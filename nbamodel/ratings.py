"""Player ratings: offensive and defensive RAPM with a box-score prior.

Model (one row per team-offense stint):
    100 * points / possessions = intercept + home/2 + sum(O of 5 offensive players) - sum(D of 5 defenders)

Solved as weighted ridge regression that shrinks each player toward a prior instead of toward zero:
    minimize  sum_w (y - X b)^2 + lambda * sum (b - prior)^2
Weights = possessions x recency decay.

The prior comes from box-score stats (a "statistical plus-minus"): regress a first-pass RAPM on
per-100 box rates, then blend that prediction with replacement level by sample size. Players
with lots of minutes are driven by their on/off data; rookies and bench guys lean on the prior.

Units: points per 100 possessions vs. an average player. Net = O + D (higher is better for both).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import config, store

FEATURES = ["pts", "fga", "fta", "fg3a", "ast", "tov", "oreb", "dreb", "stl", "blk", "pf"]
SHOT_FEATURES = ["rim_fga", "rim_fgm", "mid_fga", "mid_fgm", "ast_fgm", "unast_fgm"]   # from play-by-play
_SHOTS = {}     # per-stint shooter detail, filled by load_all (see _luck)
_BIO = {}       # player_id -> birth date as a fractional year


@dataclass
class Ratings:
    players: pd.DataFrame            # index player_id: O, D, net, prior_O, prior_D, poss, name, team_id, pos
    intercept: float                 # league points per 100 possessions
    home: float                      # home edge in points per 100 (split +h/2 / -h/2)
    as_of: str
    params: dict = field(default_factory=dict)
    feat: dict = field(default_factory=dict)  # schedule effects, points per 100 (see SCHED_COLS)

    def get(self, pid: str) -> tuple[float, float]:
        if pid in self.players.index:
            r = self.players.loc[pid]
            return float(r.O), float(r.D)
        return config.REPLACEMENT_O, config.REPLACEMENT_D


SCHED_COLS = ["off_b2b", "def_b2b", "off_rest2", "def_rest2", "off_trav", "def_trav", "alt"]


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load stints and box scores once (backtests reuse them for every date).

    Each stint also gets a garbage-time flag and its game's schedule context."""
    from . import schedule
    st = store.read("""SELECT s.rowid AS rid, s.game_id, s.period, s.home_players, s.away_players, s.home_pts,
                              s.away_pts, s.home_poss, s.away_poss, s.start_sec, s.end_sec, s.valid,
                              s.home_shots, s.away_shots, g.game_date, g.neutral
                       FROM stints s JOIN games g USING(game_id)""")
    box = store.read("""SELECT b.*, g.game_date, g.date_utc, sh.rim_fga, sh.rim_fgm, sh.mid_fga, sh.mid_fgm,
                               sh.ast2m, sh.ast3m
                        FROM box b JOIN games g USING(game_id)
                        LEFT JOIN shots sh ON sh.game_id = b.game_id AND sh.player_id = b.player_id""")
    for c in ("rim_fga", "rim_fgm", "mid_fga", "mid_fgm", "ast2m", "ast3m"):
        box[c] = box[c].fillna(0.0)
    box["ast_fgm"] = box.ast2m + box.ast3m
    box["unast_fgm"] = (box.fgm - box.ast_fgm).clip(lower=0)
    bio = store.read("SELECT player_id, dob, height FROM bio")
    _BIO.clear()
    for pid, dob in zip(bio.player_id, bio.dob):
        if dob:
            d = pd.Timestamp(dob)
            _BIO[pid] = d.year + (d.dayofyear - 1) / 365.25
    box = box.merge(bio[["player_id", "height"]], on="player_id", how="left")
    st = st.sort_values(["game_id", "start_sec", "rid"])
    lead = (st.groupby("game_id").home_pts.cumsum() - st.home_pts) - (st.groupby("game_id").away_pts.cumsum() - st.away_pts)
    rem = 2880 - st.start_sec
    big = (((rem <= 720) & (rem > 540) & (lead.abs() >= 25)) | ((rem <= 540) & (rem > 360) & (lead.abs() >= 20))
           | ((rem <= 360) & (lead.abs() >= 10))) & (st.period == 4)
    starters = box[box.starter == 1].groupby("game_id").player_id.agg(set).to_dict()
    on = [sum(p in starters.get(g, ()) for p in (h + "," + a).split(","))
          for g, h, a in zip(st.game_id, st.home_players, st.away_players)]
    st["garbage"] = (big & (np.array(on) <= 2)).astype(int)
    st["lead0"] = lead                                   # home lead when the stint started
    pend = np.where(st.period <= 4, st.period * 720, 2880 + (st.period - 4) * 300)
    st["rem"] = pend - st.start_sec                      # seconds left in the period at the start
    st["late"] = (st.period >= 4).astype(int)
    st = st[st.valid == 1].drop(columns=["valid"])
    # shooter detail -> flat arrays (stint rid, side 0=home/1=away, player, 3PA, 3PM, FTA, FTM)
    rid, side, pid, vals = [], [], [], []
    for r, h, a in zip(st.rid, st.home_shots.fillna(""), st.away_shots.fillna("")):
        for sd, txt in ((0, h), (1, a)):
            for e in filter(None, txt.split(";")):
                p, *v = e.split(":")
                rid.append(r); side.append(sd); pid.append(p); vals.append(v)
    v = np.array(vals, dtype=float).reshape(-1, 4)
    _SHOTS.clear()
    _SHOTS.update(rid=np.array(rid), side=np.array(side), pid=np.array(pid), a3=v[:, 0], m3=v[:, 1],
                  af=v[:, 2], mf=v[:, 3])
    st = st.drop(columns=["home_shots", "away_shots"])

    games = store.read("SELECT game_id, date_utc, game_date, home_abbr, away_abbr, neutral FROM games")
    ctx = pd.DataFrame([{"game_id": k, **v.as_dict()} for k, v in schedule.contexts(games).items()])
    st = st.merge(ctx, on="game_id", how="left").fillna({c: 0.0 for c in ctx.columns if c != "game_id"})
    return st, box


def _luck(st: pd.DataFrame, box: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Points above expectation on threes and free throws, per stint, for the home and away offense.

    Expected makes use each shooter's own 3P% and FT% from games before the fit date, pulled toward
    the league average (LUCK_K3 / LUCK_KFT attempts of league-average shooting)."""
    n = len(st)
    if not _SHOTS or n == 0:
        return np.zeros(n), np.zeros(n)
    tot = box.groupby("player_id")[["fg3m", "fg3a", "ftm", "fta"]].sum()
    lg3 = tot.fg3m.sum() / max(tot.fg3a.sum(), 1)
    lgf = tot.ftm.sum() / max(tot.fta.sum(), 1)
    p3 = (tot.fg3m + config.LUCK_K3 * lg3) / (tot.fg3a + config.LUCK_K3)
    pf = (tot.ftm + config.LUCK_KFT * lgf) / (tot.fta + config.LUCK_KFT)
    pos = pd.Series(np.arange(n), index=st.rid.to_numpy())
    S = _SHOTS
    m = np.isin(S["rid"], st.rid.to_numpy())
    row = pos.reindex(S["rid"][m]).to_numpy()
    ids = pd.Index(S["pid"][m])
    e3 = p3.reindex(ids).fillna(lg3).to_numpy()
    ef = pf.reindex(ids).fillna(lgf).to_numpy()
    luck = 3 * (S["m3"][m] - S["a3"][m] * e3) + (S["mf"][m] - S["af"][m] * ef)
    sd = S["side"][m]
    return (np.bincount(row[sd == 0], luck[sd == 0], minlength=n),
            np.bincount(row[sd == 1], luck[sd == 1], minlength=n))


def _age_gain(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Expected change in net rating (pts/100) from age a1 to a2: yearly change AGE_SLOPE*(AGE_PEAK-age),
    held flat outside ages 20-36."""
    k, pk, lo, hi = config.AGE_SLOPE, config.AGE_PEAK, 20.0, 36.0
    def F(a):
        a = np.asarray(a, dtype=float)
        s_lo, s_hi = k * (pk - lo), k * (pk - hi)
        mid = s_lo * lo + k * (pk * (np.clip(a, lo, hi) - lo) - (np.clip(a, lo, hi) ** 2 - lo ** 2) / 2)
        return np.where(a < lo, s_lo * a, mid + np.where(a > hi, s_hi * (a - hi), 0.0))
    return F(a2) - F(a1)


def _solve(X, y, w, pen, prior):
    XtW = X.T.multiply(w).tocsr()
    A = (XtW @ X).toarray()
    diag = A.diagonal().copy()                 # = weighted possessions per column
    b = XtW @ y + pen * prior
    A[np.diag_indices_from(A)] += pen
    return np.linalg.solve(A, b), diag


def fit(st: pd.DataFrame, box: pd.DataFrame, as_of: str, lam: float | None = None,
        half_life: float | None = None) -> Ratings:
    lam = lam or config.RIDGE_LAMBDA
    half_life = half_life or config.HALF_LIFE_DAYS
    st = st[st.game_date < as_of]
    box = box[box.game_date < as_of]
    if st.empty:
        raise ValueError(f"No games before {as_of}. Run backfill first.")
    asof = pd.Timestamp(as_of)
    wg = 0.5 ** ((asof - pd.to_datetime(st.game_date)).dt.days.to_numpy() / half_life)

    hp = st.home_players.str.split(",").tolist()
    ap = st.away_players.str.split(",").tolist()
    pids = sorted({p for lu in hp for p in lu} | {p for lu in ap for p in lu})
    idx = {p: i for i, p in enumerate(pids)}
    P = len(pids)
    H = np.array([[idx[p] for p in lu] for lu in hp])
    A = np.array([[idx[p] for p in lu] for lu in ap])

    off, de = np.vstack([H, A]), np.vstack([A, H])
    poss = np.concatenate([st.home_poss.to_numpy(), st.away_poss.to_numpy()])
    pts = np.concatenate([st.home_pts.to_numpy(), st.away_pts.to_numpy()]).astype(float)
    neutral = st.neutral.to_numpy() == 1
    homecol = np.concatenate([np.where(neutral, 0.0, 0.5), np.where(neutral, 0.0, -0.5)])
    gw = np.ones(len(st))
    if config.USE_GARBAGE_FILTER and "garbage" in st:
        gw = np.where(st.garbage.to_numpy() == 1, config.GARBAGE_WEIGHT, 1.0)
    if config.USE_ENDGAME_FILTER and "rem" in st:        # intentional-foul stretches at the end of close games
        lead = st.lead0.abs().to_numpy()
        eg = ((st.late.to_numpy() == 1) & (st.rem.to_numpy() <= config.ENDGAME_SECONDS)
              & (lead >= config.ENDGAME_LEAD[0]) & (lead <= config.ENDGAME_LEAD[1]))
        gw = np.where(eg, config.ENDGAME_WEIGHT, gw)
    pts_raw = pts.copy()
    if config.USE_LUCK_ADJUST:
        lh, la = _luck(st, box)
        pts = pts - config.LUCK_WEIGHT * np.concatenate([lh, la])
    w = np.concatenate([wg * gw, wg * gw]) * poss
    # schedule context: rows 0..n-1 are the home team on offense, n..2n-1 the away team on offense
    F = np.zeros((2 * len(st), len(SCHED_COLS)))
    if config.USE_SCHEDULE_FEATURES and "b2b_h" in st:
        c = {k: st[k].to_numpy(dtype=float) for k in ("b2b_h", "b2b_a", "rest2_h", "rest2_a", "trav_h", "trav_a", "alt")}
        F[:, 0] = np.r_[c["b2b_h"], c["b2b_a"]]
        F[:, 1] = np.r_[c["b2b_a"], c["b2b_h"]]
        F[:, 2] = np.r_[c["rest2_h"], c["rest2_a"]]
        F[:, 3] = np.r_[c["rest2_a"], c["rest2_h"]]
        F[:, 4] = np.r_[c["trav_h"], c["trav_a"]]
        F[:, 5] = np.r_[c["trav_a"], c["trav_h"]]
        F[:, 6] = np.r_[0.5 * c["alt"], -0.5 * c["alt"]]
    keep = (poss > 0) & (w > 0)
    off, de, poss, pts, homecol, w, F = off[keep], de[keep], poss[keep], pts[keep], homecol[keep], w[keep], F[keep]
    y = 100 * pts / poss
    y_raw = 100 * pts_raw[keep] / poss          # actual scoring, for the league level
    if config.USE_AGE_CURVE and _BIO:
        # express every past stint in terms of each player's expected level today
        dob = np.array([_BIO.get(p, np.nan) for p in pids])
        gd = pd.to_datetime(st.game_date)
        t = np.concatenate([(gd.dt.year + (gd.dt.dayofyear - 1) / 365.25).to_numpy()] * 2)[keep]
        now = asof.year + (asof.dayofyear - 1) / 365.25
        gain = np.nan_to_num(_age_gain(t[:, None] - dob[off], now - dob[off]))
        loss = np.nan_to_num(_age_gain(t[:, None] - dob[de], now - dob[de]))
        so = config.AGE_O_SHARE
        y = y + so * gain.sum(1) - (1 - so) * loss.sum(1)
    m = len(y)
    nf = len(SCHED_COLS)

    rows = np.repeat(np.arange(m), 5)
    Xo = sparse.csr_matrix((np.ones(5 * m), (rows, off.ravel())), shape=(m, P))
    Xd = sparse.csr_matrix((-np.ones(5 * m), (rows, de.ravel())), shape=(m, P))
    X = sparse.hstack([Xo, Xd, sparse.csr_matrix(F), sparse.csr_matrix(homecol[:, None]),
                       sparse.csr_matrix(np.ones((m, 1)))]).tocsr()
    pen = np.r_[np.full(P, lam), np.full(P, lam * config.LAMBDA_D_MULT), np.full(nf, config.SCHEDULE_LAMBDA), 1e-6, 1e-6]
    iF, iH, iC = 2 * P, 2 * P + nf, 2 * P + nf + 1

    # ---- pass 1: shrink toward zero (target for the box-score prior)
    b0, diag = _solve(X, y, w, pen, np.zeros(2 * P + nf + 2))
    poss_off, poss_def = diag[:P], diag[P:2 * P]           # decayed possessions on the floor
    on_poss = (poss_off + poss_def) / 2

    # ---- box-score prior
    wb = 0.5 ** ((asof - pd.to_datetime(box.game_date)).dt.days.to_numpy() / half_life)
    feats = FEATURES + (SHOT_FEATURES if config.USE_SHOT_PRIOR else [])
    agg = box.assign(**{f: box[f] * wb for f in feats}).groupby("player_id")[feats].sum()
    agg = agg.reindex(pids).fillna(0.0)
    denom = np.maximum(on_poss, 1.0)[:, None]
    rates = 100 * agg.to_numpy() / denom
    if config.USE_SHOT_PRIOR:                      # size and age, filled with typical values when unknown
        h = box.groupby("player_id").height.last().reindex(pids)
        age = asof.year + (asof.dayofyear - 1) / 365.25 - pd.Series([_BIO.get(p, np.nan) for p in pids])
        rates = np.c_[rates, h.fillna(h.median()).to_numpy(), age.fillna(26.0).clip(19, 40).to_numpy()]
    prior_O, prior_D = _box_prior(rates, on_poss, b0[:P], b0[P:2 * P])
    shrink_O = on_poss / (on_poss + config.PRIOR_HALF_POSS)
    shrink_D = on_poss / (on_poss + config.PRIOR_HALF_POSS * config.PRIOR_HALF_D_MULT)
    mu_O = shrink_O * prior_O + (1 - shrink_O) * config.REPLACEMENT_O
    mu_D = shrink_D * prior_D + (1 - shrink_D) * config.REPLACEMENT_D

    # ---- pass 2: shrink toward the prior
    b, _ = _solve(X, y, w, pen, np.r_[mu_O, mu_D, np.zeros(nf), 0.0, 0.0])
    O, D = b[:P], b[P:2 * P]
    if config.HALF_LIFE_D and config.HALF_LIFE_D != half_life:   # defense on its own memory
        wd = (0.5 ** ((asof - pd.to_datetime(st.game_date)).dt.days.to_numpy() / config.HALF_LIFE_D))
        wd = (np.concatenate([wd * gw, wd * gw]) * np.concatenate([st.home_poss.to_numpy(), st.away_poss.to_numpy()]))[keep]
        bd, _ = _solve(X, y, wd, pen, np.r_[mu_O, mu_D, np.zeros(nf), 0.0, 0.0])
        D = bd[P:2 * P]
    feat = {k: float(v) for k, v in zip(SCHED_COLS, b[iF:iF + nf])}
    home, intercept = b[iH], b[iC]

    # Scoring-level drift: shrinkage and older seasons can leave the overall level stale.
    # Re-center on the last ~3 weeks of actual efficiency (cancels out of margins, fixes totals).
    days = np.concatenate([(asof - pd.to_datetime(st.game_date)).dt.days.to_numpy()] * 2)[keep]   # same row order
    recent = days <= config.LEVEL_WINDOW_DAYS
    if recent.sum() > 500:
        resid = y_raw[recent] - X[recent] @ b       # level from real points, not luck-adjusted ones
        intercept += float(np.average(resid, weights=poss[recent]))

    # names / teams / positions from each player's latest box row
    latest = (box.sort_values("date_utc").groupby("player_id").tail(1)
              .set_index("player_id")[["name", "team_id", "pos"]])
    played = box[box["min"] > 0].groupby("player_id").agg(games=("game_id", "nunique"), minutes=("min", "sum"))
    df = pd.DataFrame({"O": O, "D": D, "net": O + D, "prior_O": mu_O, "prior_D": mu_D,
                       "poss": on_poss}, index=pd.Index(pids, name="player_id"))
    df = df.join(latest).join(played)
    return Ratings(players=df, intercept=float(intercept), home=float(home), as_of=as_of,
                   params={"lambda": lam, "half_life": half_life, "rows": int(m)}, feat=feat)


def _box_prior(rates, on_poss, rapm_O, rapm_D):
    """Weighted ridge of first-pass RAPM on standardized per-100 box rates."""
    fit_mask = on_poss >= 400
    if fit_mask.sum() < 40:                 # thin history (first weeks of a fresh database)
        if (on_poss > 0).sum() < 15:
            return np.zeros(len(rates)), np.zeros(len(rates))
        fit_mask = on_poss >= np.sort(on_poss)[-min(40, int((on_poss > 0).sum()))]
    Z = rates[fit_mask]
    mean, sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
    Zs = (Z - mean) / sd
    wts = on_poss[fit_mask]
    Zs1 = np.c_[Zs, np.ones(len(Zs))]
    pen = np.r_[np.full(Zs.shape[1], config.SPM_ALPHA * wts.mean()), 1e-6]
    out = []
    for target in (rapm_O[fit_mask], rapm_D[fit_mask]):
        A = (Zs1 * wts[:, None]).T @ Zs1 + np.diag(pen)
        coef = np.linalg.solve(A, (Zs1 * wts[:, None]).T @ target)
        all_z = np.c_[(np.clip(rates, 0, None) - mean) / sd, np.ones(len(rates))]
        out.append(np.clip(all_z @ coef, -8, 8))
    return out[0], out[1]


def current(as_of: str | None = None) -> Ratings:
    from datetime import date, timedelta
    st, box = load_all()
    as_of = as_of or (date.today() + timedelta(days=1)).isoformat()
    return fit(st, box, as_of)
