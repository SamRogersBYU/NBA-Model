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


@dataclass
class Ratings:
    players: pd.DataFrame            # index player_id: O, D, net, prior_O, prior_D, poss, name, team_id, pos
    intercept: float                 # league points per 100 possessions
    home: float                      # home edge in points per 100 (split +h/2 / -h/2)
    as_of: str
    params: dict = field(default_factory=dict)

    def get(self, pid: str) -> tuple[float, float]:
        if pid in self.players.index:
            r = self.players.loc[pid]
            return float(r.O), float(r.D)
        return config.REPLACEMENT_O, config.REPLACEMENT_D


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load stints and box scores once (backtests reuse them for every date)."""
    st = store.read("""SELECT s.game_id, s.home_players, s.away_players, s.home_pts, s.away_pts,
                              s.home_poss, s.away_poss, s.start_sec, s.end_sec, g.game_date, g.neutral
                       FROM stints s JOIN games g USING(game_id) WHERE s.valid = 1""")
    box = store.read("""SELECT b.*, g.game_date, g.date_utc FROM box b JOIN games g USING(game_id)""")
    return st, box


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
    w = np.concatenate([wg, wg]) * poss
    keep = poss > 0
    off, de, poss, pts, homecol, w = off[keep], de[keep], poss[keep], pts[keep], homecol[keep], w[keep]
    y = 100 * pts / poss
    m = len(y)

    rows = np.repeat(np.arange(m), 5)
    Xo = sparse.csr_matrix((np.ones(5 * m), (rows, off.ravel())), shape=(m, P))
    Xd = sparse.csr_matrix((-np.ones(5 * m), (rows, de.ravel())), shape=(m, P))
    X = sparse.hstack([Xo, Xd, sparse.csr_matrix(homecol[:, None]), sparse.csr_matrix(np.ones((m, 1)))]).tocsr()
    pen = np.r_[np.full(2 * P, lam), 1e-6, 1e-6]

    # ---- pass 1: shrink toward zero (target for the box-score prior)
    b0, diag = _solve(X, y, w, pen, np.zeros(2 * P + 2))
    poss_off, poss_def = diag[:P], diag[P:2 * P]           # decayed possessions on the floor
    on_poss = (poss_off + poss_def) / 2

    # ---- box-score prior
    wb = 0.5 ** ((asof - pd.to_datetime(box.game_date)).dt.days.to_numpy() / half_life)
    agg = box.assign(**{f: box[f] * wb for f in FEATURES}).groupby("player_id")[FEATURES].sum()
    agg = agg.reindex(pids).fillna(0.0)
    denom = np.maximum(on_poss, 1.0)[:, None]
    rates = 100 * agg.to_numpy() / denom
    prior_O, prior_D = _box_prior(rates, on_poss, b0[:P], b0[P:2 * P])
    shrink = on_poss / (on_poss + config.PRIOR_HALF_POSS)
    mu_O = shrink * prior_O + (1 - shrink) * config.REPLACEMENT_O
    mu_D = shrink * prior_D + (1 - shrink) * config.REPLACEMENT_D

    # ---- pass 2: shrink toward the prior
    b, _ = _solve(X, y, w, pen, np.r_[mu_O, mu_D, 0.0, 0.0])
    O, D = b[:P], b[P:2 * P]
    home, intercept = b[2 * P], b[2 * P + 1]

    # Scoring-level drift: shrinkage and older seasons can leave the overall level stale.
    # Re-center on the last ~3 weeks of actual efficiency (cancels out of margins, fixes totals).
    days = np.concatenate([(asof - pd.to_datetime(st.game_date)).dt.days.to_numpy()] * 2)[keep]
    recent = days <= config.LEVEL_WINDOW_DAYS
    if recent.sum() > 500:
        resid = y[recent] - X[recent] @ b
        intercept += float(np.average(resid, weights=poss[recent]))

    # names / teams / positions from each player's latest box row
    latest = (box.sort_values("date_utc").groupby("player_id").tail(1)
              .set_index("player_id")[["name", "team_id", "pos"]])
    played = box[box["min"] > 0].groupby("player_id").agg(games=("game_id", "nunique"), minutes=("min", "sum"))
    df = pd.DataFrame({"O": O, "D": D, "net": O + D, "prior_O": mu_O, "prior_D": mu_D,
                       "poss": on_poss}, index=pd.Index(pids, name="player_id"))
    df = df.join(latest).join(played)
    return Ratings(players=df, intercept=float(intercept), home=float(home), as_of=as_of,
                   params={"lambda": lam, "half_life": half_life, "rows": int(m)})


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
