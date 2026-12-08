"""Fast accuracy checks for the two halves of the model (much more data than whole games).

lineup_error:  fit ratings at cutoffs, predict every lineup stretch in the following two weeks,
               score points per 100 possessions (stint level) and team points per game.
minutes_error: project every team's minutes with a perfect injury report, compare with what happened.

Flip a setting in config.py, run `python nba.py evaluate` again, and compare the numbers.
"""
import numpy as np
import pandas as pd

from . import config, ratings, schedule, store
from .minutes import MinutesBook, project, situational

SCHED = ("b2b_h", "b2b_a", "rest2_h", "rest2_a", "trav_h", "trav_a", "alt")


def _cutoffs(start: str, end: str, days: int = 14) -> list[tuple[str, str]]:
    out, d = [], pd.Timestamp(start)
    while d < pd.Timestamp(end):
        e = min(d + pd.Timedelta(days=days), pd.Timestamp(end) + pd.Timedelta(days=1))
        out.append((str(d.date()), str(e.date())))
        d = e
    return out


def lineup_error(start: str, end: str, data=None) -> dict:
    st, box = data or ratings.load_all()
    se = poss_sum = 0.0
    team_err = []
    for d, e in _cutoffs(start, end):
        r = ratings.fit(st, box, d)
        w = st[(st.game_date >= d) & (st.game_date < e)]
        if w.empty:
            continue
        O, D = r.players.O.to_dict(), r.players.D.to_dict()
        so = lambda lu: sum(O.get(p, config.REPLACEMENT_O) for p in lu.split(","))
        sd = lambda lu: sum(D.get(p, config.REPLACEMENT_D) for p in lu.split(","))
        f = {k: r.feat.get(k, 0.0) for k in ratings.SCHED_COLS} if r.feat else dict.fromkeys(ratings.SCHED_COLS, 0.0)
        c = {k: w[k].to_numpy(float) for k in SCHED}
        adj_h = (f["off_b2b"] * c["b2b_h"] + f["def_b2b"] * c["b2b_a"] + f["off_rest2"] * c["rest2_h"]
                 + f["def_rest2"] * c["rest2_a"] + f["off_trav"] * c["trav_h"] + f["def_trav"] * c["trav_a"] + 0.5 * f["alt"] * c["alt"])
        adj_a = (f["off_b2b"] * c["b2b_a"] + f["def_b2b"] * c["b2b_h"] + f["off_rest2"] * c["rest2_a"]
                 + f["def_rest2"] * c["rest2_h"] + f["off_trav"] * c["trav_a"] + f["def_trav"] * c["trav_h"] - 0.5 * f["alt"] * c["alt"])
        hc = np.where(w.neutral.to_numpy() == 1, 0.0, r.home / 2)
        yh = r.intercept + hc + np.array([so(x) for x in w.home_players]) - np.array([sd(x) for x in w.away_players]) + adj_h
        ya = r.intercept - hc + np.array([so(x) for x in w.away_players]) - np.array([sd(x) for x in w.home_players]) + adj_a
        for yhat, pts, poss in ((yh, w.home_pts, w.home_poss), (ya, w.away_pts, w.away_poss)):
            pts, poss = pts.to_numpy(float), poss.to_numpy(float)
            m = poss > 0
            se += float(np.sum(poss[m] * (100 * pts[m] / poss[m] - yhat[m]) ** 2))
            poss_sum += float(poss[m].sum())
            t = pd.DataFrame({"g": w.game_id.to_numpy()[m], "pts": pts[m], "x": poss[m] * yhat[m] / 100}).groupby("g").sum()
            team_err += list(t.pts - t.x)
    te = np.array(team_err)
    return {"stint_mse": se / poss_sum, "team_rmse": float(np.sqrt(np.mean(te ** 2))), "team_games": len(te)}


def minutes_error(start: str, end: str, data=None) -> dict:
    st, box = data or ratings.load_all()
    mb = MinutesBook(box)
    games = store.read("SELECT * FROM games ORDER BY date_utc")
    games = games[(games.game_date >= start) & (games.game_date <= end)]
    lines = store.read("SELECT game_id, spread FROM lines").set_index("game_id").spread.to_dict()
    ctx = schedule.contexts(store.read("SELECT * FROM games"))
    errs = []
    for g in games.itertuples():
        for tid, home in ((g.home_id, True), (g.away_id, False)):
            recent = mb.recent_team_games(tid, g.date_utc, config.MINUTES_LOOKBACK_GAMES)
            tb = box[(box.game_id == g.game_id) & (box.team_id == tid) & (box["min"] > 0)]
            if len(tb) < 5:
                continue
            actual = dict(zip(tb.player_id, tb["min"]))
            rot = box[box.game_id.isin(recent[:10]) & (box.team_id == tid) & (box["min"] > 0)].player_id
            cand = list(dict.fromkeys(rot.tolist() + list(actual)))
            base, lost = {}, {}
            for p in cand:
                b = mb.baseline(p, tid, g.date_utc, recent)[0] * mb.return_factor(p, tid, recent)[0]
                base[p], lost[p] = b, b * mb.recent_share(p, tid, recent)
            proj = project(base, set(actual), {p: mb.pos.get(p) for p in cand}, lost=lost)
            sp = lines.get(g.game_id)
            exp_margin = 0.0 if sp is None or sp != sp else -sp          # market line as the expected margin
            c = ctx.get(g.game_id)
            proj = situational(proj, exp_margin, bool(c and (c.b2b_h if home else c.b2b_a)))
            tot = sum(actual.values())
            errs += [proj.get(p, 0.0) - m * 240.0 / tot for p, m in actual.items()]   # overtime scaled out
    e = np.array(errs)
    return {"minutes_mae": float(np.abs(e).mean()), "minutes_rmse": float(np.sqrt((e ** 2).mean())), "player_games": len(e)}
