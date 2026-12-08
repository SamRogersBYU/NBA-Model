"""Walk-forward backtest: for each date, fit only on earlier games, predict, compare to results
and to DraftKings' closing line.

mode="known": the players who actually suited up are treated as known (what a good injury feed
              gives you by tip-off); their minutes are still projected from earlier games.
mode="naive": ignore injury news; assume everyone from the recent rotation is available.
mode="perfect": like a perfect injury report: the recent rotation is listed, players who sat are
              marked out and their minutes are handed to teammates (what the live model does).
"""
import numpy as np
import pandas as pd

from . import config, ratings, schedule, store
from .minutes import MinutesBook
from .model import PaceBook, TeamInput, predict_game


class Context:
    """Everything a backtest needs, loaded once."""

    def __init__(self):
        self.st, self.box = ratings.load_all()
        self.games = store.read("SELECT * FROM games ORDER BY date_utc")
        self.lines = store.read("SELECT * FROM lines")
        self.mb = MinutesBook(self.box)
        self.pb = PaceBook(self.st, self.games)
        self.ctx = schedule.contexts(self.games)


def team_input(ctx: Context, game, tid: str, mode: str) -> TeamInput:
    recent = ctx.mb.recent_team_games(tid, game.date_utc, config.MINUTES_LOOKBACK_GAMES)
    if mode == "perfect":
        gb = ctx.box[(ctx.box.game_id == game.game_id) & (ctx.box.team_id == tid) & (ctx.box["min"] > 0)]
        played = set(gb.player_id)
        rot = ctx.box[ctx.box.game_id.isin(recent[:10]) & (ctx.box.team_id == tid) & (ctx.box["min"] > 0)]
        cand = list(dict.fromkeys(rot.player_id.tolist() + gb.player_id.tolist()))
        base, lost, flags = {}, {}, {}
        for p in cand:
            b = ctx.mb.baseline(p, tid, game.date_utc, recent)[0]
            f, note = ctx.mb.return_factor(p, tid, recent)
            base[p] = b * f
            lost[p] = base[p] * ctx.mb.recent_share(p, tid, recent)
            if note:
                flags[p] = note
        return TeamInput(team_id=tid, players={p: float(p in played) for p in cand}, baselines=base, lost=lost,
                         positions={p: ctx.mb.pos.get(p) for p in cand}, flags=flags)
    if mode == "known":
        gb = ctx.box[(ctx.box.game_id == game.game_id) & (ctx.box.team_id == tid) & (ctx.box["min"] > 0)]
        cand = gb.player_id.tolist()
    else:
        last5 = recent[:5]
        b = ctx.box[ctx.box.game_id.isin(last5) & (ctx.box.team_id == tid) & (ctx.box["min"] > 0)]
        cand = b.player_id.unique().tolist()
    base, flags = {}, {}
    for p in cand:
        b = ctx.mb.baseline(p, tid, game.date_utc, recent)[0]
        f, note = ctx.mb.return_factor(p, tid, recent)
        base[p] = b * f
        if note:
            flags[p] = note
    return TeamInput(team_id=tid, players={p: 1.0 for p in cand}, baselines=base,
                     positions={p: ctx.mb.pos.get(p) for p in cand}, flags=flags)


def run(start: str, end: str, mode: str = "known", lam=None, half_life=None, every: int = 1,
        ctx: Context | None = None, log=print) -> pd.DataFrame:
    ctx = ctx or Context()
    g = ctx.games[(ctx.games.game_date >= start) & (ctx.games.game_date <= end)]
    dates = sorted(g.game_date.unique())[::every]
    rows = []
    for i, d in enumerate(dates):
        r = ratings.fit(ctx.st, ctx.box, d, lam, half_life)
        paces, league = ctx.pb.get(d)
        for game in g[g.game_date == d].itertuples():
            home = team_input(ctx, game, game.home_id, mode)
            away = team_input(ctx, game, game.away_id, mode)
            if not home.players or not away.players:
                continue
            p = predict_game(r, home, away, paces.get(game.home_id, league), paces.get(game.away_id, league),
                             league, bool(game.neutral), ctx=ctx.ctx.get(game.game_id))
            rows.append({"game_id": game.game_id, "game_date": d, "matchup": f"{game.away_abbr}@{game.home_abbr}",
                         "model_margin": p["margin"], "model_total": p["total"], "home_win_prob": p["home_win_prob"],
                         "actual_margin": game.home_pts - game.away_pts, "actual_total": game.home_pts + game.away_pts})
        if (i + 1) % 10 == 0:
            log(f"  {i + 1}/{len(dates)} dates")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.merge(ctx.lines[["game_id", "spread", "total", "spread_open", "total_open"]], on="game_id", how="left")


def summarize(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["spread"]).copy()
    d["market_margin"] = -d.spread
    out = {"games": len(df), "games_with_line": len(d)}
    err = df.actual_margin - df.model_margin
    out["model_mae"] = err.abs().mean()
    out["model_rmse"] = np.sqrt((err ** 2).mean())
    out["model_bias"] = err.mean()
    out["market_mae"] = (d.actual_margin - d.market_margin).abs().mean()
    out["model_mae_same_games"] = (d.actual_margin - d.model_margin).abs().mean()
    out["total_mae"] = (df.actual_total - df.model_total).abs().mean()
    out["total_bias"] = (df.actual_total - df.model_total).mean()
    out["market_total_mae"] = (d.actual_total - d.total).abs().mean()
    # does the model add information beyond the market?  actual = a + b*market + c*(model - market)
    X = np.c_[np.ones(len(d)), d.market_margin, d.model_margin - d.market_margin]
    coef, res, *_ = np.linalg.lstsq(X, d.actual_margin, rcond=None)
    resid = d.actual_margin - X @ coef
    s2 = resid @ resid / max(len(d) - 3, 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    out["edge_coef"], out["edge_coef_se"] = coef[2], se[2]
    # against the spread
    d["edge"] = d.model_margin - d.market_margin
    cover = d.actual_margin + d.spread          # >0 home covered
    ats = {}
    for t in (0, 1, 2, 3, 4):
        pick = d[d.edge.abs() >= t]
        won = ((pick.edge > 0) & (cover[pick.index] > 0)) | ((pick.edge < 0) & (cover[pick.index] < 0))
        push = cover[pick.index] == 0
        n = int((~push).sum())
        ats[t] = (int(won.sum()), n, won.sum() / n if n else float("nan"))
    out["ats"] = ats
    # totals
    d["tedge"] = d.model_total - d.total
    over = d.actual_total - d.total
    tot = {}
    for t in (0, 2, 4, 6):
        pick = d[d.tedge.abs() >= t]
        won = ((pick.tedge > 0) & (over[pick.index] > 0)) | ((pick.tedge < 0) & (over[pick.index] < 0))
        n = int((over[pick.index] != 0).sum())
        tot[t] = (int(won.sum()), n, won.sum() / n if n else float("nan"))
    out["totals"] = tot
    # line movement: does the model's edge vs the OPEN predict where the line CLOSES?
    o = d.dropna(subset=["spread_open"])
    move = o.spread_open - o.spread             # >0 = line moved toward home
    edge_open = o.model_margin + o.spread_open
    out["clv_corr"] = float(np.corrcoef(edge_open, move)[0, 1]) if len(o) > 5 else float("nan")
    big = o[edge_open.abs() >= 2]
    out["clv_avg_move_with_model"] = float((np.sign(edge_open[big.index]) * move[big.index]).mean()) if len(big) else float("nan")
    out["clv_n"] = len(big)
    # baseline: a know-nothing "home team by 2" model also 'predicts' moves, because noisy openers revert
    dumb = 2.0 + o.spread_open
    bigd = dumb.abs() >= 2
    out["clv_dumb_move"] = float((np.sign(dumb[bigd]) * move[bigd]).mean()) if bigd.any() else float("nan")
    out["clv_dumb_n"] = int(bigd.sum())
    # win probability
    p = df.home_win_prob.clip(1e-4, 1 - 1e-4)
    y = (df.actual_margin > 0).astype(float)
    out["brier"] = ((p - y) ** 2).mean()
    out["resid_sd"] = err.std()
    return out


def report(s: dict) -> str:
    lines = [
        f"Games: {s['games']}  (with DraftKings line: {s['games_with_line']})",
        f"Margin MAE   model {s['model_mae_same_games']:.2f}  vs  market {s['market_mae']:.2f}   (lower is better)",
        f"Model bias {s['model_bias']:+.2f} pts | residual SD {s['resid_sd']:.2f} | Brier {s['brier']:.3f}",
        f"Total MAE    model {s['total_mae']:.2f}  vs  market {s['market_total_mae']:.2f}  (model bias {s['total_bias']:+.2f})",
        f"Info beyond market: coef on (model - market) = {s['edge_coef']:.2f} +/- {s['edge_coef_se']:.2f}"
        "  (0 = no extra info, 1 = model fully right)",
        "ATS vs closing spread (need 52.4% to beat -110):",
    ]
    for t, (w, n, pct) in s["ats"].items():
        lines.append(f"   edge >= {t} pts: {w}-{n - w}  ({pct:.1%})" if n else f"   edge >= {t} pts: no bets")
    lines.append("Totals vs closing total:")
    for t, (w, n, pct) in s["totals"].items():
        lines.append(f"   edge >= {t} pts: {w}-{n - w}  ({pct:.1%})" if n else f"   edge >= {t} pts: no bets")
    lines.append(f"Opening line -> close: when model disagrees with the OPEN by 2+, the line moves "
                 f"{s['clv_avg_move_with_model']:+.2f} pts toward the model (n={s['clv_n']}); "
                 f"know-nothing baseline {s['clv_dumb_move']:+.2f} (n={s['clv_dumb_n']})")
    return "\n".join(lines)
