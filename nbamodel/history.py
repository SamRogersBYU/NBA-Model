"""Season record: one pre-game prediction for every finished game this season.

Two sources, best first:
  live      - the last prediction the pipeline logged before tip-off (injury report as of then)
  backfill  - walk-forward: ratings fit only on earlier games, minutes projected from earlier games,
              and the players who actually suited up (about what the final injury report says)
Backfilled rows are computed once and stored, so daily runs only add the newest games.
"""
import pandas as pd

from . import config, ratings, store
from .backtest import Context, team_input
from .model import predict_game

SCHEMA = """CREATE TABLE IF NOT EXISTS history (
    game_id TEXT PRIMARY KEY, game_date TEXT, model_margin REAL, model_total REAL,
    home_win_prob REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, version TEXT)"""


def _ensure(con):
    con.execute(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(history)")}
    if "version" not in cols:            # databases made before versioning
        con.execute("ALTER TABLE history ADD COLUMN version TEXT")


def update(season: int, log=print) -> int:
    """Backfill any finished game without a prediction from the current model version."""
    with store.connect() as con:
        _ensure(con)
        done = {r[0] for r in con.execute("SELECT game_id FROM history WHERE version = ?", (config.MODEL_VERSION,))}
    games = store.read("SELECT * FROM games WHERE season = ? ORDER BY date_utc", (season,))
    todo = games[~games.game_id.isin(done)]
    if todo.empty:
        return 0
    ctx = Context()
    dates = sorted(todo.game_date.unique())
    log(f"Season record: predicting {len(todo)} games over {len(dates)} dates (one-time catch-up)...")
    rows = []
    for i, d in enumerate(dates, 1):
        try:
            r = ratings.fit(ctx.st, ctx.box, d)
        except ValueError:      # nothing earlier to learn from (first day in the database)
            rows += [(g.game_id, d, None, None, None) for g in todo[todo.game_date == d].itertuples()]  # noqa
            continue
        paces, league = ctx.pb.get(d)
        for g in todo[todo.game_date == d].itertuples():
            home, away = team_input(ctx, g, g.home_id, "known"), team_input(ctx, g, g.away_id, "known")
            if not home.players or not away.players:
                continue
            p = predict_game(r, home, away, paces.get(g.home_id, league), paces.get(g.away_id, league),
                             league, bool(g.neutral), ctx=ctx.ctx.get(g.game_id))
            rows.append((g.game_id, d, round(p["margin"], 3), round(p["total"], 2), round(p["home_win_prob"], 4)))
        if i % 10 == 0:
            log(f"  {i}/{len(dates)} dates")
    with store.connect() as con:
        con.executemany("INSERT OR REPLACE INTO history (game_id, game_date, model_margin, model_total, home_win_prob,"
                        " version) VALUES (?,?,?,?,?,?)", [r + (config.MODEL_VERSION,) for r in rows])
    return len(rows)


def season_games(season: int) -> pd.DataFrame:
    """Finished games with the prediction used for the record, the closing lines and the result."""
    with store.connect() as con:
        _ensure(con)
    g = store.read("""SELECT g.game_id, g.game_date, g.date_utc, g.home_abbr, g.away_abbr, g.home_pts, g.away_pts,
                             g.neutral, h.model_margin, h.model_total, h.home_win_prob,
                             l.spread, l.spread_open, l.total, l.ml_home, l.ml_away
                      FROM games g JOIN history h USING(game_id) LEFT JOIN lines l USING(game_id)
                      WHERE g.season = ? ORDER BY g.date_utc""", (season,))
    g["source"] = "backfill"
    live = store.read("SELECT game_id, created_at, model_margin, model_total, home_win_prob FROM predictions")
    if not live.empty and not g.empty:
        live["created"] = pd.to_datetime(live.created_at, utc=True, format="ISO8601", errors="coerce")
        tips = g.set_index("game_id").date_utc.map(lambda s: pd.to_datetime(s, utc=True))
        live = live[live.game_id.isin(tips.index)]
        live = live[live.created < live.game_id.map(tips)]
        last = live.sort_values("created").groupby("game_id").tail(1).set_index("game_id")
        m = g.game_id.isin(last.index)
        for col in ("model_margin", "model_total", "home_win_prob"):
            g[col] = g["game_id"].map(last[col]).fillna(g[col])
        g["source"] = g["source"].where(~m, "live")
    return g
