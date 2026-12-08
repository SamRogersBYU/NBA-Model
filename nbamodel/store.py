"""SQLite storage. One file (data/nba.db); every table is safe to re-write per game."""
import gzip
import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY, date_utc TEXT, game_date TEXT, season INT, season_type INT,
    home_id TEXT, away_id TEXT, home_abbr TEXT, away_abbr TEXT, home_pts INT, away_pts INT,
    neutral INT, periods INT, stint_quality REAL, fetched_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS box (
    game_id TEXT, team_id TEXT, player_id TEXT, name TEXT, pos TEXT, starter INT, dnp INT, reason TEXT,
    min REAL, pts REAL, fgm REAL, fga REAL, fg3m REAL, fg3a REAL, ftm REAL, fta REAL, oreb REAL, dreb REAL,
    ast REAL, stl REAL, blk REAL, tov REAL, pf REAL, pm REAL, PRIMARY KEY (game_id, player_id));
CREATE TABLE IF NOT EXISTS stints (
    game_id TEXT, period INT, start_sec REAL, end_sec REAL, home_players TEXT, away_players TEXT,
    home_pts INT, away_pts INT, home_poss REAL, away_poss REAL, valid INT, home_shots TEXT, away_shots TEXT);
CREATE INDEX IF NOT EXISTS stints_game ON stints(game_id);
CREATE TABLE IF NOT EXISTS shots (
    game_id TEXT, player_id TEXT, rim_fga INT, rim_fgm INT, mid_fga INT, mid_fgm INT, ast2m INT, ast3m INT,
    PRIMARY KEY (game_id, player_id));
CREATE TABLE IF NOT EXISTS bio (player_id TEXT PRIMARY KEY, dob TEXT, height REAL, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS lines (
    game_id TEXT PRIMARY KEY, provider TEXT, spread REAL, total REAL, spread_open REAL, total_open REAL,
    ml_home REAL, ml_away REAL);
CREATE TABLE IF NOT EXISTS line_snapshots (
    game_id TEXT, captured_at TEXT, provider TEXT, spread REAL, total REAL, spread_open REAL,
    total_open REAL, ml_home REAL, ml_away REAL);
CREATE TABLE IF NOT EXISTS predictions (
    game_id TEXT, created_at TEXT, game_date TEXT, home_abbr TEXT, away_abbr TEXT,
    model_margin REAL, model_total REAL, home_win_prob REAL, market_spread REAL, market_total REAL,
    edge_spread REAL, edge_total REAL, notes TEXT);
CREATE TABLE IF NOT EXISTS injury_snapshots (
    captured_at TEXT, player_id TEXT, name TEXT, team_id TEXT, status TEXT, designation TEXT,
    prob REAL, comment TEXT, comment_date TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS players (
    player_id TEXT PRIMARY KEY, name TEXT, pos TEXT, team_id TEXT, updated_at TEXT);
"""


@contextmanager
def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    try:
        con.executescript(SCHEMA)
        cols = {r[1] for r in con.execute("PRAGMA table_info(stints)")}
        for c in ("home_shots", "away_shots"):          # databases made before shot detail existed
            if c not in cols:
                con.execute(f"ALTER TABLE stints ADD COLUMN {c} TEXT")
        yield con
        con.commit()
    finally:
        con.close()


def _insert(con, table: str, rows: list[dict], replace=True):
    if not rows:
        return
    cols = list(rows[0].keys())
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    con.executemany(f"{verb} INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [tuple(r.get(c) for c in cols) for r in rows])


def save_game(con, parsed: dict):
    g = dict(parsed["game"])
    gid = g["game_id"]
    g.pop("completed", None)
    con.execute("DELETE FROM stints WHERE game_id=?", (gid,))
    con.execute("DELETE FROM box WHERE game_id=?", (gid,))
    con.execute("DELETE FROM shots WHERE game_id=?", (gid,))
    _insert(con, "games", [g])
    _insert(con, "box", parsed["box"])
    _insert(con, "stints", parsed["stints"], replace=False)
    _insert(con, "shots", parsed.get("shots") or [])
    if parsed.get("line"):
        _insert(con, "lines", [parsed["line"]])


def get_meta(con, key: str, default=None):
    r = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return r[0] if r else default


def set_meta(con, key: str, value):
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))


def stored_game_ids(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT game_id FROM games")}


def read(sql: str, params=()) -> pd.DataFrame:
    with connect() as con:
        return pd.read_sql_query(sql, con, params=params)


def write_raw(season: int, game_id: str, js: dict):
    d = config.RAW_DIR / str(season)
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"{game_id}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(js, f)


def iter_raw():
    for p in sorted(config.RAW_DIR.glob("*/*.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            yield json.load(f)
