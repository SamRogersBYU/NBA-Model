"""Build the website: site/index.html (layout + app) and site/data.js (every number it shows).

The page works three ways with no server code: opened from disk, hosted on GitHub Pages,
or published as a Claude artifact. Rebuild with:  python nba.py site
"""
import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, data, history, schedule, store
from .model import team_strength
from .predict import TEAM_NAMES, Slate

TEMPLATE = Path(__file__).with_name("site_template.html")
SITE_DIR = config.ROOT / "site"


def _r(x, n=2):
    return None if x is None or pd.isna(x) else round(float(x), n)


def _records(season: int) -> dict[str, str]:
    g = store.read("SELECT home_abbr, away_abbr, home_pts, away_pts FROM games WHERE season = ? AND season_type = 2",
                   (season,))
    w, l = {}, {}
    for r in g.itertuples():
        win, lose = (r.home_abbr, r.away_abbr) if r.home_pts > r.away_pts else (r.away_abbr, r.home_abbr)
        w[win] = w.get(win, 0) + 1
        l[lose] = l.get(lose, 0) + 1
    return {t: f"{w.get(t, 0)}-{l.get(t, 0)}" for t in set(w) | set(l)}


def _team_payload(slate: Slate, tid: str, abbr: str, now_utc: str, records: dict) -> dict:
    t = slate.team(tid, now_utc)
    r = slate.r
    roster = []
    for pid, prob in t.players.items():          # keep model order: the Matchup Lab replays it exactly
        o, d = r.get(pid)
        inj = slate.inj.get(pid, {})
        roster.append({"id": pid, "n": slate.names.get(pid, pid), "pos": t.positions.get(pid) or "F",
                       "O": round(o, 3), "D": round(d, 3), "b": round(t.baselines.get(pid, 0), 2),
                       "l": round(t.lost.get(pid, 0), 2), "p": round(prob, 3),
                       "st": inj.get("designation") or inj.get("status") or "",
                       "note": (inj.get("comment") or "")[:180], "ret": t.flags.get(pid, "")})
    healthy = set(t.players)
    likely = {p for p, pr in t.players.items() if pr >= 0.5}
    o1, d1, _ = team_strength(r, t, healthy)
    o2, d2, _ = team_strength(r, t, likely)
    return {"id": tid, "abbr": abbr, "name": TEAM_NAMES.get(tid, abbr), "rec": records.get(abbr, "0-0"),
            "pace": round(slate.paces.get(tid, slate.league_pace), 3), "roster": roster,
            "full": o1 + d1, "now": o2 + d2}


def _minutes_list(team, mins: dict, r) -> list:
    out = []
    for pid, m in sorted(mins.items(), key=lambda kv: -kv[1])[:10]:
        o, d = r.get(pid)
        out.append([team.names.get(pid, pid), round(m, 1), round(o, 2), round(d, 2), round(team.players.get(pid, 1), 2),
                    team.flags.get(pid, "")])
    return out


def build(days: int = 7, slate: Slate | None = None, log=print) -> Path:
    season = data.current_season()
    added = history.update(season, log)
    if added:
        log(f"  season record: {added} games added")
    today = date.today()
    slate = slate or Slate(today, log)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    records = _records(season)
    abbr_by_id = dict(store.read("SELECT home_id, home_abbr FROM games GROUP BY home_id").itertuples(index=False))

    upcoming, teams, provider = [], {}, None
    for i in range(days):
        day = today + timedelta(days=i)
        try:
            slate.refresh_news(day, log_snapshots=(i == 0))
        except Exception as e:
            log(f"  {day}: schedule unavailable ({e})")
            continue
        if i == 0:   # Matchup Lab rosters use today's injury report
            for tid in sorted(config.NBA_TEAM_IDS, key=int):
                ab = abbr_by_id.get(tid)
                if ab and (tid in slate.rosters or not slate.live):
                    teams[ab] = _team_payload(slate, tid, ab, now_utc, records)
        preds = slate.predict()
        slate.save(preds)
        provider = provider or next((g["provider"] for g in preds if g.get("provider")), None)
        for g in preds:
            upcoming.append({
                "id": g["game_id"], "d": g["game_date"], "t": g["date_utc"], "state": g["state"],
                "a": g["away_abbr"], "h": g["home_abbr"],
                "mm": _r(g["model_margin"], 3), "mt": _r(g["model_total"]), "wp": _r(g["home_win_prob"], 4),
                "sp": _r(g["market_spread"], 1), "so": _r(g["spread_open"], 1), "tt": _r(g["market_total"], 1),
                "mlh": _r(g.get("ml_home"), 0), "mla": _r(g.get("ml_away"), 0),
                "news": [{"team": n["team"], "n": n["name"], "st": n["status"], "p": round(n["prob"], 2),
                          "imp": round(n["impact"], 2), "fresh": n["fresh"], "note": (n["note"] or "")[:180]}
                         for n in g["news"]],
                "min": {"a": _minutes_list(g["away_players"], g["minutes"]["away"], slate.r),
                        "h": _minutes_list(g["home_players"], g["minutes"]["home"], slate.r)},
                "ctx": g.get("ctx"), "sched": round(g.get("sched_pts") or 0.0, 2),
            })
    slate.refresh_news(today, log_snapshots=False)   # leave the slate on today for watch mode

    # center team ratings so an average team is 0, in points per game on a neutral floor
    if teams:
        ppg = config.DISPERSION_SHRINK * slate.league_pace / 100
        mean_full = sum(t["full"] for t in teams.values()) / len(teams)
        for t in teams.values():
            t["full"] = round((t["full"] - mean_full) * ppg, 2)
            t["now"] = round((t["now"] - mean_full) * ppg, 2)

    sg = history.season_games(season)
    games = [{"id": r.game_id, "d": r.game_date, "a": r.away_abbr, "h": r.home_abbr,
              "as": int(r.away_pts), "hs": int(r.home_pts), "nt": int(r.neutral),
              "mm": _r(r.model_margin, 3), "mt": _r(r.model_total), "wp": _r(r.home_win_prob, 4),
              "sp": _r(r.spread, 1), "so": _r(r.spread_open, 1), "tt": _r(r.total, 1),
              "mlh": _r(r.ml_home, 0), "mla": _r(r.ml_away, 0), "src": r.source}
             for r in sg.itertuples()]
    cx = schedule.contexts(store.read("SELECT game_id, date_utc, game_date, home_abbr, away_abbr, neutral FROM games"))
    for gm in games:                    # back-to-back flags for the games filter: [away, home]
        c = cx.get(gm["id"])
        if c is not None and (c.b2b_a or c.b2b_h):
            gm["b2"] = [int(c.b2b_a), int(c.b2b_h)]

    roster_team = {p["id"]: ab for ab, t in teams.items() for p in t["roster"]}
    rp = slate.r.players
    top = rp[rp.poss > 1200].sort_values("net", ascending=False).head(150)
    players = [{"n": p["name"], "t": roster_team.get(pid) or abbr_by_id.get(p["team_id"], ""),
                "O": round(p["O"], 2), "D": round(p["D"], 2), "net": round(p["net"], 2),
                "min": int(p["minutes"]) if not pd.isna(p["minutes"]) else 0}
               for pid, p in top.iterrows()]

    now_local = datetime.now(ZoneInfo(config.DISPLAY_TZ))
    meta = {
        "updated": now_utc,
        "updated_local": now_local.strftime("%b ") + str(now_local.day) + ", " + now_local.strftime("%I:%M %p %Z").lstrip("0"),
        "season": f"{season - 1}-{str(season)[2:]}", "as_of": slate.r.as_of,
        "intercept": round(slate.r.intercept, 4), "home": round(slate.r.home, 4),
        "shrink": config.DISPERSION_SHRINK, "sd": config.MARGIN_SD, "league_pace": round(slate.league_pace, 3),
        "cap": config.MINUTES_CAP, "edge_spread": config.EDGE_FLAG_POINTS, "edge_ml": 0.03,
        "mpos": config.MINUTES_POS_STRENGTH, "madd": config.MINUTES_REDIST_ADD,
        "sit": ([config.MINUTES_BLOWOUT_K, config.MINUTES_BLOWOUT_START, config.MINUTES_B2B_K, *config.MINUTES_TIER]
                if config.USE_SITUATIONAL_MINUTES else None),
        "provider": provider or "DraftKings",
        "tz": config.DISPLAY_TZ,
        "feat": {k: round(v, 4) for k, v in (slate.r.feat or {}).items()} if config.USE_SCHEDULE_FEATURES else {},
        "arenas": schedule.ARENAS, "alt_teams": sorted(config.ALTITUDE_TEAMS),
        "injuries": slate.injury_source, "version": config.MODEL_VERSION, "model_updated": config.MODEL_UPDATED,
    }
    payload = {"meta": meta, "games": games, "upcoming": upcoming, "teams": teams, "players": players}
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    (SITE_DIR / "data.js").write_text("window.NBA=" + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")
    shutil.copyfile(TEMPLATE, SITE_DIR / "index.html")
    log(f"Website: {SITE_DIR / 'index.html'}  ({len(games)} games in the season record, {len(upcoming)} upcoming)")
    return SITE_DIR / "index.html"
