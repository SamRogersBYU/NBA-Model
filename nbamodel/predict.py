"""Live predictions for a slate: current rosters + injury news + market lines."""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import pandas as pd

from . import config, espn, injuries, nbareport, parse, ratings, schedule, store
from .minutes import MinutesBook
from .model import PaceBook, TeamInput, player_impact, predict_game

RESTRICTION_RE = re.compile(r"minutes? (restriction|limit)|limited minutes|minutes cap|on a minutes", re.I)


TEAM_NAMES: dict[str, str] = {}      # team_id -> "Denver Nuggets" (filled by fetch_rosters)


def fetch_rosters() -> dict[str, dict]:
    """team_id -> {player_id: {name, pos}} from ESPN team rosters (handles trades/signings)."""
    def one(tid):
        try:
            js = espn.roster(tid)
        except Exception:
            return tid, None
        name = (js.get("team") or {}).get("displayName")
        if name:
            TEAM_NAMES[tid] = name
        return tid, {a["id"]: {"name": a.get("displayName"), "pos": (a.get("position") or {}).get("abbreviation")}
                     for a in js.get("athletes", [])}
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = dict(ex.map(one, sorted(config.NBA_TEAM_IDS)))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [{"player_id": pid, "name": v["name"], "pos": v["pos"], "team_id": tid, "updated_at": now}
            for tid, ros in res.items() if ros for pid, v in ros.items()]
    if rows:
        with store.connect() as con:
            con.executemany("INSERT OR REPLACE INTO players VALUES (?,?,?,?,?)",
                            [(r["player_id"], r["name"], r["pos"], r["team_id"], r["updated_at"]) for r in rows])
    return {tid: ros for tid, ros in res.items() if ros}


class Slate:
    """Everything needed to predict one day's games. Ratings are fit once; injuries/odds can refresh."""

    def __init__(self, day: date, log=print):
        self.day, self.log = day, log
        self.st, self.box = ratings.load_all()
        self.games_hist = store.read("SELECT * FROM games")
        self.r = ratings.fit(self.st, self.box, day.isoformat())
        self.paces, self.league_pace = PaceBook(self.st, self.games_hist).get(day.isoformat())
        self.mb = MinutesBook(self.box)
        self.live = day >= date.today()
        self.rosters = fetch_rosters() if self.live else {}
        self.names = dict(zip(self.box.player_id, self.box.name))
        for ros in self.rosters.values():
            self.names.update({pid: v["name"] for pid, v in ros.items()})
        self.pos = self.mb.pos.to_dict()
        for ros in self.rosters.values():
            self.pos.update({pid: v["pos"] for pid, v in ros.items() if v.get("pos") and pid not in self.pos})
        self.inj: dict[str, dict] = {}
        self.injury_source = "ESPN"
        self.sched_events: dict[str, dict] = {}     # upcoming games seen so far (for rest/travel)
        self.abbr_id = dict(zip(self.games_hist.home_abbr, self.games_hist.home_id))

    def _official_rows(self, day: date) -> list[dict]:
        """Official NBA designations for games on `day`, matched to player ids."""
        if not (config.USE_NBA_REPORT and self.live):
            return []
        rows, label = nbareport.fetch_latest(self.log)
        if not rows:
            return []
        by_team: dict[str, dict] = {}
        for tid, ros in self.rosters.items():
            by_team[tid] = {injuries.normalize_name(v["name"]): pid for pid, v in ros.items() if v.get("name")}
        everyone = {injuries.normalize_name(n): pid for pid, n in self.names.items() if n}
        out, missed = [], 0
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for r in rows:
            if r["date"] != day.isoformat():
                continue
            key = injuries.normalize_name(r["name"])
            tid = self.abbr_id.get(r["team"])
            pid = by_team.get(tid, {}).get(key) or everyone.get(key)
            if not pid:
                missed += 1
                continue
            out.append({"captured_at": now, "player_id": pid, "name": r["name"], "team_id": tid, "status": r["status"],
                        "designation": r["status"], "prob": config.STATUS_PROB.get(r["status"], 1.0),
                        "comment": f"Official report: {r['status']} ({r['reason'] or 'no reason listed'})",
                        "comment_date": day.isoformat(), "source": "nba"})
        if out:
            self.injury_source = f"NBA official report ({label}) + ESPN"
        if missed:
            self.log(f"  official report: {missed} players not matched to a roster (left to ESPN)")
        return out

    def refresh_news(self, day: date | None = None, log_snapshots: bool = True):
        """Pull the scoreboard (games + odds) and injury news for self.day, or for another day."""
        if day is not None:
            self.day = day
        events = [e for e in parse.parse_scoreboard(espn.scoreboard(self.day)) if parse.is_real_game(e)]
        missing = [e["game_id"] for e in events if not e.get("odds")]
        if missing:   # ESPN drops pregame odds at tip-off: use the stored closing line, else the last pregame snapshot
            ph = ','.join('?' * len(missing))
            stored = store.read(f"SELECT * FROM lines WHERE game_id IN ({ph})", tuple(missing)).set_index("game_id")
            snaps = store.read(f"""SELECT * FROM line_snapshots WHERE game_id IN ({ph}) AND spread IS NOT NULL
                                   ORDER BY captured_at""", tuple(missing))
            if not snaps.empty:
                last = snaps.groupby("game_id").tail(1).set_index("game_id")
                stored = pd.concat([stored, last[~last.index.isin(stored.index)]])
            for e in events:
                if not e.get("odds") and e["game_id"] in stored.index:
                    row = stored.loc[e["game_id"]]
                    e["odds"] = {k: (None if pd.isna(row[k]) else row[k]) for k in
                                 ("provider", "spread", "total", "spread_open", "total_open", "ml_home", "ml_away")}
        self.events = events
        for e in events:
            self.sched_events[e["game_id"]] = {k: e[k] for k in ("game_id", "date_utc", "game_date", "home_abbr",
                                                                  "away_abbr", "neutral")}
        self.inj = {}
        if self.live:
            try:
                rows = injuries.fetch(self.day)
            except Exception as e:
                self.log(f"  injury feed unavailable ({e}); continuing without it")
                rows = []
            rows += self._official_rows(self.day)          # official designations beat ESPN's
            name_to_id = {injuries.normalize_name(n): pid for pid, n in self.names.items() if n}
            rows += injuries.load_overrides(name_to_id, self.day)
            for row in rows:                      # later sources win: ESPN < official report < your overrides
                self.inj[row["player_id"]] = row
            if not log_snapshots:
                return
            with store.connect() as con:
                store._insert(con, "injury_snapshots", rows, replace=False)
                snaps = [{"game_id": e["game_id"], "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          **{k: v for k, v in e["odds"].items()}} for e in events if e.get("odds")]
                store._insert(con, "line_snapshots", snaps, replace=False)

    def _prob(self, pid: str, tid: str, before_utc: str) -> float:
        row = self.inj.get(pid)
        if not row:
            return 1.0
        p = row["prob"]
        if row["source"] == "espn" and row["status"] == "day-to-day" and not row["designation"]:
            last = self.mb.recent_team_games(tid, before_utc, 1)
            played = not self.box[(self.box.game_id.isin(last)) & (self.box.player_id == pid) & (self.box["min"] > 0)].empty
            p = 0.85 if played else 0.45      # recap/old note: lean on whether he played last game
        return p

    def team(self, tid: str, before_utc: str) -> TeamInput:
        recent = self.mb.recent_team_games(tid, before_utc, config.MINUTES_LOOKBACK_GAMES)
        if tid in self.rosters:
            cand = list(self.rosters[tid].keys())
        else:   # past date / roster fetch failed: anyone who played in the team's last 5 games
            b = self.box[self.box.game_id.isin(recent[:5]) & (self.box.team_id == tid) & (self.box["min"] > 0)]
            cand = b.player_id.unique().tolist()
        players, base, lost, flags = {}, {}, {}, {}
        for pid in cand:
            b, n = self.mb.baseline(pid, tid, before_utc, recent)
            if n == 0 and pid not in self.r.players.index:
                b = 2.0                          # unknown call-up: deep bench
            players[pid] = self._prob(pid, tid, before_utc)
            lost[pid] = b * self.mb.recent_share(pid, tid, recent)
            f, note = self.mb.return_factor(pid, tid, recent)
            row = self.inj.get(pid) or {}
            if config.USE_RETURN_CAPS and RESTRICTION_RE.search(row.get("comment") or ""):
                if config.MINUTES_RESTRICTION_FACTOR < f:
                    f, note = config.MINUTES_RESTRICTION_FACTOR, f"minutes restriction (usual minutes x{config.MINUTES_RESTRICTION_FACTOR:.2f})"
            base[pid] = b * f
            if note:
                flags[pid] = note
        return TeamInput(team_id=tid, players=players, baselines=base, lost=lost, flags=flags,
                         positions={p: self.pos.get(p) for p in cand}, names=self.names)

    def contexts(self) -> dict:
        upcoming = pd.DataFrame(list(self.sched_events.values()))
        hist = self.games_hist[["game_id", "date_utc", "game_date", "home_abbr", "away_abbr", "neutral"]]
        return schedule.contexts(pd.concat([hist, upcoming], ignore_index=True) if len(upcoming) else hist)

    def predict(self) -> list[dict]:
        out = []
        ctxs = self.contexts() if config.USE_SCHEDULE_FEATURES else {}
        for e in self.events:
            home, away = self.team(e["home_id"], e["date_utc"]), self.team(e["away_id"], e["date_utc"])
            ph, pa = self.paces.get(e["home_id"], self.league_pace), self.paces.get(e["away_id"], self.league_pace)
            ctx = ctxs.get(e["game_id"])
            p = predict_game(self.r, home, away, ph, pa, self.league_pace, bool(e["neutral"]), ctx=ctx)
            odds = e.get("odds") or {}
            mkt_margin = -odds["spread"] if odds.get("spread") is not None else None
            news = []
            for side, t in (("home", home), ("away", away)):
                for pid, pr in t.players.items():
                    if pr >= 0.999:
                        continue
                    base = t.baselines.get(pid, 0)
                    fresh = t.lost.get(pid, 0) >= 5 or (pr > 0.001 and base >= 8)   # changes tonight vs recent games
                    if fresh or base >= 15:
                        row = self.inj.get(pid, {})
                        news.append({"side": side, "team": e[f"{side}_abbr"], "player_id": pid,
                                     "name": self.names.get(pid, pid), "prob": pr, "fresh": fresh,
                                     "status": row.get("designation") or row.get("status", ""),
                                     "minutes": base,
                                     "impact": player_impact(self.r, t, pid, p["pace"]),
                                     "note": row.get("comment", "") if fresh else "already missing recent games; "
                                             "baked into teammates' minutes. " + row.get("comment", "")})
            news.sort(key=lambda x: (not x["fresh"], -abs(x["impact"])))
            out.append({**{k: e[k] for k in ("game_id", "date_utc", "game_date", "home_id", "away_id",
                                             "home_abbr", "away_abbr", "state")},
                        "model_margin": p["margin"], "model_total": p["total"], "home_win_prob": p["home_win_prob"],
                        "pace": p["pace"], "scenario_sd": p["margin_sd_scen"],
                        "market_spread": odds.get("spread"), "market_total": odds.get("total"),
                        "spread_open": odds.get("spread_open"), "provider": odds.get("provider"),
                        "ml_home": odds.get("ml_home"), "ml_away": odds.get("ml_away"),
                        "edge_spread": None if mkt_margin is None else p["margin"] - mkt_margin,
                        "edge_total": None if odds.get("total") is None else p["total"] - odds["total"],
                        "news": news, "minutes": p["exp_minutes"],
                        "ctx": ctx.as_dict() if ctx else None, "sched_pts": p.get("sched_pts", 0.0),
                        "home_players": home, "away_players": away})
        return out

    def save(self, preds: list[dict]):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [{"game_id": g["game_id"], "created_at": now, "game_date": g["game_date"],
                 "home_abbr": g["home_abbr"], "away_abbr": g["away_abbr"],
                 "model_margin": round(g["model_margin"], 2), "model_total": round(g["model_total"], 2),
                 "home_win_prob": round(g["home_win_prob"], 4), "market_spread": g["market_spread"],
                 "market_total": g["market_total"],
                 "edge_spread": None if g["edge_spread"] is None else round(g["edge_spread"], 2),
                 "edge_total": None if g["edge_total"] is None else round(g["edge_total"], 2),
                 "notes": "; ".join(f"{n['name']} {n['status']} ({n['prob']:.0%})" for n in g["news"][:6])}
                for g in preds if g["state"] == "pre"]
        with store.connect() as con:
            store._insert(con, "predictions", rows, replace=False)


def fmt_spread(margin: float) -> str:
    """Home margin -> home spread string (margin +4.2 -> '-4.2')."""
    return f"{-margin:+.1f}"
