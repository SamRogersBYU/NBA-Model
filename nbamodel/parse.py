"""Turn ESPN JSON into tidy rows: games, box scores, betting lines, and lineup stints."""
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from . import config

BOX_KEYS = {
    "minutes": "min", "points": "pts",
    "fieldGoalsMade-fieldGoalsAttempted": ("fgm", "fga"),
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("fg3m", "fg3a"),
    "freeThrowsMade-freeThrowsAttempted": ("ftm", "fta"),
    "offensiveRebounds": "oreb", "defensiveRebounds": "dreb",
    "assists": "ast", "steals": "stl", "blocks": "blk", "turnovers": "tov",
    "fouls": "pf", "plusMinus": "pm",
}
STAT_COLS = ["min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
             "ast", "stl", "blk", "tov", "pf", "pm"]

# Play types that don't prove a player was on the floor (bench techs, coach challenges...)
NON_EVIDENCE = ("Technical", "Ejection", "Timeout", "Substitution", "End Period", "End Game",
                "Delay", "Challenge", "Replay", "Review", "Jumpball Violation")
FT_RE = re.compile(r"(\d) of (\d)")


def eastern_date(iso_utc: str) -> str:
    """ESPN timestamps are UTC; NBA 'game dates' are US Eastern (UTC-5/-4). -5h is safe for tip times."""
    dt = datetime.strptime(iso_utc.replace("Z", ""), "%Y-%m-%dT%H:%M" if len(iso_utc) <= 17 else "%Y-%m-%dT%H:%M:%S")
    return (dt.replace(tzinfo=timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _line_from_odds(o: dict) -> dict:
    """Works for both scoreboard 'odds' and summary 'pickcenter' entries."""
    out = {
        "provider": (o.get("provider") or {}).get("name"),
        "spread": _num(o.get("spread"), None),          # home spread (negative = home favored)
        "total": _num(o.get("overUnder"), None),
        "spread_open": None, "total_open": None,
        "ml_home": None, "ml_away": None,
    }
    ps = o.get("pointSpread") or {}
    home = ps.get("home") or {}
    if home.get("close", {}).get("line") not in (None, ""):
        out["spread"] = _num(home["close"]["line"], out["spread"])
    if home.get("open", {}).get("line") not in (None, ""):
        out["spread_open"] = _num(home["open"]["line"], None)
    tot = o.get("total") or {}
    over = tot.get("over") or {}
    if over.get("close", {}).get("line"):
        out["total"] = _num(over["close"]["line"].lstrip("ou"), out["total"])
    if over.get("open", {}).get("line"):
        out["total_open"] = _num(over["open"]["line"].lstrip("ou"), None)
    ml = o.get("moneyline") or {}
    if ml:
        out["ml_home"] = _num((ml.get("home") or {}).get("close", {}).get("odds"), None)
        out["ml_away"] = _num((ml.get("away") or {}).get("close", {}).get("odds"), None)
    else:
        out["ml_home"] = _num((o.get("homeTeamOdds") or {}).get("moneyLine"), None)
        out["ml_away"] = _num((o.get("awayTeamOdds") or {}).get("moneyLine"), None)
    return out


# ----------------------------------------------------------------------------- scoreboard
def parse_scoreboard(js: dict) -> list[dict]:
    events = []
    for e in js.get("events", []):
        comp = e["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        st = e["status"]["type"]
        row = {
            "game_id": e["id"],
            "date_utc": e["date"],
            "game_date": eastern_date(e["date"]),
            "season": e.get("season", {}).get("year"),
            "season_type": e.get("season", {}).get("type"),
            "home_id": teams["home"]["team"]["id"], "away_id": teams["away"]["team"]["id"],
            "home_abbr": teams["home"]["team"]["abbreviation"], "away_abbr": teams["away"]["team"]["abbreviation"],
            "home_pts": int(_num(teams["home"].get("score"))), "away_pts": int(_num(teams["away"].get("score"))),
            "state": st.get("state"), "completed": bool(st.get("completed")),
            "neutral": int(bool(comp.get("neutralSite"))),
            "odds": _line_from_odds(comp["odds"][0]) if comp.get("odds") else None,
        }
        events.append(row)
    return events


def is_real_game(ev: dict) -> bool:
    return (ev["home_id"] in config.NBA_TEAM_IDS and ev["away_id"] in config.NBA_TEAM_IDS
            and ev.get("season_type") not in config.SKIP_SEASON_TYPES)


# ----------------------------------------------------------------------------- summary
def trim_summary(js: dict) -> dict:
    """Keep only what the model needs (cuts file size ~5x)."""
    return {k: js.get(k) for k in ("header", "boxscore", "plays", "pickcenter")}


def parse_summary(js: dict) -> dict:
    comp = js["header"]["competitions"][0]
    teams = {c["homeAway"]: c for c in comp["competitors"]}
    home_id, away_id = teams["home"]["id"], teams["away"]["id"]
    season = js["header"].get("season", {})
    game = {
        "game_id": comp["id"],
        "date_utc": comp["date"],
        "game_date": eastern_date(comp["date"]),
        "season": season.get("year"), "season_type": season.get("type"),
        "home_id": home_id, "away_id": away_id,
        "home_abbr": teams["home"]["team"]["abbreviation"], "away_abbr": teams["away"]["team"]["abbreviation"],
        "home_pts": int(_num(teams["home"].get("score"))), "away_pts": int(_num(teams["away"].get("score"))),
        "neutral": int(bool(comp.get("neutralSite"))),
        "completed": bool(comp.get("status", {}).get("type", {}).get("completed")),
    }

    # ---- box score
    box = []
    for t in (js.get("boxscore") or {}).get("players", []):
        tid = t["team"]["id"]
        if not t.get("statistics"):
            continue
        st = t["statistics"][0]
        keys = st.get("keys", [])
        for a in st.get("athletes", []):
            ath = a.get("athlete") or {}
            if not ath.get("id"):      # ESPN occasionally lists a DNP player with no id
                continue
            row ={"game_id": game["game_id"], "team_id": tid, "player_id": ath["id"],
                   "name": ath.get("displayName"), "pos": (ath.get("position") or {}).get("abbreviation"),
                   "starter": int(bool(a.get("starter"))), "dnp": int(bool(a.get("didNotPlay"))),
                   "reason": a.get("reason") or ""}
            for c in STAT_COLS:
                row[c] = 0.0
            for k, v in zip(keys, a.get("stats") or []):
                tgt = BOX_KEYS.get(k)
                if tgt is None:
                    continue
                if isinstance(tgt, tuple):
                    parts = str(v).split("-")
                    if len(parts) == 2:
                        row[tgt[0]], row[tgt[1]] = _num(parts[0]), _num(parts[1])
                else:
                    row[tgt] = _num(str(v).replace("+", ""))
            if row["min"] <= 0 and not a.get("stats"):
                row["dnp"] = 1
            box.append(row)

    # ---- betting line (DraftKings via ESPN; open + close)
    line = None
    pcs = js.get("pickcenter") or []
    if pcs:
        pc = sorted(pcs, key=lambda o: (o.get("provider") or {}).get("priority", 99))[0]
        line = {"game_id": game["game_id"], **_line_from_odds(pc)}

    stints, diag = build_stints(js.get("plays") or [], box, home_id, away_id)
    for s in stints:
        s["game_id"] = game["game_id"]
    shots = shot_profile(js.get("plays") or [], game["game_id"])
    game["periods"] = max([p["period"]["number"] for p in js.get("plays") or [{"period": {"number": 4}}]])
    game["stint_quality"] = diag.get("quality", 0.0)
    return {"game": game, "box": box, "line": line, "stints": stints, "shots": shots, "diag": diag}


RIM_WORDS = ("layup", "dunk", "tip", "alley oop", "putback", "finger roll")


def is_rim(pl: dict) -> bool:
    tt = pl["type"]["text"].lower()
    if any(w in tt for w in RIM_WORDS):
        return True
    c = pl.get("coordinate") or {}
    x, y = c.get("x"), c.get("y")
    return x is not None and abs(x) < 1000 and ((x - 25) ** 2 + y ** 2) <= 9   # within 3 ft of the rim


def shot_profile(plays: list, game_id: str) -> list[dict]:
    """Per player: shots at the rim / other twos, and how many makes were assisted."""
    acc = defaultdict(lambda: Counter())
    for pl in plays:
        pa = pl.get("pointsAttempted", 0)
        if not pl.get("shootingPlay") or pa not in (2, 3):
            continue
        parts = _participants(pl)
        if not parts:
            continue
        c, made = acc[parts[0]], bool(pl.get("scoringPlay"))
        if pa == 2:
            k = "rim" if is_rim(pl) else "mid"
            c[k + "_fga"] += 1
            c[k + "_fgm"] += made
            c["ast2m"] += made and len(parts) >= 2
        else:
            c["ast3m"] += made and len(parts) >= 2
    cols = ("rim_fga", "rim_fgm", "mid_fga", "mid_fgm", "ast2m", "ast3m")
    return [{"game_id": game_id, "player_id": pid, **{k: int(c[k]) for k in cols}} for pid, c in acc.items()]


# ----------------------------------------------------------------------------- stints
def _clock(s: str) -> float:
    s = str(s)
    if ":" in s:
        m, sec = s.split(":")
        return int(m) * 60 + float(sec)
    return float(s)


def _period_len(p: int) -> int:
    return 720 if p <= 4 else 300


def _period_offset(p: int) -> int:
    return (p - 1) * 720 if p <= 4 else 2880 + (p - 5) * 300


def _participants(pl: dict) -> list[str]:
    return [x["athlete"]["id"] for x in pl.get("participants", []) if x.get("athlete", {}).get("id")]


def _is_ft(tt: str) -> bool:
    return tt.startswith("Free Throw")


def _is_turnover(pl: dict) -> bool:
    tt, txt = pl["type"]["text"].lower(), (pl.get("text") or "").lower()
    if "no turnover" in tt:
        return False
    return "turnover" in tt or tt == "traveling" or "turnover" in txt


def _period_starters(per, pp, team_of, starters, prev_end, minutes, teams, diag):
    if per == 1 and all(len(starters.get(t, [])) == 5 for t in teams):
        return {t: list(starters[t]) for t in teams}
    on = {t: [] for t in teams}
    decided = set()
    for pl in pp:
        tt = pl["type"]["text"]
        parts = _participants(pl)
        if tt == "Substitution":
            if len(parts) >= 2:
                pin, pout = parts[0], parts[1]
                if pout not in decided and pout in team_of:
                    on[team_of[pout]].append(pout)      # first seen leaving -> was on the floor
                decided.update((pin, pout))
            continue
        if any(k in tt for k in NON_EVIDENCE):
            continue
        for pid in parts:
            if pid in decided or pid not in team_of:
                continue
            on[team_of[pid]].append(pid)
            decided.add(pid)
    for t in teams:
        if len(on[t]) < 5:   # someone played the whole period without touching the stat sheet
            diag["starter_fill"] += 1
            cands = [p for p in (prev_end or {}).get(t, []) if p not in decided]
            cands += sorted([p for p, tm in team_of.items() if tm == t and p not in decided and p not in cands],
                            key=lambda p: -minutes.get(p, 0))
            for p in cands:
                if len(on[t]) >= 5:
                    break
                if minutes.get(p, 0) > 0 and p not in on[t]:
                    on[t].append(p)
        if len(on[t]) > 5:
            diag["starter_overflow"] += 1
            on[t] = on[t][:5]
    return on


def _shots_str(sh: dict) -> str:
    """'pid:3pa:3pm:fta:ftm;...' for every player who shot a three or a free throw in the stint."""
    return ";".join(f"{p}:{a}:{b}:{c}:{d}" for p, (a, b, c, d) in sorted(sh.items()))


def build_stints(plays: list, box: list, home_id: str, away_id: str):
    """Split a game into stretches where all 10 players on the floor stay the same.

    Each stint records points and estimated possessions for both teams.
    Possessions = FGA + 0.44*FTA - OREB + TOV (team rebounds after missed non-final FTs excluded).
    Substitutions made mid free-throw trip are applied after the trip, so FT points stay with
    the lineup that drew the foul.
    """
    diag = Counter()
    teams = (home_id, away_id)
    team_of = {b["player_id"]: b["team_id"] for b in box}
    minutes = {b["player_id"]: b["min"] for b in box}
    starters = defaultdict(list)
    for b in box:
        if b["starter"]:
            starters[b["team_id"]].append(b["player_id"])

    by_period = defaultdict(list)
    for pl in plays:
        by_period[pl["period"]["number"]].append(pl)

    stints = []
    lh = la = 0
    prev_end = None

    def new(cur, start, score):
        return {"start": start, "lineup": {t: set(cur[t]) for t in teams}, "score0": score,
                "c": {t: Counter() for t in teams}, "sh": {t: defaultdict(lambda: [0, 0, 0, 0]) for t in teams}}

    def close(st, end, score):
        dur = end - st["start"]
        h, a = st["lineup"][home_id], st["lineup"][away_id]
        hp, ap = score[0] - st["score0"][0], score[1] - st["score0"][1]
        poss = {}
        for t in teams:
            c = st["c"][t]
            poss[t] = max(0.0, c["fga"] + 0.44 * c["fta"] - c["orb"] + c["tov"])
        if dur <= 0 and hp == 0 and ap == 0 and sum(poss.values()) == 0:
            return
        valid = len(h) == 5 and len(a) == 5 and not (h & a)
        diag["stints"] += 1
        diag["invalid"] += int(not valid)
        stints.append({
            "period": per, "start_sec": st["start"], "end_sec": end,
            "home_players": ",".join(sorted(h)), "away_players": ",".join(sorted(a)),
            "home_pts": hp, "away_pts": ap,
            "home_poss": round(poss[home_id], 2), "away_poss": round(poss[away_id], 2),
            "valid": int(valid),
            "home_shots": _shots_str(st["sh"][home_id]), "away_shots": _shots_str(st["sh"][away_id]),
        })

    for per in sorted(by_period):
        pp = by_period[per]
        lu = _period_starters(per, pp, team_of, starters, prev_end, minutes, teams, diag)
        cur = {t: set(lu[t]) for t in teams}
        plen, off = _period_len(per), _period_offset(per)
        st = new(cur, off, (lh, la))
        pending, pending_clock, prev = [], None, None
        for pl in pp:
            tt = pl["type"]["text"]
            clk = pl["clock"]["displayValue"]
            if tt == "Substitution":
                pending.append(pl)
                pending_clock = clk
                continue
            if pending and not (_is_ft(tt) and clk == pending_clock):
                t_sub = off + plen - _clock(pending_clock)
                close(st, t_sub, (lh, la))
                for sp in pending:
                    parts = _participants(sp)
                    if len(parts) < 2:
                        continue
                    pin, pout = parts[0], parts[1]
                    tid = (sp.get("team") or {}).get("id") or team_of.get(pin)
                    if tid not in cur:
                        continue
                    if pout in cur[tid]:
                        cur[tid].discard(pout)
                    else:
                        diag["sub_out_missing"] += 1
                    cur[tid].add(pin)
                st = new(cur, t_sub, (lh, la))
                pending = []
            # ---- count possession components
            tid = (pl.get("team") or {}).get("id")
            if tid in st["c"]:
                c = st["c"][tid]
                parts = _participants(pl)
                if parts and (_is_ft(tt) or (pl.get("shootingPlay") and pl.get("pointsAttempted") == 3)):
                    rec = st["sh"][tid][parts[0]]
                    j = 2 if _is_ft(tt) else 0
                    rec[j] += 1
                    rec[j + 1] += int(bool(pl.get("scoringPlay")))
                if _is_ft(tt):
                    if "Technical" not in tt:
                        c["fta"] += 1
                elif pl.get("shootingPlay") and pl.get("pointsAttempted", 0) in (2, 3):
                    c["fga"] += 1
                elif tt == "Offensive Rebound":
                    artifact = clk in ("0.0", "0:00")
                    if prev is not None and _is_ft(prev["type"]["text"]) and not prev.get("scoringPlay"):
                        m = FT_RE.search(prev["type"]["text"])
                        if m and int(m.group(1)) < int(m.group(2)):
                            artifact = True
                    if not artifact:
                        c["orb"] += 1
                elif _is_turnover(pl):
                    c["tov"] += 1
            lh, la = int(_num(pl.get("homeScore"), lh)), int(_num(pl.get("awayScore"), la))
            prev = pl
        if pending:   # subs logged after the last play of the period
            for sp in pending:
                parts = _participants(sp)
                tid = (sp.get("team") or {}).get("id")
                if len(parts) >= 2 and tid in cur:
                    cur[tid].discard(parts[1])
                    cur[tid].add(parts[0])
        close(st, off + plen, (lh, la))
        prev_end = {t: list(cur[t]) for t in teams}

    # ---- quality check: minutes implied by stints vs box score
    stint_min = Counter()
    for s in stints:
        d = (s["end_sec"] - s["start_sec"]) / 60
        for p in (s["home_players"] + "," + s["away_players"]).split(","):
            stint_min[p] += d
    played = [b for b in box if b["min"] > 0]
    ok = sum(1 for b in played if abs(stint_min[b["player_id"]] - b["min"]) <= 1.5)
    diag["quality"] = round(ok / len(played), 3) if played else 0.0
    diag["pts_match"] = int(sum(s["home_pts"] for s in stints) == lh and sum(s["away_pts"] for s in stints) == la)
    return stints, diag
