"""Injury news: ESPN's injury feed + your manual overrides -> probability each player suits up.

ESPN's status field is coarse ("Out" / "Day-To-Day") and sometimes stale, so the player
note is read for the official designation ("questionable for Monday's game", "ruled out").
A note that names a different weekday than tonight's game is ignored (it's about another game).
"""
import csv
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone

from . import config, espn

ID_RE = re.compile(r"/id/(\d+)/")
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SHIFT_RE = re.compile(r"\b(upgraded|downgraded) (?:\w+ )?to (questionable|doubtful|probable|available|out)\b")
PATTERNS = [
    ("out", r"\b(ruled out|won't play|will not play|will miss|is out for|be out for|out for (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tonight)|won't suit up|not expected to play|will sit)\b"),
    ("doubtful", r"\bdoubtful\b"),
    ("questionable", r"\bquestionable\b"),
    ("game-time decision", r"\bgame-time decision\b"),
    ("probable", r"\bprobable\b"),
    ("available", r"\b(will play|cleared to play|is available|will be available|expected to play|will return|set to return|will make his return|plans to play|will start)\b"),
]


def normalize_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def parse_designation(comment: str, comment_date: str | None, game_day: date) -> str | None:
    text = (comment or "").lower().replace("’", "'")
    if not text:
        return None
    named_days = [d for d in WEEKDAYS if re.search(rf"\b{d}\b", text)]
    game_wd = WEEKDAYS[game_day.weekday()]
    if named_days and game_wd not in named_days and "tonight" not in text:
        return None                              # note is about a different game
    if not named_days and comment_date:
        try:
            cd = datetime.strptime(comment_date[:10], "%Y-%m-%d").date()
            if (game_day - cd).days > 1:
                return None                      # stale note with no game reference
        except ValueError:
            pass
    m = SHIFT_RE.search(text)
    if m:
        return m.group(2)
    best = None
    for label, pat in PATTERNS:
        hit = re.search(pat, text)
        if hit and (best is None or hit.start() < best[1]):
            best = (label, hit.start())
    return best[0] if best else None


def fetch(game_day: date) -> list[dict]:
    js = espn.injuries()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for team in js.get("injuries", []):
        for inj in team.get("injuries", []):
            ath = inj.get("athlete") or {}
            pid = None
            for link in ath.get("links", []):
                m = ID_RE.search(link.get("href", ""))
                if m:
                    pid = m.group(1)
                    break
            if not pid:
                continue
            status = (inj.get("status") or "").strip().lower()
            fantasy = ((inj.get("details") or {}).get("fantasyStatus") or {}).get("abbreviation", "")
            if fantasy == "OFS":
                status = "out for season"
            comment = inj.get("shortComment") or ""
            desig = parse_designation(comment, inj.get("date"), game_day)
            key = desig or status
            prob = config.STATUS_PROB.get(key, config.STATUS_PROB["day-to-day"])
            out.append({"captured_at": now, "player_id": pid, "name": ath.get("displayName"),
                        "team_id": team.get("id"), "status": status, "designation": desig or "",
                        "prob": prob, "comment": comment, "comment_date": inj.get("date"), "source": "espn"})
    return out


def load_overrides(name_to_id: dict, game_day: date) -> list[dict]:
    """overrides.csv columns: player, status, expires (optional YYYY-MM-DD), note (optional)."""
    path = config.OVERRIDES_PATH
    if not path.exists():
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            player = (row.get("player") or "").strip()
            if not player or player.startswith("#"):
                continue
            exp = (row.get("expires") or "").strip()
            if exp and exp < game_day.isoformat():
                continue
            pid = player if player.isdigit() else name_to_id.get(normalize_name(player))
            if not pid:
                print(f"  override: couldn't match player '{player}' (check spelling)")
                continue
            st = (row.get("status") or "").strip().lower()
            try:
                prob = float(st)
            except ValueError:
                prob = config.STATUS_PROB.get(st)
            if prob is None:
                print(f"  override: unknown status '{st}' for {player}")
                continue
            out.append({"captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "player_id": pid,
                        "name": player, "team_id": None, "status": st, "designation": st, "prob": prob,
                        "comment": row.get("note") or "manual override", "comment_date": game_day.isoformat(),
                        "source": "override"})
    return out


def add_override(player: str, status: str, note: str = "", expires: str | None = None):
    path = config.OVERRIDES_PATH
    new = not path.exists()
    expires = expires or (date.today() + timedelta(days=1)).isoformat()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["player", "status", "expires", "note"])
        w.writerow([player, status, expires, note])
