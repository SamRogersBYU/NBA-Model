"""The NBA's official injury report (a PDF posted every 15 minutes on game days).

fetch_latest() walks back from the current 15-minute slot until it finds the newest report;
parse() reads its columns (date, time, matchup, team, player, status, reason).
Anything that fails returns nothing, so the model falls back to ESPN's feed.
"""
import importlib.util
import io
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from . import config

STATUSES = {"out", "doubtful", "questionable", "probable", "available"}
NICKNAMES = {
    "hawks": "ATL", "celtics": "BOS", "nets": "BKN", "hornets": "CHA", "bulls": "CHI", "cavaliers": "CLE",
    "mavericks": "DAL", "nuggets": "DEN", "pistons": "DET", "warriors": "GS", "rockets": "HOU", "pacers": "IND",
    "clippers": "LAC", "lakers": "LAL", "grizzlies": "MEM", "heat": "MIA", "bucks": "MIL", "timberwolves": "MIN",
    "pelicans": "NO", "knicks": "NY", "thunder": "OKC", "magic": "ORL", "76ers": "PHI", "suns": "PHX",
    "trailblazers": "POR", "kings": "SAC", "spurs": "SA", "raptors": "TOR", "jazz": "UTAH", "wizards": "WSH",
}
# column left edges seen in the 2026-27 report, used when a page has no header row
DEFAULT_COLS = [("date", 0), ("time", 112), ("matchup", 195), ("team", 260), ("player", 420), ("status", 580), ("reason", 660)]
_cache: dict = {}


def _slots(now: datetime) -> list[datetime]:
    t = now.replace(second=0, microsecond=0, minute=now.minute // 15 * 15)
    out = [t - timedelta(minutes=15 * i) for i in range(12)]            # last 3 hours, every 15 minutes
    top = t.replace(minute=0)
    out += [top - timedelta(hours=h) for h in range(3, 30)]            # then hourly back past a day
    return out


def _url(t: datetime) -> str:
    return config.NBA_REPORT_URL.format(date=t.strftime("%Y-%m-%d"), hh=t.strftime("%I"), mm=t.strftime("%M"),
                                        ampm=t.strftime("%p"))


def fetch_latest(log=print, max_age_min: float = 10) -> tuple[list[dict], str | None]:
    """Rows from the newest report (cached for a few minutes), and a label like '7:45 PM ET'."""
    if _cache.get("at") and time.time() - _cache["at"] < max_age_min * 60:
        return _cache["rows"], _cache["label"]
    rows, label = [], None
    if importlib.util.find_spec("pdfplumber") is None:
        log("  official injury report skipped: run  pip install pdfplumber")
        return rows, label
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (nba-model)"})
    errors = 0
    for t in _slots(datetime.now(ZoneInfo("America/New_York"))):
        try:
            r = s.get(_url(t), timeout=12)
        except requests.RequestException as e:
            errors += 1
            if errors >= 3:
                log(f"  official injury report unreachable ({e.__class__.__name__}); using ESPN's feed")
                break
            continue
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            try:
                rows = parse(r.content)
                label = t.strftime("%b ") + str(t.day) + " " + t.strftime("%I:%M %p").lstrip("0") + " ET"
            except Exception as e:  # layout change: keep going on ESPN alone
                log(f"  official injury report could not be read ({e}); using ESPN's feed")
            break
    _cache.update(at=time.time(), rows=rows, label=label)
    return rows, label


def _team_abbr(text: str) -> str | None:
    t = re.sub(r"[^a-z0-9]", "", text.lower())
    for nick, ab in NICKNAMES.items():
        if nick in t:
            return ab
    return None


def _first_last(name: str) -> str:
    if "," not in name:
        return name.strip()
    last, first = name.split(",", 1)
    return f"{first.strip()} {last.strip()}"


def parse(pdf_bytes: bytes) -> list[dict]:
    import pdfplumber
    out = []
    cur = {"date": None, "matchup": None, "team": None}
    cols = DEFAULT_COLS
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1.5, y_tolerance=2)
            lines: dict[int, list] = {}
            for w in words:
                key = next((k for k in lines if abs(k - w["top"]) <= 3), None)
                lines.setdefault(round(w["top"]) if key is None else key, []).append(w)
            for top in sorted(lines):
                ws = sorted(lines[top], key=lambda w: w["x0"])
                texts = [w["text"] for w in ws]
                if "Matchup" in texts and "Team" in texts:          # header row: learn the column edges
                    x = {w["text"]: w["x0"] for w in ws}
                    games = [w["x0"] for w in ws if w["text"] == "Game"]
                    if len(games) >= 2 and all(k in x for k in ("Player", "Current", "Reason")):
                        cols = [("date", 0), ("time", games[1] - 4), ("matchup", x["Matchup"] - 4),
                                ("team", x["Team"] - 4), ("player", x["Player"] - 4), ("status", x["Current"] - 4),
                                ("reason", x["Reason"] - 4)]
                    continue
                cell = {name: [] for name, _ in cols}
                for w in ws:
                    name = [n for n, left in cols if w["x0"] >= left][-1]
                    cell[name].append(w["text"])
                txt = {k: " ".join(v).strip() for k, v in cell.items()}
                if re.fullmatch(r"\d{2}/\d{2}/\d{4}", txt["date"] or ""):
                    m, d, y = txt["date"].split("/")
                    cur["date"] = f"{y}-{m}-{d}"
                if re.fullmatch(r"[A-Z]{2,4}@[A-Z]{2,4}", txt["matchup"] or ""):
                    cur["matchup"] = txt["matchup"]
                if txt["team"]:
                    cur["team"] = _team_abbr(txt["team"]) or cur["team"]
                status = txt["status"].lower()
                if status in STATUSES and "," in txt["player"] and cur["date"]:
                    out.append({"date": cur["date"], "matchup": cur["matchup"], "team": cur["team"],
                                "name": _first_last(txt["player"]), "status": status, "reason": txt["reason"]})
    return out
