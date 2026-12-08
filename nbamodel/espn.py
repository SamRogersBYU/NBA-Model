"""Thin client for ESPN's public NBA endpoints."""
import random
import threading
import time
from datetime import date

import requests

from . import config

_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (nba-model)", "Accept": "application/json"})
        _local.session = s
    return s


def get_json(path: str, params: dict | None = None, retries: int = 4, timeout: int = 25) -> dict:
    url = path if path.startswith("http") else f"{config.ESPN_BASE}/{path}"
    last_err = None
    for attempt in range(retries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code}"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1) + random.random())
                continue
            break
        except requests.RequestException as e:  # network blip: back off and retry
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1) + random.random())
    raise RuntimeError(f"ESPN request failed ({last_err}): {url} {params or ''}")


def scoreboard(day: date) -> dict:
    return get_json("scoreboard", {"dates": day.strftime("%Y%m%d")})


def summary(game_id: str) -> dict:
    return get_json("summary", {"event": game_id})


def injuries() -> dict:
    return get_json("injuries")


def roster(team_id: str) -> dict:
    return get_json(f"teams/{team_id}/roster")


def athlete(player_id: str) -> dict:
    """Birth date and height (inches) live on ESPN's core API."""
    return get_json(f"https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/athletes/{player_id}", retries=2)
