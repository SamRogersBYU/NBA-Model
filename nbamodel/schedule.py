"""Schedule context for every game: rest days, back-to-backs, travel and altitude."""
import math
from dataclasses import asdict, dataclass

import pandas as pd

from . import config

# Arena locations (lat, lon), keyed by ESPN team abbreviation.
ARENAS = {
    "ATL": (33.757, -84.396), "BOS": (42.366, -71.062), "BKN": (40.683, -73.976), "CHA": (35.225, -80.839),
    "CHI": (41.881, -87.674), "CLE": (41.497, -81.688), "DAL": (32.790, -96.810), "DEN": (39.749, -105.008),
    "DET": (42.341, -83.055), "GS": (37.768, -122.388), "HOU": (29.751, -95.362), "IND": (39.764, -86.156),
    "LAC": (33.945, -118.343), "LAL": (34.043, -118.267), "MEM": (35.138, -90.051), "MIA": (25.781, -80.188),
    "MIL": (43.045, -87.917), "MIN": (44.979, -93.276), "NO": (29.949, -90.082), "NY": (40.751, -73.993),
    "OKC": (35.463, -97.515), "ORL": (28.539, -81.384), "PHI": (39.901, -75.172), "PHX": (33.446, -112.071),
    "POR": (45.532, -122.667), "SAC": (38.580, -121.500), "SA": (29.427, -98.438), "TOR": (43.643, -79.379),
    "UTAH": (40.768, -111.901), "WSH": (38.898, -77.021),
}


def miles(a: str, b: str) -> float:
    if a not in ARENAS or b not in ARENAS or a == b:
        return 0.0
    (la1, lo1), (la2, lo2) = ARENAS[a], ARENAS[b]
    p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 3958.8 * math.acos(max(-1.0, min(1.0, c)))


@dataclass
class GameContext:
    b2b_h: float = 0.0     # home team playing the second night of a back-to-back
    b2b_a: float = 0.0
    rest2_h: float = 0.0   # two or more days off
    rest2_a: float = 0.0
    trav_h: float = 0.0    # thousands of miles traveled since the previous game
    trav_a: float = 0.0
    alt: float = 0.0       # game in Denver or Salt Lake City (visitors at altitude)

    def as_dict(self):
        return {k: round(v, 3) for k, v in asdict(self).items()}


def contexts(games: pd.DataFrame) -> dict[str, GameContext]:
    """games: game_id, date_utc, game_date, home_abbr, away_abbr, neutral (finished and scheduled).
    Each team's previous game sets its rest and where it traveled from."""
    g = games.drop_duplicates("game_id").sort_values("date_utc")
    long = pd.concat([
        pd.DataFrame({"game_id": g.game_id, "date": g.game_date, "t": g.date_utc, "team": g.home_abbr, "loc": g.home_abbr}),
        pd.DataFrame({"game_id": g.game_id, "date": g.game_date, "t": g.date_utc, "team": g.away_abbr, "loc": g.home_abbr}),
    ]).sort_values(["team", "t"])
    long["prev_date"] = long.groupby("team").date.shift(1)
    long["prev_loc"] = long.groupby("team")["loc"].shift(1)
    d = pd.to_datetime(long.date)
    pdt = pd.to_datetime(long.prev_date)
    long["rest"] = ((d - pdt).dt.days - 1).fillna(3).clip(lower=0)
    # after a long break (season start, All-Star break: 5+ days off) the team starts from home, not its last stop
    start = [p if isinstance(p, str) and r < 5 else t for p, r, t in zip(long.prev_loc, long["rest"], long.team)]
    long["trav"] = [miles(p, c) / 1000 for p, c in zip(start, long["loc"])]
    key = {(r.game_id, r.team): r for r in long.itertuples()}
    out = {}
    for r in g.itertuples():
        h, a = key.get((r.game_id, r.home_abbr)), key.get((r.game_id, r.away_abbr))
        if h is None or a is None:
            continue
        out[r.game_id] = GameContext(
            b2b_h=float(h.rest == 0), b2b_a=float(a.rest == 0),
            rest2_h=float(h.rest >= 2), rest2_a=float(a.rest >= 2),
            trav_h=float(h.trav), trav_a=float(a.trav),
            alt=float(r.home_abbr in config.ALTITUDE_TEAMS and not getattr(r, "neutral", 0)))
    return out


def hypothetical(home: str, away: str, neutral: bool = False, b2b_h: bool = False, b2b_a: bool = False) -> GameContext:
    """Stand-alone matchup: visitors fly in from home, both teams on normal rest unless told otherwise."""
    return GameContext(b2b_h=float(b2b_h), b2b_a=float(b2b_a), trav_a=0.0 if neutral else miles(away, home) / 1000,
                       alt=float(home in config.ALTITUDE_TEAMS and not neutral))
