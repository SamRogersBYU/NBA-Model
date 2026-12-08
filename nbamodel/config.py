"""All tunable settings live here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # gzipped ESPN game files (re-parse without re-downloading)
DB_PATH = DATA_DIR / "nba.db"         # everything else lives in this SQLite file
REPORT_DIR = ROOT / "reports"
OVERRIDES_PATH = ROOT / "overrides.csv"
SAVE_RAW = os.environ.get("NBA_SAVE_RAW", "1") != "0"   # keep raw game files (set 0 in CI to save space)

# ---- Data source (ESPN public API) ----
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
MAX_WORKERS = 6                       # parallel downloads during backfill
NBA_TEAM_IDS = {str(i) for i in range(1, 31)}  # ESPN ids for the 30 NBA teams
SKIP_SEASON_TYPES = {1}               # 1 = preseason

# Season start dates (ESPN season year = year the season ends)
SEASON_START = {
    2025: "2024-10-22",
    2026: "2025-10-21",
    2027: "2026-10-20",
}
SEASON_END = {2025: "2025-06-25", 2026: "2026-06-25", 2027: "2027-06-25"}

# ---- Player ratings (O/D RAPM with box-score prior) ----
RIDGE_LAMBDA = 1500        # strength of pull toward the prior, in possessions of evidence (tuned on 2025-26)
HALF_LIFE_DAYS = 720       # recency weighting of games (tuned on 2025-26)
PRIOR_HALF_POSS = 3000     # possessions where box-score prior and replacement level get equal weight
REPLACEMENT_O = -1.2       # prior for players with little/no data (points per 100 vs average)
REPLACEMENT_D = -0.4
SPM_ALPHA = 2.0            # ridge penalty for the box-score prior regression (on standardized stats)
LEVEL_WINDOW_DAYS = 21     # re-center league scoring level on this many recent days

# ---- Minutes projection ----
MINUTES_HALF_LIFE_GAMES = 6   # recent games matter most
MINUTES_LOOKBACK_GAMES = 20
MINUTES_CAP = 40.0
NEW_PLAYER_MINUTES = 8.0      # baseline for someone with no recent minutes
ROTATION_LOOKBACK_GAMES = 12  # who counts as "on the team" when no roster is available

# ---- Injury status -> probability of playing ----
STATUS_PROB = {
    "out": 0.0,
    "out for season": 0.0,
    "suspension": 0.0,
    "doubtful": 0.15,
    "questionable": 0.5,
    "game-time decision": 0.5,
    "day-to-day": 0.65,
    "probable": 0.92,
    "available": 1.0,
}
MAX_ENUMERATED_QUESTIONABLE = 6   # beyond this, scenarios are sampled instead of enumerated
SCENARIO_SAMPLES = 128

# ---- Game model ----
HOME_COURT_PRIOR = 2.0       # points; overwritten by the fitted value when available
MARGIN_SD = 13.5             # game-to-game noise around the model margin (measured in backtests)
DISPERSION_SHRINK = 0.9      # pull team efficiency forecasts 10% toward average (tuned on 2025-26)
PACE_HALF_LIFE_DAYS = 45
EDGE_FLAG_POINTS = 2.0       # highlight games where model and market differ by this much
DISPLAY_TZ = "America/Denver"  # tip times in reports
