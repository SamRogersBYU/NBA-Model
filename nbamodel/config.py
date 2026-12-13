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
PRIOR_HALF_POSS = 300      # possessions where box-score prior and replacement level get equal weight (re-tuned Dec 2026)
REPLACEMENT_O = -1.2       # prior for players with little/no data (points per 100 vs average)
REPLACEMENT_D = -0.4
SPM_ALPHA = 2.0            # ridge penalty for the box-score prior regression (on standardized stats)
LEVEL_WINDOW_DAYS = 21     # re-center league scoring level on this many recent days

# ---- Rating refinements (each tested on its own; see reports/ablation.txt) ----
USE_LUCK_ADJUST = True     # count threes and free throws at the shooter's expected percentage
LUCK_WEIGHT = 0.75         # share of the shooting luck removed (tuned on 2025-26)
LUCK_K3 = 400              # attempts of league-average shooting mixed into each player's 3P%
LUCK_KFT = 100             # ... and FT%
USE_AGE_CURVE = False      # credit young players for expected improvement, older players for decline
AGE_SLOPE = 0.25           # yearly change in net rating per year below the peak age (pts/100)
AGE_PEAK = 27.0
AGE_O_SHARE = 0.5          # share of the change that shows up on offense
LAMBDA_D_MULT = 1.0        # defense ratings pulled harder toward the prior when > 1
PRIOR_HALF_D_MULT = 1.0    # ... and lean on box stats longer
HALF_LIFE_D = None         # separate memory for defense (days); None = same as offense
USE_SHOT_PRIOR = False     # box-score prior adds rim/midrange shots, assisted makes, height and age
USE_ENDGAME_FILTER = False  # drop intentional-foul stretches at the end of close games
ENDGAME_SECONDS = 60
ENDGAME_LEAD = (3, 10)
ENDGAME_WEIGHT = 0.0

# ---- Garbage time (ignored when rating players) ----
# 4th quarter only: lead >= 25 with 12-9 min left, >= 20 with 9-6 min, >= 10 inside 6 min,
# and two or fewer starters on the floor between both teams.
USE_GARBAGE_FILTER = False
GARBAGE_WEIGHT = 0.0       # 0 = drop those stretches entirely

# ---- Schedule effects (fit inside the ratings regression) ----
USE_SCHEDULE_FEATURES = True
SCHEDULE_LAMBDA = 2000     # light shrinkage on rest/travel/altitude effects
ALTITUDE_TEAMS = {"DEN", "UTAH"}

# ---- Minutes for players coming back from an absence ----
# Share of usual minutes in games 1, 2, 3 after missing N straight games (measured 2024-25 to 2026-27).
USE_RETURN_CAPS = True
RETURN_MINUTES = {2: (0.91, 0.97, 0.97), 3: (0.83, 0.93, 0.95), 6: (0.79, 0.83, 0.91),
                  11: (0.73, 0.84, 0.88), 21: (0.73, 0.76, 0.83)}
MINUTES_RESTRICTION_FACTOR = 0.70   # injury note mentions a minutes restriction

# ---- Official NBA injury report (falls back to ESPN when unreachable) ----
USE_NBA_REPORT = True
NBA_REPORT_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{date}_{hh}_{mm}{ampm}.pdf"

MODEL_VERSION = "2026.12.08-a"   # bump to recompute the season record with a changed model
MODEL_UPDATED = "2026-12-08"     # first game day the current model version called live (site chart switch)
DB_VERSION = 2                   # bump when the parser gains fields: stored games get re-read once

# ---- Minutes projection ----
MINUTES_HALF_LIFE_GAMES = 3   # recent games matter most (re-tuned Dec 2026)
MINUTES_LOOKBACK_GAMES = 20
MINUTES_CAP = 40.0
NEW_PLAYER_MINUTES = 8.0      # baseline for someone with no recent minutes
MINUTES_POS_STRENGTH = 0.75   # how strongly a missing player's minutes go to teammates at his position
MINUTES_REDIST_ADD = 12.0     # ... and how evenly they spread (bigger = more to the deep bench)
USE_SITUATIONAL_MINUTES = True  # starters play less in expected blowouts and on back-to-backs
MINUTES_BLOWOUT_K = 0.10      # per 10 pts of expected margin beyond MINUTES_BLOWOUT_START
MINUTES_BLOWOUT_START = 6.0
MINUTES_B2B_K = 0.06
MINUTES_TIER = (18.0, 14.0)   # minutes where the effect flips from bench (+) to starters (-), and its width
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
DISPERSION_SHRINK = 1.0      # 1 = no pull toward average (re-tuned Dec 2026: luck-adjusted ratings are already tighter)
PACE_HALF_LIFE_DAYS = 45
EDGE_FLAG_POINTS = 2.0       # highlight games where model and market differ by this much
DISPLAY_TZ = "America/Denver"  # tip times in reports
