# NBA Model vs. Market

A player-based NBA model with its own website. The site has four main sections:

- **Season:** the record against the spread and moneyline for every game this season, with a running units chart.
- **Upcoming games:** the next 7 days, showing model line vs. DraftKings, the side it leans, fair moneyline and injury news.
- **Matchup lab:** any two teams on any floor, with every player switchable between Auto, In and Out.
- **Ratings:** team strength and top players.

## Setup (once)

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python nba.py backfill        # downloads the last 3 seasons from ESPN (~2-4 min)
```

## Use it

```bash
python nba.py run --open      # add new games, predict the week, rebuild + open the website
python nba.py watch           # game days: refreshes injuries, odds and the website every 15 min
python nba.py override "Stephen Curry" out --note "Kerr: sitting tonight"   # beat the feed, then run again
```

The website is `site/index.html` plus `site/data.js`. Open the HTML file in any browser; it works from disk.

The first `run` backfills this season's record, about a minute. After that a run takes seconds.

## Put it online (updates itself)

GitHub Pages hosts it free, and the included workflow rebuilds it on this schedule:

- 4 AM MT: last night's results.
- Every 30 min, 9 AM–5 PM MT: injury news and odds.
- Every 15 min, 5–9 PM MT: around tip-offs.

1. Create a **public** repo on github.com, for example `nba-model`. Public repos get unlimited free Actions minutes; the schedule would exceed a private repo's quota.
2. Upload this folder's contents, including the `.github` folder (Add file → Upload files → drag everything in → Commit).
3. Go to **Settings → Pages → Build and deployment → Source: GitHub Actions**.
4. Open **Actions → nba-model → Run workflow** once. The first run downloads history, about 5 min.
5. Your site is live at `https://<your-username>.github.io/nba-model/`.

## How the season record is graded

- **One prediction per game.**
  - **Backfilled games** (before the site went live): ratings are fit only on earlier games, minutes are projected from earlier games, and the lineup is the players who actually suited up. That's about what the final injury report tells you.
  - **Games marked "live"**: the last prediction logged before tip-off.
- **Spread bets:** taken when the model differs from the closing line by at least the threshold you pick on the page. Graded at −110.
- **Moneyline bets:** taken when expected value at the closing odds clears your threshold. Graded at those odds. 1 unit per bet.
- **Comparisons:** spread error and Brier score are shown against the market's own.

## How the model works

- **Stints.** ESPN play-by-play is split into stretches where the same 10 players are on the floor. 99.9% of player minutes rebuilt this way match the box score.
- **Player ratings.** Offensive and defensive RAPM: a ridge regression on those stretches, shrunk toward a box-score prior and recency-weighted.
- **Minutes.** Each player's recent average. A sitting player's minutes go mostly to teammates at his position, then the rotation is scaled to 240. Long-term absences free up nothing, because teammates' minutes already include them.
- **Injuries.** ESPN's feed, with the official designation read from the player note. Probabilities: out 0, doubtful 15%, questionable 50%, probable 92%. `overrides.csv` wins over everything.
- **Game prediction.** Minutes-weighted O/D ratings give each team's efficiency. That's multiplied by pace and averaged over every questionable-player scenario. Win probability uses a 13.5-point standard deviation.
- **Matchup lab.** Runs the same math in your browser. It matches the Python model to within 0.002 points.
- **Tuning.** Settings were tuned on 2025-26 and tested out-of-sample on 2026-27 (`reports/backtest.txt`).

## Files

```
nba.py                      command line
nbamodel/site.py            builds site/ (data.js + index.html)
nbamodel/site_template.html the website (layout, charts, matchup lab)
nbamodel/history.py         season record (backfill + live predictions)
nbamodel/ratings.py         O/D RAPM with box-score prior
nbamodel/minutes.py         minutes projection + redistribution
nbamodel/model.py           game prediction (injury scenario mixture)
nbamodel/predict.py         live slate: rosters + injuries + odds
nbamodel/injuries.py        injury feed parsing + overrides
nbamodel/parse.py, data.py  ESPN data → database (data/nba.db)
nbamodel/backtest.py        walk-forward backtest
nbamodel/config.py          every tunable setting
overrides.csv               your manual injury calls
```

## Known limits

- No rest or back-to-back adjustment yet. That's typically worth about 1–2 pts.
- Minutes restrictions after injuries aren't modeled. Use an override with a probability.
- ESPN's API is unofficial and could change. All parsing lives in `parse.py` and `injuries.py`.
- For research, not betting advice.
