# NBA Model vs. Market

A player-based NBA model with its own website. The site has four main sections:

- **Season:** the record against the spread and moneyline for every game this season, with a running units chart.
- **Games:** upcoming games (model line vs. DraftKings, lean, fair moneyline, injury news) and every result this season, with shared filters: team, opponent, home/away, favorite/underdog, spread size, model lean, model-vs-market gap, back-to-backs, result, bets and dates, plus quick filters. The summary cards and edge tables follow the filters.
- **Matchup lab:** any two teams on any floor, with every player switchable between Auto, In and Out, plus back-to-back toggles. Add any player from any team (search box under each roster), remove players, or start a side from an empty roster to build a what-if team; the lab shows how much your changes are worth against the real rosters. Travel and altitude fill in automatically.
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
python nba.py evaluate        # fast accuracy check of the ratings (lineup level) and minutes
```

The website is `site/index.html` plus `site/data.js`. Open the HTML file in any browser; it works from disk.

The first `run` backfills this season's record, about a minute. After that a run takes seconds.

## Put it online (updates itself)

GitHub Pages hosts it free, and the included workflow rebuilds it on this schedule:

- 4 AM MT: last night's results.
- Every 30 min, 9 AM–5 PM MT: injury news and odds.
- Every 15 min, 5–9 PM MT: around tip-offs.

1. Create a free account at github.com.
2. New repository named `nba-model`, **Public**, with no README.
3. Click "uploading an existing file". Drag in everything from this folder **except `data` and `site`**: browser uploads take at most 100 files, and the workflow downloads its own data. Then Commit changes.
4. Check that a `.github` folder appears in the repo. If it doesn't, use Add file → Create new file, name it `.github/workflows/nba-model.yml`, and paste in that file's contents.
5. Go to **Settings → Pages → Build and deployment → Source: GitHub Actions**.
6. Open **Actions → nba-model → Run workflow**. The first run downloads history, about 5–10 min.
7. Your site is live at `https://<your-username>.github.io/nba-model/`.

A small daily commit (`reports/last_run.txt`) keeps the schedule from being paused. GitHub pauses scheduled workflows in public repos with no activity for 60 days.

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
- **Shooting luck.** Threes and free throws count at the shooter's usual percentage (75% of the way), so an opponent's hot night doesn't sink a defender's rating.
- **Low-minute players.** They lean on their box-score stats almost right away instead of a generic bench-player rating.
- **Tried and left off:** age curves, separate offense/defense settings, shot location and size in the box-score prior, and dropping end-of-game fouling. None beat the current model on the lineup-level test (`reports/ablation.txt`); each has a switch in `config.py`.
- **Schedule.** The same regression estimates what a back-to-back, 2+ days of rest, miles traveled since the last game and altitude are worth (`nbamodel/schedule.py`). Currently a back-to-back costs about 1.6 points; 1,000 miles of travel about 0.3.
- **Garbage time.** A Cleaning the Glass-style filter is built in but off: it helped 2025-26 and hurt 2026-27 (`reports/ablation.txt`). Turn it on with `USE_GARBAGE_FILTER` in `config.py`.
- **Minutes.** Each player's recent average, weighted heavily to the last few games. A sitting player's minutes go to teammates, leaning toward his position and spreading a bit into the bench. Heavy-minute players play less when the expected margin is big (blowout risk) and on the second night of a back-to-back. The rotation is then scaled to 240. Long-term absences free up nothing, because teammates' minutes already include them.
- **Back from injury.** In his first three games after missing 2+ games, a player gets a share of his usual minutes measured from three seasons of data, e.g. ×0.79 in game one after missing 6–10. An injury note mentioning a minutes restriction cuts him to ×0.70. The site tags these players "returning".
- **Injuries.** The NBA's official injury report (PDF, every 15 min) comes first, then ESPN's feed for anyone it doesn't list. Probabilities: out 0, doubtful 15%, questionable 50%, probable 92%. `overrides.csv` wins over everything. The header shows which report was used.
- **Game prediction.** Minutes-weighted O/D ratings plus the schedule terms give each team's efficiency. That's multiplied by pace and averaged over every questionable-player scenario. Win probability uses a 13.5-point standard deviation.
- **Matchup lab.** Runs the same math in your browser. It matches the Python model to within 0.002 points.
- **Tuning.** Settings were tuned on 2025-26 and tested out-of-sample on 2026-27 (`reports/backtest.txt`). Each December 2026 change was tested the same way and kept only if it held up (`reports/ablation.txt`).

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
nbamodel/schedule.py        rest, back-to-backs, travel, altitude
nbamodel/nbareport.py       official NBA injury report (PDF) reader
nbamodel/injuries.py        injury feed parsing + overrides
nbamodel/parse.py, data.py  ESPN data → database (data/nba.db)
nbamodel/backtest.py        walk-forward backtest
nbamodel/evaluate.py        lineup-level and minutes accuracy checks
nbamodel/config.py          every tunable setting
overrides.csv               your manual injury calls
```

## Known limits

- Travel is measured arena to arena. Time zones and neutral-site games (Mexico City, Europe, Las Vegas) aren't modeled.
- A minutes restriction is only caught when the injury note says so. Use an override for anything else.
- ESPN's API is unofficial and could change. All parsing lives in `parse.py` and `injuries.py`. If the NBA changes its report layout, the model falls back to ESPN by itself.
- For research, not betting advice.
