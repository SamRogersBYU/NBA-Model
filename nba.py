#!/usr/bin/env python3
"""NBA player-based model — command line.

  python nba.py backfill                 # one-time: download past seasons (~2-4 min)
  python nba.py run                      # add new games, predict the next 7 days, rebuild the website
  python nba.py site --open              # rebuild the website only and open it
  python nba.py watch [--every 15]       # game days: refresh injuries/odds + website every N minutes
  python nba.py override "Player" out    # breaking news the feed doesn't have yet
  python nba.py predict [--date D]       # quick console table (+ reports/ page) for one slate
  python nba.py ratings [--team BOS]     # player ratings
  python nba.py backtest [--start D --end D --mode known|naive]
"""
import argparse
import sys
import time
import webbrowser
from datetime import date, datetime, timedelta

from nbamodel import config


def _day(s: str | None) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date() if s else date.today()


def cmd_backfill(a):
    from nbamodel import data
    cur = data.current_season()
    n = data.backfill(a.seasons or [cur - 2, cur - 1, cur])
    print(f"Backfill done: {n} games stored.")


def cmd_update(a):
    from nbamodel import data
    data.upgrade()
    data.update(lookback_days=a.days)


def _write_reports(preds, slate, day):
    from nbamodel import report
    bt = config.REPORT_DIR / "backtest.txt"
    text = bt.read_text() if bt.exists() else None
    p1 = report.write_html(preds, slate.r, day, config.REPORT_DIR / f"{day.isoformat()}.html", text)
    if day >= date.today():          # past slates don't replace the live page
        p1 = report.write_html(preds, slate.r, day, config.REPORT_DIR / "latest.html", text)
    _write_csv(preds, config.REPORT_DIR / f"{day.isoformat()}.csv")
    return p1


def _write_csv(preds, path):
    import pandas as pd
    cols = ["game_date", "date_utc", "away_abbr", "home_abbr", "model_margin", "model_total", "home_win_prob",
            "market_spread", "market_total", "edge_spread", "edge_total", "pace"]
    df = pd.DataFrame([{c: g[c] for c in cols} | {"news": "; ".join(
        f"{n['team']} {n['name']} {n['status']} {n['prob']:.0%} ({n['impact']:+.1f})" for n in g["news"] if n["fresh"])} for g in preds])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path, index=False)


def cmd_predict(a):
    from nbamodel import predict, report
    day = _day(a.date)
    print(f"Building slate for {day} ...")
    slate = predict.Slate(day)
    slate.refresh_news()
    preds = slate.predict()
    if not preds:
        print("No games on this date.")
        return
    slate.save(preds)
    print(report.console(preds))
    print(f"\nReport: {_write_reports(preds, slate, day)}")


def cmd_site(a):
    from nbamodel import site
    path = site.build(days=a.ahead)
    if a.open:
        webbrowser.open(path.resolve().as_uri())


def cmd_run(a):
    from nbamodel import predict, report, site
    cmd_update(a)
    slate = predict.Slate(date.today())
    path = site.build(days=a.ahead, slate=slate)
    preds = slate.predict()
    if preds:
        print(report.console(preds))
    print(f"\nOpen the website: {path}")
    if getattr(a, "open", False):
        webbrowser.open(path.resolve().as_uri())


def cmd_watch(a):
    from nbamodel import predict, report, site
    day = _day(a.date)
    slate = predict.Slate(day)
    last, first = {}, True
    while True:
        try:
            site.build(days=a.ahead, slate=slate, log=lambda *x: None)
            preds = slate.predict()
        except Exception as e:      # network hiccup: try again next cycle
            print(f"[{datetime.now():%H:%M}] refresh failed: {e}", flush=True)
            time.sleep(a.every * 60)
            continue
        changed = []
        for g in preds:
            prev = last.get(g["game_id"])
            if prev is not None and (abs(g["model_margin"] - prev["model_margin"]) >= 0.5
                                     or (g["market_spread"] or 0) != (prev["market_spread"] or 0)):
                changed.append(f"  {g['away_abbr']}@{g['home_abbr']}: model {report._spread(prev['model_margin'])} -> "
                               f"{report._spread(g['model_margin'])}, market {prev['market_spread']} -> {g['market_spread']}")
            last[g["game_id"]] = g
        print(f"\n[{datetime.now():%H:%M}] refreshed {len(preds)} games; website rebuilt", flush=True)
        print("\n".join(changed) if changed else "  no material changes", flush=True)
        if changed or first:
            print(report.console(preds), flush=True)
        first = False
        if preds and all(g["state"] != "pre" for g in preds):
            print("All games have tipped. Done.")
            return
        time.sleep(a.every * 60)


def cmd_override(a):
    from nbamodel import injuries
    injuries.add_override(a.player, a.status, a.note or "", a.expires)
    print(f"Saved: {a.player} -> {a.status} (expires {a.expires or 'tomorrow'}). Re-run predict to apply.")


def cmd_ratings(a):
    import pandas as pd
    from nbamodel import ratings, store
    r = ratings.current()
    df = r.players[r.players.poss > a.min_poss].copy()
    teams = store.read("SELECT home_id AS team_id, home_abbr AS team FROM games GROUP BY home_id")
    df = df.join(teams.set_index("team_id"), on="team_id")
    if a.team:
        df = df[df.team == a.team.upper()]
    pd.set_option("display.width", 160)
    print(df.sort_values("net", ascending=False).head(a.top)[["name", "team", "O", "D", "net", "minutes"]]
          .round(2).to_string())
    print(f"\nLeague {r.intercept:.1f} pts/100, home edge {r.home:.2f} pts/100. Units: pts/100 poss vs average.")


def cmd_backtest(a):
    from nbamodel import backtest
    print(f"Walk-forward backtest {a.start} -> {a.end} ({a.mode} lineups) ...")
    df = backtest.run(a.start, a.end, mode=a.mode)
    text = backtest.report(backtest.summarize(df))
    print(text)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.REPORT_DIR / f"backtest_{a.mode}.csv", index=False)
    (config.REPORT_DIR / "backtest.txt").write_text(f"{a.start} to {a.end}, {a.mode} lineups\n{text}\n")


def cmd_evaluate(a):
    from nbamodel import evaluate, ratings
    data = ratings.load_all()
    print(f"Lineup-level check {a.start} -> {a.end} (ratings refit every two weeks) ...")
    r = evaluate.lineup_error(a.start, a.end, data)
    print(f"  stint error {r['stint_mse']:.1f} (pts/100 squared, possession-weighted) | "
          f"team points RMSE {r['team_rmse']:.2f} over {r['team_games']} team-games")
    print("Minutes check (perfect injury report) ...")
    m = evaluate.minutes_error(a.start, a.end, data)
    print(f"  minutes MAE {m['minutes_mae']:.2f} | RMSE {m['minutes_rmse']:.2f} over {m['player_games']} player-games")
    print("Lower is better. Change a setting in nbamodel/config.py and run again to compare.")


def cmd_reparse(a):
    from nbamodel import data
    data.reparse_all()


def main():
    p = argparse.ArgumentParser(description="Player-based NBA game model")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("backfill"); s.add_argument("--seasons", type=int, nargs="+", default=None,
                                                   help="ESPN season years (2027 = 2026-27)"); s.set_defaults(f=cmd_backfill)
    s = sub.add_parser("update"); s.add_argument("--days", type=int, default=3); s.set_defaults(f=cmd_update)
    s = sub.add_parser("predict"); s.add_argument("--date"); s.set_defaults(f=cmd_predict)
    s = sub.add_parser("run"); s.add_argument("--days", type=int, default=3, help="days back to re-check for finished games")
    s.add_argument("--ahead", type=int, default=7, help="days of upcoming games on the website")
    s.add_argument("--open", action="store_true", help="open the website when done"); s.set_defaults(f=cmd_run)
    s = sub.add_parser("site"); s.add_argument("--ahead", type=int, default=7); s.add_argument("--open", action="store_true")
    s.set_defaults(f=cmd_site)
    s = sub.add_parser("watch"); s.add_argument("--date"); s.add_argument("--every", type=float, default=15)
    s.add_argument("--ahead", type=int, default=7); s.set_defaults(f=cmd_watch)
    s = sub.add_parser("override"); s.add_argument("player"); s.add_argument("status", help="out/doubtful/questionable/probable/available or 0-1")
    s.add_argument("--note"); s.add_argument("--expires", help="YYYY-MM-DD (default: tomorrow)"); s.set_defaults(f=cmd_override)
    s = sub.add_parser("ratings"); s.add_argument("--team"); s.add_argument("--top", type=int, default=30)
    s.add_argument("--min-poss", type=float, default=1000); s.set_defaults(f=cmd_ratings)
    s = sub.add_parser("backtest"); s.add_argument("--start", default=(date.today() - timedelta(days=35)).isoformat())
    s.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat())
    s.add_argument("--mode", choices=["known", "naive", "perfect"], default="known"); s.set_defaults(f=cmd_backtest)
    s = sub.add_parser("evaluate", help="fast lineup-level and minutes accuracy checks")
    s.add_argument("--start", default=(date.today() - timedelta(days=35)).isoformat())
    s.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat()); s.set_defaults(f=cmd_evaluate)
    s = sub.add_parser("reparse"); s.set_defaults(f=cmd_reparse)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
