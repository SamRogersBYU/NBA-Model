"""Console + HTML output."""
import html
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, store


def _tip(date_utc: str) -> str:
    dt = datetime.strptime(date_utc.replace("Z", ""), "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    loc = dt.astimezone(ZoneInfo(config.DISPLAY_TZ))
    return loc.strftime("%I:%M %p %Z").lstrip("0")


def _now() -> str:
    n = datetime.now(ZoneInfo(config.DISPLAY_TZ))
    return n.strftime("%b ") + str(n.day) + " " + n.strftime("%I:%M %p %Z").lstrip("0")


def _spread(margin) -> str:
    """Home margin -> home spread text (margin +4.2 -> '-4.2')."""
    if margin is None or pd.isna(margin):
        return "—"
    return "PK" if abs(margin) < 0.05 else f"{-margin:+.1f}"


def _num(x, fmt="{:.1f}"):
    return "—" if x is None or pd.isna(x) else fmt.format(x)


def _last(name: str) -> str:
    parts = [w for w in str(name).split() if w.rstrip(".").lower() not in {"jr", "sr", "ii", "iii", "iv"}]
    return parts[-1] if parts else str(name)


def lean_side(g: dict) -> str:
    """Which side the model likes vs. the market spread, e.g. 'MIA 1.3'."""
    e = g.get("edge_spread")
    if e is None or pd.isna(e) or abs(e) < 0.05:
        return "—"
    return f"{g['home_abbr'] if e > 0 else g['away_abbr']} {abs(e):.1f}"


def lean_total(g: dict) -> str:
    e = g.get("edge_total")
    if e is None or pd.isna(e) or abs(e) < 0.05:
        return "—"
    return f"{'Over' if e > 0 else 'Under'} {abs(e):.1f}"


def console(preds: list[dict]) -> str:
    lines = [f"{'Tip':>11}  {'Matchup':<11} {'Model':>6} {'Mkt':>6}  {'Lean':<9}  {'Tot':>6} {'Mkt':>6}  {'Lean':<10} {'Home%':>5}  News"]
    for g in sorted(preds, key=lambda x: x["date_utc"]):
        news = ", ".join(f"{n['team']} {_last(n['name'])} {n['status'] or ''} ({n['prob']:.0%}, {n['impact']:+.1f})"
                         for n in g["news"] if n["fresh"])
        flag = "*" if g["edge_spread"] is not None and abs(g["edge_spread"]) >= config.EDGE_FLAG_POINTS else " "
        mkt = None if g["market_spread"] is None else -g["market_spread"]
        lines.append(f"{_tip(g['date_utc']):>11}  {g['away_abbr'] + ' @ ' + g['home_abbr']:<11} "
                     f"{_spread(g['model_margin']):>6} {_spread(mkt):>6} {flag}{lean_side(g):<9}  "
                     f"{_num(g['model_total']):>6} {_num(g['market_total']):>6}  {lean_total(g):<10} "
                     f"{g['home_win_prob']:>5.0%}  {news}")
    lines.append("Spreads are the home team's line. Lean = side the model likes vs. the market, and by how many points. "
                 f"* = {config.EDGE_FLAG_POINTS:g}+ pts. News: (chance he plays, what he's worth to his team in pts).")
    return "\n".join(lines)


CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1d1d1f;background:#fafafa;margin:0}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:34px 0 10px}
.sub{color:#6e6e73;font-size:13px;margin-bottom:18px}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #e5e5ea;border-radius:8px;overflow:hidden}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid #f0f0f3;white-space:nowrap}
th{background:#f5f5f7;font-weight:600;font-size:12px;color:#3a3a3c}
td.l,th.l{text-align:left}
td.news{white-space:normal;text-align:left;color:#3a3a3c;font-size:12.5px;min-width:260px}
td.lean{font-weight:600}td.strong{background:#fff4d6;font-weight:700}
.muted{color:#8e8e93}.up{color:#0a7d32}.down{color:#b42318}
.card{background:#fff;border:1px solid #e5e5ea;border-radius:8px;padding:14px 16px;margin-bottom:14px}
.card h3{margin:0 0 10px;font-size:15px}.card .meta{font-weight:400;color:#6e6e73;font-size:13px}
.card table{border:none}.card td,.card th{padding:4px 8px;font-size:12.5px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
@media(max-width:760px){.two{grid-template-columns:1fr}}
.note{color:#6e6e73;font-size:12px}
footer{color:#6e6e73;font-size:12px;margin-top:36px;line-height:1.6}
pre{background:#fff;border:1px solid #e5e5ea;border-radius:8px;padding:12px;font-size:12px;overflow:auto}
"""


def write_html(preds: list[dict], r, day, path, backtest_text: str | None = None) -> str:
    teams = store.read("SELECT home_id AS team_id, home_abbr AS abbr FROM games GROUP BY home_id")
    abbr = dict(zip(teams.team_id, teams.abbr))
    e = html.escape
    games = sorted(preds, key=lambda x: x["date_utc"])

    rows = []
    for g in games:
        strong = g["edge_spread"] is not None and abs(g["edge_spread"]) >= config.EDGE_FLAG_POINTS
        strong_t = g["edge_total"] is not None and abs(g["edge_total"]) >= 2 * config.EDGE_FLAG_POINTS
        news = "; ".join(f"{e(n['team'])} {e(n['name'])} <b>{e(n['status'] or '?')}</b> {n['prob']:.0%} ({n['impact']:+.1f})"
                         for n in g["news"] if n["fresh"]) or '<span class="muted">no new absences</span>'
        mkt = None if g["market_spread"] is None else -g["market_spread"]
        rows.append(f"""<tr><td class="l">{_tip(g['date_utc'])}</td>
<td class="l"><b>{e(g['away_abbr'])} @ {e(g['home_abbr'])}</b></td>
<td>{_spread(g['model_margin'])}</td><td>{_spread(mkt)}</td>
<td class="lean{' strong' if strong else ''}">{lean_side(g)}</td>
<td>{_num(g['model_total'])}</td><td>{_num(g['market_total'])}</td>
<td class="lean{' strong' if strong_t else ''}">{lean_total(g)}</td>
<td>{g['home_win_prob']:.0%}</td><td class="news">{news}</td></tr>""")

    cards = []
    for g in games:
        cols = []
        for side in ("away", "home"):
            t = g[f"{side}_players"]
            mins = sorted(g["minutes"][side].items(), key=lambda kv: -kv[1])[:10]
            trs = "".join(
                f"<tr><td class='l'>{e(str(t.names.get(pid, pid)))}"
                f"{' <span class=muted>(' + format(t.players[pid], '.0%') + ' to play)</span>' if t.players.get(pid, 1) < 0.999 else ''}</td>"
                f"<td>{m:.0f}</td><td>{r.get(pid)[0]:+.1f}</td><td>{r.get(pid)[1]:+.1f}</td></tr>" for pid, m in mins)
            cols.append(f"<div><table><tr><th class='l'>{e(g[side + '_abbr'])} projected minutes</th><th>Min</th><th>O</th><th>D</th></tr>{trs}</table></div>")
        news_rows = "".join(
            f"<tr><td class='l'>{e(n['team'])} {e(n['name'])}</td><td class='l'>{e(n['status'] or '?')}</td><td>{n['prob']:.0%}</td>"
            f"<td>{n['minutes']:.0f}</td><td class='{'up' if n['impact'] > 0 else 'down' if n['impact'] < 0 else ''}'>{n['impact']:+.1f}</td>"
            f"<td class='news'>{e(n['note'][:220])}</td></tr>" for n in g["news"][:10])
        news_tbl = (f"<table><tr><th class='l'>Player</th><th class='l'>Status</th><th>Plays</th><th>Usual min</th>"
                    f"<th>Worth</th><th class='l'>Latest note</th></tr>{news_rows}</table>") if news_rows \
            else "<p class='muted'>No injury news for rotation players.</p>"
        cards.append(f"""<div class="card"><h3>{e(g['away_abbr'])} @ {e(g['home_abbr'])}
<span class="meta">· model {e(g['home_abbr'])} {_spread(g['model_margin'])} (market {_spread(None if g['market_spread'] is None else -g['market_spread'])})
· total {_num(g['model_total'])} · pace {g['pace']:.1f} · {e(g['home_abbr'])} win {g['home_win_prob']:.0%}</span></h3>
{news_tbl}<div class="two">{''.join(cols)}</div></div>""")

    top = r.players[(r.players.poss > 1200)].sort_values("net", ascending=False).head(30)
    trs = "".join(f"<tr><td class='l'>{i}</td><td class='l'>{e(str(p['name']))}</td><td class='l'>{e(abbr.get(p['team_id'], ''))}</td>"
                  f"<td>{p['O']:+.1f}</td><td>{p['D']:+.1f}</td><td><b>{p['net']:+.1f}</b></td><td>{p['minutes']:,.0f}</td></tr>"
                  for i, (_, p) in enumerate(top.iterrows(), 1))
    bt = f"<h2>Backtest</h2><pre>{e(backtest_text)}</pre>" if backtest_text else ""
    provider = next((g["provider"] for g in preds if g.get("provider")), "n/a")
    title_day = day.strftime("%a %b ") + str(day.day) + day.strftime(", %Y")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NBA model · {day}</title><style>{CSS}</style></head><body><main>
<h1>NBA model · {title_day}</h1>
<div class="sub">Updated {_now()} · ratings use games before {r.as_of} · league {r.intercept:.1f} pts/100 ·
home edge {r.home:.1f} pts/100 · market: {e(str(provider))}</div>
<table><tr><th class="l">Tip</th><th class="l">Game</th><th>Model</th><th>Market</th><th>Lean</th>
<th>Model total</th><th>Market</th><th>Lean</th><th>Home win</th><th class="l">New injury news (chance he plays, worth in pts)</th></tr>
{''.join(rows) or '<tr><td class="l" colspan="10">No games.</td></tr>'}</table>
<p class="note">Model and Market are the home team's spread. Lean = the side the model likes against the market and by how many points
(highlighted at {config.EDGE_FLAG_POINTS:g}+ for spreads, {2 * config.EDGE_FLAG_POINTS:g}+ for totals). "Worth" = change in tonight's margin
if that player plays vs. sits.</p>
<h2>Games</h2>{''.join(cards)}
<h2>Top player ratings</h2><table><tr><th class="l">#</th><th class="l">Player</th><th class="l">Team</th><th>Off</th><th>Def</th>
<th>Net</th><th>Minutes in data</th></tr>{trs}</table>
<p class="note">Points per 100 possessions vs. an average player. Built from play-by-play lineups (RAPM), with a box-score prior
and recency weighting. Minutes cover every season in the database.</p>
{bt}
<footer>How it works: ESPN play-by-play → stretches where the same 10 players are on the floor → offensive/defensive rating per player →
minutes projected from recent games, with a missing player's minutes redistributed by position → every questionable-player scenario
weighted by its probability → margin, total and win probability. Not betting advice.</footer></main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return str(path)
