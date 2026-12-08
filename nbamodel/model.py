"""Game prediction: projected minutes x player ratings -> margin, total, win probability.

Injury uncertainty is handled as a mixture: every combination of questionable players playing
or sitting is a scenario with its own minutes projection and margin, weighted by probability.
"""
import itertools
from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np
import pandas as pd

from . import config
from .minutes import project, situational
from .ratings import Ratings
from .schedule import GameContext


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


class PaceBook:
    """Team possessions per 48 minutes, recency-weighted and shrunk toward league average."""

    def __init__(self, st: pd.DataFrame, games: pd.DataFrame):
        d = st.assign(dur=st["end_sec"] - st["start_sec"])
        pg = d.groupby("game_id").agg(hp=("home_poss", "sum"), ap=("away_poss", "sum"), dur=("dur", "sum"))
        pg["poss48"] = (pg.hp + pg.ap) / 2 * 2880.0 / pg.dur.clip(lower=60)
        g = games.set_index("game_id").join(pg[["poss48"]], how="inner")
        long = pd.concat([g[["game_date", "home_id", "poss48"]].rename(columns={"home_id": "team_id"}),
                          g[["game_date", "away_id", "poss48"]].rename(columns={"away_id": "team_id"})])
        self.long = long.sort_values("game_date")

    def get(self, before: str) -> tuple[dict, float]:
        d = self.long[self.long.game_date < before]
        w = 0.5 ** ((pd.Timestamp(before) - pd.to_datetime(d.game_date)).dt.days / config.PACE_HALF_LIFE_DAYS)
        league = float(np.average(d.poss48, weights=w))
        out = {}
        for tid, grp in d.assign(w=w).groupby("team_id"):
            k = 4.0   # prior weight (in recent games) toward league pace
            out[tid] = float((np.sum(grp.w * grp.poss48) + k * league) / (grp.w.sum() + k))
        return out, league


@dataclass
class TeamInput:
    team_id: str
    players: dict            # player_id -> probability of playing (0..1)
    baselines: dict          # player_id -> baseline minutes (already capped for players just back from injury)
    positions: dict          # player_id -> position string
    names: dict = field(default_factory=dict)
    lost: dict = field(default_factory=dict)   # minutes freed if he sits (0 for long-term absences)
    flags: dict = field(default_factory=dict)  # player_id -> note, e.g. "2nd game back after 8 missed"


def schedule_adjust(r: Ratings, ctx: GameContext | None) -> tuple[float, float]:
    """Points per 100 added to the home and away offense by rest, travel and altitude."""
    if ctx is None or not r.feat:
        return 0.0, 0.0
    f = r.feat
    h = (f["off_b2b"] * ctx.b2b_h + f["def_b2b"] * ctx.b2b_a + f["off_rest2"] * ctx.rest2_h
         + f["def_rest2"] * ctx.rest2_a + f["off_trav"] * ctx.trav_h + f["def_trav"] * ctx.trav_a + 0.5 * f["alt"] * ctx.alt)
    a = (f["off_b2b"] * ctx.b2b_a + f["def_b2b"] * ctx.b2b_h + f["off_rest2"] * ctx.rest2_a
         + f["def_rest2"] * ctx.rest2_h + f["off_trav"] * ctx.trav_a + f["def_trav"] * ctx.trav_h - 0.5 * f["alt"] * ctx.alt)
    return h, a


def _scenarios(team: TeamInput):
    certain = {p for p, pr in team.players.items() if pr >= 0.999}
    unsure = [(p, pr) for p, pr in team.players.items() if 0.001 < pr < 0.999]
    unsure.sort(key=lambda x: -team.baselines.get(x[0], 0))
    if len(unsure) <= config.MAX_ENUMERATED_QUESTIONABLE:
        for combo in itertools.product([0, 1], repeat=len(unsure)):
            prob = 1.0
            avail = set(certain)
            for (p, pr), on in zip(unsure, combo):
                prob *= pr if on else 1 - pr
                if on:
                    avail.add(p)
            yield prob, avail
    else:
        rng = np.random.default_rng(7)
        for _ in range(config.SCENARIO_SAMPLES):
            avail = set(certain) | {p for p, pr in unsure if rng.random() < pr}
            yield 1.0 / config.SCENARIO_SAMPLES, avail


def team_strength(r: Ratings, team: TeamInput, available: set, exp_margin: float = 0.0,
                  b2b: bool = False) -> tuple[float, float, dict]:
    """Minutes-weighted sums of O and D ratings (each player's share = minutes / 48)."""
    mins = project({p: team.baselines.get(p, config.NEW_PLAYER_MINUTES) for p in team.players},
                   available, team.positions, lost=team.lost or None)
    mins = situational(mins, exp_margin, b2b)
    o = d = 0.0
    for p, m in mins.items():
        po, pd_ = r.get(p)
        o += m / 48 * po
        d += m / 48 * pd_
    return o, d, mins


def predict_game(r: Ratings, home: TeamInput, away: TeamInput, pace_h: float, pace_a: float,
                 league_pace: float, neutral: bool = False, margin_sd: float | None = None,
                 ctx: GameContext | None = None) -> dict:
    sd = margin_sd or config.MARGIN_SD
    hc = 0.0 if neutral else r.home
    pace = pace_h * pace_a / league_pace
    adj_h, adj_a = schedule_adjust(r, ctx)
    b2b_h, b2b_a = (bool(ctx.b2b_h), bool(ctx.b2b_a)) if ctx is not None else (False, False)

    def mix(expm):
        hs = [(p, *team_strength(r, home, a, expm, b2b_h)) for p, a in _scenarios(home)]
        as_ = [(p, *team_strength(r, away, a, expm, b2b_a)) for p, a in _scenarios(away)]
        margins, totals, probs = [], [], []
        for ph, oh, dh, _ in hs:
            for pa, oa, da, _ in as_:
                k = config.DISPERSION_SHRINK
                ortg_h = r.intercept + k * (hc / 2 + oh - da + adj_h)
                ortg_a = r.intercept + k * (-hc / 2 + oa - dh + adj_a)
                margins.append((ortg_h - ortg_a) * pace / 100)
                totals.append((ortg_h + ortg_a) * pace / 100)
                probs.append(ph * pa)
        margins, totals, probs = np.array(margins), np.array(totals), np.array(probs)
        return hs, as_, margins, totals, probs / probs.sum()

    hs, as_, margins, totals, probs = mix(0.0)
    if config.USE_SITUATIONAL_MINUTES:      # second pass: minutes react to the expected margin
        hs, as_, margins, totals, probs = mix(float(probs @ margins))
    win = float(sum(p * norm_cdf(m / sd) for p, m in zip(probs, margins)))
    # expected minutes (probability-weighted) for display
    exp_min = {}
    for side, scen in (("home", hs), ("away", as_)):
        tot = {}
        for p, _, _, mins in scen:
            for pid, m in mins.items():
                tot[pid] = tot.get(pid, 0) + p * m
        z = sum(p for p, *_ in scen)
        exp_min[side] = {k: v / z for k, v in tot.items()}
    return {"margin": float(probs @ margins), "total": float(probs @ totals), "home_win_prob": win,
            "pace": pace, "sched_pts": config.DISPERSION_SHRINK * (adj_h - adj_a) * pace / 100, "margin_sd_scen": float(np.sqrt(probs @ (margins - probs @ margins) ** 2)),
            "exp_minutes": exp_min, "n_scenarios": len(margins)}


def player_impact(r: Ratings, team: TeamInput, pid: str, pace: float) -> float:
    """Points of margin this player is worth tonight: (team with him) - (team without him)."""
    base = {p for p, pr in team.players.items() if pr >= 0.5}
    with_ = base | {pid}
    without = base - {pid}
    o1, d1, _ = team_strength(r, team, with_)
    o0, d0, _ = team_strength(r, team, without)
    return config.DISPERSION_SHRINK * ((o1 + d1) - (o0 + d0)) * pace / 100
