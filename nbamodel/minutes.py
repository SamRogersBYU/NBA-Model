"""Minutes projection: who plays, how much, and who absorbs a missing player's minutes."""
import math

import pandas as pd

from . import config

POS_NUM = {"PG": 1.0, "G": 1.2, "SG": 1.4, "GF": 1.6, "SF": 1.8, "F": 2.0, "PF": 2.3, "FC": 2.5, "C": 3.0}
AVAILABLE_REASONS = ("COACH'S DECISION", "COACH'S DECISION ", "")


def pos_value(pos) -> float:
    return POS_NUM.get(str(pos or "F").upper(), 2.0)


def pos_sim(a, b) -> float:
    return math.exp(-config.MINUTES_POS_STRENGTH * abs(pos_value(a) - pos_value(b)))


class MinutesBook:
    """Pre-indexes box scores so baselines are quick to compute for any date."""

    def __init__(self, box: pd.DataFrame):
        b = box.copy()
        b["available"] = (b["min"] > 0) | ((b["dnp"] == 1) & b["reason"].fillna("").str.upper().str.startswith("COACH"))
        self.box = b.sort_values("date_utc")
        self.team_games = (b.groupby(["team_id", "game_id"]).date_utc.first().reset_index()
                           .sort_values("date_utc"))
        self.by_player = {pid: g for pid, g in self.box.groupby("player_id")}
        self.pos = (b[b["pos"].notna() & (b["pos"] != "")].groupby("player_id")["pos"].agg(lambda s: s.mode().iloc[0]))

    def recent_team_games(self, team_id: str, before_utc: str, n: int) -> list[str]:
        tg = self.team_games[(self.team_games.team_id == team_id) & (self.team_games.date_utc < before_utc)]
        return tg.game_id.tolist()[-n:][::-1]          # most recent first

    def baseline(self, pid: str, team_id: str, before_utc: str, team_recent: list[str]) -> tuple[float, int]:
        rows = self.by_player.get(pid)
        if rows is None:
            return config.NEW_PLAYER_MINUTES, 0
        rows = rows[rows.date_utc < before_utc]
        mine = rows[(rows.team_id == team_id) & rows.available]
        mins = dict(zip(mine.game_id, mine["min"]))
        num = den = 0.0
        n = 0
        for gid in team_recent:          # weight by recency among the games he was available for
            if gid in mins:
                w = 0.5 ** (n / config.MINUTES_HALF_LIFE_GAMES)
                num += w * float(mins[gid])
                den += w
                n += 1
        if n == 0:   # new to this team: use his recent minutes elsewhere, discounted
            other = rows[rows.available].tail(10)
            if len(other):
                return 0.9 * float(other["min"].mean()), 0
            return config.NEW_PLAYER_MINUTES, 0
        w0 = 0.4      # light shrink toward a bench role for tiny samples
        return (num + w0 * config.NEW_PLAYER_MINUTES) / (den + w0), n

    def recent_share(self, pid: str, team_id: str, team_recent: list[str], n: int = 5) -> float:
        """Share of the team's last n games he was available for. A player out for weeks has 0:
        his minutes are already spread across teammates' recent baselines, so nothing to redistribute."""
        rows = self.by_player.get(pid)
        last = team_recent[:n]
        if rows is None or not last:
            return 0.0
        avail = set(rows[(rows.team_id == team_id) & rows.available].game_id)
        return sum(g in avail for g in last) / len(last)

    def return_factor(self, pid: str, team_id: str, team_recent: list[str]) -> tuple[float, str]:
        """Minutes multiplier for a player in his first three games back from 2+ missed games, plus a note.
        team_recent is the team's games before tonight, most recent first."""
        rows = self.by_player.get(pid)
        if not config.USE_RETURN_CAPS or rows is None or not team_recent:
            return 1.0, ""
        mine = rows[rows.team_id == team_id]
        played = set(mine[mine["min"] > 0].game_id)
        avail = set(mine[mine.available].game_id)
        i = back = 0
        while i < len(team_recent) and team_recent[i] in played:
            back += 1
            i += 1
        missed = 0
        while i < len(team_recent) and team_recent[i] not in avail:
            missed += 1
            i += 1
        if i >= len(team_recent):          # gap runs past the lookback: long absence, or new to the team
            older = mine[~mine.game_id.isin(team_recent) & (mine["min"] > 0)]
            if older.empty:
                return 1.0, ""
        if back >= 3 or missed < 2:
            return 1.0, ""
        key = max(k for k in config.RETURN_MINUTES if k <= missed)
        f = config.RETURN_MINUTES[key][back]
        nth = ("1st", "2nd", "3rd")[back]
        more = "+" if i >= len(team_recent) else ""
        return f, f"{nth} game back after {missed}{more} missed (usual minutes x{f:.2f})"

    def rotation(self, team_id: str, before_utc: str) -> list[str]:
        """Players who suited up for the team recently (fallback when no live roster)."""
        recent = self.recent_team_games(team_id, before_utc, config.ROTATION_LOOKBACK_GAMES)
        b = self.box[self.box.game_id.isin(recent) & (self.box.team_id == team_id)]
        return b.player_id.unique().tolist()


def _waterfill(m: dict, amount: float, weights: dict, cap: float) -> float:
    remaining = amount
    for _ in range(25):
        active = [p for p in m if weights.get(p, 0) > 0 and m[p] < cap - 1e-9]
        if remaining <= 1e-6 or not active:
            break
        W = sum(weights[p] for p in active)
        given = 0.0
        for p in active:
            g = min(remaining * weights[p] / W, cap - m[p])
            m[p] += g
            given += g
        remaining -= given
    return remaining


def project(baselines: dict, available: set, positions: dict, total: float = 240.0,
            cap: float | None = None, lost: dict | None = None) -> dict:
    """Projected minutes for available players.

    Each missing player's minutes go mostly to teammates at a similar position who still have
    room under the cap. The rotation is then scaled to exactly 240 minutes.
    """
    cap = cap or config.MINUTES_CAP
    m = {p: min(b, cap) for p, b in baselines.items() if p in available}
    if not m:
        return {}
    for q, base in baselines.items():
        if q in available:
            continue
        gone = base if lost is None else lost.get(q, base)   # minutes his absence frees up tonight
        if gone <= 0:
            continue
        wts = {p: pos_sim(positions.get(p), positions.get(q)) * (m[p] + config.MINUTES_REDIST_ADD) * max(0.0, cap - m[p]) / cap
               for p in m}
        _waterfill(m, gone, wts, cap)
    s = sum(m.values())
    if s > total:
        m = {p: v * total / s for p, v in m.items()}
    elif s < total:
        left = _waterfill(m, total - s, {p: v + 1.0 for p, v in m.items()}, cap)
        if left > 1e-6:   # tiny rotation: lift the cap rather than lose minutes
            _waterfill(m, left, {p: 1.0 for p in m}, 48.0)
    return m


def situational(mins: dict, exp_margin: float = 0.0, b2b: bool = False) -> dict:
    """Heavy-minute players play less in expected blowouts and on the second night of a back-to-back;
    the bench picks up the difference (team total unchanged). Measured on 2025-26 minutes."""
    if not config.USE_SITUATIONAL_MINUTES or not mins:
        return mins
    k = (config.MINUTES_BLOWOUT_K * max(0.0, abs(exp_margin) - config.MINUTES_BLOWOUT_START) / 10
         + config.MINUTES_B2B_K * (1.0 if b2b else 0.0))
    if k <= 0:
        return mins
    lo, wid = config.MINUTES_TIER
    out = {p: m * (1 - k * min(1.0, max(-1.0, (m - lo) / wid))) for p, m in mins.items()}
    t, s = sum(out.values()), sum(mins.values())
    return {p: v * s / t for p, v in out.items()} if t > 0 else mins
