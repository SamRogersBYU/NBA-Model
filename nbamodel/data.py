"""Download finished games from ESPN and keep the local database current."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

from . import config, espn, parse, store


def _daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def scan_schedule(start: date, end: date, log=print) -> list[dict]:
    """Every NBA game between two dates (scoreboard is keyed by US Eastern date)."""
    days = list(_daterange(start, end))
    events = []
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as ex:
        futs = {ex.submit(espn.scoreboard, d): d for d in days}
        for f in as_completed(futs):
            try:
                events += [e for e in parse.parse_scoreboard(f.result()) if parse.is_real_game(e)]
            except Exception as e:  # one bad day shouldn't stop a backfill
                log(f"  scoreboard {futs[f]} failed: {e}")
    return sorted(events, key=lambda e: e["date_utc"])


def _fetch_and_parse(game_id: str):
    js = espn.summary(game_id)
    trimmed = parse.trim_summary(js)
    return trimmed, parse.parse_summary(trimmed)


def ingest(game_ids: list[str], log=print) -> int:
    """Fetch, parse and store games. Returns number stored."""
    if not game_ids:
        return 0
    n, bad = 0, 0
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as ex:
        futs = {ex.submit(_fetch_and_parse, gid): gid for gid in game_ids}
        with store.connect() as con:
            for i, f in enumerate(as_completed(futs), 1):
                gid = futs[f]
                try:
                    raw, parsed = f.result()
                except Exception as e:
                    bad += 1
                    log(f"  game {gid} failed: {e}")
                    continue
                if not parsed["game"]["completed"]:
                    continue
                if config.SAVE_RAW:
                    store.write_raw(parsed["game"]["season"], gid, raw)
                store.save_game(con, parsed)
                n += 1
                if i % 100 == 0:
                    con.commit()
                    log(f"  {i}/{len(game_ids)} games processed")
    if bad:
        log(f"  {bad} games failed (re-run update to retry)")
    return n


def current_season(today: date | None = None) -> int:
    today = today or date.today()
    return today.year + 1 if today.month >= 8 else today.year


def backfill(seasons: list[int], log=print) -> int:
    total = 0
    today = date.today()
    with store.connect() as con:
        fresh = not store.stored_game_ids(con)
    for s in seasons:
        start = datetime.strptime(config.SEASON_START.get(s, f"{s - 1}-10-01"), "%Y-%m-%d").date()
        end = min(datetime.strptime(config.SEASON_END.get(s, f"{s}-06-30"), "%Y-%m-%d").date(), today)
        log(f"Season {s - 1}-{str(s)[2:]}: scanning {start} to {end}")
        events = scan_schedule(start, end, log)
        with store.connect() as con:
            have = store.stored_game_ids(con)
        todo = [e["game_id"] for e in events if e["completed"] and e["game_id"] not in have]
        log(f"  {len(events)} games found, {len(todo)} to download")
        total += ingest(todo, log)
    if fresh:                      # parsed with the current parser: nothing to upgrade
        with store.connect() as con:
            store.set_meta(con, "db_version", config.DB_VERSION)
    update_bio(log)
    return total


def update(log=print, lookback_days: int = 3) -> int:
    """Pull every finished game since the last one stored (re-checks a few days back for stragglers)."""
    today = date.today()
    with store.connect() as con:
        last = con.execute("SELECT MAX(game_date) FROM games").fetchone()[0]
    if last is None:
        log("No games stored yet - run:  python nba.py backfill")
        return 0
    start = min(datetime.strptime(last, "%Y-%m-%d").date(), today) - timedelta(days=lookback_days)
    events = scan_schedule(start, today, log)
    with store.connect() as con:
        have = store.stored_game_ids(con)
    todo = [e["game_id"] for e in events if e["completed"] and e["game_id"] not in have]
    n = ingest(todo, log)
    log(f"Stats update: {n} new games stored")
    update_bio(log)
    return n


def upgrade(log=print) -> None:
    """Re-read every stored game once when the parser gains new fields (config.DB_VERSION)."""
    with store.connect() as con:
        ids = store.stored_game_ids(con)
        v = int(store.get_meta(con, "db_version", "1"))
        if v >= config.DB_VERSION or not ids:
            if not ids:
                store.set_meta(con, "db_version", config.DB_VERSION)
            return
    log(f"Upgrading the database (v{v} -> v{config.DB_VERSION}): re-reading {len(ids)} games ...")
    done = set()
    with store.connect() as con:
        for js in store.iter_raw():
            try:
                parsed = parse.parse_summary(js)
            except Exception:
                continue
            if parsed["game"]["game_id"] in ids:
                store.save_game(con, parsed)
                done.add(parsed["game"]["game_id"])
    todo = sorted(ids - done)
    if todo:                       # no saved copy (e.g. on GitHub): download those games again
        log(f"  {len(done)} re-parsed from saved files, downloading {len(todo)} ...")
        ingest(todo, log)
    with store.connect() as con:
        store.set_meta(con, "db_version", config.DB_VERSION)
    update_bio(log)


def update_bio(log=print, limit: int = 1500) -> int:
    """Birth date and height for every player who has logged minutes (needed for age curves)."""
    with store.connect() as con:
        need = [r[0] for r in con.execute(
            "SELECT DISTINCT player_id FROM box WHERE min > 0 AND player_id NOT IN (SELECT player_id FROM bio)")][:limit]
    if not need:
        return 0
    now = datetime.utcnow().isoformat(timespec="seconds")

    def one(pid):
        try:
            js = espn.athlete(pid)
        except Exception:
            return None
        dob = (js.get("dateOfBirth") or "")[:10] or None
        h = js.get("height")
        return (pid, dob, float(h) if h else None, now)

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as ex:
        rows = [r for r in ex.map(one, need) if r]
    with store.connect() as con:
        con.executemany("INSERT OR REPLACE INTO bio VALUES (?,?,?,?)", rows)
    log(f"  player bios: {len(rows)} of {len(need)} fetched")
    return len(rows)


def reparse_all(log=print) -> int:
    """Rebuild every table from the cached raw files (after changing the parser)."""
    n = 0
    with store.connect() as con:
        for js in store.iter_raw():
            store.save_game(con, parse.parse_summary(js))
            n += 1
    log(f"Re-parsed {n} games")
    return n
