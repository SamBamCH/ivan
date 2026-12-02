# src/ivan/sports/nba/draft/night.py
"""
Every game of the night for the draft: the draft room lists all of the evening's games, a classic slate only its own, so the
pool (draft.pool.load_pool) is every held slate of the day and this loads the ones that are missing.

    missing(dg, lobby)     the DraftKings lobby's classic slates of the slate's day that this machine does not hold
    load_night(dg)         each of them loaded into its own directory the way the desk loads a slate (ingest.run_ingest: the
                           pool, Rotowire's starters, the projection and the public projection). Free by default (no props:
                           those players are projected from history until their slate is refreshed with odds); odds=True
                           fetches the props too (odds-API credits, as the desk's refresh does).

A slate loaded here is an ordinary held slate: it has its own page, and working its teams there moves the draft board.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from ivan.sports.nba import slates as S

Log = Callable[[str], None]


def missing(dg: int, lobby: Optional[List[dict]] = None) -> List[dict]:
    """The lobby's classic slates locking on the slate's day that are not held: [{id, lock, games, title}], by lock. `lobby`:
    data_fetch.slate.classic_slates() rows (fetched when not given)."""
    day = S.read_meta(int(dg)).get("day")
    if not day:
        return []
    if lobby is None:
        from ivan.sports.nba.data_fetch.slate import classic_slates
        lobby = classic_slates()
    out = []
    for s in lobby:
        lock = s.get("lock")
        if lock is None or lock.date().isoformat() != str(day)[:10] or S.holds(int(s["id"])):
            continue
        out.append(dict(id=int(s["id"]), lock=lock, games=s.get("games"), title=s.get("title") or ""))
    return sorted(out, key=lambda r: r["lock"])


def load_night(dg: int, log: Log = print, odds: bool = False, n_worlds: Optional[int] = None) -> dict:
    """Load every slate `missing` lists. Returns {loaded: [dg], failed: [dg], slates: the night's held slates after it}."""
    from ivan.database.session import init_db
    from ivan.sports.nba.draft.pool import night_slates
    from ivan.sports.nba.ingest import ensure_schema, run_ingest
    ensure_schema(init_db("nba"))
    todo = missing(dg)
    loaded, failed = [], []
    if not todo:
        log(f"every classic slate the lobby lists for slate {dg}'s day is held")
    for s in todo:
        other = int(s["id"])
        sess = S.session(other)
        try:
            with S.using(other):
                out = run_ingest(sess, other, update_odds=bool(odds), starters=True, n_worlds=n_worlds, log=log, by="script", field=False)
            if s.get("title"):
                S.write_meta(other, title=s["title"])
            pr = out.get("projected")
            log(f"{other} ({s['lock']:%H:%M}, {s.get('games') or '?'} games): loaded, {getattr(pr, 'players', '?')} projected" + ("" if odds else " (no props: history only)"))
            loaded.append(other)
        except Exception as e:   # noqa: BLE001 - the next slate still loads
            failed.append(other); log(f"{other}: load failed: {type(e).__name__}: {e}")
        finally:
            sess.close()
    return dict(loaded=loaded, failed=failed, slates=night_slates(int(dg)))
