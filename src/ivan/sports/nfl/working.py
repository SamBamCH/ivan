# src/ivan/sports/nfl/working.py
"""
The working slate: the one in the database's working tables (nfl_player, lineup, ...), put there by the ingest.

    working(session) -> (slate key, first lock, mode, players)

nfl_player carries no draft group, so the key is the one the ingest capture archived at the pool's first game time
(ivan.core.archive: DraftKings' draft group as text), else "lock-<YYYYmmdd-HHMM>". (None, None, "", 0): nothing ingested.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional, Tuple

from sqlalchemy import text


def working(session) -> Tuple[Optional[str], Optional[datetime], str, int]:
    from ivan.core import archive
    n, lock, cpt = session.execute(text("SELECT count(*), min(gametime), sum(CASE WHEN roster_slot_id = 511 OR slot_label = 'CPT' THEN 1 ELSE 0 END) FROM nfl_player")).one()
    if not n:
        return None, None, "", 0
    lock = datetime.fromisoformat(lock) if isinstance(lock, str) else lock
    caps = [c for c in archive.captures(session, "nfl", since=lock - timedelta(minutes=1), until=lock + timedelta(minutes=1)) if c.source == "ingest"] if lock else []
    key = max(caps, key=lambda c: c.captured_at).slate_key if caps else (f"lock-{lock:%Y%m%d-%H%M}" if lock else "working")
    mode = (caps[-1].mode if caps else ("showdown" if cpt else "classic"))
    return str(key), lock, mode, int(n)
