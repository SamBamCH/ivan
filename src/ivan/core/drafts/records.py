# src/ivan/core/drafts/records.py
"""
One file per draft, <drafts dir>/<n>.json (the sport's Room says where: Room.drafts_dir), written on every pick, so a
restarted desk resumes the draft where it was and the drafts stay on file (they are what the pick model is fitted to).

    id            1, 2, 3, ... per slate
    created_at, updated_at, and what the sport adds at the start (NBA: draft_group; NFL: slate)
    seat          my seat, 1-based (the first pick of the draft is seat 1's)
    contest       the tournament it is in (drafts.contests.to_dict: contest_id, name, entries, fee, tiers, lobby: the teams
                  in the draft; absent or 0 in a record written before it was kept: the config's lobby_size)
    picks         in draft order: {k (0-based pick), seat (1-based), player (the pool's key), name (as shown), at}
    boards        {k: the board's top rows when I was on the clock at pick k}: what the board said, for looking back
    projected_at  the projection's stamp the last board was built on
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional


def path(d: Path, draft_id: int) -> Path:
    return Path(d) / f"{int(draft_id)}.json"


def ids(d: Path) -> List[int]:
    d = Path(d)
    return sorted(int(p.stem) for p in d.glob("*.json") if p.stem.isdigit()) if d.is_dir() else []


def load(d: Path, draft_id: int) -> Optional[dict]:
    try:
        return json.loads(path(d, draft_id).read_text())
    except (OSError, ValueError):
        return None


def all_of(d: Path) -> List[dict]:
    return [r for r in (load(d, i) for i in ids(d)) if r is not None]


def write_json(p: Path, obj) -> None:
    """Atomically: a reader never sees half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, p)


def save(d: Path, rec: dict) -> dict:
    """Write the record atomically; updated_at moves."""
    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(path(d, rec["id"]), rec)
    return rec


def create(d: Path, seat: int, contest: dict, lobby_size: int, **head) -> dict:
    if not 1 <= int(seat) <= int(lobby_size):
        raise ValueError(f"seat {seat}: a lobby of {lobby_size} has seats 1 to {lobby_size}")
    have = ids(d)
    rec = dict(id=(max(have) + 1) if have else 1, **head, created_at=datetime.now().isoformat(timespec="seconds"),
               seat=int(seat), contest=dict(contest), picks=[], boards={}, projected_at=None)
    return save(d, rec)


def delete(d: Path, draft_id: int) -> bool:
    """Remove a draft's record (one started by mistake). Returns whether it was there."""
    p = path(d, draft_id)
    if p.exists():
        p.unlink()
        return True
    return False
