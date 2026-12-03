# src/ivan/sports/nba/draft/records.py
"""
One file per draft: data/nba/slates/<draft group>/drafts/<n>.json, written on every pick, so a restarted desk resumes the
draft where it was and the drafts stay on file (they are what the pick model can later be checked against).

    id            1, 2, 3, ... per slate
    draft_group, created_at, updated_at
    seat          my seat, 1-based (the first pick of the draft is seat 1's)
    contest       the tournament it is in (draft.contests.to_dict: contest_id, name, entries, fee, tiers, lobby: the teams
                  in the draft; absent or 0 in a record written before it was kept: config battle_royale.lobby_size)
    picks         in draft order: {k (0-based pick), seat (1-based), player (the pool's key), name (as shown), at}
    boards        {k: the board's top rows when I was on the clock at pick k}: what the board said, for looking back
    projected_at  the projection store's stamp the last board was built on
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ivan.sports.nba import slates as S


def drafts_dir(dg: int) -> Path:
    return S.paths(int(dg)).root / "drafts"


def path(dg: int, draft_id: int) -> Path:
    return drafts_dir(dg) / f"{int(draft_id)}.json"


def ids(dg: int) -> List[int]:
    d = drafts_dir(dg)
    return sorted(int(p.stem) for p in d.glob("*.json") if p.stem.isdigit()) if d.is_dir() else []


def load(dg: int, draft_id: int) -> Optional[dict]:
    try:
        return json.loads(path(dg, draft_id).read_text())
    except (OSError, ValueError):
        return None


def all_of(dg: int) -> List[dict]:
    return [r for r in (load(dg, i) for i in ids(dg)) if r is not None]


def save(dg: int, rec: dict) -> dict:
    """Write the record atomically; updated_at moves."""
    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
    p = path(dg, rec["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, p)
    return rec


def create(dg: int, seat: int, contest: dict, lobby_size: int) -> dict:
    if not 1 <= int(seat) <= int(lobby_size):
        raise ValueError(f"seat {seat}: a lobby of {lobby_size} has seats 1 to {lobby_size}")
    have = ids(dg)
    rec = dict(id=(max(have) + 1) if have else 1, draft_group=int(dg), created_at=datetime.now().isoformat(timespec="seconds"),
               seat=int(seat), contest=dict(contest), picks=[], boards={}, projected_at=None)
    return save(dg, rec)


def delete(dg: int, draft_id: int) -> bool:
    """Remove a draft's record (one started by mistake). Returns whether it was there."""
    p = path(dg, draft_id)
    if p.exists():
        p.unlink()
        return True
    return False
