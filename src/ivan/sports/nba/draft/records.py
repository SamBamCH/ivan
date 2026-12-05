# src/ivan/sports/nba/draft/records.py
"""
One file per draft: data/nba/slates/<draft group>/drafts/<n>.json (ivan.core.drafts.records, bound to the slate's
directory), written on every pick, so a restarted desk resumes the draft where it was and the drafts stay on file (they
are what the pick model can later be checked against).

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

from pathlib import Path
from typing import List, Optional

from ivan.core.drafts import records as _R
from ivan.sports.nba import slates as S


def drafts_dir(dg: int) -> Path:
    return S.paths(int(dg)).root / "drafts"


def path(dg: int, draft_id: int) -> Path:
    return _R.path(drafts_dir(dg), draft_id)


def ids(dg: int) -> List[int]:
    return _R.ids(drafts_dir(dg))


def load(dg: int, draft_id: int) -> Optional[dict]:
    return _R.load(drafts_dir(dg), draft_id)


def all_of(dg: int) -> List[dict]:
    return _R.all_of(drafts_dir(dg))


def save(dg: int, rec: dict) -> dict:
    """Write the record atomically; updated_at moves."""
    return _R.save(drafts_dir(dg), rec)


def create(dg: int, seat: int, contest: dict, lobby_size: int) -> dict:
    return _R.create(drafts_dir(dg), seat, contest, lobby_size, draft_group=int(dg))


def delete(dg: int, draft_id: int) -> bool:
    """Remove a draft's record (one started by mistake). Returns whether it was there."""
    return _R.delete(drafts_dir(dg), draft_id)
