# src/ivan/sports/nba/draft/contests.py
"""
The tournament a draft is in: every draft is tied to one DraftKings contest, and the field it is valued against is read at
that contest's real size and payout table (ivan.core.draft.build_field).

    listed(session, dg)             the Battle Royale contests on file for the slate's evening (name or game type holds
                                    battle_royale.contest_match), biggest first: what the Draft view's picker lists
    fetch(session, dg)              the DraftKings lobby -> those contests stored (the lobby's other contests are left out)
    contest(session, contest_id)    one contest by id as ivan.core.draft.Contest: its row (data_fetch.contests.ensure_contest:
                                    the table, the lobby, the contest detail) and its payout table (fetch_payouts)
    by_hand(entries, fee, text)     the same typed by hand when DraftKings' endpoints do not give it: "1:2500, 2:1000, 3-5:300"
    with_lobby(c, n)                the contest with n teams in each of its drafts (Contest.lobby; DraftKings gives the
                                    size of a draft nowhere, so it is typed: 0 = config battle_royale.lobby_size)
    saved() / save(c) / forget(k)   the contests kept for the next night (data/nba/draft_contests.json): every contest a draft
                                    is started in is saved by its shape (name, size, fee, payouts, teams a draft), so one typed by hand once
                                    is picked from a list afterwards. from_saved(k) gives it back as a Contest

A draft's record keeps the contest it was started with (to_dict / from_dict), so the board never waits on DraftKings mid-draft.
What needs no sport (by hand, the saved contests, the dicts) is ivan.core.drafts.contests, bound here to the NBA Room.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from sqlalchemy.orm import Session

from ivan.core import draft as D
from ivan.core.drafts import contests as _C
from ivan.core.drafts.contests import by_hand, from_dict, key, parse_tiers, to_dict     # noqa: F401
from ivan.sports.nba import slates as S
from ivan.sports.nba.models import ContestPayout, HistoricalContest

Log = Callable[[str], None]
EVENING = timedelta(hours=14)          # a contest belongs to the slate's evening when it starts within this of the slate's lock


is_battle_royale = _C.is_format


def _lock_utc(dg: int) -> Optional[datetime]:
    lock = S.meta_time(S.read_meta(dg), "lock")                       # local, naive
    return lock.astimezone(timezone.utc).replace(tzinfo=None) if lock else None


def listed(session: Session, dg: int, match: Optional[str] = None) -> List[dict]:
    """The stored contests that are Battle Royale and belong to the slate (its draft group, or a start within EVENING of its
    lock: DraftKings may give the format a draft group of its own). Rows: contest_id, name, fee, entries, draft_group, paid
    (whether the payout table is on file)."""
    from ivan.sports.nba.draft.pool import settings
    match = match if match is not None else settings()["contest_match"]
    lock = _lock_utc(dg)
    have = {int(c) for (c,) in session.query(ContestPayout.contest_id).distinct().all() if c is not None}
    out = []
    for hc in session.query(HistoricalContest).all():
        if not is_battle_royale(hc.name, hc.contest_type, match):
            continue
        same_evening = lock is not None and hc.date is not None and abs(hc.date - lock) <= EVENING
        if int(hc.draft_group_id or 0) != int(dg) and not same_evening:
            continue
        out.append(dict(contest_id=int(hc.contest_id), name=str(hc.name or ""), fee=float(hc.entry_fee or 0.0), entries=int(hc.total_entries or 0),
                        draft_group=int(hc.draft_group_id or 0), paid=int(hc.contest_id) in have))
    return sorted(out, key=lambda r: (-r["entries"], r["fee"], r["contest_id"]))


def fetch(session: Session, dg: int, log: Log = print, match: Optional[str] = None) -> int:
    """The lobby's Battle Royale contests into the slate's contest table. Returns how many are on file for the slate after it."""
    from ivan.sports.common.draftkings import fetch_all_contests
    from ivan.sports.nba.data_fetch.contests import upsert_contests
    from ivan.sports.nba.draft.pool import settings
    match = match if match is not None else settings()["contest_match"]
    lobby = fetch_all_contests("NBA", raw_sport="nba")
    mine = [c for c in lobby if is_battle_royale(c.get("n"), c.get("gameType"), match)]
    added = upsert_contests(session, mine)
    n = len(listed(session, dg, match))
    log(f"battle royale contests: {len(mine)} of the lobby's {len(lobby)} match '{match}', {added} new, {n} on file for slate {dg}")
    return n


def tiers_of(session: Session, contest_id: int) -> Tuple[Tuple[int, int, float], ...]:
    rows = session.query(ContestPayout).filter(ContestPayout.contest_id == int(contest_id)).all()
    seen = {}
    for r in rows:                                                    # a table stored twice reads once
        if r.min_position and r.max_position and float(r.payout_amount or 0.0) > 0:
            seen[(int(r.min_position), int(r.max_position))] = float(r.payout_amount)
    return tuple(sorted((lo, hi, v) for (lo, hi), v in seen.items()))


def contest(session: Session, contest_id: int, log: Log = print) -> D.Contest:
    """The contest by id, fetched when it is not on file. Raises ValueError with what is missing (the Draft view shows it
    and offers the by-hand fields)."""
    from ivan.sports.nba.data_fetch.contests import ensure_contest, fetch_payouts
    cid = int(contest_id)
    hc = ensure_contest(session, cid, log=log)
    if hc is None:
        raise ValueError(f"DraftKings has nothing for contest {cid}; enter its size, fee and payouts by hand")
    tiers = tiers_of(session, cid)
    if not tiers:
        fetch_payouts(session, contest_ids=[cid], since_days=None, log=log)
        tiers = tiers_of(session, cid)
    if not tiers:
        raise ValueError(f"contest {cid} ({hc.name}) has no cash payout table on file; enter the payouts by hand")
    if not int(hc.total_entries or 0):
        raise ValueError(f"contest {cid} ({hc.name}) has no size on file; enter it by hand")
    return D.Contest(contest_id=cid, name=str(hc.name or f"contest {cid}"), entries=int(hc.total_entries), fee=float(hc.entry_fee or 0.0), tiers=tiers)


def _room():
    from ivan.sports.nba.draft.room import ROOM
    return ROOM


def with_lobby(c: D.Contest, lobby: Optional[int]) -> D.Contest:
    """The contest with `lobby` teams in each of its drafts (None or 0: as it is). 2 to 12 (draft.pool.check_lobby)."""
    return _C.with_lobby(_room(), c, lobby)


# ----------------------------------------------------------------------------- the contests kept from night to night
def saved_path() -> Path:
    return Path(S.SLATES_DIR).parent / "draft_contests.json"


def shape_key(c: D.Contest) -> str:
    """A saved contest's handle: its name, size, fee, payouts and teams a draft (the DraftKings id changes every night, the
    shape does not). A contest of the config's lobby size hashes without it: the key it had before a contest carried one."""
    return _C.shape_key(_room(), c)


def saved() -> List[dict]:
    """The kept contests, the last used first: {key, contest_id, name, entries, fee, tiers, lobby (teams a draft), first (the
    top prize), paid (places), saved_at}."""
    return _C.saved(_room())


def save(c: D.Contest) -> str:
    """Keep the contest (or move it to the top when its shape is already kept). Returns its key."""
    return _C.save(_room(), c)


def forget(k: str) -> bool:
    return _C.forget(_room(), k)


def from_saved(k: str, contest_id: int = 0) -> D.Contest:
    """A kept contest by its key, or by a piece of its name when one contest holds it. contest_id: tonight's DraftKings id for
    it (the kept one is last time's)."""
    return _C.from_saved(_room(), k, contest_id)
