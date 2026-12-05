# src/ivan/sports/nfl/draft/contests.py
"""
The DraftKings side of a draft's contest for NFL (typed by hand and the saved contests are ivan.core.drafts.contests):

    listed(session, key)            the Battle Royale contests on file for the slate (name or game type holds
                                    battle_royale.contest_match; the slate's draft group, or a start within NEAR of its lock)
    fetch(session, key)             the DraftKings lobby -> those contests stored, each with its payout table
                                    (ivan.sports.nfl.contests.add_contests: the contest detail by id)
    contest(session, contest_id)    one contest by id as ivan.core.draft.Contest, fetched when it is not on file
"""
from __future__ import annotations

from datetime import timedelta, timezone
from typing import Callable, List, Optional, Tuple

from sqlalchemy.orm import Session

from ivan.core import draft as D
from ivan.core.drafts.contests import is_format
from ivan.sports.nfl.models import ContestPayout, HistoricalContest

Log = Callable[[str], None]
NEAR = timedelta(hours=14)            # a contest belongs to the slate when it starts within this of the slate's lock


def _lock_utc(session):
    from ivan.sports.nfl.working import working
    lock = working(session)[1]                                        # local, naive
    return lock.astimezone(timezone.utc).replace(tzinfo=None) if lock else None


def listed(session: Session, key, match: str) -> List[dict]:
    """Rows: contest_id, name, fee, entries, draft_group, paid (whether the payout table is on file); biggest first."""
    lock = _lock_utc(session)
    have = {int(c) for (c,) in session.query(ContestPayout.contest_id).distinct().all() if c is not None}
    out = []
    for hc in session.query(HistoricalContest).filter(HistoricalContest.name.isnot(None)).all():
        if not is_format(hc.name, hc.contest_type, match):
            continue
        near = lock is not None and hc.date is not None and abs(hc.date - lock) <= NEAR
        if str(hc.draft_group_id or "") != str(key) and not near:
            continue
        out.append(dict(contest_id=int(hc.contest_id), name=str(hc.name or ""), fee=float(hc.entry_fee or 0.0), entries=int(hc.total_entries or 0),
                        draft_group=int(hc.draft_group_id or 0), paid=int(hc.contest_id) in have))
    return sorted(out, key=lambda r: (-r["entries"], r["fee"], r["contest_id"]))


def fetch(session: Session, key, match: str, log: Log = print) -> int:
    """The lobby's Battle Royale contests into the contest tables. Returns how many are on file for the slate after it."""
    from ivan.sports.common.draftkings import fetch_all_contests
    from ivan.sports.nfl.contests import add_contests
    lobby = fetch_all_contests("NFL", raw_sport="nfl")
    mine = [int(c["id"]) for c in lobby if c.get("id") and is_format(c.get("n"), c.get("gameType"), match)]
    got = add_contests(session, mine, log=log) if mine else {"added": []}
    n = len(listed(session, key, match))
    log(f"battle royale contests: {len(mine)} of the lobby's {len(lobby)} match '{match}', {len(got['added'])} new, {n} on file for slate {key}")
    return n


def tiers_of(session: Session, contest_id: int) -> Tuple[Tuple[int, int, float], ...]:
    rows = session.query(ContestPayout).filter(ContestPayout.contest_id == int(contest_id)).all()
    seen = {}
    for r in rows:                                                    # a table stored twice reads once
        if r.min_position and r.max_position and float(r.payout_amount or 0.0) > 0:
            seen[(int(r.min_position), int(r.max_position))] = float(r.payout_amount)
    return tuple(sorted((lo, hi, v) for (lo, hi), v in seen.items()))


def contest(session: Session, contest_id: int, log: Log = print) -> D.Contest:
    """The contest by id, fetched from DraftKings' contest detail when it is not on file. Raises ValueError with what is
    missing (the Draft view shows it and offers the by-hand fields)."""
    from ivan.sports.nfl.contests import add_contests
    cid = int(contest_id)
    got = add_contests(session, [cid], log=log)
    hc: Optional[HistoricalContest] = session.get(HistoricalContest, cid)
    if hc is None:
        raise ValueError(f"DraftKings has nothing for contest {cid} ({got['failed'].get(cid, 'no detail')}); enter its size, fee and payouts by hand")
    tiers = tiers_of(session, cid)
    if not tiers:
        raise ValueError(f"contest {cid} ({hc.name}) has no cash payout table on file; enter the payouts by hand")
    if not int(hc.total_entries or 0):
        raise ValueError(f"contest {cid} ({hc.name}) has no size on file; enter it by hand")
    return D.Contest(contest_id=cid, name=str(hc.name or f"contest {cid}"), entries=int(hc.total_entries), fee=float(hc.entry_fee or 0.0), tiers=tiers)
