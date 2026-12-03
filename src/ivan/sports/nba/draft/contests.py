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
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from sqlalchemy.orm import Session

from ivan.core import draft as D
from ivan.sports.nba import slates as S
from ivan.sports.nba.models import ContestPayout, HistoricalContest

Log = Callable[[str], None]
EVENING = timedelta(hours=14)          # a contest belongs to the slate's evening when it starts within this of the slate's lock


def is_battle_royale(name: Optional[str], contest_type: Optional[str], match: str) -> bool:
    m = str(match or "").strip().lower()
    return bool(m) and (m in str(name or "").lower() or m in str(contest_type or "").lower())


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


TIER = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+))?\s*[:=]\s*\$?\s*([\d,]*\.?\d+)\s*$")


def parse_tiers(text: str) -> Tuple[Tuple[int, int, float], ...]:
    """'1:2500, 2:1000, 3-5:300' (commas, semicolons or lines between tiers) -> ((1, 1, 2500.0), (2, 2, 1000.0), (3, 5, 300.0))."""
    out = []
    for part in re.split(r"[;\n]|,(?=\s*\d+\s*(?:-\s*\d+\s*)?[:=])", str(text or "")):
        if not part.strip():
            continue
        m = TIER.match(part)
        if not m:
            raise ValueError(f"payout tier not understood: '{part.strip()}' (write 1:2500, 2:1000, 3-5:300)")
        lo = int(m.group(1)); hi = int(m.group(2) or lo)
        if hi < lo:
            raise ValueError(f"payout tier '{part.strip()}' ends before it starts")
        out.append((lo, hi, float(m.group(3).replace(",", ""))))
    out.sort()
    for a, b in zip(out, out[1:]):
        if b[0] <= a[1]:
            raise ValueError(f"payout tiers overlap at rank {b[0]}")
    return tuple(out)


def with_lobby(c: D.Contest, lobby: Optional[int]) -> D.Contest:
    """The contest with `lobby` teams in each of its drafts (None or 0: as it is). 2 to 12 (draft.pool.check_lobby)."""
    from ivan.sports.nba.draft.pool import check_lobby
    return c if not lobby else replace(c, lobby=check_lobby(lobby))


def by_hand(entries: int, fee: float, payouts: str, name: str = "", contest_id: int = 0) -> D.Contest:
    tiers = parse_tiers(payouts)
    if int(entries) < 2 or not tiers:
        raise ValueError("a contest typed by hand needs its size (entries) and at least one payout tier")
    if tiers[-1][1] > int(entries):
        raise ValueError(f"the payouts reach rank {tiers[-1][1]:,} but the contest holds {int(entries):,}")
    return D.Contest(contest_id=int(contest_id or 0), name=str(name or "by hand"), entries=int(entries), fee=float(fee), tiers=tiers)


# ----------------------------------------------------------------------------- the contests kept from night to night
def saved_path() -> Path:
    return Path(S.SLATES_DIR).parent / "draft_contests.json"


def shape_key(c: D.Contest) -> str:
    """A saved contest's handle: its name, size, fee, payouts and teams a draft (the DraftKings id changes every night, the
    shape does not). A contest of the config's lobby size hashes without it: the key it had before a contest carried one."""
    from ivan.sports.nba.draft.pool import lobby_of, settings
    shape = [c.name.strip().lower(), int(c.entries), round(float(c.fee), 2), [list(t) for t in c.tiers]]
    if lobby_of(c) != int(settings()["lobby_size"]):
        shape.append(lobby_of(c))
    return hashlib.sha1(json.dumps(shape).encode()).hexdigest()[:10]


def _seed() -> dict:
    """The contests of the drafts already on file, the first time the list is read."""
    from ivan.sports.nba.draft import records as R
    out: dict = {}
    for dg in S.held():
        for rec in R.all_of(int(dg)):
            try:
                c = from_dict(rec["contest"])
            except (KeyError, TypeError, ValueError):
                continue
            out.setdefault(shape_key(c), dict(to_dict(c), saved_at=str(rec.get("created_at") or "")))
    return out


def _read() -> dict:
    p = saved_path()
    try:
        return dict(json.loads(p.read_text()))
    except (OSError, ValueError):
        return _seed() if not p.exists() else {}


def _write(rows: dict) -> None:
    p = saved_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    os.replace(tmp, p)


def saved() -> List[dict]:
    """The kept contests, the last used first: {key, contest_id, name, entries, fee, tiers, lobby (teams a draft), first (the
    top prize), paid (places), saved_at}."""
    from ivan.sports.nba.draft.pool import lobby_of
    out = []
    for k, d in _read().items():
        tiers = d.get("tiers") or []
        out.append(dict(d, key=k, lobby=lobby_of(d), first=float(tiers[0][2]) if tiers else 0.0, paid=max((int(t[1]) for t in tiers), default=0)))
    return sorted(out, key=lambda r: str(r.get("saved_at") or ""), reverse=True)


def save(c: D.Contest) -> str:
    """Keep the contest (or move it to the top when its shape is already kept). Returns its key."""
    rows = _read()
    k = shape_key(c)
    rows[k] = dict(to_dict(c), saved_at=datetime.now().isoformat(timespec="seconds"))
    _write(rows)
    return k


def forget(k: str) -> bool:
    rows = _read()
    had = rows.pop(str(k), None) is not None
    _write(rows)                                                      # written even when nothing went: the seed is then on file
    return had


def from_saved(k: str, contest_id: int = 0) -> D.Contest:
    """A kept contest by its key, or by a piece of its name when one contest holds it. contest_id: tonight's DraftKings id for
    it (the kept one is last time's)."""
    rows = saved()
    hit = [r for r in rows if r["key"] == str(k)] or [r for r in rows if str(k).strip().lower() in str(r["name"]).lower()]
    if len(hit) != 1:
        raise ValueError(f"'{k}' is {'no' if not hit else len(hit)} saved contest{'' if len(hit) == 1 else 's'} (saved: {', '.join(r['name'] for r in rows) or 'none'})")
    c = from_dict(hit[0])
    return replace(c, contest_id=int(contest_id or 0))


def to_dict(c: D.Contest) -> dict:
    return dict(contest_id=int(c.contest_id), name=c.name, entries=int(c.entries), fee=float(c.fee), tiers=[list(t) for t in c.tiers], lobby=int(c.lobby or 0))


def from_dict(d: dict) -> D.Contest:
    return D.Contest(contest_id=int(d.get("contest_id") or 0), name=str(d.get("name") or ""), entries=int(d["entries"]), fee=float(d.get("fee") or 0.0),
                     tiers=tuple((int(a), int(b), float(v)) for a, b, v in d.get("tiers") or []), lobby=int(d.get("lobby") or 0))


def key(c: D.Contest) -> tuple:
    """What a field depends on of the contest: its size and payouts (two contests of one shape share a field)."""
    return (int(c.entries), tuple(c.tiers))
