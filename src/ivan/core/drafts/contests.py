# src/ivan/core/drafts/contests.py
"""
The tournament a draft is in, as far as no sport is needed: every draft is tied to one DraftKings contest, and the field
it is valued against is read at that contest's real size and payout table (ivan.core.draft.build_field).

    by_hand(entries, fee, text)     a contest typed by hand: "1:2500, 2:1000, 3-5:300"
    with_lobby(room, c, n)          the contest with n teams in each of its drafts (Contest.lobby; DraftKings gives the size
                                    of a draft nowhere, so it is typed: 0 = the config's lobby_size)
    saved(room) / save(room, c) / forget(room, k) / from_saved(room, k)
                                    the contests kept from slate to slate (Room.saved_path): every contest a draft is started
                                    in is saved by its shape (name, size, fee, payouts, teams a draft), so one typed by hand
                                    once is picked from a list afterwards. On a consumer (the server) the laptop's saved
                                    contests arrive with every pull (ivan.core.feed, Room.published_path) and are listed
                                    under its own; the laptop never reads the server's
    to_dict / from_dict             a draft's record keeps the contest it was started with, so the board never waits on
                                    DraftKings mid-draft
    is_format(name, type, match)    whether a lobby contest is the format's (its name or game type holds the config's match)

A contest fetched by its DraftKings id is the sport's (Room.contest: its own contest tables).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime
from typing import List, Optional, Tuple

from ivan.core import draft as D
from ivan.core.drafts import records as R


def is_format(name: Optional[str], contest_type: Optional[str], match: str) -> bool:
    m = str(match or "").strip().lower()
    return bool(m) and (m in str(name or "").lower() or m in str(contest_type or "").lower())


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


def with_lobby(room, c: D.Contest, lobby: Optional[int]) -> D.Contest:
    """The contest with `lobby` teams in each of its drafts (None or 0: as it is). 2 to 12 (Room.check_lobby)."""
    return c if not lobby else replace(c, lobby=room.check_lobby(lobby))


def by_hand(entries: int, fee: float, payouts: str, name: str = "", contest_id: int = 0) -> D.Contest:
    tiers = parse_tiers(payouts)
    if int(entries) < 2 or not tiers:
        raise ValueError("a contest typed by hand needs its size (entries) and at least one payout tier")
    if tiers[-1][1] > int(entries):
        raise ValueError(f"the payouts reach rank {tiers[-1][1]:,} but the contest holds {int(entries):,}")
    return D.Contest(contest_id=int(contest_id or 0), name=str(name or "by hand"), entries=int(entries), fee=float(fee), tiers=tiers)


def to_dict(c: D.Contest) -> dict:
    return dict(contest_id=int(c.contest_id), name=c.name, entries=int(c.entries), fee=float(c.fee), tiers=[list(t) for t in c.tiers], lobby=int(c.lobby or 0))


def from_dict(d: dict) -> D.Contest:
    return D.Contest(contest_id=int(d.get("contest_id") or 0), name=str(d.get("name") or ""), entries=int(d["entries"]), fee=float(d.get("fee") or 0.0),
                     tiers=tuple((int(a), int(b), float(v)) for a, b, v in d.get("tiers") or []), lobby=int(d.get("lobby") or 0))


def key(c: D.Contest) -> tuple:
    """What a field depends on of the contest: its size and payouts (two contests of one shape share a field)."""
    return (int(c.entries), tuple(c.tiers))


# ----------------------------------------------------------------------------- the contests kept from slate to slate
def shape_key(room, c: D.Contest) -> str:
    """A saved contest's handle: its name, size, fee, payouts and teams a draft (the DraftKings id changes every slate, the
    shape does not). A contest of the config's lobby size hashes without it: the key it had before a contest carried one."""
    shape = [c.name.strip().lower(), int(c.entries), round(float(c.fee), 2), [list(t) for t in c.tiers]]
    if room.lobby_of(c) != int(room.settings()["lobby_size"]):
        shape.append(room.lobby_of(c))
    return hashlib.sha1(json.dumps(shape).encode()).hexdigest()[:10]


def _seed(room) -> dict:
    """The contests of the drafts already on file, the first time the list is read."""
    out: dict = {}
    for slate in room.slates():
        for rec in R.all_of(room.drafts_dir(slate)):
            try:
                c = from_dict(rec["contest"])
            except (KeyError, TypeError, ValueError):
                continue
            out.setdefault(shape_key(room, c), dict(to_dict(c), saved_at=str(rec.get("created_at") or "")))
    return out


def _own(room) -> dict:
    """This machine's own file: the contests saved here, and None for a laptop's contest forgotten here."""
    p = room.saved_path()
    try:
        return dict(json.loads(p.read_text()))
    except (OSError, ValueError):
        return _seed(room) if not p.exists() else {}


def _published(room) -> dict:
    """The laptop's saved contests as the last pull left them (Room.published_path; only a consumer has the file)."""
    try:
        return {k: dict(d, laptop=True) for k, d in json.loads(room.published_path().read_text()).items() if d}
    except (OSError, ValueError):
        return {}


def _read(room) -> dict:
    """The laptop's contests under this machine's own; one forgotten here (None in the own file) stays gone."""
    return {k: d for k, d in {**_published(room), **_own(room)}.items() if d}


def saved(room) -> List[dict]:
    """The kept contests, the last used first: {key, contest_id, name, entries, fee, tiers, lobby (teams a draft), first (the
    top prize), paid (places), saved_at}."""
    out = []
    for k, d in _read(room).items():
        tiers = d.get("tiers") or []
        out.append(dict(d, key=k, lobby=room.lobby_of(d), first=float(tiers[0][2]) if tiers else 0.0, paid=max((int(t[1]) for t in tiers), default=0)))
    return sorted(out, key=lambda r: str(r.get("saved_at") or ""), reverse=True)


def save(room, c: D.Contest) -> str:
    """Keep the contest (or move it to the top when its shape is already kept). Returns its key."""
    rows = _own(room)
    k = shape_key(room, c)
    rows[k] = dict(to_dict(c), saved_at=datetime.now().isoformat(timespec="seconds"))
    R.write_json(room.saved_path(), rows)
    return k


def forget(room, k: str) -> bool:
    rows = _own(room)
    had = rows.pop(str(k), None) is not None
    if str(k) in _published(room):                                    # the laptop's: marked, or the next pull brings it back
        rows[str(k)] = None; had = True
    R.write_json(room.saved_path(), rows)                             # written even when nothing went: the seed is then on file
    return had


def from_saved(room, k: str, contest_id: int = 0) -> D.Contest:
    """A kept contest by its key, or by a piece of its name when one contest holds it. contest_id: this slate's DraftKings id
    for it (the kept one is last time's)."""
    rows = saved(room)
    hit = [r for r in rows if r["key"] == str(k)] or [r for r in rows if str(k).strip().lower() in str(r["name"]).lower()]
    if len(hit) != 1:
        raise ValueError(f"'{k}' is {'no' if not hit else len(hit)} saved contest{'' if len(hit) == 1 else 's'} (saved: {', '.join(r['name'] for r in rows) or 'none'})")
    c = from_dict(hit[0])
    return replace(c, contest_id=int(contest_id or 0))
