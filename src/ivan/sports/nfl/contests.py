# src/ivan/sports/nfl/contests.py
"""
Contests the lobby listing no longer carries (it drops a contest once it fills or locks): DraftKings' contest-detail
endpoint still answers for them by id, with the fee, the field, the draft group and the payout table.

    contest_from_detail   one detail payload -> a HistoricalContest row
    payout_rows           one detail payload -> its payout tiers
    game_type_of          the game type the detail leaves out, from the draft group's other contests or the name
    add_contests          every id without a row gets one, every id without a payout table gets one
    entry_contest_ids     the contest ids of a DraftKings entries export

scripts/nfl/add_contests.py is the terminal; the desk's "Contests + payouts" step runs it on the uploaded entries file.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Callable, Iterable, List, Optional

import requests
from sqlalchemy.orm import Session

from ivan.core import raw
from ivan.sports.common.draftkings import DK_CONTESTDETAIL_URL
from ivan.sports.nfl.models import ContestPayout, HistoricalContest

Log = Callable[[str], None]


def _when(value) -> Optional[datetime]:
    """The contest's start as naive UTC (what get_contest_ids.py stores), from '/Date(ms)/' or an ISO stamp."""
    s = str(value or "")
    m = re.search(r"Date\((\d+)\)", s)
    if m:
        return datetime.fromtimestamp(int(m.group(1)) / 1000.0, tz=timezone.utc).replace(tzinfo=None)
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?(Z|[+-]\d\d:?\d\d)?$", s)
    if not m:
        return None
    d = datetime.fromisoformat(m.group(1) + ("+00:00" if m.group(2) in (None, "Z") else m.group(2)))
    return d.astimezone(timezone.utc).replace(tzinfo=None)


def _first(d: dict, *keys, default=None):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return default


def contest_from_detail(contest_id: int, payload: dict) -> Optional[HistoricalContest]:
    """The contest row, or None when the payload names no draft group (DraftKings has nothing for the id)."""
    d = (payload or {}).get("contestDetail") or {}
    if not d.get("draftGroupId"):
        return None
    return HistoricalContest(contest_id=int(contest_id), draft_group_id=int(d["draftGroupId"]), name=d.get("name"),
                             date=_when(d.get("contestStartTime")) or datetime.utcnow(), entry_fee=float(d.get("entryFee") or 0.0),
                             contest_type=_first(d, "gameType", "gameTypeName", "contestTypeDetail"),
                             total_entries=int(_first(d, "maximumEntries", "maxEntries", "totalEntries", default=0)),
                             multi_entry=int(_first(d, "maximumEntriesPerUser", "maxEntriesPerUser", default=1)))


def payout_rows(contest_id: int, payload: dict) -> List[ContestPayout]:
    """The payout tiers of a detail payload (the first description of each tier, as get_payouts.py reads them)."""
    rows = []
    for tier in ((payload or {}).get("contestDetail") or {}).get("payoutSummary") or []:
        descs = tier.get("payoutDescriptions") or []
        if not descs:
            continue
        rows.append(ContestPayout(contest_id=int(contest_id), min_position=tier.get("minPosition"), max_position=tier.get("maxPosition"),
                                  payout_amount=float(descs[0].get("value") or 0.0), payout_text=descs[0].get("payoutDescription", ""), currency="USD"))
    return rows


def game_type_of(session: Session, draft_group_id: int, name: Optional[str]) -> str:
    """The lobby's game type for a contest the detail does not type (it carries no gameType): the type of another contest of
    the same draft group, else read off the name. The dupe model and the settle job branch on it (Showdown... / Classic)."""
    known = (session.query(HistoricalContest.contest_type).filter(HistoricalContest.draft_group_id == int(draft_group_id),
                                                                  HistoricalContest.contest_type.isnot(None), HistoricalContest.contest_type != "").first())
    if known:
        return known[0]
    return "Showdown Captain Mode" if "showdown" in str(name or "").lower() else "Classic"


def fetch_detail(contest_id: int, timeout: int = 20) -> dict:
    """The contest-detail payload, kept raw under dk/payouts/<contest id> like every payout fetch."""
    r = requests.get(DK_CONTESTDETAIL_URL.format(cid=int(contest_id)), params={"format": "json"}, timeout=timeout)
    r.raise_for_status()
    payload = r.json()
    try:
        raw.store("nfl", "dk/payouts", int(contest_id), payload)
    except Exception:   # noqa: BLE001 - keeping the raw copy must never stop the add
        pass
    return payload


def add_contests(session: Session, contest_ids: Iterable[int], log: Log = print, fetch: Callable[[int], dict] = fetch_detail) -> dict:
    """
    Make sure every contest id has a row and a payout table, from the contest detail (one request per contest that lacks
    either; a contest with both is not asked for). Returns {"added": [...], "payouts": [...], "had": [...], "failed": {id: why}}.
    """
    ids = sorted({int(c) for c in contest_ids})
    out = {"added": [], "payouts": [], "had": [], "failed": {}}
    for cid in ids:
        row = session.get(HistoricalContest, cid)
        paid = session.query(ContestPayout.id).filter(ContestPayout.contest_id == cid).first() is not None
        if row is not None and paid:
            out["had"].append(cid)
            continue
        try:
            payload = fetch(cid)
        except (requests.RequestException, ValueError) as e:
            out["failed"][cid] = f"{type(e).__name__}: {e}"; log(f"contest {cid}: FAILED, {out['failed'][cid]}")
            continue
        if row is None:
            row = contest_from_detail(cid, payload)
            if row is None:
                out["failed"][cid] = "DraftKings returned no detail for this id"; log(f"contest {cid}: FAILED, {out['failed'][cid]}")
                continue
            if not row.contest_type:
                row.contest_type = game_type_of(session, row.draft_group_id, row.name)
            session.add(row); out["added"].append(cid)
        tiers = [] if paid else payout_rows(cid, payload)
        if tiers:
            session.add_all(tiers); out["payouts"].append(cid)
        session.commit()
        log(f"contest {cid}: {row.name} · ${row.entry_fee:g} · {row.total_entries:,} entries · draft group {row.draft_group_id}"
            + f" · {row.contest_type}" + (" · added" if cid in out["added"] else " · already there") + (f" · {len(tiers)} payout tiers" if tiers else "" if paid else " · NO payout table in the detail"))
    return out


def entry_contest_ids(entries_csv) -> List[int]:
    """The contest ids of a DraftKings entries export, in file order."""
    from ivan.sports.nfl.lineup_export import read_entries
    return list(dict.fromkeys(int(c) for c in read_entries(entries_csv)["Contest ID"]))
