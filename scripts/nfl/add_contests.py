#!/usr/bin/env python
"""
scripts/nfl/add_contests.py

Add contests the lobby no longer lists (filled or locked) to the database by id, with their payout tables, from
DraftKings' contest-detail endpoint (ivan.sports.nfl.contests.add_contests). A contest already there with its payouts
is left alone, so the command can be repeated.

    scripts/nfl/add_contests.py 198150098 198150101          these contests
    scripts/nfl/add_contests.py --entries DKEntries.csv      every contest of an entries export
    scripts/nfl/add_contests.py                              every contest of the desk's entries file (data/nfl/input/web/entries.csv)
"""
import argparse
from pathlib import Path

from ivan.database.session import get_session, init_db
from ivan.sports.nfl.contests import add_contests, entry_contest_ids
from ivan.sports.nfl.paths import INPUT_DIR

WEB_ENTRIES = INPUT_DIR / "web" / "entries.csv"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("contest_ids", nargs="*", type=int, help="DraftKings contest ids")
    ap.add_argument("--entries", default=None, help="a DraftKings entries export: every contest in it")
    a = ap.parse_args()
    ids = list(a.contest_ids)
    path = Path(a.entries) if a.entries else (WEB_ENTRIES if not ids else None)
    if path is not None:
        if not path.exists():
            print(f"no entries file at {path}: nothing to add"); return 0
        ids += entry_contest_ids(path)
    if not ids:
        print("no contest ids"); return 0
    session = get_session(init_db("nfl"))
    r = add_contests(session, ids)
    print(f"{len(r['added'])} added, {len(r['payouts'])} payout tables stored, {len(r['had'])} already complete, {len(r['failed'])} failed")
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
