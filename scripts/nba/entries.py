#!/usr/bin/env python3
"""
scripts/nba/entries.py

Our entries of a slate as they stand now and their exposure (ivan.sports.nba.desk.entries.latest_entries; the desk's players
table counts the same set under "our entries"): entry by entry, the newest lineup the chooser, the uploaded entries file or
a late swap gave it.

    scripts/nba/entries.py --slate DG              the exposure table, the top 40 players
    scripts/nba/entries.py --slate DG --lineups    every entry: its contest, what wrote its lineup and when, the players
"""
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.desk import entries as E
from ivan.sports.nba.models import HistoricalContest, NBAPlayer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--lineups", action="store_true", help="list every entry's lineup")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    mine = {int(c) for (c,) in session.query(HistoricalContest.contest_id).filter(HistoricalContest.draft_group_id == int(dg)).all()}
    le = E.latest_entries(session, mine or None)
    if le is None:
        print(f"slate {dg}: no entry holds a lineup yet (Choose, or upload the entries file)")
        return 0
    print(E.format_exposure(session, le, top=a.top))
    if a.lineups:
        names = {int(p.id): p.name for p in session.query(NBAPlayer).all()}
        for eid, r in sorted(le["entries"].items(), key=lambda kv: (kv[1]["contest_id"], kv[0])):
            print(f"{eid}  {r['contest'][:34]:<34}  {E.SOURCES[r['source']]:<12} {r['when']:%m-%d %H:%M}  " + ", ".join(names.get(i, str(i)) for i in r["ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
