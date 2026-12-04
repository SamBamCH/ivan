#!/usr/bin/env python3
"""
Ingest an NBA slate: DraftKings pool, Rotowire starters, player props (--update-odds),
then project it and record a timestamped projection capture. Steps live in
ivan.sports.nba.ingest. The pool is replaced and projected in one transaction, the same path as the desk's
Refresh, so this can run while scripts/nba/serve.py is up: the desk shows "new data · load" and loads
it on a click (a different slate reloads by itself).

  python scripts/nba/ingest.py --list                       # today's classic draft groups (scripts/nba/slate.py --lobby: the same beside the held slates)
  python scripts/nba/ingest.py --draft-group 154575 --update-odds
  python scripts/nba/ingest.py --draft-group 154575 --no-odds       # DK + Rotowire only (free)
  python scripts/nba/ingest.py --project-only                       # re-project the stored pool
  python scripts/nba/ingest.py --stok-csv data/nba/input/stok.csv   # record Stokastic as a yardstick
"""
import argparse
import logging

from ivan.sports.nba.data_fetch.slate import IngestError, classic_slates

from ivan.sports.nba.ingest import project_slate, run_ingest

from ivan.sports.nba.projection.record import record_external_projections
from ivan.sports.nba import slates as S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list today's classic draft groups and exit")
    ap.add_argument("--draft-group", type=int, default=None, help="DK draft group id to ingest")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--update-odds", action="store_true", help="fetch player props (costs odds-api credits)")
    g.add_argument("--no-odds", action="store_true", help="skip props (default)")
    ap.add_argument("--lines", action="store_true", help="fetch the game lines (spread, total; ~3 credits) without the props; --update-odds fetches them anyway")
    ap.add_argument("--no-starters", action="store_true", help="skip the Rotowire fetch")
    ap.add_argument("--no-project", action="store_true", help="store only; do not project")
    ap.add_argument("--project-only", action="store_true", help="re-project the stored pool, no fetch")
    ap.add_argument("--stok-csv", default=None, help="record a Stokastic CSV as yardstick capture rows")
    ap.add_argument("--worlds", type=int, default=None, help="worlds per game (default config projection.n_worlds)")
    ap.add_argument("--field", action="store_true", help="build the public field and write ownership even after the slate's lock (before lock a refresh does it by itself; scripts/nba/field_ownership.py does it alone)")
    ap.add_argument("--no-field", action="store_true", help="leave the public field and ownership as they are")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if args.list:                                                    # the lobby, before any slate is opened: a fresh day holds none yet
        for s in classic_slates():
            print(f"{s['id']}  {s['start']}  {s['name']}" + (f"  [{s['title']}]" if s.get('title') else "") + f"  ({s['contests']} contests)"
                  + ("  held" if S.holds(int(s["id"])) else ""))
        return 0
    dg, session = S.open(args.draft_group, create=True)
    try:
        if args.stok_csv:
            record_external_projections(session, args.stok_csv)
            return 0
        if args.project_only:
            project_slate(session, n_worlds=args.worlds)
            return 0
        if args.draft_group is None:
            ap.error("--draft-group is required (see --list)")
        run_ingest(session, args.draft_group, update_odds=args.update_odds, project=not args.no_project,
                   starters=not args.no_starters, n_worlds=args.worlds, field=False if args.no_field else (True if args.field else None), lines=True if args.lines else None)
        return 0
    except IngestError as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
