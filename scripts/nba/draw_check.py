#!/usr/bin/env python3
"""
scripts/nba/draw_check.py

The draw against the desk (ivan.sports.nba.projection.checks): every player of a slate whose worlds say something the team
page does not: out of a large share of the worlds with a points prop posted, scoring well over the mapping or the public
number in the worlds he plays, a per-minute rate or minutes off the page's. Reads the slate's projection store as it stands
(nothing is projected or written). The team card's special considerations show the same list.

    scripts/nba/draw_check.py                   the loaded slate, every team
    scripts/nba/draw_check.py --slate DG --team DAL
    scripts/nba/draw_check.py --warn            only the warnings (exit code 1 when there is one)
"""
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.models import NBAPlayer
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection import checks as CK


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--team", default=None); ap.add_argument("--warn", action="store_true")
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    rows = session.query(NBAPlayer.name, NBAPlayer.pub_fpts, NBAPlayer.p_play, NBAPlayer.status).all()
    pubs = {normalize_name(n): float(p) for n, p, _, _ in rows if p}
    typed = {normalize_name(n) for n, _, pp, _ in rows if pp is not None}
    statuses = {normalize_name(n): str(st) for n, _, _, st in rows if st}
    found = 0
    from ivan.sports.nba.projection import worlds as WS
    for team, items in CK.slate_checks(pubs, typed, statuses, WS.all_nights_pubs(session)).items():
        if a.team and team != a.team.upper():
            continue
        items = [x for x in items if not a.warn or x["level"] == "warn"]
        if not items:
            continue
        print(team)
        for x in items:
            print(f"  {x['level']:4} {x['kind']:12} {x['text']}")
        found += sum(1 for x in items if x["level"] == "warn")
    print(f"slate {dg}: {found} warning(s)")
    return 1 if (a.warn and found) else 0


if __name__ == "__main__":
    raise SystemExit(main())
