#!/usr/bin/env python3
"""
scripts/nba/status_moves.py

Whose minutes are open tonight (ivan.sports.nba.slate.changes.status_moves): the players whose availability is not what it was
at their team's last game: out tonight after playing it (NEW OUT, with the minutes he played), back after being listed out for
it (BACK), questionable after playing it (NEW Q). The team page flags the same rows and sums the freed minutes over the grid;
the page adds the statuses that moved at the last refresh, which only the running desk remembers.

    scripts/nba/status_moves.py                 every team of the slate
    scripts/nba/status_moves.py --team DET
"""
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.projection.live import LiveSlate
from ivan.sports.nba.slate import changes as CH


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--team", default=None)
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    slate = LiveSlate(session)
    for team in ([a.team.upper()] if a.team else sorted(slate.teams())):
        mv = CH.status_moves(session, slate.box, [p for p in slate.players if p.team == team], team)
        if not mv["list"]:
            print(f"{team}: as the last game ({mv['game_date']})"); continue
        print(f"{team}: against the last game ({mv['game_date']}){', %.0f minutes freed' % mv['freed'] if mv['freed'] else ''}")
        for x in mv["list"]:
            print(f"  {x['label']:<10} {x['name']:<26} {x['tip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
