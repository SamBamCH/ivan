#!/usr/bin/env python3
"""
scripts/nba/stop_job.py

Ask a running build of the slate to stop and keep what it has done (the desk's "stop, keep what is done";
ivan.sports.nba.slate.stop). A cancel kills the job and loses what it has not written.

    scripts/nba/stop_job.py lateswap     # the late swap finishes the contest it is on, then writes the upload file and the
                                         # report for the contests done; the other contests' entries stay as they are
    scripts/nba/stop_job.py generate     # the workers stop solving; the lineups made are kept, deduplicated and reported
    scripts/nba/stop_job.py lateswap --clear    # withdraw a request the job has not read yet
"""
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.slate import stop as STOP


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("step", choices=STOP.STEPS)
    ap.add_argument("--clear", action="store_true", help="withdraw the request")
    a = ap.parse_args()
    dg = S.resolve(str(a.slate) if a.slate is not None else None)
    if a.clear:
        STOP.clear(a.step, dg); print(f"slate {dg}: the stop request for {a.step} is withdrawn")
    else:
        print(f"slate {dg}: {a.step} asked to stop and keep what is done ({STOP.request(a.step, dg)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
