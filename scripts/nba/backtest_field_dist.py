#!/usr/bin/env python3
"""
scripts/nba/backtest_field_dist.py

One contest's real field against the field the sim drew for it, as distributions over lineups
(ivan.sports.nba.backtest.field_dist; the block "the field's lineups" of the backtest's contest panel): salary used,
projected points, summed ownership, points scored, copies of the lineup, the most players from one team, each as the
real field's histogram beside the predicted one's, and the players whose ownership the predicted field missed most.

    scripts/nba/backtest_field_dist.py --slate 157439                       # every contest of the slate with both fields on file
    scripts/nba/backtest_field_dist.py --slate 157439 --contest 198327587

The real field is the contest's derived field (a final standings export: scripts/nba/standings.py); the predicted one is
the newest sim run's artifact for the contest (slates/<dg>/output/sim/<stamp>/contest_<id>.npz). Read only.
"""
import argparse

from ivan.sports.nba.backtest import field_dist as FD
from ivan.sports.nba import slates as S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--contest", type=int, default=None, help="one contest id (default: every contest of the slate the sim kept a field for)")
    ap.add_argument("--seed", type=int, default=0, help="the seed of the draw that cuts both fields to one size for the copies")
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    if a.contest:
        cids = [a.contest]
    else:
        base = S.paths(dg).output / "sim"
        cids = sorted({int(f.stem.split("_")[1]) for f in base.glob("*/contest_*.npz")}) if base.is_dir() else []
        if not cids:
            print(f"slate {dg}: no sim run kept a field (no {base}/<stamp>/contest_<id>.npz)"); return 1
    shown = 0
    for cid in cids:
        out = FD.contest_field_dist(session, dg, cid, seed=a.seed)
        if not out["ok"] and not a.contest:
            print(f"{cid}: {out['why']}\n"); continue
        print(FD.format_text(out)); shown += out["ok"]
    session.close()
    return 0 if shown else 1


if __name__ == "__main__":
    raise SystemExit(main())
