#!/usr/bin/env python3
"""
scripts/nba/public_blend.py

The gate behind config projection.public_weight (ivan.sports.nba.backtest.blend): every slate with a tip record rerun from
its first tip (the World's own number, no blend), then how far from the public projection toward ours the scored fantasy
points sat. Nothing is written.

    scripts/nba/public_blend.py [--since 2026-10-28] [--min-games 3] [-n 300] [--seed 0]
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import blend as B
from ivan.sports.nba.backtest import tips as T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-10-28"); ap.add_argument("--min-games", type=int, default=3)
    ap.add_argument("-n", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    meta = S.held_meta()
    dgs = sorted(dg for dg, m in meta.items() if str(m.get("day", "")) >= a.since and int(m.get("games") or 0) >= a.min_games and T.tips_of(dg))
    if not dgs:
        print(f"no held slate since {a.since} with a tip record"); return 1
    d = B.collect(lambda dg: S.open(dg)[1], dgs, n=a.n, seed=a.seed)
    if d.empty:
        print("no player-games collected"); return 1
    r = B.report(d)
    pd.set_option("display.width", 200)
    print(f"\n{r['n']} player-games, {r['slates']} slates: actual - pub = {r['slope']:.2f} x (ours - pub) {r['const']:+.2f}")
    s = pd.DataFrame(r["by_slate"])
    print(f"slope per slate: median {s.slope.median():.2f}, under 1.0 on {(s.slope < 1).sum()} of {len(s)}, min {s.slope.min():.2f}, max {s.slope.max():.2f}")
    print(f"held out by slate: MAE {r['held_out']['ours']:.3f} ours, {r['held_out']['fitted']:.3f} with the weight fitted on the other slates")
    print("\nby weight (1 = ours alone, 0 = the public number):"); print(pd.DataFrame(r["weights"]).round(3).to_string(index=False))
    print("\nbias (projected - scored) by ours minus public:"); print(pd.DataFrame(r["gaps"]).round(2).to_string(index=False))
    print(f"\nthe top {B.TOP_N} by projected value per slate under each weight:"); print(pd.DataFrame(r["top"]).round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
