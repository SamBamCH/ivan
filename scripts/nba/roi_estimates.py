#!/usr/bin/env python3
"""
scripts/nba/roi_estimates.py

Past slates' real contests: which reading of a lineup's simulated results picks the lineups that really did well
(ivan.sports.nba.backtest.roi_estimates). For every stored candidate its real payout against the real field; then the top
N (our entry count) by the sim's raw ROI, by the shrunk ROI, by the ROI with a share of each lineup's swing believed
(the chooser's roi_estimate "swing", one book per --k), by its median score, by our projection and the public's, and at
random, compared on real points, cash, top finishes and dollars. Read only.

    scripts/nba/roi_estimates.py                          # every held slate with a final export and stored results
    scripts/nba/roi_estimates.py --since 2026-11-02 --k 0 --k 0.25 --k 0.5
    scripts/nba/roi_estimates.py --slate 156338 --csv /tmp/roi_estimates.csv

It is what config choose.swing is set from.
"""
import argparse

from ivan.sports.nba.backtest import roi_estimates as RE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slate", type=int, action="append", default=None, help="a slate (draft group); repeat for several. Default: every held slate")
    ap.add_argument("--since", default=None, help="first slate day (YYYY-MM-DD)")
    ap.add_argument("--until", default=None, help="last slate day")
    ap.add_argument("--k", type=float, action="append", default=None, help="a swing share to test, 0 to 1; repeat (default 0, 0.25, 0.5, 0.75)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random book and the resampling")
    ap.add_argument("--csv", default=None, help="also write the per-contest rows here")
    a = ap.parse_args()
    out = RE.compare(a.slate, ks=tuple(a.k) if a.k else RE.DEFAULT_KS, since=a.since, until=a.until, seed=a.seed, log=lambda m: print(m, flush=True))
    print()
    print(RE.report(out))
    if a.csv and not out["rows"].empty:
        out["rows"].to_csv(a.csv, index=False)
        print(f"\nrows written to {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
