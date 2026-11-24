#!/usr/bin/env python3
"""
scripts/nba/compare_choosers.py

Past slates' real contests, scored for several ways of choosing from the same candidate pool
(ivan.sports.nba.backtest.choosers): what we entered, what the chooser picked before lock, the top of the pool by our
projection (with and without an exposure cap), the top by the public projection, and lineups at random from the pool.
Each book replaces our entries in the final standings export and everyone is ranked and paid again. Read only.

    scripts/nba/compare_choosers.py                       # every held slate that has a pool, picks and final exports
    scripts/nba/compare_choosers.py --since 2026-11-02
    scripts/nba/compare_choosers.py --slate 156338
    scripts/nba/compare_choosers.py --since 2026-11-02 --csv /tmp/books.csv

The books other than `entered` are not late-swapped; `chosen` (the picks before any swap) is the one to read them
against. Slates without a stored pool are listed as skipped.
"""
import argparse

from ivan.sports.nba.backtest import choosers as CH


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slate", type=int, action="append", default=None, help="a slate (draft group); repeat for several. Default: every held slate")
    ap.add_argument("--since", default=None, help="first slate day (YYYY-MM-DD)")
    ap.add_argument("--until", default=None, help="last slate day")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random book and the resampling")
    ap.add_argument("--csv", default=None, help="also write the per-contest rows here")
    a = ap.parse_args()
    out = CH.compare(a.slate, since=a.since, until=a.until, seed=a.seed, log=lambda m: print(m, flush=True))
    print()
    print(CH.report(out))
    if a.csv and not out["rows"].empty:
        out["rows"].to_csv(a.csv, index=False)
        print(f"\nrows written to {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
