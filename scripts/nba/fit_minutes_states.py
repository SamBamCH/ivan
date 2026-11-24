#!/usr/bin/env python3
"""
scripts/nba/fit_minutes_states.py

Fit the minutes by the state of a man's night (ivan.sports.nba.projection.minutes_states): from every slate's first tip
record against the box scores, what a man with a pin really plays when he starts and when he comes off the bench (the pin
shrunk toward his own minutes in that state), and how often a man off the bench does not play.

    scripts/nba/fit_minutes_states.py                                   print the table and the leave-one-slate-out card; write nothing
    scripts/nba/fit_minutes_states.py --write                           and write data/nba/models/minutes_states.json
    scripts/nba/fit_minutes_states.py --until 2026-11-08 --out /tmp/states.json
                                                                        fitted on the slates up to a day, to a file (for a gate on the later ones:
                                                                        scripts/nba/rerun_slate.py --compare stints,states --since ... --states-model)

The draw reads the table only with config/nba.json gamesim.minutes_states on.
"""
from __future__ import annotations

import argparse

import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.projection import minutes_states as MS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="first slate day (YYYY-MM-DD)"); ap.add_argument("--until", help="last slate day")
    ap.add_argument("--write", action="store_true", help=f"write {MS.TABLE_JSON}"); ap.add_argument("--out", help="write the table to this file instead")
    ap.add_argument("--rows", help="also write the training rows to this csv")
    a = ap.parse_args()
    _, ses = S.open_any(None)
    try:
        rows = MS.training_rows(ses, since=a.since, until=a.until, log=lambda m: None)
    finally:
        ses.close()
    if rows.empty:
        print("no tip records in range"); return 1
    table = MS.fit(rows)
    pd.set_option("display.width", 200)
    print(f"{len(rows)} player-games on {rows.slate.nunique()} slates, {rows.day.min()} to {rows.day.max()}")
    for st in MS.STATES:
        c = table["centre"][st]
        print(f"{st}: minutes = {c['own'][0]:.2f} + {c['own'][1]:.3f} x pin + {c['own'][2]:.3f} x own minutes in the state ({c['n_own']} rows; residual sd {table['sd'][st]:.1f}); "
              f"without {table['min_games']}+ games in it: {c['pin'][0]:.2f} + {c['pin'][1]:.3f} x pin ({c['n']} rows)")
    print("off the bench, does not play: " + ", ".join(f"pin {m}: {MS.dnp_chance(table, m):.1%}" for m in (6, 10, 14, 18, 22, 26)) + f" (all {table['dnp_rate']:.1%})")
    print("\nleave one slate out, players who played (minutes; the pin against the centre):")
    print(MS.leave_one_slate_out(rows).round(2).to_string(index=False))
    if a.rows:
        rows.to_csv(a.rows, index=False)
    if a.out or a.write:
        print(f"written {MS.save_table(table, a.out) if a.out else MS.save_table(table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
