#!/usr/bin/env python3
"""
scripts/nba/tail_audit.py

The tail audit (ivan.sports.nba.backtest.tails): each past slate's game simulation drawn again from its first tip record
and set beside what happened and what the same players have ever done. Are the top of the drawn minutes and fantasy
points nights that happen, by planned-minutes band and starter / bench; how often the draw beats a player's own record;
the level scaling; fantasy points a minute on long nights; the players our picks were overweight on; our picked lineups
against their own simulated scores. Nothing is written to a slate.

    scripts/nba/tail_audit.py --since 2026-11-02
    scripts/nba/tail_audit.py --slate 156338 --worlds 500
    scripts/nba/tail_audit.py --since 2026-11-02 --out /tmp/tails          # also players.csv, exposure.csv, lineups.csv
    scripts/nba/tail_audit.py --since 2026-11-09 --states                  # the redraw with the minutes steered by state
    scripts/nba/tail_audit.py --since 2026-11-09 --minute-cap on           # the redraw with each man's ceiling of regulation minutes
                                                                           # (gamesim.stints.minute_caps); off = without, whatever the config says

About 20 s a slate at 1,000 worlds.
"""
import argparse
from pathlib import Path

from ivan.sports.nba.backtest import tails as TA


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slate", type=int, action="append", default=None, help="a slate (draft group); repeat for several. Default: every held slate with a tip record")
    ap.add_argument("--since", default=None, help="first slate day (YYYY-MM-DD)")
    ap.add_argument("--until", default=None, help="last slate day")
    ap.add_argument("--worlds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="a directory for players.csv, exposure.csv and lineups.csv")
    ap.add_argument("--states", action="store_true", help="redraw with the minutes steered by state (projection.minutes_states), whatever the config says")
    ap.add_argument("--states-model", default=None, help="with --states: the table to use (default data/nba/models/minutes_states.json)")
    ap.add_argument("--minute-cap", choices=("on", "off"), default=None, help="redraw with (on) or without (off) the ceiling of regulation minutes, whatever config gamesim.minute_cap says")
    ap.add_argument("--minute-cap-set", default=None, help='with --minute-cap on: the ceiling\'s own table as json, e.g. \'{"abs": 42, "headroom": [[16, 19], [24, 16.5], [30, 11], [34, 9], [99, 6]]}\'')
    a = ap.parse_args()
    params = None
    if a.states:
        params = {"rotation": "stints", "minutes_states": True, **({"minutes_states_path": a.states_model} if a.states_model else {})}
    if a.minute_cap:
        import json
        params = dict(params or {}, minute_cap=(json.loads(a.minute_cap_set) if a.minute_cap_set else True) if a.minute_cap == "on" else False)
    out = TA.audit(a.slate, since=a.since, until=a.until, n=a.worlds, seed=a.seed, log=lambda m: print(m, flush=True), params=params)
    print()
    print(TA.report(out))
    if a.out:
        d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
        for k in ("players", "exposure", "lineups"):
            if len(out[k]):
                out[k].to_csv(d / f"{k}.csv", index=False)
        print(f"\nwritten {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
