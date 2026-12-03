#!/usr/bin/env python3
"""
scripts/nba/prop_targets.py

The props against what happened (ivan.sports.nba.backtest.props): every slate's first tip record, each priced player's
market mean per stat beside the line it came from and the real number. Prints how often the lines go over, how far the
market mean sits from the real mean by stat and role, and the line that corrects it (real = a + b x market mean), checked
on slates the fit did not see.

    scripts/nba/prop_targets.py [--since 2026-11-01] [--until ...] [--csv rows.csv]
    scripts/nba/prop_targets.py --write        also keep the fit as "target", and the fit on the nights he played as "target_played"
                                               (what gamesim.level_basis = played solves to), in data/nba/models/projection_calibration.json

projection.market.target_mean reads the fit (the code's own numbers when the file has none); the game simulation solves each
priced player to it with config/nba.json gamesim.prop_targets on.
"""
from __future__ import annotations

import argparse
import json

from ivan.sports.nba.backtest import props as PB
from ivan.sports.nba.projection import market as M


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since"); ap.add_argument("--until"); ap.add_argument("--csv", help="also write the rows here")
    ap.add_argument("--write", action="store_true", help=f"keep the fit in {M.CALIBRATION_JSON}")
    a = ap.parse_args()
    d = PB.rows(a.since, a.until)
    if d.empty:
        print("no tip records with props in range"); return 1
    print(PB.report(d))
    if a.csv:
        d.to_csv(a.csv, index=False)
    if a.write:
        cal = json.loads(M.CALIBRATION_JSON.read_text()) if M.CALIBRATION_JSON.exists() else {"dispersion": dict(M.DEFAULT_DISPERSION)}
        cal["target"] = PB.fit(d); cal["target_played"] = PB.fit(d[d.minutes > 0]); cal["target_fitted"] = dict(rows=int(len(d)), slates=int(d.slate.nunique()), days=[str(d.day.min()), str(d.day.max())])
        M.CALIBRATION_JSON.write_text(json.dumps(cal, indent=1))
        print(f"written {M.CALIBRATION_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
