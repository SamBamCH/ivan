#!/usr/bin/env python3
"""
scripts/nba/played_levels.py

The gate behind config gamesim.level_basis and gamesim.priced_play (ivan.sports.nba.backtest.levels): is a player's level
what he scores when he plays, and does the draw sit him as often as he really sits. Every slate with a tip record is rerun
from its first tip once per variant (now: the level as the mean over every world; played: over the worlds he plays;
played+priced: and a no-status man with a points prop on the floor in 98.7% of the worlds). Nothing is written but --csv.

    scripts/nba/played_levels.py --sits                       who really sat, by priced / role / status / salary (no draw, a minute)
    scripts/nba/played_levels.py [--since 2026-10-23] [--min-games 2] [-n 300] [--seed 0] [--csv rows.csv] [--variants now,played]
    scripts/nba/played_levels.py --read rows.csv              the report on rows kept earlier
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import levels as L
from ivan.sports.nba.backtest import tips as T


def sits_report(d: pd.DataFrame) -> str:
    pd.set_option("display.width", 220)
    d = d.assign(salary_band=pd.cut(d.salary, [0, 3500, 4500, 6000, 20000], labels=["3,500 or less", "3,600-4,500", "4,600-6,000", "over 6,000"]))
    g = lambda x: pd.Series(dict(n=len(x), mapping_p_out=x.p_out.mean(), sat=1 - x.played.mean(), pin=x.pin.mean(), minutes_when_played=x.minutes[x.played].mean()))   # noqa: E731
    out = [f"{len(d)} pinned players ({L.MIN_PIN:g}+ minutes, team played) on {d.dg.nunique()} slates with props, {d.day.min()} to {d.day.max()}", "",
           "By role, priced (a points prop in the first tip record) and status", d.groupby(["starter", "priced", "status"]).apply(g, include_groups=False).round(3).to_string()]
    b = d[(~d.starter) & (d.status == "none")]
    out += ["", "No-status bench by salary", b.groupby(["priced", "salary_band"], observed=True).apply(g, include_groups=False).round(3).to_string(),
            "", "No-status bench by the mapping's scratch chance", b.groupby(["priced", "p_out"]).apply(g, include_groups=False).round(3).to_string()]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-10-23"); ap.add_argument("--until"); ap.add_argument("--min-games", type=int, default=2)
    ap.add_argument("-n", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sits", action="store_true"); ap.add_argument("--csv"); ap.add_argument("--read"); ap.add_argument("--variants")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.sits:
        d = L.sits(a.since, a.until)
        if d.empty:
            print("no tip records with props in range"); return 1
        print(sits_report(d)); return 0
    if a.read:
        d = pd.read_csv(a.read)
    else:
        meta = S.held_meta()
        dgs = sorted(dg for dg, m in meta.items() if str(m.get("day", "")) >= a.since and (not a.until or str(m.get("day", "")) <= a.until)
                     and int(m.get("games") or 0) >= a.min_games and T.tips_of(dg))
        if not dgs:
            print(f"no held slate since {a.since} with a tip record"); return 1
        variants = {k: L.VARIANTS[k] for k in a.variants.split(",")} if a.variants else None
        d = L.collect(lambda dg: S.open(dg)[1], dgs, variants=variants, n=a.n, seed=a.seed)
        if d.empty:
            print("no player-games collected"); return 1
        if a.csv:
            d.to_csv(a.csv, index=False)
    print(L.report(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
