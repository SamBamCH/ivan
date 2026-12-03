#!/usr/bin/env python3
"""
scripts/nba/minute_cap.py

What the ceiling of regulation minutes (config gamesim.minute_cap, gamesim.stints.minute_caps) is read from, and what it
does to a slate's draw.

    scripts/nba/minute_cap.py                      # the box scores: how far over his last-ten mean a man goes in a game he
                                                   # plays, by band, all games and regulation only (the table CAP_HEADROOM is from)
    scripts/nba/minute_cap.py --draw --slate DG    # the slate's World drawn without and with the ceiling: per band the spread
                                                   # over the mean, and the share of player-worlds over 40 / 42 / 44 minutes
    scripts/nba/minute_cap.py --since 2025-10-01

The gate over the past slates is the tail audit: scripts/nba/tail_audit.py --minute-cap off | on. Nothing is written.
"""
import argparse

import numpy as np
import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.gamesim import stints as ST

BANDS = [8, 16, 24, 30, 34, 48]
LABELS = ["8-16", "16-24", "24-30", "30-34", "34+"]


def real_table(session, since: str) -> None:
    box = ST.load_box(session)
    box = box[box.minutes > 0].copy(); box["game_date"] = pd.to_datetime(box.game_date)
    box = box[box.game_date >= since].sort_values(["player_name", "game_date"])
    box["usual"] = box.groupby("player_name").minutes.transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    team_min = box.groupby(["game_id", "team"]).minutes.sum().rename("team_min").reset_index()
    d = box.dropna(subset=["usual"]); d = d[d.usual >= 8].merge(team_min, on=["game_id", "team"])
    d["ot"] = d.team_min > 241; d["above"] = d.minutes - d.usual; d["band"] = pd.cut(d.usual, BANDS, labels=LABELS)
    for label, x in (("all games", d), ("regulation only", d[~d.ot])):
        q = x.groupby("band", observed=True)
        print(f"\nREAL since {since}, {label}: {len(x):,} player-games (minutes over the mean of his last ten played games)")
        print(pd.DataFrame(dict(games=q.size(), usual=q.usual.mean(), sd=q.above.std(), p95_over=q.above.quantile(.95), p99_over=q.above.quantile(.99),
                                p999_over=q.above.quantile(.999), max_over=q.above.max(), over8_pct=q.above.apply(lambda s: 100 * (s > 8).mean()),
                                over10_pct=q.above.apply(lambda s: 100 * (s > 10).mean()), max_min=q.minutes.max())).round(2).to_string())
        print("share over 40 / 42 / 44 / 46 minutes: " + " / ".join("%.2f%%" % (100 * (x.minutes > m).mean()) for m in (40, 42, 44, 46)))
    print(f"\novertime: {100 * (team_min.team_min > 241).mean():.1f}% of team-games")


def draw_table(session, n: int, seed: int) -> None:
    from ivan.sports.nba.gamesim import script as SC
    from ivan.sports.nba.gamesim.world import World
    for label, cap in (("without the ceiling", False), ("with the ceiling", True)):
        w = World.draw(session, n=n, seed=seed, params={**SC.load_params(), "minute_cap": cap})
        M = np.asarray(w.stats["minutes"], dtype=float); played = M > 0
        rows = []
        for j in range(M.shape[1]):
            x = M[played[:, j], j]
            if len(x) < n * 0.5 or x.mean() < 8:
                continue
            m = x.mean()
            rows.append(dict(mean=m, sd=x.std(), p95_over=np.percentile(x, 95) - m, p99_over=np.percentile(x, 99) - m, max_over=x.max() - m,
                             over8_pct=100 * (x > m + 8).mean(), over10_pct=100 * (x > m + 10).mean(), max_min=x.max()))
        d = pd.DataFrame(rows); d["band"] = pd.cut(d["mean"], BANDS, labels=LABELS)
        q = d.groupby("band", observed=True)
        print(f"\nWORLD {label}: {n} worlds, players on the floor in at least half of them (overtime worlds included)")
        print(pd.DataFrame(dict(players=q.size(), mean=q["mean"].mean(), sd=q.sd.mean(), p95_over=q.p95_over.mean(), p99_over=q.p99_over.mean(), max_over=q.max_over.mean(),
                                over8_pct=q.over8_pct.mean(), over10_pct=q.over10_pct.mean(), max_min=q.max_min.max())).round(2).to_string())
        print("share of player-worlds over 40 / 42 / 44 / 46 minutes: " + " / ".join("%.2f%%" % (100 * (M[played] > m).mean()) for m in (40, 42, 44, 46)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--since", default="2025-10-01", help="first game day of the box scores read")
    ap.add_argument("--draw", action="store_true", help="draw the slate without and with the ceiling instead of reading the box scores")
    ap.add_argument("--worlds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    dg, session = S.open_any(a.slate) if not a.draw else S.open(a.slate)
    if a.draw:
        draw_table(session, a.worlds, a.seed)
    else:
        real_table(session, a.since)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
