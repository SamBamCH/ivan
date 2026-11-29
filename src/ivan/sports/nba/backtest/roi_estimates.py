# src/ivan/sports/nba/backtest/roi_estimates.py
"""
Which reading of a lineup's simulated results picks the lineups that really did well (scripts/nba/roi_estimates.py). Read only.

For each past slate's contests with a final standings export and entries of ours, every candidate the sim kept results for is
given what it would really have been paid: its players' real points, ranked alone against the real field (our own entries
taken out), ties sharing the places they cover. Then, with N = our entries in the contest, the top N candidates by each
ranking are a book, and the books are compared on real points, real cash rate, real top-10% and top-1% finishes and real
dollars:

    raw            the sim's own mean ROI
    shrunk         mean ROI after chooser.shrink_rows (a contest where it makes every lineup the same is a random book)
    scaled         mean ROI after chooser.scale_rows (the same trust in each mean, the row's shape kept; random in the same case)
    swing_k        mean ROI with a share k of each lineup's simulated swing believed (chooser.swing_rows), for each k asked
    sim_median     the lineup's median simulated score
    our_proj / pub_proj   the summed projection, ours when the chooser ran and the public's at the first tip
    random         N candidates at random

The candidates are the stored ones: every candidate for a run with result arrays (contest.results), the best 6,000 by raw
ROI for a run before them, which is a pool already picked on the number under test. A top-N rule is not the slate book: it
says which ranking carries the signal, not what the chooser would have entered.

    contest_rows(dg, ks)      one row per contest and book
    compare(dgs, ks)          {"rows", "total", "skipped"}; total has each book's sums and its gap to `raw` with a slate bootstrap
    report(out)               the table as text
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ivan.core.chooser import scale_rows, shrink_rows, swing_rows
from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import choosers as CH, results as R
from ivan.sports.nba.contest import results as RS
from ivan.sports.nba.names import normalize_name

Log = Callable[[str], None]
DEFAULT_KS = (0.0, 0.25, 0.5, 0.75)


def real_payouts(field_pts: np.ndarray, pts: np.ndarray, pay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(payout, rank) of each score entered alone into the field: one below the entries that outscore it, sharing the places of those tied with it."""
    f = np.sort(np.asarray(field_pts, dtype=float)); n = len(f)
    csum = np.concatenate([[0.0], np.cumsum(pay)]); last = len(csum) - 1
    right = np.searchsorted(f, pts, side="right"); left = np.searchsorted(f, pts, side="left")
    higher = n - right; tie = right - left + 1
    return (csum[np.minimum(higher + tie, last)] - csum[np.minimum(higher, last)]) / tie, higher + 1


def contest_rows(dg: int, ks: Sequence[float] = DEFAULT_KS, root: Optional[Path] = None, seed: int = 0, log: Log = lambda m: None) -> List[dict]:
    sd = CH.load_slate(dg, root)
    arts = CH.exports_by_contest(sd.contests.keys())
    from ivan.sports.nba.backtest.slate import our_entry_ids
    ours_ids = our_entry_ids(sd.contests.keys(), sd.out_dir)
    user = R.our_user(); box = CH.box_points(sd.day)
    pool_of = {int(i): r for i, r in zip(sd.lineup_ids, sd.pool)}
    ses = CH.ro_session(S.paths(dg, root).db)
    rows: List[dict] = []
    try:
        for cid in sorted(arts):
            got = CH.final_export(arts[cid])
            if got is None:
                continue
            ent, side, _ = got
            mine = R.ours_mask(ent, ours_ids.get(cid, set()), user); n = int(mine.sum())
            res = RS.load(ses, cid, output=S.paths(dg, root).output) if n else None
            if res is None:
                continue
            keep = np.array([k for k, l in enumerate(res.lineup_ids) if int(l) in pool_of], dtype=int)
            if len(keep) < max(50, n):
                continue
            res = res.take(keep)
            players = np.array([pool_of[int(l)] for l in res.lineup_ids], dtype=np.int64)
            fee = float(sd.contests[cid]["entry_fee"]); pts_all = ent.points.fillna(0).to_numpy(dtype=float)
            real = dict(box); real.update({normalize_name(str(nm)): float(v) for nm, v in zip(side.name, side.fpts) if pd.notna(v)})
            real_pts = CH._vec({i: real.get(nm, 0.0) for i, nm in sd.name.items()}, players)
            won, rank = real_payouts(pts_all[~mine], real_pts, R.payout_table(ses, cid, len(ent)))
            pct = rank / float(len(ent))
            Rm = (res.payout - np.float32(fee)) / np.float32(fee); F = res.fpts; N = len(real_pts)
            rng = np.random.default_rng([int(seed), int(cid)])
            sc = {"raw": Rm.mean(axis=1), "shrunk": shrink_rows(Rm)[0].mean(axis=1), "scaled": scale_rows(Rm)[0].mean(axis=1), "sim_median": np.median(F, axis=1),
                  "our_proj": CH._vec(sd.proj, players), "random": rng.random(N)}
            if sd.pub:
                sc["pub_proj"] = CH._vec(sd.pub, players)
            for k in ks:
                sc[f"swing_{k:g}"] = swing_rows(Rm, F, k).mean(axis=1)
            for book, v in sc.items():
                idx = rng.choice(N, n, replace=False) if np.ptp(v) < 1e-5 else np.argsort(-v, kind="stable")[:n]
                rows.append(dict(slate=int(dg), day=sd.day, contest_id=int(cid), contest=sd.contests[cid]["name"], field=int(len(ent)), fee=fee, book=book, n=int(len(idx)),
                                 fees=fee * len(idx), net=float(won[idx].sum() - fee * len(idx)), points=float(real_pts[idx].mean()), cash=float((won[idx] > 0).mean()),
                                 top10=float((pct[idx] <= 0.10).mean()), top1=float((pct[idx] <= 0.01).mean()), claimed=float(v[idx].mean()),
                                 candidates=N, source=res.source))
            log(f"  {dg} {cid} {sd.contests[cid]['name'][:40]:40s} {N:,} candidates ({res.source}), ours {n}")
    finally:
        ses.close()
    return rows


def compare(dgs: Optional[Iterable[int]] = None, ks: Sequence[float] = DEFAULT_KS, since: Optional[str] = None, until: Optional[str] = None,
            root: Optional[Path] = None, seed: int = 0, draws: int = 5000, log: Log = lambda m: None) -> dict:
    metas = S.held_meta(root)
    want = sorted(int(d) for d in dgs) if dgs else sorted(metas)
    rows: List[dict] = []; skipped = []
    for dg in want:
        day = str((metas.get(dg) or {}).get("day") or "")[:10]
        if (since and day < since) or (until and day > until):
            continue
        try:
            got = contest_rows(dg, ks, root, seed, log)
        except ValueError as e:
            skipped.append((dg, day, str(e))); continue
        if not got:
            skipped.append((dg, day, "no contest with a final export, entries of ours and stored sim results")); continue
        rows.extend(got)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"rows": df, "total": df, "skipped": skipped}
    tot = df.groupby("book").agg(contests=("contest_id", "nunique"), entries=("n", "sum"), fees=("fees", "sum"), net=("net", "sum"), points=("points", "mean"),
                                 cash=("cash", "mean"), top10=("top10", "mean"), top1=("top1", "mean"))
    tot["roi"] = tot.net / tot.fees
    net = df.pivot_table(index="slate", columns="book", values="net", aggfunc="sum").fillna(0.0); pts = df.pivot_table(index="slate", columns="book", values="points", aggfunc="mean")
    pick = np.random.default_rng(seed).integers(0, len(net), size=(draws, len(net)))
    for b in tot.index:
        tot.loc[b, "points_vs_raw"] = float((pts[b] - pts["raw"]).mean())
        tot.loc[b, "p_points_ahead"] = float(((pts[b] - pts["raw"]).to_numpy()[pick].mean(axis=1) > 0).mean())
        tot.loc[b, "net_vs_raw"] = float((net[b] - net["raw"]).sum())
        tot.loc[b, "p_net_ahead"] = float(((net[b] - net["raw"]).to_numpy()[pick].sum(axis=1) > 0).mean())
    return {"rows": df, "total": tot.sort_values("points", ascending=False), "skipped": skipped}


def report(out: dict) -> str:
    df, tot = out["rows"], out["total"]
    if df.empty:
        return "no slate with a final export, entries of ours and stored sim results"
    src = df.drop_duplicates("contest_id").source.value_counts().to_dict()
    L = [f"{df.contest_id.nunique()} contests of {df.slate.nunique()} slates; candidates from: " + ", ".join(f"{k} {v}" for k, v in src.items())
         + " (table = the best 6,000 by raw ROI of a run before the arrays)", "",
         f"{'book':12s} {'entries':>7s} {'net':>10s} {'ROI':>6s} {'points':>7s} {'cash':>6s} {'top10%':>7s} {'top1%':>6s}   {'points vs raw':>14s}  {'net vs raw':>16s}"]
    for b, r in tot.iterrows():
        L.append(f"{b:12s} {int(r.entries):7d} {r.net:+10.2f} {r.roi:+6.0%} {r.points:7.1f} {r.cash:6.1%} {r.top10:7.1%} {r.top1:6.1%}   "
                 f"{r.points_vs_raw:+6.1f} ({r.p_points_ahead:4.0%})  {r.net_vs_raw:+9.2f} ({r.p_net_ahead:4.0%})")
    L.append("\nin brackets: the share of slate resamples in which the book is ahead of raw")
    if out["skipped"]:
        L.append("\nSkipped:"); L.extend(f"  {dg} {day}: {why}" for dg, day, why in out["skipped"])
    return "\n".join(L)
