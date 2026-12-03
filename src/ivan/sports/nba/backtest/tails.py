# src/ivan/sports/nba/backtest/tails.py
"""
The tail audit: are the nights the draw pays for nights that happen? (scripts/nba/tail_audit.py)

Each past slate's World is drawn again from its first tip record (backtest.rerun, nothing written), every player's fantasy
points scaled to his level the way the live draw scales them (gamesim.draw: the World's mean pulled toward the public
projection by config projection.public_weight, every sample multiplied by level / mean), and set beside what happened and
beside what the same players have ever done:

    by role          per planned-minutes band and starter / bench: the pooled drawn minutes and fantasy points against
                     the pooled real ones at the median, the 90th and 99th percentile and the maximum; how often the
                     real number fell under the drawn p10 and over the drawn p90 and p99 (10%, 10% and 1% when the draw
                     is right)
    own record       the share of worlds in which a player beats the most minutes / fantasy points he has on file. A
                     player with g earlier games sets a new high about once in g + 1 nights: the drawn share against
                     that, and against how often it really happened
    level scaling    level / the World's mean per player, with the share of worlds he does not play: every sample of his
                     is multiplied by it
    long nights      a player's fantasy points a minute in the worlds he plays 8+ minutes over his plan, against the real
                     nights players did
    our exposure     per slate, the players the chooser's picks held well over the real field (the largest contest's
                     %drafted): what they were projected, what they scored, and their flags above
    our lineups      where each picked lineup's real score fell in its simulated scores (lineup_simulation_results), and
                     how much of its simulated payout came from its best 1% of worlds

    audit_slate(session, dg, n, seed)   one slate: {"players": DataFrame, "pooled": {...}, "lineups": DataFrame, "exposure": DataFrame}
    audit(dgs, since, until, n, seed)   every slate with a tip record; report(out) the text
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import choosers as CH
from ivan.sports.nba.backtest import rerun as RR
from ivan.sports.nba.backtest import tips as T
from ivan.sports.nba.names import normalize_name

Log = Callable[[str], None]
BANDS = (("fringe (0)", -1.0, 0.0), ("deep (<=12)", 0.0, 12.0), ("bench (12-22)", 12.0, 22.0), ("mid (22-30)", 22.0, 30.0), ("star (30+)", 30.0, 99.0))
LONG = 8.0                   # a long night: this many minutes over the plan
OVERWEIGHT = 15.0            # our exposure this many points over the field's: an overweight
MIN_GAMES = 15               # a player's own record is read from this many earlier games on
POOL_WORLDS = 250            # worlds per player kept for the pooled quantiles


def band_of(plan: float) -> str:
    for label, lo, hi in BANDS:
        if lo < plan <= hi:
            return label
    return BANDS[0][0] if plan <= 0 else BANDS[-1][0]


def box_history(session: Session) -> pd.DataFrame:
    """Every box score row on file: player (normalized), day, minutes, dk_fpts, starter."""
    df = pd.read_sql(text("select player_name, game_date, minutes, dk_fpts, position from nba_stats"), session.get_bind())
    df["player"] = df.player_name.map(normalize_name)
    df["day"] = df.game_date.astype(str).str[:10]
    df["minutes"] = df.minutes.fillna(0.0).astype(float); df["dk_fpts"] = df.dk_fpts.fillna(0.0).astype(float)
    df["starter"] = df.position.astype(str).str.upper() != "BENCH"
    return df[["player", "day", "minutes", "dk_fpts", "starter"]]


def _pit(sample: np.ndarray, x: float) -> float:
    s = np.sort(sample)
    return float((np.searchsorted(s, x, side="left") + np.searchsorted(s, x, side="right")) / (2.0 * len(s)))


def audit_slate(session: Session, dg: int, box: pd.DataFrame, n: int = 1000, seed: int = 0, root: Optional[Path] = None, log: Log = lambda m: None,
                params: Optional[dict] = None) -> dict:
    """params: overrides on the World's parameters for the redraw (e.g. {"minutes_states": True})."""
    from ivan.sports.nba.projection import worlds as WS
    tips = T.tips_of(dg, root)
    if not tips:
        raise ValueError("no tip record")
    res = RR.rerun(session, dg, n=n, seed=seed, tip=tips[0], root=root, log=lambda m: None, write=False, params=params)
    world = res["world"]; day = res["meta"]["day"]
    rec = T.read_tip(dg, tips[0], root)
    tip = {int(p["id"]): p for p in rec["players"] if p.get("id") is not None}
    weight = WS.public_weight()
    before = box[box.day < day]
    hist = before[before.minutes > 0].groupby("player").agg(games=("minutes", "size"), max_min=("minutes", "max"), max_fpts=("dk_fpts", "max"))
    today = box[box.day == day].drop_duplicates("player").set_index("player")
    rows = []; pooled = defaultdict(lambda: defaultdict(list))
    keep = np.random.default_rng(seed).choice(world.n, size=min(POOL_WORLDS, world.n), replace=False)
    for j, nm in enumerate(world.names):
        p = tip.get(int(world.pids[j]), {})
        plan = float(p.get("minutes_proj") or 0.0)
        mins = world.stats["minutes"][:, j].astype(float); raw = world.fpts[:, j].astype(float)
        pub = p.get("pub_fpts")
        # his level the way the live draw applies it (worlds.level_ratio: over every world, or over the worlds he plays under gamesim.level_basis)
        ratio = WS.level_ratio(nm, raw, mins, {}, {nm: float(pub)} if pub else {}, weight, basis=(params or {}).get("level_basis"))
        mean = float(raw.mean()); level = mean * ratio
        x = raw * ratio
        starter = str(p.get("starter") or "") in ("confirmed", "expected")
        band = band_of(plan); role = "starter" if starter else "bench"
        listed = nm in today.index
        a_min = float(today.loc[nm, "minutes"]) if listed else 0.0
        a_fp = float(today.loc[nm, "dk_fpts"]) if listed else 0.0
        h = hist.loc[nm] if nm in hist.index else None
        plays = mins > 0
        long_w = mins >= plan + LONG
        norm_w = plays & ~long_w
        row = dict(slate=int(dg), day=day, player=nm, team=world.team_of[j], pid=int(world.pids[j]), starter=starter, plan=plan, band=band, role=role, listed=listed,
                   pub=None if pub is None else float(pub), tip_fpts=p.get("fpts_mean"), world_mean=mean, level=float(level), ratio=float(ratio), p_zero=float((~plays).mean()),
                   min_p50=float(np.median(mins)), min_p90=float(np.percentile(mins, 90)), min_p99=float(np.percentile(mins, 99)), min_max=float(mins.max()),
                   fp_p50=float(np.median(x)), fp_p90=float(np.percentile(x, 90)), fp_p99=float(np.percentile(x, 99)), fp_max=float(x.max()),
                   raw_p99=float(np.percentile(raw, 99)), raw_max=float(raw.max()),
                   games=int(h.games) if h is not None else 0, rec_min=float(h.max_min) if h is not None else None, rec_fpts=float(h.max_fpts) if h is not None else None,
                   over_rec_min=float((mins > h.max_min).mean()) if h is not None else None, over_rec_fpts=float((x > h.max_fpts).mean()) if h is not None else None,
                   over_rec_raw=float((raw > h.max_fpts).mean()) if h is not None else None,
                   actual_min=a_min, actual_fpts=a_fp, pit_fpts=_pit(x, a_fp), pit_min=_pit(mins, a_min),
                   long_share=float(long_w.mean()), long_fp=float(x[long_w].sum()), long_min=float(mins[long_w].sum()),
                   norm_fp=float(x[norm_w].sum()), norm_min=float(mins[norm_w].sum()))
        rows.append(row)
        if listed and (plan > 0 or float(p.get("fringe_p") or 0) > 0):
            k = (band, role)
            pooled[k]["d_min"].append(mins[keep]); pooled[k]["d_fp"].append(x[keep]); pooled[k]["d_raw"].append(raw[keep])
            pooled[k]["a_min"].append(a_min); pooled[k]["a_fp"].append(a_fp)
    players = pd.DataFrame(rows)
    lineups, exposure = _our_side(dg, players, root, log)
    return dict(players=players, pooled=pooled, lineups=lineups, exposure=exposure)


def _our_side(dg: int, players: pd.DataFrame, root: Optional[Path], log: Log) -> tuple:
    """(our picked lineups against their simulated scores, our exposure per player against the real field's); empty frames when the slate has no pool or picks."""
    empty = (pd.DataFrame(), pd.DataFrame())
    try:
        sd = CH.load_slate(dg, root)
    except ValueError:
        return empty
    if not sd.chosen:
        return empty
    arts = CH.exports_by_contest(sd.contests.keys())
    box = CH.box_points(sd.day)
    # the real field: the largest contest we picked for that has a final export
    best = None
    for cid in sorted(sd.chosen, key=lambda c: -sd.contests.get(c, {}).get("total_entries", 0)):
        if cid in arts:
            got = CH.final_export(arts[cid])
            if got is not None:
                best = (cid, got); break
    if best is None:
        return empty
    cid0, (ent, side, _) = best
    real = dict(box); real.update({normalize_name(str(nm)): float(v) for nm, v in zip(side.name, side.fpts) if pd.notna(v)})
    drafted = {normalize_name(str(nm)): float(v) for nm, v in zip(side.name, side.drafted_pct) if pd.notna(v)}
    picks = [l for ls in sd.chosen.values() for l in ls]
    cnt = Counter(i for l in picks for i in l)
    proj_l = CH._vec(sd.proj, sd.pool)
    top = CH.top_by(proj_l, sd.pool, max(len(ls) for ls in sd.chosen.values()))
    tcnt = Counter(int(i) for k in top for i in sd.pool[k])
    flags = players.set_index("pid")
    rows = []
    for pid in set(cnt) | set(tcnt):
        nm = sd.name.get(pid, "")
        f = flags.loc[pid] if pid in flags.index else None
        rows.append(dict(slate=int(dg), day=sd.day, pid=int(pid), player=nm, ours=100.0 * cnt.get(pid, 0) / len(picks), top_proj=100.0 * tcnt.get(pid, 0) / max(len(top), 1),
                         field=drafted.get(nm, 0.0), proj=sd.proj.get(pid), pub=sd.pub.get(pid), actual=real.get(nm, 0.0),
                         band=None if f is None else f.band, role=None if f is None else f.role, plan=None if f is None else float(f.plan),
                         ratio=None if f is None else float(f.ratio), p_zero=None if f is None else float(f.p_zero),
                         over_rec_fpts=None if f is None else f.over_rec_fpts, fp_p99=None if f is None else float(f.fp_p99), rec_fpts=None if f is None else f.rec_fpts,
                         games=None if f is None else int(f.games)))
    exposure = pd.DataFrame(rows)
    # the picked lineups against their own simulated scores
    ses = CH.ro_session(S.paths(dg, root).db)
    lrows = []
    try:
        ids_of = {tuple(sorted(int(p) for p in r)): int(i) for i, r in zip(sd.lineup_ids, sd.pool)}
        for cid, ls in sd.chosen.items():
            want = sorted({ids_of[l] for l in ls if l in ids_of})
            from ivan.sports.nba.contest import results as RS
            got = RS.load(ses, int(cid), want, output=S.paths(dg, root).output) if want else None      # the run's arrays, else the rows of a run before them
            for a in range(0, len(got.lineup_ids) if got is not None else 0, 400):
                for lid, fp, pay in zip(got.lineup_ids[a:a + 400], got.fpts[a:a + 400], got.payout[a:a + 400]):
                    lid = int(lid); fp = np.asarray(fp, dtype=float); pay = np.asarray(pay, dtype=float)
                    if not len(fp):
                        continue
                    k = int(np.flatnonzero(sd.lineup_ids == lid)[0])
                    score = float(sum(real.get(sd.name.get(int(i), ""), 0.0) for i in sd.pool[k]))
                    top1 = np.sort(pay)[-max(1, len(pay) // 100):].sum()
                    lrows.append(dict(slate=int(dg), day=sd.day, contest_id=int(cid), lineup_id=int(lid), actual=score, sim_mean=float(fp.mean()), sim_p50=float(np.median(fp)),
                                      sim_p90=float(np.percentile(fp, 90)), sim_p99=float(np.percentile(fp, 99)), pit=_pit(fp, score), proj=float(proj_l[k]),
                                      payout_mean=float(pay.mean()), payout_top1=float(top1 / pay.sum()) if pay.sum() > 0 else None, cash=float((pay > 0).mean())))
    except Exception as e:   # noqa: BLE001 - a slate whose sim results are gone or of another shape: the exposure still stands
        log(f"  {dg}: the picked lineups' simulated scores could not be read ({type(e).__name__}: {e})")
    finally:
        ses.close()
    return pd.DataFrame(lrows), exposure


def audit(dgs: Optional[Iterable[int]] = None, since: Optional[str] = None, until: Optional[str] = None, n: int = 1000, seed: int = 0,
          root: Optional[Path] = None, log: Log = print, params: Optional[dict] = None) -> dict:
    want = [int(d) for d in dgs] if dgs else sorted(S.held(root))
    players, lineups, exposure, skipped = [], [], [], []
    pooled: Dict[tuple, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    box = None
    for dg in want:
        day = str(S.read_meta(dg, root).get("day") or "")[:10]
        if (since and day and day < since) or (until and day and day > until):
            continue
        tok = S.use(dg)
        try:
            ses = S.session(dg, root)
            try:
                if box is None:
                    box = box_history(ses)
                out = audit_slate(ses, dg, box, n=n, seed=seed, root=root, log=log, params=params)
            finally:
                ses.close()
        except (ValueError, FileNotFoundError, DatabaseError) as e:      # a slate whose database cannot be read is skipped and listed, not the end of the audit
            skipped.append(dict(slate=dg, day=day, why=str(e))); continue
        finally:
            S.release(tok)
        players.append(out["players"]); lineups.append(out["lineups"]); exposure.append(out["exposure"])
        for k, d in out["pooled"].items():
            for kk, v in d.items():
                pooled[k][kk] += v
        log(f"{dg} {day}: {len(out['players'])} players drawn, {len(out['lineups'])} picked lineups read")
    cat = lambda xs: pd.concat([x for x in xs if len(x)], ignore_index=True) if any(len(x) for x in xs) else pd.DataFrame()      # noqa: E731
    return dict(players=cat(players), lineups=cat(lineups), exposure=cat(exposure), pooled=pooled, skipped=skipped, n=n)


# ----------------------------------------------------------------------------- the report
def by_role(out: dict) -> pd.DataFrame:
    """One row per band and role: pooled drawn against pooled real quantiles of minutes and fantasy points, and the exceedance rates."""
    pl = out["players"]; rows = []
    for (band, role), d in out["pooled"].items():
        dm = np.concatenate(d["d_min"]); df = np.concatenate(d["d_fp"]); dr = np.concatenate(d["d_raw"]); am = np.asarray(d["a_min"]); af = np.asarray(d["a_fp"])
        g = pl[(pl.band == band) & (pl.role == role) & pl.listed]
        q = lambda v, p: float(np.percentile(v, p))      # noqa: E731
        rows.append(dict(band=band, role=role, n=len(am),
                         min_d50=q(dm, 50), min_a50=q(am, 50), min_d90=q(dm, 90), min_a90=q(am, 90), min_d99=q(dm, 99), min_a99=q(am, 99), min_dmax=float(dm.max()), min_amax=float(am.max()),
                         fp_d50=q(df, 50), fp_a50=q(af, 50), fp_d90=q(df, 90), fp_a90=q(af, 90), fp_d99=q(df, 99), fp_a99=q(af, 99), fp_dmax=float(df.max()), fp_amax=float(af.max()),
                         raw_d99=q(dr, 99), fp_over_amax=float((df > af.max()).mean()), min_over_amax=float((dm > am.max()).mean()),
                         fp_under_p10=float((g.pit_fpts < 0.10).mean()), fp_over_p90=float((g.actual_fpts > g.fp_p90).mean()), fp_over_p99=float((g.actual_fpts > g.fp_p99).mean()),
                         min_over_p90=float((g.actual_min > g.min_p90).mean()), min_over_p99=float((g.actual_min > g.min_p99).mean()),
                         mean_d=float(df.mean()), mean_a=float(af.mean())))
    order = {b[0]: i for i, b in enumerate(BANDS)}
    return pd.DataFrame(rows).sort_values(by=["band", "role"], key=lambda s: s.map(order) if s.name == "band" else s).reset_index(drop=True)


def own_record(out: dict) -> pd.DataFrame:
    """Per band and role, players with MIN_GAMES+ earlier games: how often the draw beats a player's own record against how often a record falls."""
    pl = out["players"]; g = pl[pl.listed & (pl.games >= MIN_GAMES) & (pl.plan > 0)].copy()
    g["expected"] = 1.0 / (g.games + 1.0)
    g["hit_fpts"] = g.actual_fpts > g.rec_fpts; g["hit_min"] = g.actual_min > g.rec_min
    return (g.groupby(["band", "role"]).agg(n=("player", "size"), games=("games", "mean"), expected=("expected", "mean"), drawn_fpts=("over_rec_fpts", "mean"),
                                           drawn_raw=("over_rec_raw", "mean"), real_fpts=("hit_fpts", "mean"), drawn_min=("over_rec_min", "mean"), real_min=("hit_min", "mean"))
            .reset_index())


def long_nights(out: dict) -> pd.DataFrame:
    """Fantasy points a minute on nights 8+ minutes over the plan, drawn and real, against ordinary nights, by band and role."""
    pl = out["players"]; g = pl[pl.listed & (pl.plan > 0)].copy()
    g["real_long"] = g.actual_min >= g.plan + LONG
    g["real_norm"] = (g.actual_min > 0) & ~g.real_long
    rows = []
    for (band, role), x in g.groupby(["band", "role"]):
        rl = x[x.real_long]; rn = x[x.real_norm]
        rows.append(dict(band=band, role=role, n=len(x), drawn_share=float(x.long_share.mean()), real_share=float(x.real_long.mean()),
                         drawn_fppm_long=float(x.long_fp.sum() / x.long_min.sum()) if x.long_min.sum() > 0 else None,
                         real_fppm_long=float(rl.actual_fpts.sum() / rl.actual_min.sum()) if rl.actual_min.sum() > 0 else None,
                         drawn_fppm=float(x.norm_fp.sum() / x.norm_min.sum()) if x.norm_min.sum() > 0 else None,
                         real_fppm=float(rn.actual_fpts.sum() / rn.actual_min.sum()) if rn.actual_min.sum() > 0 else None,
                         drawn_fp_long=float(x.long_fp.sum() / max((x.long_share * out["n"]).sum(), 1)), real_fp_long=float(rl.actual_fpts.mean()) if len(rl) else None))
    return pd.DataFrame(rows)


def report(out: dict) -> str:
    pl = out["players"]
    if pl.empty:
        return "nothing audited" + "".join(f"\n  skipped {s['slate']} {s['day']}: {s['why']}" for s in out["skipped"])
    L = [f"Tail audit: {pl.slate.nunique()} slate(s) {pl.day.min()} to {pl.day.max()}, {int(pl.listed.sum()):,} player-games in a box score, {out['n']} worlds each, "
         f"fantasy points scaled to each player's level as the live draw does", ""]
    br = by_role(out)
    L.append("Minutes, drawn | real (pooled over the player-games of the band):")
    L.append(f"  {'band':14s} {'role':8s} {'n':>5s} {'median':>13s} {'p90':>13s} {'p99':>13s} {'max':>13s} {'real > p90':>11s} {'real > p99':>11s} {'worlds > real max':>18s}")
    for r in br.itertuples():
        L.append(f"  {r.band:14s} {r.role:8s} {r.n:5d} {r.min_d50:6.1f}|{r.min_a50:<6.1f} {r.min_d90:6.1f}|{r.min_a90:<6.1f} {r.min_d99:6.1f}|{r.min_a99:<6.1f} {r.min_dmax:6.1f}|{r.min_amax:<6.1f} "
                 f"{r.min_over_p90:11.1%} {r.min_over_p99:11.1%} {r.min_over_amax:18.2%}")
    L.append("")
    L.append("Fantasy points, drawn | real (real > p90 is 10% and real > p99 is 1% when the draw is right; under 10% and 1% means the draw's top is too high):")
    L.append(f"  {'band':14s} {'role':8s} {'n':>5s} {'mean':>13s} {'median':>13s} {'p90':>13s} {'p99':>13s} {'max':>13s} {'real < p10':>11s} {'real > p90':>11s} {'real > p99':>11s} {'worlds > real max':>18s}")
    for r in br.itertuples():
        L.append(f"  {r.band:14s} {r.role:8s} {r.n:5d} {r.mean_d:6.1f}|{r.mean_a:<6.1f} {r.fp_d50:6.1f}|{r.fp_a50:<6.1f} {r.fp_d90:6.1f}|{r.fp_a90:<6.1f} {r.fp_d99:6.1f}|{r.fp_a99:<6.1f} {r.fp_dmax:6.1f}|{r.fp_amax:<6.1f} "
                 f"{r.fp_under_p10:11.1%} {r.fp_over_p90:11.1%} {r.fp_over_p99:11.1%} {r.fp_over_amax:18.2%}")
    L.append("")
    L.append(f"A player's own record (players with {MIN_GAMES}+ earlier games; a record falls about once in games + 1 nights):")
    L.append(f"  {'band':14s} {'role':8s} {'n':>5s} {'games':>6s} {'expected':>9s} {'fpts drawn':>11s} {'unscaled':>9s} {'fpts real':>10s} {'min drawn':>10s} {'min real':>9s}")
    for r in own_record(out).itertuples():
        L.append(f"  {r.band:14s} {r.role:8s} {r.n:5d} {r.games:6.0f} {r.expected:9.1%} {r.drawn_fpts:11.1%} {r.drawn_raw:9.1%} {r.real_fpts:10.1%} {r.drawn_min:10.1%} {r.real_min:9.1%}")
    L.append("")
    g = pl[pl.listed & (pl.world_mean > 0)]
    L.append("Level scaling (level / the World's mean; every sample is multiplied by it):")
    for label, lo, hi in (("under 0.80", 0, 0.8), ("0.80 to 0.95", 0.8, 0.95), ("0.95 to 1.05", 0.95, 1.05), ("1.05 to 1.25", 1.05, 1.25), ("1.25 to 1.60", 1.25, 1.6), ("over 1.60", 1.6, 1e9)):
        x = g[(g.ratio >= lo) & (g.ratio < hi)]
        if len(x):
            L.append(f"  {label:13s} {len(x):5d} player-games ({len(x) / len(g):5.1%}); planned {x.plan.mean():4.1f} min, sits {x.p_zero.mean():4.0%} of worlds; level {x.level.mean():5.1f}, "
                     f"scored {x.actual_fpts.mean():5.1f}; drawn p99 {x.fp_p99.mean():5.1f} (unscaled {x.raw_p99.mean():5.1f})")
    L.append("")
    L.append(f"Long nights ({LONG:.0f}+ minutes over the plan): how often, and fantasy points a minute on them against ordinary nights, drawn | real:")
    L.append(f"  {'band':14s} {'role':8s} {'n':>5s} {'how often':>13s} {'fp/min long':>13s} {'fp/min usual':>13s} {'points long':>13s}")
    f2 = lambda v: "   -  " if v is None or pd.isna(v) else f"{v:6.2f}"      # noqa: E731
    f1 = lambda v: "   -  " if v is None or pd.isna(v) else f"{v:6.1f}"      # noqa: E731
    for r in long_nights(out).itertuples():
        L.append(f"  {r.band:14s} {r.role:8s} {r.n:5d} {r.drawn_share:6.1%}|{r.real_share:<6.1%} {f2(r.drawn_fppm_long)}|{f2(r.real_fppm_long).strip():<6s} {f2(r.drawn_fppm)}|{f2(r.real_fppm).strip():<6s} "
                 f"{f1(r.drawn_fp_long)}|{f1(r.real_fp_long).strip():<6s}")
    ex = out["exposure"]
    if len(ex):
        ex = ex.copy(); ex["gap"] = ex.ours - ex.field
        L.append("")
        L.append(f"Our exposure against the real field ({ex.slate.nunique()} slates; the field = the largest contest's %drafted):")
        L.append(f"  {'group':34s} {'n':>5s} {'ours':>6s} {'field':>6s} {'top proj':>9s} {'proj':>6s} {'pub':>6s} {'scored':>7s} {'minus proj':>11s} {'bench':>6s} {'ratio':>6s} {'p99':>6s} {'record':>7s}")
        groups = (("overweight (ours 15+ over the field)", ex[ex.gap >= OVERWEIGHT]), ("near the field", ex[ex.gap.abs() < OVERWEIGHT]),
                  ("underweight (15+ under)", ex[ex.gap <= -OVERWEIGHT]))
        for label, x in groups:
            x = x[x.proj.notna()]
            if not len(x):
                continue
            w = x.ours.clip(lower=0.01) if label.startswith("over") else None
            m = lambda c: float(np.average(x[c].astype(float).fillna(0), weights=w)) if w is not None else float(x[c].astype(float).mean())      # noqa: E731
            L.append(f"  {label:34s} {len(x):5d} {x.ours.mean():6.1f} {x.field.mean():6.1f} {x.top_proj.mean():9.1f} {m('proj'):6.1f} {x['pub'].astype(float).mean():6.1f} {m('actual'):7.1f} "
                     f"{m('actual') - m('proj'):+11.1f} {(x.role == 'bench').mean():6.0%} {x.ratio.astype(float).mean():6.2f} {x.fp_p99.astype(float).mean():6.1f} {x.rec_fpts.astype(float).mean():7.1f}")
        top = ex[ex.gap >= OVERWEIGHT].sort_values("gap", ascending=False).head(40)
        L.append("")
        L.append("  The 40 largest overweights:")
        L.append(f"    {'day':10s} {'player':24s} {'band':14s} {'ours':>6s} {'field':>6s} {'top proj':>9s} {'proj':>6s} {'pub':>6s} {'scored':>7s} {'ratio':>6s} {'sits':>5s} {'p99':>6s} {'record':>7s}")
        fx = lambda v, w=6, d=1: " " * (w - 1) + "-" if v is None or pd.isna(v) else f"{float(v):{w}.{d}f}"      # noqa: E731
        for r in top.itertuples():
            L.append(f"    {r.day:10s} {r.player[:24]:24s} {str(r.band or '-'):14s} {r.ours:6.1f} {r.field:6.1f} {r.top_proj:9.1f} {fx(r.proj)} {fx(r.pub)} {r.actual:7.1f} {fx(r.ratio, 6, 2)} "
                     f"{fx(None if r.p_zero is None or pd.isna(r.p_zero) else 100 * r.p_zero, 4, 0)}% {fx(r.fp_p99)} {fx(r.rec_fpts, 7)}")
    lu = out["lineups"]
    if len(lu):
        L.append("")
        L.append(f"Our picked lineups against their own simulated scores ({len(lu):,} lineup-contests on {lu.slate.nunique()} slates):")
        L.append(f"  simulated mean {lu.sim_mean.mean():.1f}, projection {lu.proj.mean():.1f}, scored {lu.actual.mean():.1f} ({lu.actual.mean() - lu.sim_mean.mean():+.1f})")
        L.append(f"  the real score fell under the simulated p10 for {(lu.pit < 0.10).mean():.0%} (10% when right), under the median for {(lu.pit < 0.5).mean():.0%} (50%), "
                 f"over the p90 for {(lu.pit > 0.90).mean():.0%} (10%), over the p99 for {(lu.pit > 0.99).mean():.1%} (1%)")
        k = lu[lu.payout_top1.notna()]
        if len(k):
            L.append(f"  of a lineup's simulated payout, {k.payout_top1.median():.0%} (median; mean {k.payout_top1.mean():.0%}) came from its best 1% of worlds; "
                     f"it cashed in {k.cash.mean():.0%} of worlds")
    if out["skipped"]:
        L.append("")
        L.append("Skipped: " + "; ".join(f"{s['slate']} {s['day']} ({s['why']})" for s in out["skipped"]))
    return "\n".join(L)
