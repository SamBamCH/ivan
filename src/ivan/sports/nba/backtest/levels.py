# src/ivan/sports/nba/backtest/levels.py
"""
The gate behind config gamesim.level_basis and gamesim.priced_play: what a player's level is the mean of, and how often the
draw sits a man against how often he really sat.

Why (2026-12-02, Santi Aldama, $3,400): the mapping had him at 19 minutes and 20.7 fantasy points, the draw sat him in 41% of
the worlds (the 35% bench scratch chance by salary on top of his cut history), and both his prop targets and the pull toward
the public number were means over EVERY world, so the worlds he played were pushed to 31 points: more than he has scored in a
game. The contest sim paid for that tail and the chooser put him in 62% of the entries. He had a points prop; of 1,261
no-status bench players with one, 16 did not play.

    sits(since, until)                    one row per pinned player (8+ minutes, his team played) of each slate's first tip record:
                                          priced (a points prop in the record), role, status, salary, the mapping's p_out and p_cut,
                                          whether he played and for how long
    collect(session_of, dgs, variants)    every slate rerun from its first tip record once per variant (the World's parameters:
                                          level_basis, priced_play), the level applied the way the live draw applies it
                                          (worlds.level_ratio with the record's public number, no hand pins); one row per player
                                          and variant: the share of the worlds he sat, his mean over every world and over the worlds
                                          he played, the top of his draw (p90, p99) and what happened
    report(rows)                          the text scripts/nba/played_levels.py prints: sat (drawn against real) by group, bias and
                                          MAE of the mean, the played mean against what he scored when he played, the drawn top
                                          against the real top, and the selected tail (per slate the largest gaps of ours over the
                                          public, the cheap players with the highest drawn p90 for the price), then one by one
    VARIANTS                              now (all, no priced play), played, played+priced, played+priced+status (and a questionable
                                          man scratched as often as questionable men sat)

Nothing is written; the rerun reads nothing dated after the tip but the actuals.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import rerun as R
from ivan.sports.nba.backtest import tips as T
from ivan.sports.nba.gamesim import world as W
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection import worlds as WS

MIN_PIN = 8.0
PRICED_PLAY = 0.987          # 1,245 of 1,261 no-status bench players with a points prop played (47 slates, 2026-10-23 to 12-02)
STATUS_SCRATCH = {"Q": {"start": 0.15, "bench": 0.45}, "GTD": {"start": 0.15, "bench": 0.45}}     # 65 questionable starters sat 15%, 59 off the bench 46% (the same slates)
VARIANTS = {"now": dict(level_basis="all", priced_play=None, status_scratch=None), "played": dict(level_basis="played", priced_play=None, status_scratch=None),
            "played+priced": dict(level_basis="played", priced_play=PRICED_PLAY, status_scratch=None),
            "played+priced+status": dict(level_basis="played", priced_play=PRICED_PLAY, status_scratch=STATUS_SCRATCH)}
POINTS_MARKETS = ("player_points", "player_points_alternate")


def _priced(odds) -> set:
    if odds is None or not len(odds):
        return set()
    o = odds[odds.market.isin(POINTS_MARKETS)]
    return set(o.player.map(normalize_name))


def _starter(p: dict) -> bool:
    return str(p.get("starter") or "") in ("confirmed", "expected")


def _status(p: dict) -> str:
    s = str(p.get("status") or "").strip().upper()
    return "none" if s in W.NO_STATUS else s


def sits(since: Optional[str] = None, until: Optional[str] = None, root: Optional[Path] = None) -> pd.DataFrame:
    out: List[dict] = []
    base = Path(root) if root else S.SLATES_DIR
    for dg in sorted(int(p.name) for p in base.iterdir() if p.name.isdigit()):
        tips = T.tips_of(dg, root)
        if not tips:
            continue
        day = tips[0].date()
        if (since and str(day) < since) or (until and str(day) > until):
            continue
        rec = T.read_tip(dg, tips[0], root)
        if rec is None:
            continue
        priced = _priced(rec["odds"])
        if not priced:
            continue
        _, ses = S.open(dg)
        try:
            act = R.actuals(ses, day).drop_duplicates("player").set_index("player")
        finally:
            ses.close()
        played_teams = set(act.team)
        for p in rec["players"]:
            pin = float(p.get("minutes_proj") or 0.0)
            if pin < MIN_PIN or p.get("team") not in played_teams:
                continue
            nm = normalize_name(str(p["name"]))
            mins = float(act.loc[nm, "minutes"] or 0.0) if nm in act.index else 0.0
            out.append(dict(dg=dg, day=str(day), name=nm, pin=pin, starter=_starter(p), status=_status(p), salary=float(p.get("salary") or 0.0),
                            p_out=float(p.get("p_out") or 0.0), p_cut=p.get("p_cut"), priced=nm in priced, minutes=mins, played=mins > 0))
    return pd.DataFrame(out)


def collect(session_of: Callable, dgs: Iterable[int], variants: Optional[Dict[str, dict]] = None, n: int = 300, seed: int = 0, log=print) -> pd.DataFrame:
    """session_of(dg) -> a session on that slate. One row per variant and player the plan had at MIN_PIN minutes or more whose team played."""
    variants = variants or VARIANTS
    weight = WS.public_weight()
    rows: List[dict] = []
    for dg in dgs:
        tip = T.tips_of(dg)[0]; rec = T.read_tip(dg, tip)
        by = {normalize_name(str(p["name"])): p for p in rec["players"]}
        priced = _priced(rec["odds"])
        pubs = {nm: float(p["pub_fpts"]) for nm, p in by.items() if p.get("pub_fpts") and p.get("pub_source") != WS.OURS_AS_PUBLIC}
        # a public number built from history is a mean over every night (worlds.all_nights_pubs); a record from before pub_source: no points prop
        nights = {nm for nm, p in by.items() if (p.get("pub_source") in WS.PUB_ALL_NIGHTS if p.get("pub_source") else nm not in priced)}
        k = 0
        for v, params in variants.items():
            sess = session_of(dg)
            try:
                r = R.rerun(sess, dg, n=n, seed=seed, log=lambda *a: None, write=False, params=dict(params))
                w = r["world"]; day = pd.Timestamp(r["meta"]["day"]).date()
                act = R.actuals(sess, day).drop_duplicates("player").set_index("player")
            except Exception as e:   # noqa: BLE001 - a slate without a usable record: said, skipped
                log(f"slate {dg} {v}: skipped ({type(e).__name__}: {e})"); continue
            finally:
                sess.close()
            played_teams = set(act.team)
            mins = w.stats["minutes"]
            for j, nm in enumerate(w.names):
                p = by.get(nm)
                if p is None or float(p.get("minutes_proj") or 0.0) < MIN_PIN or p.get("team") not in played_teams:
                    continue
                x = w.fpts[:, j].astype(float); m = mins[:, j]
                x = x * WS.level_ratio(nm, x, m, {}, pubs, weight, basis=params["level_basis"], all_nights=nights)
                on = m > 0
                am = float(act.loc[nm, "minutes"] or 0.0) if nm in act.index else 0.0
                actual = float(act.loc[nm, "dk_fpts"] or 0.0) if am > 0 else 0.0
                rows.append(dict(variant=v, dg=int(dg), day=str(day), name=nm, team=p.get("team"), pin=float(p["minutes_proj"]), starter=_starter(p), status=_status(p),
                                 salary=float(p.get("salary") or 0.0), priced=nm in priced, p_out=float(p.get("p_out") or 0.0), own=float(p.get("ownership") or 0.0),
                                 pub=pubs.get(nm), published=p.get("fpts_mean"), sat=float(1.0 - on.mean()), mean=float(x.mean()),
                                 mean_played=float(x[on].mean()) if on.any() else np.nan, min_played=float(m[on].mean()) if on.any() else np.nan,
                                 p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)), top=float(x.max()),
                                 actual=actual, minutes=am, played=am > 0))
                k += 1
        log(f"slate {dg} ({tip:%m-%d}): {k} rows")
    return pd.DataFrame(rows)


def _group(d: pd.DataFrame) -> pd.Series:
    b = d.status == "none"
    return pd.Series(np.select([d.starter & b, ~d.starter & b & d.priced, ~d.starter & b & ~d.priced, ~b], ["starter", "bench, priced", "bench, unpriced", "has a status"], "?"),
                     index=d.index)


def card(g: pd.DataFrame) -> pd.Series:
    p = g[g.played]
    return pd.Series(dict(n=len(g), sat_drawn=g.sat.mean(), sat_real=1.0 - g.played.mean(), mean=g["mean"].mean(), real=g.actual.mean(), bias=(g["mean"] - g.actual).mean(),
                          mae=(g["mean"] - g.actual).abs().mean(), when_plays=g.mean_played.mean(), real_when_played=p.actual.mean() if len(p) else np.nan,
                          over_p90=(g.actual > g.p90).mean(), over_p99=(g.actual > g.p99).mean(), high10=((g["mean"] - g.actual) >= 10).mean()))


def selected(d: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Per slate and variant the k largest gaps of our mean over the public number (what an optimiser reaches for), one row each."""
    x = d[d["pub"].notna()].assign(gap=lambda t: t["mean"] - t["pub"])
    return x.sort_values("gap", ascending=False).groupby(["variant", "dg"]).head(k)


def boom(d: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Per slate and variant the k cheap players (salary 4,500 or less) whose drawn 90th percentile is highest for the price: the
    tail a top-heavy contest pays for."""
    x = d[d.salary.between(1, 4500)].assign(reach=lambda t: t.p90 / (t.salary / 1000.0))
    return x.sort_values("reach", ascending=False).groupby(["variant", "dg"]).head(k)


def _tail_card(g: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(n=len(g), own=g.own.mean(), salary=g.salary.mean(), public=g["pub"].mean(), mean=g["mean"].mean(), when_plays=g.mean_played.mean(), p90=g.p90.mean(),
                          real=g.actual.mean(), bias=(g["mean"] - g.actual).mean(), sat_drawn=g.sat.mean(), sat_real=1 - g.played.mean(), over_p90=(g.actual > g.p90).mean(),
                          high10=((g["mean"] - g.actual) >= 10).mean()))


def report(d: pd.DataFrame, list_top: int = 25) -> str:
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    d = d.assign(group=_group(d))
    order = list(dict.fromkeys(d.variant))
    L = [f"{d[d.variant == order[0]].shape[0]} player-games (pin {MIN_PIN:g}+) on {d.dg.nunique()} slates, {d.day.min()} to {d.day.max()}; variants: {', '.join(order)}", "",
         "Fantasy points by group: sat = the share of worlds / nights with no minutes; mean = over every world; when_plays = over the worlds he plays;",
         "over_p90 / over_p99 = how often he scored above the drawn 90th / 99th percentile (10% / 1% when the top of the draw is right); high10 = our mean 10+ over what he scored"]
    allrow = d.groupby("variant", sort=False).apply(card, include_groups=False).assign(group="all").reset_index().set_index(["group", "variant"])
    L.append(pd.concat([d.groupby(["group", "variant"], sort=False).apply(card, include_groups=False).sort_index(level=0, sort_remaining=False), allrow]).round(3).to_string())
    b = d[d.group == "bench, priced"]
    L += ["", "Priced bench by the mapping's scratch chance (p_out)", b.groupby(["p_out", "variant"], sort=True).apply(card, include_groups=False).round(3).to_string()]
    for title, f in (("The 5 largest gaps of ours over the public per slate", selected), ("The 5 cheap players per slate with the highest drawn p90 for the price", boom)):
        L += ["", title, f(d).groupby("variant", sort=False).apply(_tail_card, include_groups=False).round(2).to_string()]
    now = d[d.variant == order[0]].assign(inflate=lambda t: t.mean_played - t["pub"].fillna(t.mean_played))
    worst = now[now.sat >= 0.15].sort_values("inflate", ascending=False).head(list_top)
    cols = ["day", "name", "salary", "pin", "priced", "p_out", "sat", "pub", "mean", "mean_played", "p90", "actual", "minutes", "own"]
    L += ["", f"One by one, the {list_top} players the '{order[0]}' draw sits in 15%+ of the worlds whose played-worlds mean is furthest over the public number",
          worst[cols].round(2).to_string(index=False)]
    if len(order) > 1:
        m = worst[["dg", "name"]].merge(d[d.variant == order[-1]], on=["dg", "name"], how="left")
        L += ["", f"The same players under '{order[-1]}'", m[cols].round(2).to_string(index=False)]
    return "\n".join(L)
