"""
ivan.sports.nba.backtest.props

The props against what happened: is the mean we solve from a prop (projection.market.market_means) the mean of what the
player does, and the line that corrects it (projection.market.target_mean, what gamesim.prop_targets solves the game to).

    rows(since, until)        one row per priced (player, stat) of each slate's first tip record with a pin of MIN_PIN+:
                              the main line, its de-vigged P(over), the market mean, the real number (0 when he did not play)
    fit(rows)                 per stat real = a + b x market mean (least squares)
    leave_one_slate_out(rows) per stat, on slates the fit did not see: MAE and bias of the market mean, the fitted target and
                              the main line itself
    report(rows)              the text scripts/nba/prop_targets.py prints

First run (34 slates, 2026-10-23 to 11-23, 10,641 rows): a points line averages 13.0 and goes over 46% of the time, the
players averaged 13.1, and the market mean is 14.2: the solve assumes a full night and real nights include short ones
(with the minutes within 3 of the pin the line goes over 50%). The mean runs 16% high for a bench player and 6% for a
starter; one flat factor to the team's line then leaves the bench high and the stars short.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import rerun as R
from ivan.sports.nba.backtest import tips as T
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection import market as M

MIN_PIN = 8.0
BOX = {"points": "points", "rebounds": "rebounds", "assists": "assists", "fg3m": "fg3m", "steals": "steals", "blocks": "blocks"}


def rows(since: Optional[str] = None, until: Optional[str] = None, root: Optional[Path] = None, log=lambda m: None) -> pd.DataFrame:
    out = []
    base = Path(root) if root else S.SLATES_DIR
    for dg in sorted(int(p.name) for p in base.iterdir() if p.name.isdigit()):
        tips = T.tips_of(dg, root)
        if not tips:
            continue
        day = tips[0].date()
        if (since and str(day) < since) or (until and str(day) > until):
            continue
        rec = T.read_tip(dg, tips[0], root); odds = rec["odds"] if rec else None
        if odds is None or not len(odds):
            continue
        _, ses = S.open(dg)
        try:
            act = R.actuals(ses, day).drop_duplicates("player").set_index("player")
        finally:
            ses.close()
        plan = {normalize_name(str(p["name"])): (float(p.get("minutes_proj") or 0.0), str(p.get("starter") or "") in ("confirmed", "expected")) for p in rec["players"]}
        o = odds.copy(); o["player"] = o.player.map(normalize_name)
        o = o[o.market.isin(M.MARKET_TO_STAT)]
        means = M.market_means(o)
        main = o[~o.market.str.endswith("alternate")].copy()
        main["stat"] = main.market.map(M.MARKET_TO_STAT); main["_s"] = main.side.astype(str).str.lower()
        key = ["player", "stat", "sportsbook", "point"]
        first = main.drop_duplicates(key + ["_s"])
        pr = first[first._s == "over"][key + ["price"]].merge(first[first._s == "under"][key + ["price"]].rename(columns={"price": "pu"}), on=key)
        po = M.american_to_prob_array(pr.price.to_numpy(float)); pu = M.american_to_prob_array(pr.pu.to_numpy(float))
        pr["p_over"] = po / (po + pu)
        lines = pr.groupby(["player", "stat"]).agg(line=("point", "median"), p_over=("p_over", "mean"))
        n0 = len(out)
        for r in means.itertuples(index=False):
            if r.player not in plan or plan[r.player][0] < MIN_PIN or r.stat not in BOX:
                continue
            played = r.player in act.index and float(act.loc[r.player, "minutes"] or 0.0) > 0
            ln = lines.loc[(r.player, r.stat)] if (r.player, r.stat) in lines.index else None
            out.append(dict(slate=dg, day=str(day), player=r.player, stat=r.stat, pin=plan[r.player][0], starter=plan[r.player][1], mean=float(r.mean),
                            line=np.nan if ln is None else float(ln.line), p_over=np.nan if ln is None else float(ln.p_over),
                            real=float(act.loc[r.player, BOX[r.stat]] or 0.0) if played else 0.0, minutes=float(act.loc[r.player, "minutes"] or 0.0) if played else 0.0))
        log(f"slate {dg} {day}: {len(out) - n0} priced player-stats")
    return pd.DataFrame(out)


MIN_ROLE_ROWS = 100          # rows of a role before it gets its own line for a stat


def _line(g: pd.DataFrame) -> list:
    a, b = np.linalg.lstsq(np.c_[np.ones(len(g)), g["mean"]], g.real, rcond=None)[0]
    return [round(float(a), 4), round(float(b), 4)]


def fit(d: pd.DataFrame, by_role: bool = True) -> dict:
    """stat -> {"start": [a, b], "bench": [a, b]}: real = a + b x market mean, a line per role (a role with under MIN_ROLE_ROWS
    rows of the stat takes the stat's line over both). by_role False: stat -> [a, b]."""
    out = {}
    for st, g in d.groupby("stat"):
        both = _line(g)
        if not by_role:
            out[str(st)] = both; continue
        out[str(st)] = {role: (_line(g[g.starter == flag]) if int((g.starter == flag).sum()) >= MIN_ROLE_ROWS else both) for role, flag in (("start", True), ("bench", False))}
    return out


def predict(table: dict, d: pd.DataFrame) -> np.ndarray:
    cal = {"target": table}
    return np.array([M.target_mean(s, m, cal, bool(st)) for s, m, st in zip(d.stat, d["mean"], d.starter)])


def leave_one_slate_out(d: pd.DataFrame) -> pd.DataFrame:
    """Per stat and role, on slates the fit did not see: bias and MAE of the market mean, the per-stat line, the per-role lines and the main line itself."""
    parts = []
    for s in d.slate.unique():
        tr, te = d[d.slate != s], d[d.slate == s].copy()
        te["t_stat"] = predict(fit(tr, by_role=False), te); te["t_role"] = predict(fit(tr), te)
        parts.append(te)
    x = pd.concat(parts, ignore_index=True)
    x["role"] = np.where(x.starter, "starter", "bench")
    f = lambda g: pd.Series(dict(n=len(g), real=g.real.mean(), mean_bias=(g["mean"] - g.real).mean(), stat_bias=(g.t_stat - g.real).mean(), role_bias=(g.t_role - g.real).mean(),   # noqa: E731
                                 line_bias=(g.line - g.real).mean(), mean_mae=(g["mean"] - g.real).abs().mean(), stat_mae=(g.t_stat - g.real).abs().mean(),
                                 role_mae=(g.t_role - g.real).abs().mean(), line_mae=(g.line - g.real).abs().mean()))
    return pd.concat([x.groupby("stat").apply(f, include_groups=False).reset_index().assign(role="all"), x.groupby(["stat", "role"]).apply(f, include_groups=False).reset_index()],
                     ignore_index=True)[["stat", "role", "n", "real", "mean_bias", "stat_bias", "role_bias", "line_bias", "mean_mae", "stat_mae", "role_mae", "line_mae"]]


def report(d: pd.DataFrame) -> str:
    pd.set_option("display.width", 220)
    p = d[d.minutes > 0]
    L = [f"{len(d)} priced player-stats on {d.slate.nunique()} slates, {d.day.min()} to {d.day.max()}; did not play {float((d.minutes <= 0).mean()):.1%}", "",
         "The main line against what happened (players who played): the line, its de-vigged P(over), how often it went over, the market mean, the real mean"]
    card = lambda g: pd.Series(dict(n=len(g), line=g.line.mean(), p_over=g.p_over.mean(), went_over=(g.real > g.line)[g.line.notna()].mean(), market_mean=g["mean"].mean(),   # noqa: E731
                                    real=g.real.mean(), ratio=g.real.mean() / g["mean"].mean()))
    L.append(p.groupby("stat").apply(card, include_groups=False).round(3).to_string())
    L.append(p.assign(role=np.where(p.starter, "starter", "bench")).groupby(["stat", "role"]).apply(card, include_groups=False).round(3).to_string())
    pts = p[p.stat == "points"].copy()
    pts["minutes against the pin"] = pd.cut(pts.minutes - pts.pin, [-99, -8, -3, 3, 8, 99], labels=["8+ under", "3-8 under", "within 3", "3-8 over", "8+ over"])
    L += ["", "Points, by the minutes he really played against the pin", pts.groupby("minutes against the pin", observed=True).apply(card, include_groups=False).round(3).to_string()]
    L += ["", "The fit, real = a + b x market mean (a man who did not play counts as 0), a line per role:"]
    L += [f"  {k}: " + ", ".join(f"{role} {ab[0]:+.3f} + {ab[1]:.3f}x" for role, ab in v.items()) for k, v in fit(d).items()]
    L += ["The same on the nights he played alone (the target under gamesim.level_basis = played):"]
    L += [f"  {k}: " + ", ".join(f"{role} {ab[0]:+.3f} + {ab[1]:.3f}x" for role, ab in v.items()) for k, v in fit(p).items()]
    L += ["On slates the fit did not see (bias, then MAE): the market mean, one line per stat, a line per role, the main line itself", leave_one_slate_out(d).round(3).to_string(index=False)]
    return "\n".join(L)
