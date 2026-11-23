# src/ivan/sports/nba/backtest/blend.py
"""
How much of the gap between the World's fantasy mean and the public projection is ours (config projection.public_weight,
projection.worlds.blended): the gate behind the number.

    collect(session_of, dgs, n, seed, log)   every slate rerun from its first tip record (backtest.rerun, nothing written): one row per
                                             player who has a box score that day: ours (the World's mean), pub (the tip record's
                                             pub_fpts), actual (DK points scored), salary, own (the field's ownership at the tip)
    report(rows, weights)                    {slope, const, by_slate, held_out, weights, gaps, top}: the least-squares slope of
                                             (actual - pub) on (ours - pub) pooled and per slate, the MAE with the weight fitted
                                             on the other slates, the MAE and bias at each weight, the bias by gap bucket, and the
                                             top players by value per slate under each weight (what a lineup builder would pick)

The World drawn here is the model's own number: the rerun never applies the blend, so this measures the weight, it does not
assume it.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from ivan.sports.nba.backtest import rerun as R
from ivan.sports.nba.backtest import tips as T
from ivan.sports.nba.names import normalize_name

GAP_EDGES = [-50.0, -3.0, -1.0, 1.0, 3.0, 50.0]
TOP_N = 15


def collect(session_of: Callable, dgs: Iterable[int], n: int = 300, seed: int = 0, log=print) -> pd.DataFrame:
    """session_of(dg) -> a session on that slate (ivan.sports.nba.slates.open's second value)."""
    rows: List[dict] = []
    for dg in dgs:
        sess = session_of(dg)
        try:
            r = R.rerun(sess, dg, n=n, seed=seed, log=lambda *a: None, write=False)
            w = r["world"]; day = pd.Timestamp(r["meta"]["day"]).date()
            act = R.actuals(sess, day).drop_duplicates("player").set_index("player")
        except Exception as e:   # noqa: BLE001 - a slate without a usable record: said, skipped
            log(f"slate {dg}: skipped ({type(e).__name__}: {e})"); continue
        finally:
            sess.close()
        rec = T.read_tip(dg, T.tips_of(dg)[0])
        pub = {normalize_name(str(p["name"])): p for p in rec["players"]}
        k = 0
        for j, nm in enumerate(w.names):
            p = pub.get(nm)
            if p is None or nm not in act.index or not p.get("pub_fpts") or not p.get("salary") or not (p.get("minutes_proj") or 0) > 0:
                continue
            rows.append(dict(dg=int(dg), day=str(day), name=nm, ours=float(w.fpts[:, j].mean()), pub=float(p["pub_fpts"]), actual=float(act.loc[nm, "dk_fpts"]),
                             salary=float(p["salary"]), own=float(p.get("ownership") or 0.0)))
            k += 1
        log(f"slate {dg} ({day}): {k} players")
    return pd.DataFrame(rows)


def _slope(d: pd.DataFrame) -> tuple:
    A = np.c_[d.ours - d.pub, np.ones(len(d))]
    b, c = np.linalg.lstsq(A, (d.actual - d.pub).to_numpy(), rcond=None)[0]
    return float(b), float(c)


def report(d: pd.DataFrame, weights: Sequence[float] = (1.0, 0.75, 0.6, 0.5, 0.0)) -> Dict:
    slope, const = _slope(d)
    by_slate = []; held = []
    for dg, x in d.groupby("dg"):
        rest = d[d.dg != dg]
        b_out = _slope(rest)[0] if rest.dg.nunique() else slope
        by_slate.append(dict(dg=int(dg), n=len(x), slope=_slope(x)[0]))
        held.append(np.abs(x["pub"] + b_out * (x.ours - x["pub"]) - x.actual).to_numpy())
    est = lambda w: d["pub"] + w * (d.ours - d["pub"])
    gap = pd.cut(d.ours - d["pub"], GAP_EDGES)
    out = dict(n=len(d), slates=int(d.dg.nunique()), slope=slope, const=const, by_slate=by_slate,
               held_out=dict(ours=float(np.abs(d.ours - d.actual).mean()), fitted=float(np.concatenate(held).mean()) if held else None),
               weights=[dict(weight=w, mae=float(np.abs(est(w) - d.actual).mean()), bias=float((est(w) - d.actual).mean())) for w in weights],
               gaps=[], top=[])
    for b, x in d.groupby(gap, observed=True):
        row = dict(gap=str(b), n=len(x), own=float(x.own.mean()), actual=float(x.actual.mean()), pub_bias=float((x["pub"] - x.actual).mean()))
        for w in weights:
            row[f"bias_{w:g}"] = float((x["pub"] + w * (x.ours - x["pub"]) - x.actual).mean())
        out["gaps"].append(row)
    for w in weights:
        e = est(w); t = d.assign(e=e, v=e / (d.salary / 1000.0)).sort_values("v", ascending=False).groupby("dg").head(TOP_N)
        out["top"].append(dict(weight=w, projected=float(t.e.mean()), scored=float(t.actual.mean()), own=float(t.own.mean()),
                               value=float((t.actual / (t.salary / 1000.0)).mean())))
    return out
