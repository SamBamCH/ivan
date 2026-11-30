# src/ivan/sports/nba/backtest/field_dist.py
"""
One contest's real field against the field the sim drew for it, as distributions over lineups (the backtest's contest
panel; terminal: scripts/nba/backtest_field_dist.py).

  real        the contest's derived field (data/nba/derived/contests/<id>, from a FINAL standings export: one row per
              unique lineup with its copies and DraftKings' points)
  predicted   the field the sim scored our candidates against in that contest: the newest sim run's artifact
              (data/nba/slates/<dg>/output/sim/<stamp>/contest_<id>.npz, the two-group field's unique lineups and their
              copies). Only scripts/nba/sim.py writes it, so it is the field as predicted before lock.

Both fields are measured with the same per-player numbers, so a gap is a gap between the lineups and not between yardsticks,
and every entry counts once (a lineup entered five times counts five times):

  salary      salary used (the capture's salaries)
  proj        the lineup's total under our last projection before lock (standings.projection_at_lock)
  own         the eight players' summed ownership, each player's ownership being the REAL field's (counted from its lineups)
  points      points scored: the real field's are DraftKings' own; the predicted field's lineups are scored with what the
              players did (DraftKings' points for anyone the real field rostered, the box score for the rest, 0 for a
              player with neither). The real field late-swaps a player ruled out after lock and the predicted one cannot.
  copies      entries by how many entries share their lineup, both fields cut to the same number of entries (duplication
              grows with size)
  team        the most players a lineup takes from one team

Per chart: the two histograms on shared bins (shares of entries; the ends collect what lies beyond them), mean and
10-50-90 of each, and `gap` = the share of entries that would have to move to another bin to make the two match (half the
summed absolute difference). Beside the charts: the players whose ownership in the predicted field was furthest from the
real field's.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ivan.sports.nba import slates as S
from ivan.sports.nba.data_clean import standings as SD
from ivan.sports.nba.names import normalize_name

SALARY_CAP = 50000
MAX_BINS = 22
TAIL = 0.005                     # the share of entries each end bin may collect from beyond it
COPY_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 25, "11-25"), (26, 10 ** 9, "26+")]
TEAM_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 8, "5+")]
STEPS = dict(salary=100.0, proj=2.5, own=10.0, points=5.0)
LABELS = dict(salary="salary used", proj="projected points", own="summed ownership", points="points scored",
              copies="copies of the lineup", team="most players from one team")
NOTES = dict(salary="the capture's salaries", proj="our last projection before lock", own="each player's ownership in the real field, summed over the eight",
             points="real: DraftKings' points · predicted: its lineups scored with what the players did",
             copies="entries by how many entries share their lineup, both fields at the same size", team="")


# ----------------------------------------------------------------------------- the two fields
def sim_field(dg: int, cid: int, sim_root: Optional[Path] = None) -> Optional[dict]:
    """The field the newest sim run drew for the contest: {lineups (unique x 8 player ids), copies, stamp, meta}; None when no
    run of the slate kept an artifact for it."""
    base = Path(sim_root) if sim_root is not None else S.paths(int(dg)).output / "sim"
    if not base.is_dir():
        return None
    for d in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
        npz = d / f"contest_{int(cid)}.npz"
        if not npz.exists():
            continue
        z = np.load(npz, allow_pickle=True)
        lu = z["lineup_players"].astype(np.int64)
        if lu.ndim != 2 or not len(lu):
            continue
        js = npz.with_suffix(".json")
        meta = json.loads(js.read_text()) if js.exists() else {}
        return dict(lineups=lu, copies=z["dupes"].astype(np.int64), stamp=d.name, meta=meta)
    return None


def real_field(cid: int, derived_dir: Path = SD.DERIVED_DIR) -> Optional[dict]:
    """The contest's derived field when it came from a final export: {lineups, copies, points, players (players.csv), meta}."""
    if not (Path(derived_dir) / str(int(cid)) / "field.json").exists() or not SD.derived_is_final(int(cid), derived_dir):
        return None
    L, P, meta = SD.load_field(int(cid), derived_dir)
    if L is None or not len(L):
        return None
    return dict(lineups=L[[f"p{j}" for j in range(1, 9)]].to_numpy(dtype=np.int64), copies=L.copies.to_numpy(dtype=np.int64),
                points=L.points.to_numpy(dtype=float), players=P, meta=meta or {})


def player_table(session: Session, dg: int, real: dict) -> Dict[int, dict]:
    """player id -> {name, team, salary, proj, act}: the capture the field was derived from (name, team, salary), our last
    projection before lock, and what he scored (DraftKings' points from the export's player table, else the box score)."""
    from ivan.core import archive
    from ivan.sports.nba.backtest import validation as V
    cap_id = real["meta"].get("capture_id")
    cap = session.get(archive.ArchivedSlate, int(cap_id)) if cap_id is not None else None
    rows = archive.load_blobs(session, int(cap_id)).get("players", []) if cap is not None else []
    proj = SD.projection_at_lock(session, int(dg))
    pm = {int(i): float(v) for i, v in proj.fpts_mean.items() if v == v} if len(proj) else {}
    dk = {}
    P = real.get("players")
    if P is not None and len(P) and "id" in P and "fpts" in P:
        dk = {int(i): float(f) for i, f in zip(P.id, P.fpts) if i == i and f == f}
    box = {}
    if cap is not None and cap.lock is not None:
        act = V.actuals_for(session, cap.lock.date())
        box = {normalize_name(n): float(f) for n, f in zip(act.player_name, act.fpts_act) if f == f}
    shown = {int(i): str(n) for i, n in zip(P.id, P.name) if i == i} if P is not None and len(P) and "id" in P and "name" in P else {}
    out = {}
    for r in rows:
        if r.get("id") is None:
            continue
        i = int(r["id"])
        a = dk.get(i, box.get(normalize_name(r.get("name") or "")))
        out[i] = dict(name=shown.get(i) or r.get("name"), team=str(r.get("team") or "").upper() or None, salary=int(float(r.get("salary") or 0)), proj=pm.get(i), act=a)
    return out


# ----------------------------------------------------------------------------- numbers
def _wq(v: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(v, kind="stable")
    cw = np.cumsum(w[order]) / float(w.sum())
    return float(v[order][min(len(v) - 1, int(np.searchsorted(cw, q)))])


def _stats(v: np.ndarray, w: np.ndarray) -> dict:
    return dict(mean=float(np.average(v, weights=w)), p10=_wq(v, w, 0.10), p50=_wq(v, w, 0.50), p90=_wq(v, w, 0.90))


def _fmt(key: str, x: float) -> str:
    if key == "salary":
        return f"{x / 1000:.1f}k"
    return f"{x:.1f}".rstrip("0").rstrip(".")


def histogram(key: str, a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray, step: float, mark: Optional[float] = None) -> dict:
    """The two series on shared bins of width `step` (doubled until at most MAX_BINS), from the lower to the upper TAIL
    quantile of either; what lies beyond is counted in the end bins (labelled ≤ / ≥). `mark` is a value to draw a line at."""
    lo = min(_wq(a, wa, TAIL), _wq(b, wb, TAIL)); hi = max(_wq(a, wa, 1 - TAIL), _wq(b, wb, 1 - TAIL))
    while True:
        l0 = float(np.floor(lo / step) * step); h0 = float(np.floor(hi / step) * step) + step
        n = int(round((h0 - l0) / step))
        if n <= MAX_BINS:
            break
        step *= 2
    edges = l0 + step * np.arange(n + 1)
    top = np.nextafter(edges[-1], -np.inf)
    ha, _ = np.histogram(np.clip(a, edges[0], top), bins=edges, weights=wa)
    hb, _ = np.histogram(np.clip(b, edges[0], top), bins=edges, weights=wb)
    ha = ha / float(wa.sum()); hb = hb / float(wb.sum())
    below = bool((a < edges[0]).any() or (b < edges[0]).any()); above = bool((a >= edges[-1]).any() or (b >= edges[-1]).any())
    bins = []
    for k in range(n):
        label = _fmt(key, float(edges[k]))
        if k == 0 and below:
            label = "≤" + _fmt(key, float(edges[1]))
        elif k == n - 1 and above:
            label = "≥" + label
        bins.append(dict(label=label, lo=float(edges[k]), hi=float(edges[k + 1]), real=float(ha[k]), pred=float(hb[k])))
    out = dict(bins=bins, ymax=float(max(ha.max(), hb.max())) or 1.0, gap=float(0.5 * np.abs(ha - hb).sum()), real=_stats(a, wa), pred=_stats(b, wb),
               every=max(1, int(np.ceil(n / 8))), mark_at=None, mark=mark)
    if mark is not None and mark == mark:
        out["mark_at"] = float(np.clip((float(mark) - edges[0]) / step, 0.0, n))
    return out


def bucketed(a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray, buckets: list) -> dict:
    """The two series over named integer buckets [(lo, hi, label)]."""
    ha = np.array([wa[(a >= lo) & (a <= hi)].sum() for lo, hi, _ in buckets], dtype=float) / float(wa.sum())
    hb = np.array([wb[(b >= lo) & (b <= hi)].sum() for lo, hi, _ in buckets], dtype=float) / float(wb.sum())
    bins = [dict(label=lab, lo=lo, hi=hi, real=float(x), pred=float(y)) for (lo, hi, lab), x, y in zip(buckets, ha, hb)]
    return dict(bins=bins, ymax=float(max(ha.max(), hb.max())) or 1.0, gap=float(0.5 * np.abs(ha - hb).sum()), real=_stats(a.astype(float), wa),
                pred=_stats(b.astype(float), wb), every=1, mark_at=None, mark=None)


def _resized(copies: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """The copies per unique lineup after `m` of the field's entries are drawn without replacement (zeros dropped)."""
    n = int(copies.sum())
    if m >= n:
        return copies
    pick = rng.choice(n, size=int(m), replace=False)
    c = np.bincount(np.searchsorted(np.cumsum(copies), pick, side="right"), minlength=len(copies))
    return c[c > 0]


def _lookup(ids: np.ndarray, table: Dict[int, dict], field: str, default: float = 0.0) -> np.ndarray:
    """ids (lineups x 8) -> the players' `field`, `default` where a player has none."""
    u, inv = np.unique(ids, return_inverse=True)
    vals = np.array([float(v) if (v := (table.get(int(i)) or {}).get(field)) is not None else default for i in u], dtype=float)
    return vals[inv.reshape(ids.shape)]


def _team_max(ids: np.ndarray, table: Dict[int, dict]) -> np.ndarray:
    u, inv = np.unique(ids, return_inverse=True)
    teams = sorted({(table.get(int(i)) or {}).get("team") or f"?{int(i)}" for i in u})
    code = {t: k for k, t in enumerate(teams)}
    t = np.array([code[(table.get(int(i)) or {}).get("team") or f"?{int(i)}"] for i in u])[inv.reshape(ids.shape)]
    out = np.zeros(len(ids), dtype=np.int64)
    for k in range(len(teams)):
        out = np.maximum(out, (t == k).sum(axis=1))
    return out


def ownership(ids: np.ndarray, copies: np.ndarray) -> Dict[int, float]:
    """player id -> % of the field's entries holding him."""
    u, inv = np.unique(ids, return_inverse=True)
    c = np.bincount(inv.ravel(), weights=np.repeat(copies.astype(float), ids.shape[1]), minlength=len(u))
    return {int(i): 100.0 * float(x) / float(copies.sum()) for i, x in zip(u, c)}


def compare(real: dict, pred: dict, players: Dict[int, dict], cash_line: Optional[float] = None, seed: int = 0, top: int = 10) -> dict:
    """The charts and the ownership misses for one contest. `real` and `pred` carry lineups (unique x 8 ids) and copies; `real`
    also the lineups' points. `players` is player_table's {id: {name, team, salary, proj, act}}."""
    ra, rw = real["lineups"], real["copies"].astype(float)
    pa, pw = pred["lineups"], pred["copies"].astype(float)
    own_real, own_pred = ownership(ra, real["copies"]), ownership(pa, pred["copies"])
    table = {i: dict(p, own=own_real.get(i, 0.0)) for i, p in players.items()}
    for i in set(own_real) | set(own_pred):
        table.setdefault(i, dict(name=str(i), team=None, salary=None, proj=None, act=None, own=own_real.get(i, 0.0)))
    charts = []

    def add(key, h):
        charts.append(dict(h, key=key, label=LABELS[key], note=NOTES[key]))

    for key, field in (("salary", "salary"), ("proj", "proj"), ("own", "own")):
        add(key, histogram(key, _lookup(ra, table, field).sum(axis=1), rw, _lookup(pa, table, field).sum(axis=1), pw, STEPS[key]))
    rp = np.asarray(real.get("points"), dtype=float) if real.get("points") is not None else None
    if rp is not None and np.isfinite(rp).any():
        ok = np.isfinite(rp)
        add("points", histogram("points", rp[ok], rw[ok], _lookup(pa, table, "act").sum(axis=1), pw, STEPS["points"], mark=cash_line))
    rng = np.random.default_rng(seed)
    m = int(min(rw.sum(), pw.sum()))
    rc, pc = _resized(real["copies"], m, rng), _resized(pred["copies"], m, rng)
    cop = bucketed(rc, rc.astype(float), pc, pc.astype(float), COPY_BINS)
    cop.update(entries=m, real_dup=float(rc[rc > 1].sum() / rc.sum()), pred_dup=float(pc[pc > 1].sum() / pc.sum()), real_max=int(rc.max()), pred_max=int(pc.max()))
    add("copies", cop)
    add("team", bucketed(_team_max(ra, table), rw, _team_max(pa, table), pw, TEAM_BINS))
    ids = sorted(set(own_real) | set(own_pred))
    diff = np.array([own_pred.get(i, 0.0) - own_real.get(i, 0.0) for i in ids])
    order = np.argsort(-np.abs(diff))[:top]
    misses = [dict(name=table[ids[k]].get("name") or str(ids[k]), team=table[ids[k]].get("team"), salary=table[ids[k]].get("salary"),
                   real=own_real.get(ids[k], 0.0), pred=own_pred.get(ids[k], 0.0), diff=float(diff[k]), act=table[ids[k]].get("act")) for k in order]
    used = {int(i) for i in np.unique(pa)}
    return dict(charts=charts, misses=misses, own_players=len(ids), own_mae=float(np.abs(diff).mean()) if len(diff) else None,
                real_entries=int(rw.sum()), pred_entries=int(pw.sum()), real_unique=int(len(ra)), pred_unique=int(len(pa)),
                unscored=sorted(str(table[i].get("name") or i) for i in used if table[i].get("act") is None),
                unprojected=sorted(str(table[i].get("name") or i) for i in (used | {int(x) for x in np.unique(ra)}) if table[i].get("proj") is None))


def contest_field_dist(session: Session, dg: int, cid: int, derived_dir: Path = SD.DERIVED_DIR, sim_root: Optional[Path] = None,
                       cash_line: Optional[float] = None, seed: int = 0) -> dict:
    """The contest's real field against the sim's: compare()'s result with `ok` True, the sim run (stamp, when, worlds, sampler)
    and the contest's name; or {ok: False, why} when one of the two fields is not on file."""
    real = real_field(int(cid), derived_dir)
    if real is None:
        return dict(ok=False, why="no real field on file: the contest has no derived field from a final standings export "
                                  "(scripts/nba/standings.py scrape, then derive)")
    pred = sim_field(int(dg), int(cid), sim_root)
    if pred is None:
        return dict(ok=False, why="no predicted field on file: no sim run of this slate kept an artifact for this contest "
                                  f"(slates/{int(dg)}/output/sim/<stamp>/contest_{int(cid)}.npz; the contest was not simmed here)")
    out = compare(real, pred, player_table(session, int(dg), real), cash_line=cash_line, seed=seed)
    meta = pred["meta"]
    try:
        when = datetime.strptime(pred["stamp"], "%Y%m%d-%H%M%S")
    except ValueError:
        when = None
    out.update(ok=True, contest_id=int(cid), name=real["meta"].get("name"), run=pred["stamp"], run_at=when, worlds=meta.get("n_sims"),
               sampler={k: v for k, v in (meta.get("sampler") or {}).items() if k in ("optimizer_share", "sigma_provider", "sigma_personal", "sigma_casual", "providers", "fitted_at")})
    return out


# ----------------------------------------------------------------------------- the terminal's view
def format_text(out: dict, width: int = 30) -> str:
    if not out.get("ok"):
        return out.get("why", "nothing to show")
    lines: List[str] = []
    w = lines.append
    w(f"{out['name']} ({out['contest_id']}): real field {out['real_entries']:,} entries in {out['real_unique']:,} lineups; "
      f"predicted {out['pred_entries']:,} in {out['pred_unique']:,} (sim run {out['run']}, {out['worlds']} worlds)")
    if out["sampler"]:
        w("  sampler: " + ", ".join(f"{k} {v}" for k, v in out["sampler"].items()))
    for c in out["charts"]:
        w("")
        r, p = c["real"], c["pred"]
        w(f"{c['label']}" + (f" ({c['note']})" if c["note"] else "") + f": gap {100 * c['gap']:.0f}% of entries")
        w(f"  real      mean {_fmt(c['key'], r['mean'])}  10-50-90 {_fmt(c['key'], r['p10'])} · {_fmt(c['key'], r['p50'])} · {_fmt(c['key'], r['p90'])}")
        w(f"  predicted mean {_fmt(c['key'], p['mean'])}  10-50-90 {_fmt(c['key'], p['p10'])} · {_fmt(c['key'], p['p50'])} · {_fmt(c['key'], p['p90'])}")
        if c["key"] == "copies":
            w(f"  at {c['entries']:,} entries each: duplicated real {100 * c['real_dup']:.0f}% / predicted {100 * c['pred_dup']:.0f}%, most copies {c['real_max']} / {c['pred_max']}")
        if c.get("mark") is not None:
            w(f"  the real cash line: {c['mark']:g}")
        for b in c["bins"]:
            w(f"  {b['label']:>8}  real {100 * b['real']:5.1f}% {'#' * int(round(width * b['real'] / c['ymax'])):<{width}}  predicted {100 * b['pred']:5.1f}% {'#' * int(round(width * b['pred'] / c['ymax']))}")
    w("")
    w(f"ownership, predicted minus real (mean absolute gap {out['own_mae']:.1f} points over the {out['own_players']} players either field rostered); the largest:")
    for m in out["misses"]:
        w(f"  {str(m['name'])[:24]:24} {str(m['team'] or ''):4} real {m['real']:5.1f}%  predicted {m['pred']:5.1f}%  {m['diff']:+6.1f}"
          + (f"   scored {m['act']:.1f}" if m.get("act") is not None else ""))
    if out["unscored"]:
        w(f"no points on file for {len(out['unscored'])} player(s) of the predicted field (counted 0): " + ", ".join(out["unscored"][:12]))
    if out["unprojected"]:
        w(f"no projection at lock for {len(out['unprojected'])} rostered player(s) (counted 0): " + ", ".join(out["unprojected"][:12]))
    return "\n".join(lines) + "\n"
