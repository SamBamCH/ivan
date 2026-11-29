# src/ivan/sports/nba/contest/results.py
"""
A sim run's results for EVERY candidate lineup, as arrays beside the run's artifacts (output/sim/<stamp>/):

    scores.npz             lineup_id (N,), fpts (N x W, float32): every candidate's points in every world of the run's draw,
                           written once per run (the candidates and the draw are the same in each of its contests)
    results_<contest>.npz  lineup_id (N,), payout (N x W, float32: dollars), entry_fee

The chooser reads these (load); nothing is cut before it chooses. Until 2026-11-28 the sim kept the best 6,000 candidates by
mean ROI as lineup_simulation_results rows (JSON lists, about a gigabyte a slate): a run of that time is still read from the
table, by the same call. A contest's sim report says where its arrays are (report["results"]).

    write_scores / write_results    the sim's side
    load(session, contest_id)       Results (lineup_ids, payout, fpts, fee; .roi) or None when the contest was never simulated
    traces(session, cid, ids, col)  {lineup id: its per-world roi | payout | fpts}
    count(session)                  how many results the loaded slate's lineups have (the desk: is there a sim to choose from)
    clear_old(run_dir)              a new run drops the arrays of the slate's earlier runs (their reports and fields stay)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.sports.nba import slates as S
from ivan.sports.nba.models import ContestSimReport, LineupSimulationResult

SCORES_FILE = "scores.npz"


def results_path(run_dir: str | Path, contest_id: int) -> Path:
    return Path(run_dir) / f"results_{int(contest_id)}.npz"


@dataclass
class Results:
    lineup_ids: np.ndarray        # (N,)
    payout: np.ndarray            # (N, W) dollars
    fpts: np.ndarray              # (N, W)
    fee: float
    source: str = "arrays"        # "arrays" | "table"

    @property
    def roi(self) -> np.ndarray:
        return ((self.payout - np.float32(self.fee)) / np.float32(self.fee)).astype(np.float32)

    def take(self, idx) -> "Results":
        idx = np.asarray(idx, dtype=int)
        return Results(self.lineup_ids[idx], self.payout[idx], self.fpts[idx], self.fee, self.source)


def write_scores(run_dir: str | Path, lineup_ids, fpts: np.ndarray) -> Path:
    path = Path(run_dir) / SCORES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, lineup_id=np.asarray(lineup_ids, dtype=np.int64), fpts=np.asarray(fpts, dtype=np.float32))
    return path


def write_results(run_dir: str | Path, contest_id: int, lineup_ids, payout: np.ndarray, entry_fee: float) -> Path:
    path = results_path(run_dir, contest_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, lineup_id=np.asarray(lineup_ids, dtype=np.int64), payout=np.asarray(payout, dtype=np.float32), entry_fee=np.array(float(entry_fee)))
    return path


def clear_old(run_dir: str | Path) -> int:
    """Remove the result arrays of the other runs under the same sim directory. Returns the files removed."""
    run_dir = Path(run_dir); n = 0
    if run_dir.parent.name != "sim":                       # a replay's run directory holds one run: nothing beside it is ours
        return 0
    if not run_dir.parent.is_dir():                        # the slate's first run: no sim directory yet, so no earlier runs
        return 0
    for d in run_dir.parent.iterdir():
        if d.is_dir() and d != run_dir:
            for f in list(d.glob("results_*.npz")) + [d / SCORES_FILE]:
                try:
                    f.unlink(); n += 1
                except OSError:
                    pass
    return n


def run_dir_of(session: Session, contest_id: int, output: Optional[Path] = None) -> Optional[Path]:
    """Where the contest's arrays are, from its sim report: the directory it names, else the same run under `output`/sim (a slate moved)."""
    try:
        rep = session.get(ContestSimReport, int(contest_id))
    except Exception:   # noqa: BLE001 - a slate file without the table
        session.rollback(); return None
    res = ((rep.report or {}) if rep else {}).get("results") or {}
    if not res:
        return None
    d = Path(str(res.get("dir") or ""))
    if res.get("dir") and results_path(d, contest_id).exists():
        return d
    if res.get("run"):
        try:
            d = Path(output or S.output_dir()) / "sim" / str(res["run"])
        except Exception:   # noqa: BLE001 - no slate is current (a session opened by hand)
            return None
        if results_path(d, contest_id).exists():
            return d
    return None


def _from_table(session: Session, contest_id: int, lineup_ids: Optional[Iterable[int]] = None) -> Optional[Results]:
    q = session.query(LineupSimulationResult.lineup_id, LineupSimulationResult.payout, LineupSimulationResult.fpts, LineupSimulationResult.roi).filter(LineupSimulationResult.contest_id == int(contest_id))
    rows = []
    if lineup_ids is None:
        rows = q.all()
    else:
        ids = [int(i) for i in lineup_ids]
        for i in range(0, len(ids), 900):
            rows.extend(q.filter(LineupSimulationResult.lineup_id.in_(ids[i:i + 900])).all())
    rows = [r for r in rows if r[1] and r[2]]
    if not rows:
        return None
    W = min(min(len(r[1]), len(r[2])) for r in rows)
    pay = np.array([r[1][:W] for r in rows], dtype=np.float32); roi = np.array([(r[3] or [0.0] * W)[:W] for r in rows], dtype=np.float64)
    paid = (pay > 0) & (roi > -1 + 1e-9)                     # the fee, from any world that paid: payout = fee x (1 + roi)
    fee = float(np.median(pay[paid] / (1.0 + roi[paid]))) if paid.any() else 1.0
    return Results(np.array([int(r[0]) for r in rows], dtype=np.int64), pay, np.array([r[2][:W] for r in rows], dtype=np.float32), fee, "table")


def load(session: Session, contest_id: int, lineup_ids: Optional[Iterable[int]] = None, output: Optional[Path] = None) -> Optional[Results]:
    """The contest's results for every candidate (or the given lineups, in the store's order): the run's arrays, else the table's rows."""
    d = run_dir_of(session, contest_id, output)
    if d is None or not (d / SCORES_FILE).exists():
        return _from_table(session, contest_id, lineup_ids)
    with np.load(results_path(d, contest_id)) as z, np.load(d / SCORES_FILE) as sc:
        lid = z["lineup_id"]; fee = float(z["entry_fee"])
        if lineup_ids is not None:
            keep = np.flatnonzero(np.isin(lid, np.asarray([int(i) for i in lineup_ids], dtype=np.int64)))
        else:
            keep = None
        pay = z["payout"] if keep is None else z["payout"][keep]
        slid = sc["lineup_id"]; fp = sc["fpts"]
        if keep is not None:
            lid = lid[keep]
        if len(slid) != len(z["lineup_id"]) or keep is not None or not np.array_equal(slid, lid):
            pos = {int(v): i for i, v in enumerate(slid)}
            fp = fp[np.array([pos[int(v)] for v in lid], dtype=int)] if len(lid) else fp[:0]
    W = min(pay.shape[1], fp.shape[1]) if len(lid) else 0
    return Results(lid.astype(np.int64), pay[:, :W], fp[:, :W], fee, "arrays")


def traces(session: Session, contest_id: int, lineup_ids, column: str = "roi") -> Dict[int, np.ndarray]:
    res = load(session, contest_id, lineup_ids)
    if res is None:
        return {}
    m = res.roi if column == "roi" else getattr(res, column)
    return {int(l): np.asarray(m[i], dtype=np.float32) for i, l in enumerate(res.lineup_ids)}


def count(session: Session) -> int:
    """Results on file for the loaded slate's lineups: array results of the contests whose candidates are still the slate's lineups, plus the table's rows."""
    from ivan.sports.nba.field.generate import slate_lineups
    from ivan.sports.nba.models import Lineup
    n = int(session.query(LineupSimulationResult).filter(LineupSimulationResult.lineup_id.in_(slate_lineups(session, Lineup.id))).count())
    mine = None
    try:
        reps = session.execute(text("select contest_id from contest_sim_report")).all()
    except Exception:   # noqa: BLE001
        session.rollback(); return n
    for (cid,) in reps:
        d = run_dir_of(session, int(cid))
        if d is None:
            continue
        with np.load(results_path(d, cid)) as z:
            lid = z["lineup_id"]
        if mine is None:
            mine = {int(i) for (i,) in slate_lineups(session, Lineup.id).all()}
        if len(lid) and int(lid[0]) in mine and int(lid[-1]) in mine:
            n += len(lid)
    return n
