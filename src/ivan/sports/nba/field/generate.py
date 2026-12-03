# src/ivan/sports/nba/field/generate.py
"""
The generate step: the pool of candidate lineups the simulator picks from.

generate_field() splits the count over worker processes that each open their
own session, draw one correlated universe of player scores per sample
(gamesim.draw.generate_player_samples), and solve one classic lineup per
jittered sample (field.solver.generate_single_classic_lineup),
then removes duplicate compositions. Every worker's draws are seeded from
IVAN_SEED when set (ivan.core.seed), so a replay repeat is reproducible.
scripts/nba/generate_lineups.py is argparse around it.

Config (config/nba.json): generate.n_samples, generate.randomness,
generate.jitter, generate.min_fpts, generate.player_min_fpts, generate.sweep; the solver
reads max_salary / max_salary_per_team / solver.* from the same file.

A worker draws no more worlds than the lineups it is asked for (worker_samples), and a build that needs no more worlds in
all than one draw simulates draws the slate once for every worker (shared_draw), so a small build is quick. With the
sweep on (generate.sweep, --sweep, the desk's box) the request is spread over several randomness levels with a lower
floor at each (SWEEP_STEPS), for a pool that reaches from the projection's optimal out to the game's own spread.
A stop request (ivan.sports.nba.slate.stop, scripts/nba/stop_job.py generate) ends the solving; the lineups made are kept,
deduplicated and reported.
"""
from __future__ import annotations

import json
import random
import numpy as np
import time
from datetime import datetime
from multiprocessing import Process, Queue
from pathlib import Path
from queue import Empty
from typing import Callable, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.core.seed import seed_for
from ivan.core.utils import coerce_player_ids
from ivan.sports.nba import slates as S
from ivan.sports.nba.slate import stop as STOP
from ivan.sports.nba.models import Lineup, LineupPool, NBAPlayer
from ivan.sports.nba.field.solver import FieldPlayer, generate_single_classic_lineup
from ivan.sports.nba.gamesim.draw import generate_player_samples
from ivan.core.config import cfg
from ivan.sports.nba.utils import _coerce_positions

Log = Callable[[str], None]
BATCH_COMMIT_SIZE = 100
STALL_WINDOW = 300         # solves; a worker stops when fewer than STALL_MIN_NEW of the last STALL_WINDOW solves were new lineups
STALL_MIN_NEW = 6          # (2%): on a two-game slate 25,000 lineups do not exist and the dedupe would otherwise spin for hours
PROGRESS_EVERY = 30.0      # seconds between progress lines when the bars are off (the desk reads the log)
MIN_SAMPLES = 20           # worlds a worker draws at least, however few lineups it is asked for
DEFAULTS = {"n_samples": 5000, "randomness": 0.25, "jitter": 0.05, "min_fpts": None, "min_fpts_frac": 0.9, "player_min_fpts": None, "sweep": None}
# the sweep (generate.sweep true, --sweep, the desk's box): the request split over these steps, each (randomness, the floor as a
# share of the mean-optimal total, the share of the request), from lineups close to the projection out to the world-optimal
# lineups of the game as drawn. A list of such triples in config generate.sweep replaces them.
SWEEP_STEPS = [(0.25, 0.90, 0.40), (0.50, 0.87, 0.30), (0.75, 0.84, 0.20), (1.00, 0.80, 0.10)]
# randomness scales each sampled world's spread around the mean projection: at 1.0 the lineup that is optimal in a
# random world sits a median 45 points (14%) below the mean-optimal lineup (2026-10-21 slate); at 0.25 it sits ~20
# below and the field's chalk runs 40-50%, like a real field. min_fpts_frac floors every lineup at that share of
# the mean-optimal total; min_fpts (absolute) overrides it when given.


def quotas(n_lineups: int, jobs: int) -> List[int]:
    """n_lineups split over jobs workers, the remainder on the first ones."""
    jobs = max(1, int(jobs))
    base, rem = divmod(int(n_lineups), jobs)
    return [base + (1 if i < rem else 0) for i in range(jobs)]


def worker_samples(n_samples: int, num_lineups: int) -> int:
    """
    The worlds one worker draws: never more than the lineups it is asked for (each solve reads one world, so a build of 500
    lineups over 8 workers needs about 63 worlds a worker, not the 2,000 the draw would simulate for the configured 5,000),
    MIN_SAMPLES at least, the configured generate.n_samples at most. A worker that runs out (duplicates cost solves) starts
    over on the same worlds, each solve jittered, as it always has past n_samples.
    """
    return int(max(MIN_SAMPLES, min(int(n_samples), int(num_lineups))))


def sweep_steps(setting) -> List[Tuple[float, float, float]]:
    """The sweep's steps from config generate.sweep: [] when off (None / false), SWEEP_STEPS when true, else the list of
    (randomness, min_fpts_frac, share) given; shares are normalised to sum to 1."""
    if not setting:
        return []
    steps = SWEEP_STEPS if setting is True else [(float(r), float(f), float(w)) for r, f, w in setting]
    tot = sum(w for _, _, w in steps) or 1.0
    return [(float(np.clip(r, 0.0, 1.0)), f, w / tot) for r, f, w in steps if w > 0]


def step_quotas(num_lineups: int, steps: List[Tuple[float, float, float]]) -> List[int]:
    """A worker's quota split over the sweep's steps by share, the rounding left on the first step."""
    out = [int(num_lineups * w) for _, _, w in steps]
    out[0] += int(num_lineups) - sum(out)
    return out


def generate_settings(config: dict, min_fpts: Optional[float] = None, randomness: Optional[float] = None, sweep: Optional[bool] = None) -> dict:
    s = {k: cfg(config, f"generate.{k}", v) for k, v in DEFAULTS.items()}
    if sweep is not None:
        s["sweep"] = (s["sweep"] or True) if sweep else None
    if s["player_min_fpts"] is None:                      # the older top-level key, then the solver's old floor
        s["player_min_fpts"] = cfg(config, "player_min_fpts", 15.0)
    if min_fpts is not None:
        s["min_fpts"] = float(min_fpts)
    if randomness is not None:
        s["randomness"] = float(randomness)
    return s


def optimal_total(players: List[FieldPlayer], config: dict) -> Optional[float]:
    """The mean-projection optimal lineup's total: the anchor the pool is measured against."""
    means = {p.id: float(p.fpts_mean or 0.0) for p in players}
    ids = generate_single_classic_lineup(players=players, base_scores=means, config=config, max_salary_per_team=cfg(config, "max_salary_per_team", 25000))
    return float(sum(means[i] for i in ids)) if ids else None


def player_pool(session: Session, player_min_fpts: float = 15.0) -> List[FieldPlayer]:
    """The solver's pool: every projected player above player_min_fpts, positions as a tuple."""
    out = []
    for rp in session.query(NBAPlayer).filter(NBAPlayer.fpts_mean > float(player_min_fpts)).all():
        team, opp = rp.team or "", rp.opponent
        out.append(FieldPlayer(id=int(rp.id), name=rp.name, salary=int(rp.salary), team=team, opponent=opp,
                               position=tuple(_coerce_positions(rp.position or [])), fpts_mean=float(rp.fpts_mean),
                               game_id="-".join(sorted([team.upper(), opp.upper()])) if team and opp else None,
                               gametime=rp.gametime))
    return out


def shared_draw(session: Session, quota: List[int], config: dict, min_fpts: Optional[float] = None, randomness: Optional[float] = None,
                sweep: Optional[bool] = None, log: Log = print) -> Optional[dict]:
    """
    One draw of the slate for a small build, shared by its workers. Drawing the slate costs about the same whether it is 60
    worlds or 2,000 (the prop targets are solved and the rotations calibrated either way: 36 s against 45 s on a nine-game
    slate, 2026-12-03), and until now every worker paid it. When the whole request needs no more worlds than one draw
    simulates (the workers' worker_samples add up to gamesim.draw.WORLD_CAP or fewer) the slate is drawn once here and each
    worker reads its own stretch of those worlds: the same number of distinct worlds as before, one draw's cost instead of
    one per worker fighting for the processor. A larger request keeps a draw per worker, as before (None).
    Returns {path, slices: [(start, stop) per worker]}; the caller removes the file (drop_shared).
    """
    import tempfile
    from ivan.sports.nba.gamesim.draw import WORLD_CAP
    s = generate_settings(config, min_fpts, randomness, sweep)
    need = [worker_samples(int(s["n_samples"]), n) if n > 0 else 0 for n in quota]
    if not sum(need) or sum(need) > WORLD_CAP:
        return None
    t0 = time.time()
    steps = sweep_steps(s.get("sweep"))
    samples = generate_player_samples(session, n_samples=sum(need), randomness=1.0 if steps else float(s["randomness"]), seed=seed_for("generate/shared"))
    if not samples:
        return None
    fd, path = tempfile.mkstemp(prefix="ivan-generate-", suffix=".npz")
    import os
    os.close(fd)
    pids = sorted(samples)
    np.savez(path, player_id=np.array(pids, dtype=np.int64), fpts=np.stack([np.asarray(samples[p], dtype=np.float32) for p in pids]))
    slices, at = [], 0
    for n in need:
        slices.append((at, at + n)); at += n
    log(f"the slate drawn once for the {sum(1 for n in need if n)} workers: {sum(need)} worlds in {time.time() - t0:.0f}s")
    return dict(path=path, slices=slices)


def drop_shared(shared: Optional[dict]) -> None:
    if shared:
        try:
            Path(shared["path"]).unlink()
        except OSError:
            pass


def worker(worker_id: int, num_lineups: int, config_path: str, min_fpts: Optional[float], q: Queue, randomness: Optional[float] = None,
           slate: Optional[int] = None, sweep: Optional[bool] = None, shared: Optional[dict] = None) -> None:
    """One generator process: its own session and seed; progress messages on q. Without the sweep it fills its quota at the one
    randomness and floor; with it (sweep_steps) the quota is split over the steps, the worlds drawn once at the game's own
    spread and narrowed for each step, each step with its own floor (an absolute min_fpts, when given, floors every step).
    `shared` (shared_draw): the worlds are read from the build's one draw, this worker's stretch of them, not drawn here."""
    S.use(int(slate) if slate is not None else S.current())           # a worker process: the slate does not travel with the context
    session = S.session()
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    s = generate_settings(config, min_fpts, randomness, sweep)
    seed = seed_for(f"generate/{worker_id}")
    if seed is not None:
        random.seed(seed)
    steps = sweep_steps(s.get("sweep"))
    n_samples = worker_samples(int(s["n_samples"]), num_lineups)
    q.put(("start", worker_id, num_lineups, f"samples={n_samples}" + (f", sweep over {len(steps)} steps" if steps else "")))
    try:
        dg = pool_draft_group(session)
        players = player_pool(session, s["player_min_fpts"])
        if not players:
            q.put(("done", worker_id, 0, "no players")); return
        opt = optimal_total(players, config) if (steps or (s["min_fpts"] is None and s.get("min_fpts_frac"))) else None
        if s["min_fpts"] is None and s.get("min_fpts_frac") and opt and not steps:
            s["min_fpts"] = float(s["min_fpts_frac"]) * opt
        if shared:
            a, b = shared["slices"][worker_id]
            with np.load(shared["path"]) as z:
                samples = {int(pid): z["fpts"][j, a:b].astype(np.float64) for j, pid in enumerate(z["player_id"])}
            n_samples = b - a
        else:
            samples = generate_player_samples(session, n_samples=n_samples, randomness=1.0 if steps else float(s["randomness"]), seed=seed)
        jitter = float(s["jitter"])
        max_team = cfg(config, "max_salary_per_team", 25000)
        generated: List[List[int]] = []; seen = set(); pending: List[List[int]] = []
        state = dict(cursor=0 if shared else worker_id * 1000, attempts=0)
        notes: List[str] = []
        should_stop = STOP.watcher("generate")                # the desk's "stop, keep what is done" / scripts/nba/stop_job.py generate

        def fill(target: int, worlds: dict, floor: Optional[float], label: str = "") -> None:
            """Solve until `target` lineups stand, the attempts run out, or the last STALL_WINDOW solves found almost nothing new."""
            nonlocal pending
            window: List[int] = []                             # 1 per attempt that found a new lineup, 0 otherwise, last STALL_WINDOW
            start = state["attempts"]; max_attempts = max(1, target - len(generated)) * 10
            while len(generated) < target and state["attempts"] - start < max_attempts:
                if should_stop():
                    if not any("on request" in x for x in notes):
                        notes.append("stopped on request")
                    return
                state["attempts"] += 1
                k = state["cursor"] % n_samples; state["cursor"] += 1
                scores = {pid: float(vec[k]) * (1.0 + random.uniform(-jitter, jitter)) for pid, vec in worlds.items()}
                ids = generate_single_classic_lineup(players=players, base_scores=scores, config=config, min_fpts=floor,
                                                     max_salary_per_team=max_team)
                key = tuple(sorted(ids)) if ids else None
                new_one = key is not None and key not in seen
                window.append(1 if new_one else 0)
                if len(window) > STALL_WINDOW:
                    window.pop(0)
                if len(window) == STALL_WINDOW and sum(window) < STALL_MIN_NEW:
                    notes.append(f"stalled{label}: {sum(window)} new lineups in the last {STALL_WINDOW} solves, the slate cannot fill the request")
                    return
                if not new_one:
                    continue
                seen.add(key); generated.append(ids); pending.append(ids)
                q.put(("advance", worker_id, 1, ""))
                if len(pending) >= BATCH_COMMIT_SIZE:
                    _store(session, pending, dg); pending = []

        if not steps:
            fill(num_lineups, samples, s["min_fpts"])
        else:
            mus = {pid: float(vec.mean()) for pid, vec in samples.items()}
            target = 0
            for (r, frac, _), n_step in zip(steps, step_quotas(num_lineups, steps)):
                target += n_step
                if n_step <= 0:
                    continue
                worlds = samples if r >= 1.0 else {pid: np.clip(mus[pid] + r * (vec - mus[pid]), 0.0, None) for pid, vec in samples.items()}
                floor = s["min_fpts"] if s["min_fpts"] is not None else (frac * opt if opt else None)
                fill(target, worlds, floor, label=f" at randomness {r:g}")
        _store(session, pending, dg)
        q.put(("done", worker_id, len(generated), f"created={len(generated)} attempts={state['attempts']}" + "".join(f"; {x}" for x in notes)))
    except Exception as e:   # noqa: BLE001 - the parent must hear from every worker
        q.put(("done", worker_id, 0, f"error: {type(e).__name__}: {e}"))
    finally:
        session.close()


def _store(session: Session, lineups: List[List[int]], draft_group_id: Optional[int] = None) -> None:
    if not lineups:
        return
    now = datetime.utcnow()
    for ids in lineups:
        session.add(Lineup(player_ids_list=list(ids), created_at=now, draft_group_id=draft_group_id))
    session.commit()


def pool_draft_group(session: Session) -> Optional[int]:
    row = session.query(NBAPlayer.draft_group_id).filter(NBAPlayer.draft_group_id.isnot(None)).first()
    return None if row is None else int(row[0])


def slate_lineups(session: Session, *columns):
    """The slate's lineups (Lineup.draft_group_id = the pool's draft group): what generate, the field sampler and the sim work
    on. Every slate has its own database now (ivan.sports.nba.slates), so the table holds this slate's alone; the filter stays
    for rows without a draft group (older than the column), which count as the slate's."""
    q = session.query(*columns) if columns else session.query(Lineup)
    dg = pool_draft_group(session)
    return q if dg is None else q.filter((Lineup.draft_group_id == dg) | (Lineup.draft_group_id.is_(None)))


def snapshot_pool(session: Session) -> Optional[int]:
    """Write (replace) the lineup_pool rows for the current pool's slate: what the exports read names and positions from."""
    dg = pool_draft_group(session)
    if dg is None:
        return None
    players = session.query(NBAPlayer).filter(NBAPlayer.draft_group_id == dg).all()
    lock = min((p.gametime for p in players if p.gametime), default=None)
    session.query(LineupPool).filter(LineupPool.draft_group_id == dg).delete(synchronize_session=False)
    session.bulk_insert_mappings(LineupPool, [dict(draft_group_id=dg, player_id=int(p.id), name=p.name, team=p.team, position=p.position,
                                                   salary=p.salary, lock=lock, written_at=datetime.now()) for p in players])
    session.commit()
    return dg


def run_workers(quota: List[int], config_path: str, min_fpts: Optional[float], log: Log = print, progress: bool = True,
                randomness: Optional[float] = None, sweep: Optional[bool] = None, shared: Optional[dict] = None) -> int:
    """One worker per quota entry; a rich progress bar per worker when `progress`, else a line per start/finish. Returns lineups created."""
    q: Queue = Queue()
    procs = [Process(target=worker, args=(i, n, config_path, min_fpts, q, randomness, S.current(), sweep, shared)) for i, n in enumerate(quota) if n > 0]
    for p in procs:
        p.start()
    created, done = 0, 0
    bars = _ProgressBars() if progress else None
    advanced = 0; total = sum(int(n) for n in quota); last_line = time.time(); stalled = 0; asked = 0
    while done < len(procs):
        try:
            kind, proc_no, val, note = q.get(timeout=0.25)
        except Empty:
            kind = None
        if kind == "start":
            if bars:
                bars.start(proc_no, int(val), note)
            else:
                log(f"[generate][{proc_no}] starting: {val} lineups ({note})")
        elif kind == "advance":
            advanced += int(val)
            if bars:
                bars.advance(proc_no, int(val))
        elif kind == "done":
            created += int(val); done += 1
            if "stalled" in note:
                stalled += 1
            if "on request" in note:
                asked += 1
            if bars:
                bars.done(proc_no, note)
            else:
                log(f"[generate][{proc_no}] finished ({note})")
            if note.startswith("error") and bars:
                log(f"[generate][{proc_no}] {note}")
        if not bars and time.time() - last_line >= PROGRESS_EVERY:
            log(f"[generate] {advanced:,} / {total:,} lineups so far, {done}/{len(procs)} workers finished")
            last_line = time.time()
    if bars:
        bars.stop()
    if asked:
        log(f"[generate] STOPPED on request: {created:,} of {total:,} lineups made and kept")
    if stalled:
        log(f"[generate] STOPPED EARLY: {stalled} of {len(procs)} workers ran out of new lineups; {created:,} of {total:,} made. "
            f"The slate is too small for that many unique lineups: ask for fewer, or raise randomness / lower min fpts to widen the pool.")
    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
    q.close(); q.join_thread()
    return created


class _ProgressBars:
    """rich progress, one bar per worker."""

    def __init__(self):
        from rich.console import Console
        from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
        self.progress = Progress(TextColumn("[progress.description]{task.description}"), BarColumn(), MofNCompleteColumn(),
                                 TextColumn("{task.percentage:>5.1f}%"), TimeRemainingColumn(), console=Console(),
                                 transient=False, expand=True, refresh_per_second=4)
        self.progress.start(); self.tasks = {}

    def start(self, proc_no: int, total: int, note: str) -> None:
        self.tasks[proc_no] = self.progress.add_task(f"Worker {proc_no}" + (f" ({note})" if note else ""), total=total)

    def advance(self, proc_no: int, delta: int) -> None:
        tid = self.tasks.get(proc_no)
        if tid is None:
            tid = self.tasks[proc_no] = self.progress.add_task(f"Worker {proc_no}", total=delta)
        self.progress.advance(tid, delta)

    def done(self, proc_no: int, note: str) -> None:
        tid = self.tasks.get(proc_no)
        if tid is not None:
            self.progress.update(tid, completed=self.progress.tasks[tid].total, description=f"Worker {proc_no} done {note}")

    def stop(self) -> None:
        self.progress.stop()


def deduplicate_lineups(session: Session) -> Tuple[int, int]:
    """Remove Lineup rows that repeat an earlier row's player set (any order). Returns (removed, kept)."""
    seen = set(); dupes = []
    for lid, raw in slate_lineups(session, Lineup.id, Lineup.player_ids_list).order_by(Lineup.id).all():
        key = tuple(sorted(coerce_player_ids(raw)))
        if key in seen:
            dupes.append(int(lid))
        else:
            seen.add(key)
    for i in range(0, len(dupes), 900):
        session.query(Lineup).filter(Lineup.id.in_(dupes[i:i + 900])).delete(synchronize_session=False)
    if dupes:
        session.commit()
    return len(dupes), len(seen)


def clear_lineups(session: Session) -> Tuple[int, int]:
    """Empty the loaded slate's lineups and their simulation results (a fresh generate); other slates' stay. Returns the rows
    removed from each."""
    dg = pool_draft_group(session)
    if dg is None:
        n_sims = session.execute(text("DELETE FROM lineup_simulation_results")).rowcount
        n_lineups = session.execute(text("DELETE FROM lineup")).rowcount
    else:
        mine = "SELECT id FROM lineup WHERE draft_group_id = :d OR draft_group_id IS NULL"
        n_sims = session.execute(text(f"DELETE FROM lineup_simulation_results WHERE lineup_id IN ({mine})").bindparams(d=dg)).rowcount
        n_lineups = session.execute(text("DELETE FROM lineup WHERE draft_group_id = :d OR draft_group_id IS NULL").bindparams(d=dg)).rowcount
    session.commit()
    return int(n_lineups or 0), int(n_sims or 0)


def pool_report(session: Session, config: dict, log: Log = print) -> dict:
    """Where the pool sits against the mean-optimal lineup: median and p90 gap, share within 5/10%, top exposures."""
    players = player_pool(session, generate_settings(config)["player_min_fpts"])
    opt = optimal_total(players, config)
    means = {p.id: float(p.fpts_mean or 0.0) for p in players}; names = {p.id: p.name for p in players}
    L = [coerce_player_ids(x) for (x,) in slate_lineups(session, Lineup.player_ids_list).all()]
    if not L or not opt:
        return {}
    from collections import Counter
    tot = np.array([sum(means.get(i, 0.0) for i in l) for l in L])
    exp = Counter(i for l in L for i in l)
    rep = dict(optimal=round(opt, 1), lineups=len(L), median_gap=round(float(opt - np.median(tot)), 1), p90_gap=round(float(opt - np.percentile(tot, 90)), 1),
               p10_gap=round(float(opt - np.percentile(tot, 10)), 1),
               within_5pct=round(float((tot >= 0.95 * opt).mean()), 2), within_10pct=round(float((tot >= 0.90 * opt).mean()), 2), players_used=len(exp),
               top_exposure=[(names.get(i, str(i)), round(100.0 * n / len(L), 1)) for i, n in exp.most_common(8)])
    log(f"pool vs the mean-optimal {opt:.1f}: median {rep['median_gap']} below, the best tenth within {rep['p90_gap']}, the lowest tenth {rep['p10_gap']} or more below, "
        f"{100 * rep['within_5pct']:.0f}% within 5%, {100 * rep['within_10pct']:.0f}% within 10%, "
        f"{rep['players_used']} players used; top exposure " + ", ".join(f"{n.split()[-1]} {x:.0f}%" for n, x in rep["top_exposure"][:5]))
    return rep




def generate_field(n_lineups: int, jobs: int, config_path: str | Path, log: Log = print, progress: bool = True,
                   min_fpts: Optional[float] = None, session: Optional[Session] = None, randomness: Optional[float] = None,
                   sweep: Optional[bool] = None) -> dict:
    """The whole generate step: workers, dedupe, the pool report (no field, no ownership). `session` (opened from the environment when None) is used for the dedupe.
    `sweep`: True / False turns the sweep on or off for this run whatever config generate.sweep says (None reads the config). Returns counts."""
    own = session is None
    session = session or S.session()
    try:
        STOP.clear("generate")                           # a request left from an earlier run does not stop this one
        dg = snapshot_pool(session)                      # the exports read names and positions from this, not from the live pool
        log(f"pool snapshot for slate {dg}: {session.query(LineupPool).filter(LineupPool.draft_group_id == dg).count()} players" if dg else "no draft group on the pool")
        with open(config_path, "r", encoding="utf-8") as f:
            steps = sweep_steps(generate_settings(json.load(f), min_fpts, randomness, sweep).get("sweep"))
        if steps:
            log("sweep: " + ", ".join(f"{100 * w:.0f}% at randomness {r:g} (floor {100 * fr:.0f}% of the optimal)" for r, fr, w in steps))
        quota = quotas(n_lineups, jobs)
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                shared = shared_draw(session, quota, json.load(f), min_fpts, randomness, sweep, log=log)
        except Exception as e:   # noqa: BLE001 - the workers then draw their own, as a large build does
            session.rollback(); shared = None
            log(f"the slate was not drawn once ({type(e).__name__}: {e}); every worker draws its own")
        try:
            created = run_workers(quota, str(config_path), min_fpts, log, progress, randomness, sweep, shared)
        finally:
            drop_shared(shared)
            STOP.clear("generate")
        log(f"generated {created:,} lineups across {max(1, int(jobs))} workers")
        session.expire_all()
        removed, kept = deduplicate_lineups(session)
        log(f"deduplicator: removed {removed} duplicate lineups, kept {kept} unique")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        rep = pool_report(session, config, log)
        # no ownership write here (2026-10-28): it cost a public-field build after every generate; the sim writes the
        # column from the largest contest's field, scripts/nba/field_ownership.py builds it on demand
        return {"requested": int(n_lineups), "created": int(created), "removed": int(removed), "unique": int(kept), "pool": rep}
    finally:
        if own:
            session.close()
