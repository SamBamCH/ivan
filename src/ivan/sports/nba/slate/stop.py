# src/ivan/sports/nba/slate/stop.py
"""
Stop a running build and keep what it has done.

A cancel kills the job: a late swap killed after six of nine contests writes nothing, though six are finished. A stop is
a request the job reads between its units of work: the late swap finishes the contest it is on, then writes the upload
file and the report for the contests it has done (the entries of the others stay as they are in the entries file); the
generator's workers stop solving, and the dedupe and the pool report run on the lineups made.

The request is a file in the slate's directory (data/nba/slates/<dg>/stop.<step>), written by request() (the desk's
"stop, keep what is done" button and scripts/nba/stop_job.py call it) and read by requested(). A job clears its own
request when it starts (clear()), so an old request never stops a new run.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ivan.sports.nba import slates as S

STEPS = ("lateswap", "generate")          # the jobs that read a stop request
CHECK_EVERY = 1.0                         # seconds between looks at the file in a tight loop (watcher)


def path(step: str, dg: Optional[int] = None) -> Path:
    return (S.paths() if dg is None else S.paths(int(dg))).root / f"stop.{step}"


def request(step: str, dg: Optional[int] = None) -> Path:
    """Ask the slate's running `step` to stop and keep what it has done. Returns the file written."""
    if step not in STEPS:
        raise ValueError(f"{step}: only {', '.join(STEPS)} can be stopped with their output kept (cancel the job to drop it)")
    p = path(step, dg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(datetime.now().isoformat(timespec="seconds"))
    return p


def requested(step: str, dg: Optional[int] = None) -> bool:
    try:
        return path(step, dg).exists()
    except Exception:   # noqa: BLE001 - no slate in context: nothing can have asked
        return False


def clear(step: str, dg: Optional[int] = None) -> None:
    try:
        path(step, dg).unlink()
    except Exception:   # noqa: BLE001 - not there
        pass


def watcher(step: str, dg: Optional[int] = None, every: float = CHECK_EVERY) -> Callable[[], bool]:
    """A cheap `should_stop()` for a tight loop: looks at the file at most once per `every` seconds, and stays true once it is."""
    state = dict(at=0.0, hit=False)

    def should_stop() -> bool:
        if state["hit"]:
            return True
        now = time.time()
        if now - state["at"] >= every:
            state["at"] = now
            state["hit"] = requested(step, dg)
        return state["hit"]
    return should_stop
