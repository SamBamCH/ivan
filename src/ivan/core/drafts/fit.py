# src/ivan/core/drafts/fit.py
"""
The pick model's one number, fitted to a sport's drafts on file: tau of core.draft.PickModel (P(take i) ~ list position ^ (-1 / tau)).

    tau(room)             the fitted value (Room.tau_path, the sport's draft_pick.json), else config battle_royale.tau
    fit(room, write=True) every recorded draft of every slate the Room names: the other seats' picks under the model, the
                          likelihood maximised over tau. Each draft is read against the list its record kept (`list`: the
                          positions at the last pick recorded), else against the list of today's pool for its slate (a
                          stand-in: the list has moved since). My own picks are left out (I do not draft off the list).

Two parts of one curve: the first rounds say how closely the room follows the top of the list, the last say how loose the
end is; `by_round` in the file gives tau fitted on each third of the draft, a check that one number serves both.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ivan.core import draft as D
from ivan.core.drafts import records as R

Log = Callable[[str], None]
TAUS = np.round(np.arange(0.06, 1.01, 0.02), 2)
MIN_PICKS = 40                        # fewer recorded picks than this: the config's value stands


def tau(room, path: Optional[Path] = None) -> float:
    try:
        return float(json.loads(Path(path or room.tau_path()).read_text())["tau"])
    except (OSError, ValueError, KeyError, TypeError):
        return float(room.settings().get("tau") or 0.3)


def fit(room, write: bool = True, log: Log = print, path: Optional[Path] = None) -> dict:
    ll = np.zeros(len(TAUS)); n = 0; drafts = 0; stand_in = 0
    by = [np.zeros(len(TAUS)) for _ in range(3)]
    for slate in room.slates():
        recs = [r for r in R.all_of(room.drafts_dir(slate)) if len(r.get("picks") or []) >= room.spec_of(r["contest"]).lobby_size]
        if not recs:
            continue
        with room.session(slate) as sess:
            for rec in recs:
                sp = room.spec_of(rec["contest"])                        # each draft in its own lobby size
                thirds = [(0, sp.n_picks // 3), (sp.n_picks // 3, 2 * sp.n_picks // 3), (2 * sp.n_picks // 3, sp.n_picks)]
                pool = room.load_pool(sess, slate, sp, games=rec.get("games"))
                if not len(pool):
                    continue
                idx = pool.index()
                kept = rec.get("list") or {}
                pos = np.array([float(kept.get(k, np.nan)) for k in pool.names]) if kept else None
                if pos is not None:
                    pos = D.list_positions(pool.public, pos)             # a player the kept list does not hold follows it
                else:
                    pos = D.list_positions(pool.public, pool.adp); stand_in += 1
                picks = [idx.get(p["player"], -1) for p in rec["picks"]]
                a, m = D.pick_loglik(sp, pool, picks, TAUS, skip_seat=int(rec["seat"]) - 1, pos=pos)
                ll += a; n += m; drafts += 1
                for j, (lo, hi) in enumerate(thirds):
                    full, _ = D.pick_loglik(sp, pool, picks[:hi], TAUS, skip_seat=int(rec["seat"]) - 1, pos=pos)
                    part, _ = D.pick_loglik(sp, pool, picks[:lo], TAUS, skip_seat=int(rec["seat"]) - 1, pos=pos)
                    by[j] += full - part
    if n < MIN_PICKS:
        log(f"{n} recorded picks in {drafts} drafts: too few to fit (needs {MIN_PICKS}); tau stays {tau(room, path)}")
        return dict(tau=tau(room, path), picks=n, drafts=drafts, fitted=False)
    best = float(TAUS[ll.argmax()])
    near = TAUS[ll >= ll.max() - 2.0]
    out = dict(tau=best, low=float(near.min()), high=float(near.max()), picks=int(n), drafts=int(drafts), stand_in_lists=int(stand_in),
               loglik_per_pick=round(float(ll.max() / n), 3), by_round=[float(TAUS[b.argmax()]) for b in by],
               fitted_at=datetime.now().isoformat(timespec="seconds"), fitted=True,
               note="P(take i) ~ list position ^ (-1 / tau) among the players the seat can still take; low-high: within 2 log-likelihood units")
    log(f"tau {best} (within 2 log units: {out['low']} to {out['high']}) on {n} picks of {drafts} drafts"
        + (f"; {stand_in} read against today's list, not the one drafted from" if stand_in else "")
        + f"; by third of the draft: {out['by_round']}")
    if write:
        p = Path(path or room.tau_path())
        R.write_json(p, out)
        log(f"written: {p}")
    return out
