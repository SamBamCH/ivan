# src/ivan/sports/nba/draft/fit.py
"""
The pick model's one number, fitted to the drafts on file: tau of core.draft.PickModel (P(take i) ~ list position ^ (-1 / tau)).

    tau()                 the fitted value (data/nba/models/draft_pick.json), else config battle_royale.tau
    fit(write=True)       every recorded draft of every held slate: the other seats' picks under the model, the likelihood
                          maximised over tau. Each draft is read against the list its record kept (`list`: the positions at
                          the last pick recorded), else against the list of today's pool for its slate (a stand-in: the list
                          has moved since). My own picks are left out (I do not draft off the list).

Two parts of one curve: the first rounds say how closely the room follows the top of the list, the last say how loose the
end is; `by_round` in the file gives tau fitted on each third of the draft, a check that one number serves both.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ivan.core import draft as D
from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import records as R
from ivan.sports.nba.draft.pool import load_pool, settings, spec_of
from ivan.sports.nba.field.public_field import FIELD_PARAMS_JSON

Log = Callable[[str], None]
PATH = FIELD_PARAMS_JSON.parent / "draft_pick.json"
TAUS = np.round(np.arange(0.06, 1.01, 0.02), 2)
MIN_PICKS = 40                        # fewer recorded picks than this: the config's value stands


def tau(path: Optional[Path] = None) -> float:
    try:
        return float(json.loads(Path(path or PATH).read_text())["tau"])
    except (OSError, ValueError, KeyError, TypeError):
        return float(settings().get("tau") or 0.3)


def fit(write: bool = True, log: Log = print, path: Optional[Path] = None) -> dict:
    ll = np.zeros(len(TAUS)); n = 0; drafts = 0; stand_in = 0
    by = [np.zeros(len(TAUS)) for _ in range(3)]
    for dg in S.held():
        recs = [r for r in R.all_of(int(dg)) if len(r.get("picks") or []) >= spec_of(r["contest"]).lobby_size]
        if not recs:
            continue
        sess = S.session(int(dg))
        try:
            for rec in recs:
                sp = spec_of(rec["contest"])                             # each draft in its own lobby size
                thirds = [(0, sp.n_picks // 3), (sp.n_picks // 3, 2 * sp.n_picks // 3), (2 * sp.n_picks // 3, sp.n_picks)]
                pool = load_pool(sess, int(dg), sp, games=rec.get("games"))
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
        finally:
            sess.close()
    if n < MIN_PICKS:
        log(f"{n} recorded picks in {drafts} drafts: too few to fit (needs {MIN_PICKS}); tau stays {tau(path)}")
        return dict(tau=tau(path), picks=n, drafts=drafts, fitted=False)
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
        p = Path(path or PATH)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, p)
        log(f"written: {p}")
    return out
