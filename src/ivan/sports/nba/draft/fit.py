# src/ivan/sports/nba/draft/fit.py
"""
The pick model's one number, fitted to the NBA drafts on file: tau of core.draft.PickModel (P(take i) ~ list position ^ (-1 / tau)).
The fit itself is ivan.core.drafts.fit over the NBA Room.

    tau()                 the fitted value (data/nba/models/draft_pick.json), else config battle_royale.tau
    fit(write=True)       every recorded draft of every held slate: the other seats' picks under the model, the likelihood
                          maximised over tau. Each draft is read against the list its record kept (`list`: the positions at
                          the last pick recorded), else against the list of today's pool for its slate (a stand-in: the list
                          has moved since). My own picks are left out (I do not draft off the list).

Two parts of one curve: the first rounds say how closely the room follows the top of the list, the last say how loose the
end is; `by_round` in the file gives tau fitted on each third of the draft, a check that one number serves both.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from ivan.core.drafts import fit as _F
from ivan.core.drafts.fit import MIN_PICKS, TAUS                       # noqa: F401
from ivan.sports.nba.field.public_field import FIELD_PARAMS_JSON

Log = Callable[[str], None]
PATH = FIELD_PARAMS_JSON.parent / "draft_pick.json"


def tau(path: Optional[Path] = None) -> float:
    from ivan.sports.nba.draft.room import ROOM
    return _F.tau(ROOM, path)


def fit(write: bool = True, log: Log = print, path: Optional[Path] = None) -> dict:
    from ivan.sports.nba.draft.room import ROOM
    return _F.fit(ROOM, write=write, log=log, path=path)
