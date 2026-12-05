# src/ivan/sports/nba/draft/board.py
"""
What the desk's Draft view (ivan.web.nba.draft) and scripts/nba/draft.py both call: the shared draft board
(ivan.core.drafts.board.Board) over the NBA Room (draft.room), under the names it has always had here.

    new(session, dg, seat, contest)       start a draft in a contest from seat 1 to the contest's teams a draft (its
                                          `lobby`; the config's lobby_size when it names none) -> its record
    pick(session, dg, draft_id, name)     the player goes to whoever is on the clock (the snake order says who)
    replace(session, dg, draft_id, k, name)   correct one earlier pick in place
    undo(dg, draft_id)                    take the last pick back
    state(session, dg, rec)               the board: who is on the clock, the available players in the board's order (each
                                          candidate's finished-team value when taken at my next pick), the draft's teams, my team
    exposure(session, dg)                 across the slate's drafts: per player the drafts I hold him in, the fees in on those
                                          teams and the expected winnings riding on them
    mock(session, dg, seat, contest)      a whole draft against the pick model, my seat taking the board's first every time
    set_list(dg, text)                    the room's list (DraftKings' ADP) pasted in: what the other drafters pick from
    set_games(dg, draft_id, games)        the games this draft is over (None: every game of the night)
    set_news(dg, draft_id, before, moves) the share of the contest's pods that drafted before the news, and where the news
                                          puts a player on the list for the pods still to draft
    fit (draft.fit)                       the pick model's looseness from the drafts on file

The pool is read from the projection store on every call (some tens of milliseconds), so the board is on the projection as
it stands; the field (the simulated pods of the contest) is kept in memory by what it was built on and rebuilt when the
projection, the list, the news or the contest change. The drafters pick off the room's list (core.draft.PickModel, its tau
from draft.fit).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from ivan.core import draft as D
from ivan.core.drafts.board import BOARD_KEEP, FIELDS_KEEP, Board, room_list                # noqa: F401
from ivan.core.drafts.room import Room
from ivan.sports.nba.draft.pool import load_pool, lobby_of, pool_info, settings, spec as _spec, spec_of     # noqa: F401
from ivan.sports.nba.draft.room import ROOM

Log = Callable[[str], None]
ENGINE = Board(ROOM)
LOCK = ENGINE.LOCK                        # one draft mutation or field build at a time in this process
_FIELDS: Dict[tuple, D.Field] = ENGINE.fields


def model() -> D.PickModel:
    """The drafters: off the room's list, as loose as the drafts on file say (draft.fit; config battle_royale.tau before a fit)."""
    from ivan.sports.nba.draft import fit as F
    return D.PickModel(tau=F.tau())


def bankroll() -> Optional[dict]:
    """The bankroll the book column is read on: config battle_royale.bankroll_dollars, else our results (ivan.core.bankroll),
    read at most every ten minutes. None when neither gives a positive figure."""
    return Room.bankroll(ROOM)


def pool_of(session, dg: int, rec: Optional[dict] = None, sp: Optional[D.DraftSpec] = None) -> D.Pool:
    """A draft's pool: the night's, narrowed to the draft's games, the list moved by the draft's news."""
    return ENGINE.pool_of(session, int(dg), rec, sp)


def field_of(dg: int, pool: D.Pool, contest: D.Contest, sp: Optional[D.DraftSpec] = None, log: Optional[Log] = None, before: float = 0.0) -> D.Field:
    return ENGINE.field_of(int(dg), pool, contest, sp, log=log, before=before)


def new(session, dg: int, seat: int, contest: D.Contest) -> dict:
    return ENGINE.new(session, int(dg), seat, contest)


def resolve(session, pool: D.Pool, name: str, dg: Optional[int] = None, outside: bool = False) -> tuple:
    return ENGINE.resolve(session, pool, name, slate=dg, outside=outside)


def pick(session, dg: int, draft_id: int, name: str, outside: bool = False) -> dict:
    return ENGINE.pick(session, int(dg), draft_id, name, outside=outside)


def replace(session, dg: int, draft_id: int, k: int, name: str, outside: bool = False) -> dict:
    return ENGINE.replace(session, int(dg), draft_id, k, name, outside=outside)


def undo(dg: int, draft_id: int) -> dict:
    return ENGINE.undo(int(dg), draft_id)


def delete(dg: int, draft_id: int) -> bool:
    return ENGINE.delete(int(dg), draft_id)


def set_list(dg: int, text: str, source: str = "pasted") -> dict:
    return ENGINE.set_list(int(dg), text, source=source)


def night_games(session, dg: int) -> List[dict]:
    """Every game the night's held slates project: [{key, tip, players}] by tip."""
    return ENGINE.games(session, int(dg))


def set_games(session, dg: int, draft_id: int, games: Optional[List[str]]) -> dict:
    return ENGINE.set_games(session, int(dg), draft_id, games)


def set_news(session, dg: int, draft_id: int, before: Optional[float] = None, moves: Optional[Dict[str, object]] = None) -> dict:
    return ENGINE.set_news(session, int(dg), draft_id, before=before, moves=moves)


def book_of(session, dg: int, rec: dict, sp: D.DraftSpec, worlds: int, pool: Optional[D.Pool] = None) -> dict:
    return ENGINE.book_of(session, int(dg), rec, sp, worlds, pool=pool)


def state(session, dg: int, rec: dict, pool: Optional[D.Pool] = None, log: Optional[Log] = None) -> dict:
    """The draft as the board shows it (ivan.core.drafts.board.Board.state names every field)."""
    return ENGINE.state(session, int(dg), rec, pool=pool, log=log)


def exposure(session, dg: int, pool: Optional[D.Pool] = None) -> dict:
    return ENGINE.exposure(session, int(dg), pool=pool)


def mock(session, dg: int, seat: int, contest: D.Contest, seed: int = 0, log: Log = print) -> dict:
    return ENGINE.mock(session, int(dg), seat, contest, seed=seed, log=log)
