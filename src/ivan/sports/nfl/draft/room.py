# src/ivan/sports/nfl/draft/room.py
"""
The NFL's Room for the shared draft board (ivan.core.drafts), and BOARD, the Board over it: what the desk's Draft view
(ivan.web.nfl.draft) and scripts/nfl/draft.py both call.

A slate is the working slate's key (ivan.sports.nfl.working: DraftKings' draft group as text). Its drafts, its list and its
pool are kept under data/nfl/drafts/<key>/ (n.json, draft_list.json, pool.npz), so they outlive the working tables; the
saved contests in data/nfl/draft_contests.json, the fitted tau in data/nfl/models/draft_pick.json.

    BOARD.new / pick / replace / undo / delete / state / exposure / mock / set_list / set_games / set_news
    slate_key(session, given)       the slate a command works: the one given, else the working slate
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np

from ivan.core import draft as D
from ivan.core.drafts.board import Board
from ivan.core.drafts.room import Room
from ivan.sports.nfl.draft import pool as P
from ivan.sports.nfl.paths import MODELS_DIR

_POS = re.compile(r"(?:QB|RB|WR|TE|K|DST|DEF|D/ST|FLEX|SFLEX)(?:/(?:QB|RB|WR|TE|FLEX|SFLEX))*")
TEAMS = frozenset("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX JAC KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS WSH".split())
QUESTIONABLE = ("Q", "D")
_ENGINE = None                         # the NFL database, opened on first use


class NFLRoom(Room):
    sport, label, script = "nfl", "NFL", "scripts/nfl/draft.py"
    DEFAULT = P.DEFAULT
    WORDS = dict(Room.WORDS,
                 unknown="'{name}' is not a player on this slate (a player the working slate does not hold: record him as not listed)",
                 outside="taken but not in the pool (ruled out, projected at nothing, or not on the working slate)",
                 empty="no projected players for this slate: ingest it (the desk's step 1), then the board draws its worlds")

    def key(self, slate) -> str:
        return str(slate)

    def drafts_dir(self, slate) -> Path:
        return P.slate_dir(slate)

    def list_path(self, slate) -> Path:
        return P.slate_dir(slate) / "draft_list.json"

    def saved_path(self) -> Path:
        return P.DRAFTS_DIR.parent / "draft_contests.json"

    def positions_path(self) -> Path:
        return P.positions_path()

    def tau_path(self) -> Path:
        return MODELS_DIR / "draft_pick.json"

    def slates(self) -> list:
        """Every slate with a directory under data/nfl/drafts, newest first."""
        d = P.DRAFTS_DIR
        return sorted((p.name for p in d.iterdir() if p.is_dir()), reverse=True) if d.is_dir() else []

    @contextmanager
    def session(self, slate=None):
        from ivan.database.session import get_session, init_db
        global _ENGINE
        if _ENGINE is None:
            _ENGINE = init_db("nfl")
        sess = get_session(_ENGINE)
        try:
            yield sess
        finally:
            sess.close()

    def list_drop(self, token: str) -> bool:
        return bool(_POS.fullmatch(token.upper())) or token in TEAMS or Room.list_drop(self, token)

    def load_pool(self, session, slate, sp: Optional[D.DraftSpec] = None, size: Optional[int] = None, games: Optional[list] = None,
                  moves: Optional[dict] = None) -> D.Pool:
        return P.load_pool(session, str(slate), sp or self.spec(), self.settings(), size=size, games=games, moves=moves)

    def pool_info(self, slate, pool: D.Pool) -> dict:
        info = Room.pool_info(self, slate, pool)
        at, stamp = P.drawn_at(slate)
        info.update(projected_at=at, oldest_at=at, stamp=stamp)
        return info

    def find(self, session, slate, key: str) -> Optional[str]:
        """A player of the working slate outside the pool (projected at nothing, or of a game the draft is not over)."""
        from ivan.core.utils import normalize_name
        from ivan.sports.nfl.models import NFLPlayer
        for (nm,) in session.query(NFLPlayer.name).all():
            if normalize_name(str(nm)) == key:
                return str(nm)
        return None

    def warnings(self, pool: D.Pool, order: np.ndarray) -> List[str]:
        quest = [pool.meta[i]["name"] for i in np.argsort(order)[:72] if str(pool.meta[i].get("status") or "").upper() in QUESTIONABLE]
        return [f"questionable and drawn as playing (the worlds hold no scratch): {', '.join(quest)}"] if quest else []

    def listed(self, session, slate) -> List[dict]:
        from ivan.sports.nfl.draft import contests as C
        return C.listed(session, str(slate), self.settings()["contest_match"])

    def fetch_contests(self, session, slate, log=print) -> int:
        from ivan.sports.nfl.draft import contests as C
        return C.fetch(session, str(slate), self.settings()["contest_match"], log=log)

    def contest(self, session, contest_id: int, log=print) -> D.Contest:
        from ivan.sports.nfl.draft import contests as C
        return C.contest(session, int(contest_id), log=log)


ROOM = NFLRoom()
BOARD = Board(ROOM)


def slate_key(session, given: Optional[str] = None) -> str:
    """The slate a command works: the one given, else the working slate. Raises ValueError when there is neither."""
    if given not in (None, ""):
        return str(given)
    from ivan.sports.nfl.working import working
    key = working(session)[0]
    if key is None:
        raise ValueError("no working slate: ingest one first (scripts/nfl/ingest.py -p), or name a slate with drafts on file (--slate KEY)")
    return str(key)
