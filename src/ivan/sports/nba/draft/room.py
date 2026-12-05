# src/ivan/sports/nba/draft/room.py
"""
The NBA's Room for the shared draft board (ivan.core.drafts): the pool out of the night's projection stores (draft.pool),
a slate = a DraftKings draft group, its drafts under the slate's directory, NBA names, the play chance out of the worlds
(a zero is a night he sits), the questionable warning, the contests from the NBA contest tables.

The settings, the pick model and the bankroll are read through draft.board's own names at call time, so the board module
stays the one place they are set (and replaced in a test).
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ivan.core import draft as D
from ivan.core.drafts.room import Room
from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import pool as P
from ivan.sports.nba.models import NBAPlayer
from ivan.sports.nba.names import normalize_name


class NBARoom(Room):
    sport, label, script = "nba", "NBA", "scripts/nba/draft.py"
    DEFAULT = P.DEFAULT
    LOBBY_MIN, LOBBY_MAX = P.LOBBY_MIN, P.LOBBY_MAX
    WORDS = dict(Room.WORDS,
                 unknown="'{name}' is not a player on tonight's held slates (a player of a game no held slate covers: record him as not listed)",
                 outside="taken but not in the pool (ruled out, projected at nothing, or of a game no held slate covers)",
                 no_game="no held slate projects {games} (the night's games: {have})",
                 empty="the projection store holds no draws for this slate yet (refresh or project it first)")

    def settings(self) -> dict:
        from ivan.sports.nba.draft import board as B
        return B.settings()

    def key(self, slate) -> int:
        return int(slate)

    def seed(self, slate) -> int:
        return int(slate)

    def record_head(self, slate) -> dict:
        return dict(draft_group=int(slate))

    def drafts_dir(self, slate) -> Path:
        return S.paths(int(slate)).root / "drafts"

    def list_path(self, slate) -> Path:
        return S.paths(int(slate)).root / "draft_list.json"

    def saved_path(self) -> Path:
        from ivan.sports.nba.draft import contests as C
        return C.saved_path()

    def positions_path(self) -> Path:
        return P.positions_path()

    def tau_path(self) -> Path:
        from ivan.sports.nba.draft import fit as F
        return F.PATH

    def slates(self) -> list:
        return [int(dg) for dg in S.held()]

    @contextmanager
    def session(self, slate):
        sess = S.session(int(slate))
        try:
            yield sess
        finally:
            sess.close()

    def normalize(self, name: str) -> str:
        return normalize_name(str(name))

    def list_drop(self, token: str) -> bool:
        from ivan.sports.nba.draft import lists as L
        return L.drop(token)

    def load_pool(self, session, slate, sp: Optional[D.DraftSpec] = None, size: Optional[int] = None, games: Optional[list] = None,
                  moves: Optional[dict] = None) -> D.Pool:
        return P.load_pool(session, int(slate), sp, size=size, games=games, moves=moves)

    def pool_info(self, slate, pool: D.Pool) -> dict:
        return P.pool_info(int(slate), pool)

    def find(self, session, slate, key: str) -> Optional[str]:
        """A player of one of the night's held slates outside the pool (ruled out or projected at nothing)."""
        for p in session.query(NBAPlayer).all():
            if normalize_name(str(p.name)) == key:
                return str(p.name)
        for other in (P.night_slates(int(slate))[1:] if slate is not None else []):
            sess = S.session(other)
            try:
                for (nm,) in sess.query(NBAPlayer.name).all():
                    if normalize_name(str(nm)) == key:
                        return str(nm)
            finally:
                sess.close()
        return None

    def plays(self, pool: D.Pool) -> Tuple[np.ndarray, np.ndarray]:
        """The share of the worlds he is on the floor (a world he scores nothing in is a night he sits), and our mean in those."""
        zero = (pool.S <= 0).mean(0)
        on_mean = np.array([float(pool.S[:, i][pool.S[:, i] > 0].mean()) if zero[i] < 1.0 else 0.0 for i in range(len(pool))])
        return 1.0 - zero, on_mean

    def warnings(self, pool: D.Pool, order: np.ndarray) -> List[str]:
        zero = (pool.S <= 0).mean(0)
        quest = {str(q).upper() for q in self.settings().get("questionable") or []}
        sure = [pool.meta[i]["name"] for i in np.argsort(order)[:72]
                if str(pool.meta[i].get("status") or "").upper() in quest and pool.meta[i].get("p_play") is None and zero[i] < 0.02]
        out = [f"questionable and drawn as certain to play (no play % set on the team page): {', '.join(sure)}"] if sure else []
        both = [f"{pool.meta[i]['name']} ({pool.meta[i]['position']})" for i in np.argsort(order)[:72]
                if pool.meta[i].get("position_source") == "slate" and P.straddles(pool.meta[i]["position"])]
        if both:
            out.append("no draft-room position on file, offered at both G and F/C by the slate's positions (upload DraftKings' rankings csv: "
                       f"the room gives each player one): {', '.join(both)}")
        return out

    def listed(self, session, slate) -> List[dict]:
        from ivan.sports.nba.draft import contests as C
        return C.listed(session, int(slate))

    def fetch_contests(self, session, slate, log=print) -> int:
        from ivan.sports.nba.draft import contests as C
        return C.fetch(session, int(slate), log=log)

    def contest(self, session, contest_id: int, log=print) -> D.Contest:
        from ivan.sports.nba.draft import contests as C
        return C.contest(session, int(contest_id), log=log)

    def model(self) -> D.PickModel:
        from ivan.sports.nba.draft import board as B
        return B.model()

    def bankroll(self) -> Optional[dict]:
        from ivan.sports.nba.draft import board as B
        return B.bankroll()


ROOM = NBARoom()
