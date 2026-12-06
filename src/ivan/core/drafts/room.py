# src/ivan/core/drafts/room.py
"""
Room: what a sport gives the draft board (ivan.core.drafts.board.Board). The board, the records, the saved contests, the
list and the fit know no sport; they ask the Room for

    the format        settings() (config/<sport>.json battle_royale over DEFAULT), spec(), spec_of(contest)
    the players       load_pool(session, slate, ...) -> ivan.core.draft.Pool (names, seats, our mean, the public number, the
                      draws, the room's list), pool_info(slate, pool), normalize(name), find(session, slate, key),
                      plays(pool), warnings(pool, order)
    the files         drafts_dir(slate), list_path(slate), saved_path(), tau_path(), slates(), session(slate)
    the contests      listed / fetch_contests / contest (DraftKings by id); by hand and saved are the board's own
    the money         bankroll(), model() (the pick model at the fitted tau)

A slate is whatever the sport calls one (NBA: a draft group, an int; NFL: the working slate's key, a string): key() makes
it canonical, seed() a number for the draws.
"""
from __future__ import annotations

import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ivan.core import draft as D

COMMON = {
    "lobby_size": 6, "pool_size": 120, "field_lobbies": 2000, "rollouts": 48, "candidates": 24, "contest_match": "royale",
    "tau": 0.3,                       # the pick model's looseness until the fit has written the sport's draft_pick.json
    "bankroll_dollars": None,         # the book column's bankroll; None: read from our results (ivan.core.bankroll)
    "rank_by": "list",                # the table's order: list (the room's list: who goes when), or a value: book, ev, or new
    "big_night": 0.1,                 # a player's big nights: this share of the worlds, the ones he scores most in (the covered column)
}


class Room:
    sport = ""                        # "nba": the config file, the words of a message
    label = ""                        # "NBA"
    script = ""                       # "scripts/nba/draft.py": what a button's title names
    DEFAULT: dict = dict(COMMON, seats=[])
    LOBBY_MIN, LOBBY_MAX = 2, 12
    WORDS = {
        "unknown": "'{name}' is not a player on this slate (a player the slate does not hold: record him as not listed)",
        "outside": "taken but not in the pool (ruled out, projected at nothing, or not on the slate)",
        "no_game": "the slate does not project {games} (its games: {have})",
        "empty": "the slate holds no projected players yet (ingest and project it first)",
        "stand_in": "no list on file: the other drafters are picking off our public number, not DraftKings' ADP (paste the room's list)",
    }

    def __init__(self) -> None:
        self._bank: Dict[str, object] = {}

    # ------------------------------------------------------------------------- the format
    def settings(self) -> dict:
        """config/<sport>.json battle_royale laid over DEFAULT."""
        from ivan.core.config import cfg, load_config
        try:
            got = cfg(load_config(self.sport), "battle_royale", {}) or {}
        except Exception:   # noqa: BLE001 - no config: the defaults
            got = {}
        return {**self.DEFAULT, **{k: v for k, v in got.items() if not str(k).startswith("_")}}

    def spec(self, lobby: Optional[int] = None) -> D.DraftSpec:
        """The format: the config's seats, in a lobby of `lobby` teams (None or 0: battle_royale.lobby_size)."""
        return D.DraftSpec.from_config(self.settings()).sized(lobby)

    def lobby_of(self, contest) -> int:
        """The teams in each draft of a contest (a core.draft.Contest, or a record's contest dict): its own `lobby`, else
        battle_royale.lobby_size."""
        n = contest.get("lobby") if isinstance(contest, dict) else getattr(contest, "lobby", 0)
        return int(n or 0) or int(self.settings()["lobby_size"])

    def spec_of(self, contest) -> D.DraftSpec:
        """The format of one draft: the seats of the config in a lobby of its contest's size."""
        return self.spec(lobby=self.lobby_of(contest))

    def check_lobby(self, n) -> int:
        try:
            n = int(str(n).strip())
        except (TypeError, ValueError):
            raise ValueError(f"teams: '{n}' is not a number of teams") from None
        if not self.LOBBY_MIN <= n <= self.LOBBY_MAX:
            raise ValueError(f"teams: a draft has {self.LOBBY_MIN} to {self.LOBBY_MAX} teams, not {n}")
        return n

    # ------------------------------------------------------------------------- the slate and its files
    def key(self, slate):
        return slate

    def seed(self, slate) -> int:
        """A number for the slate's draws."""
        return zlib.crc32(str(self.key(slate)).encode("utf-8"))

    def record_head(self, slate) -> dict:
        """What a new draft's record says about its slate."""
        return dict(slate=self.key(slate))

    def drafts_dir(self, slate) -> Path:
        raise NotImplementedError

    def list_path(self, slate) -> Path:
        raise NotImplementedError

    def saved_path(self) -> Path:
        raise NotImplementedError

    def published_path(self) -> Path:
        """Where a pull leaves the laptop's saved contests on a consumer (ivan.core.feed, TABLES[sport]["draft_contests"])."""
        p = self.saved_path()
        return p.with_name(p.stem + ".published.json")

    def consumer(self) -> bool:
        """The server pulling the laptop's data: its drafts are its own, it asks DraftKings nothing and has no bankroll."""
        from ivan.core import feed
        return feed.producer_source() is not None

    def positions_path(self) -> Optional[Path]:
        """The sport's draft-room positions kept across slates (drafts.lists.keep_positions). None: the sport keeps none
        (its room goes by the slate's positions)."""
        return None

    def tau_path(self) -> Path:
        raise NotImplementedError

    def slates(self) -> list:
        """Every slate that may hold drafts (the fit and the saved contests' seed read them all)."""
        return []

    @contextmanager
    def session(self, slate):
        """A database session on the slate, closed afterwards."""
        raise NotImplementedError
        yield   # pragma: no cover

    # ------------------------------------------------------------------------- the players
    def normalize(self, name: str) -> str:
        from ivan.core.utils import normalize_name
        return normalize_name(str(name))

    def list_drop(self, token: str) -> bool:
        """A word of a pasted list's line that is not part of the player's name (a position, a team code, a status)."""
        return token.upper() in ("Q", "O", "OUT", "GTD", "D", "P", "@", "VS", "VS.")

    def load_pool(self, session, slate, sp: Optional[D.DraftSpec] = None, size: Optional[int] = None, games: Optional[list] = None,
                  moves: Optional[dict] = None) -> D.Pool:
        raise NotImplementedError

    def list_info(self, slate, pool: D.Pool) -> Optional[dict]:
        """The list on file against the pool: {at, source, n, matched, missing (on the list, not in the pool), unlisted (the
        best of the pool with no place on it: a name that did not match, or a player the room does not have)}; None: no list."""
        from ivan.core.drafts import lists as L
        lst = L.read(self.list_path(slate))
        if not lst:
            return None
        idx = pool.index()
        on = [k for k in lst["adp"] if k in idx]
        missing = sorted((k for k in lst["adp"] if k not in idx), key=lambda k: lst["adp"][k])
        unlisted = [pool.meta[i]["name"] for i in np.argsort(-pool.public) if pool.names[i] not in lst["adp"]][:6] if len(on) < len(pool) else []
        return dict(at=lst.get("at"), source=lst.get("source"), n=len(lst["adp"]), matched=len(on), missing=missing[:8], unlisted=unlisted,
                    positions=len(lst.get("positions") or {}))

    def pool_info(self, slate, pool: D.Pool) -> dict:
        """What the board says about the pool: list, players, worlds, projected_at, oldest_at, teams, games, slates."""
        games = sorted({game_key(m["team"], m["opponent"]) for m in pool.meta if m.get("opponent")})
        return dict(list=self.list_info(slate, pool), players=len(pool), worlds=int(pool.S.shape[0]) if len(pool) else 0, projected_at=None, oldest_at=None,
                    teams=sorted({m["team"] for m in pool.meta}), games=games, slates=[self.key(slate)])

    def find(self, session, slate, key: str) -> Optional[str]:
        """A player the slate knows who is not in the pool (ruled out, projected at nothing): his name as shown, else None."""
        return None

    def plays(self, pool: D.Pool) -> Tuple[np.ndarray, np.ndarray]:
        """([P] the share of the worlds each player plays in, [P] our mean in those). Default: he plays in all of them."""
        return np.ones(len(pool)), np.asarray(pool.ours, dtype=float)

    def warnings(self, pool: D.Pool, order: np.ndarray) -> List[str]:
        """Things to know about the pool as the room's list orders it (order [P]: the list's positions)."""
        return []

    # ------------------------------------------------------------------------- the contests DraftKings lists
    def listed(self, session, slate) -> List[dict]:
        """The format's contests on file for the slate: [{contest_id, name, fee, entries, draft_group, paid}]."""
        return []

    def fetch_contests(self, session, slate, log=print) -> int:
        """The lobby's contests of the format stored; how many are on file for the slate afterwards."""
        return 0

    def contest(self, session, contest_id: int, log=print) -> D.Contest:
        """One contest by its DraftKings id. Raises ValueError with what is missing."""
        raise ValueError(f"contest {contest_id}: enter its size, fee and payouts by hand")

    # ------------------------------------------------------------------------- the drafters, the money
    def model(self) -> D.PickModel:
        """The drafters: off the room's list, as loose as the drafts on file say (drafts.fit; config tau before a fit)."""
        from ivan.core.drafts import fit as F
        return D.PickModel(tau=F.tau(self))

    def bankroll(self) -> Optional[dict]:
        """The bankroll the book column is read on: config battle_royale.bankroll_dollars, else our results
        (ivan.core.bankroll), read at most every ten minutes. None when neither gives a positive figure, and on a consumer
        (the server: the config and the results are the laptop's, not its drafter's)."""
        if self.consumer():
            return None
        given = self.settings().get("bankroll_dollars")
        if given:
            return dict(bankroll=float(given), source="config")
        if self._bank.get("at") and time.time() - float(self._bank["at"]) < 600:
            return self._bank.get("info")                               # type: ignore[return-value]
        info = None
        try:
            from ivan.core import bankroll as BK
            cur = BK.current()
            if float(cur.get("bankroll") or 0) > 0:
                info = dict(bankroll=float(cur["bankroll"]), source="results")
        except Exception:   # noqa: BLE001 - no ledger: no book column
            info = None
        self._bank.update(at=time.time(), info=info)
        return info


def game_key(team: str, opponent: str) -> str:
    return "-".join(sorted([str(team or "").upper(), str(opponent or "").upper()]))
