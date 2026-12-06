# src/ivan/core/drafts/board.py
"""
The draft board over a sport's Room: what a desk's Draft view (ivan.web.drafts) and scripts/<sport>/draft.py both call.

    Board(room)
    new(session, slate, seat, contest)       start a draft in a contest from seat 1 to the contest's teams a draft (its
                                             `lobby`; the config's lobby_size when it names none) -> its record
    pick(session, slate, draft_id, name)     the player goes to whoever is on the clock (the snake order says who)
    replace(session, slate, draft_id, k, name)   correct one earlier pick in place
    undo(slate, draft_id)                    take the last pick back
    state(session, slate, rec)               the board: who is on the clock, the available players in the board's order (each
                                             candidate's finished-team value when taken at my next pick, my later picks
                                             following the same order: core.draft.rank_candidates), the draft's teams, my team
    exposure(session, slate)                 across the slate's drafts: per player the drafts I hold him in, the fees in on
                                             those teams and the expected winnings riding on them
    mock(session, slate, seat, contest)      a whole draft against the pick model, my seat taking the board's first every time
    set_list(slate, text)                    the room's list (DraftKings' ADP) pasted in: what the other drafters pick from
    set_games(session, slate, draft_id, games)   the games this draft is over (None: every game of the pool)
    set_values(slate, draft_id, on, ahead)            the draft's values off (picks only, at once) or on; ahead: with them off,
                                                      valued all the same from that many picks before mine
    state_soon(session, slate, rec)                   state() that does not wait for values computed ahead of my pick
    set_sims(slate, draft_id, rollouts, candidates)   how much this draft's board computes at every pick (None: the config's)
    set_news(session, slate, draft_id, before, moves)   the share of the contest's pods that drafted before the news, and
                                             where the news puts a player on the list for the pods still to draft

The pool is the Room's (read again on every call: the board is on the projection as it stands); the field (the simulated
pods of the contest) is kept in memory by what it was built on and rebuilt when the projection, the list, the news or the
contest change. The drafters pick off the room's list (core.draft.PickModel, its tau from drafts.fit).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np

from ivan.core import draft as D
from ivan.core.drafts import contests as C
from ivan.core.drafts import lists as L
from ivan.core.drafts import records as R
from ivan.core.drafts.room import Room, game_key
from ivan.core.seed import seed_for

Log = Callable[[str], None]
FIELDS_KEEP = 6
BOARD_KEEP = 12                           # rows of the board kept in the record at each of my picks


def _pool_key(pool: D.Pool) -> str:
    h = hashlib.sha1()
    h.update("|".join(pool.names).encode())
    h.update(np.round(pool.public, 1).tobytes()); h.update(np.round(pool.ours, 1).tobytes()); h.update(np.asarray(pool.mask).tobytes())
    h.update(np.round(D.pool_pos(pool), 2).tobytes()); h.update(np.round(D.pool_pos(pool, before=True), 2).tobytes())
    h.update(str(pool.S.shape).encode())
    return h.hexdigest()[:16]


def room_list(pool: D.Pool) -> np.ndarray:
    """[P] the list as the room shows it (before any hand move)."""
    return D.pool_pos(pool, before=True)


def _game(m: dict) -> str:
    return game_key(m.get("team"), m.get("opponent"))


class Board:
    def __init__(self, room: Room) -> None:
        self.room = room
        self.LOCK = threading.RLock()         # one draft mutation or field build at a time in this process
        self.fields: Dict[tuple, D.Field] = {}
        self.ready: Dict[str, dict] = {}      # state_soon: the valued boards computed ahead of my pick, by the record they are of
        self.running: set = set()

    # ------------------------------------------------------------------------- the pool, the field
    def dir(self, slate):
        return self.room.drafts_dir(slate)

    def records(self, slate) -> List[dict]:
        return R.all_of(self.dir(slate))

    def pool_of(self, session, slate, rec: Optional[dict] = None, sp: Optional[D.DraftSpec] = None) -> D.Pool:
        """A draft's pool: the slate's, narrowed to the draft's games, the list moved by the draft's news."""
        rec = rec or {}
        return self.room.load_pool(session, slate, sp or self.room.spec(), games=rec.get("games") or None, moves=rec.get("moves") or None)

    def field_of(self, slate, pool: D.Pool, contest: D.Contest, sp: Optional[D.DraftSpec] = None, log: Optional[Log] = None, before: float = 0.0) -> D.Field:
        """The contest's simulated field on this pool (battle_royale.field_lobbies pods of the pick model, each of the
        contest's teams a draft, the share `before` of them on the list as it was before the news), cached in memory."""
        room = self.room
        sp = (sp or room.spec()).sized(room.lobby_of(contest))
        st = room.settings()
        nz = room.model()
        before = round(float(before or 0.0), 3)
        key = (room.key(slate), _pool_key(pool), C.key(contest), nz, int(st["field_lobbies"]), sp, before)
        with self.LOCK:
            fld = self.fields.get(key)
            if fld is None:
                t0 = time.time()
                rng = np.random.default_rng(seed_for(f"draft/field/{room.key(slate)}", default=room.seed(slate)))
                fld = D.build_field(sp, pool, contest, rng, n_lobbies=int(st["field_lobbies"]), model=nz, before=before)
                self.fields[key] = fld
                for old in list(self.fields)[:-FIELDS_KEEP]:
                    self.fields.pop(old, None)
                if log:
                    log(f"field: {fld.n_teams:,} teams ({fld.distinct:,} different) drafted in {int(st['field_lobbies']):,} pods at tau {nz.tau:g}"
                        + (f", {fld.before:.0%} of them before the news" if fld.before else "") + f", read at {contest.entries:,} entries ({time.time() - t0:.1f}s)")
            return fld

    # ------------------------------------------------------------------------- the draft's record
    def new(self, session, slate, seat: int, contest: D.Contest) -> dict:
        room = self.room
        with self.LOCK:
            contest = C.with_lobby(room, contest, room.lobby_of(contest))    # the record says how many teams, whatever the config says later
            rec = R.create(self.dir(slate), int(seat), C.to_dict(contest), contest.lobby, **room.record_head(slate))
            try:
                C.save(room, contest)                                 # kept for the next slate's picker
            except OSError:
                pass
            return rec

    def record(self, slate, draft_id: int) -> dict:
        rec = R.load(self.dir(slate), int(draft_id))
        if rec is None:
            raise ValueError(f"no draft {draft_id} on slate {self.room.key(slate)} (drafts: {', '.join(str(i) for i in R.ids(self.dir(slate))) or 'none'})")
        return rec

    def resolve(self, session, pool: D.Pool, name: str, slate=None, outside: bool = False) -> tuple:
        """A typed or clicked name -> (the pool's key, the name as shown, in the pool). The key itself, else the one pool
        player whose name holds the text, else a player the slate knows outside the pool (Room.find: ruled out or projected
        at nothing: he can still be taken by somebody). `outside`: a name found nowhere is recorded as typed; without it
        that is an error, so a typo is not a pick."""
        key = self.room.normalize(str(name))
        idx = pool.index()
        if key in idx:
            return key, pool.meta[idx[key]]["name"], True
        hits = [n for n in pool.names if key and key in n]
        if len(hits) == 1:
            return hits[0], pool.meta[idx[hits[0]]]["name"], True
        if len(hits) > 1:
            raise ValueError(f"'{name}' is {len(hits)} players: {', '.join(hits[:6])}")
        shown = self.room.find(session, slate, key) if key else None
        if shown is not None:
            return key, shown, False
        if outside and key:
            return key, str(name).strip(), False
        raise ValueError(self.room.WORDS["unknown"].format(name=name))

    def pick(self, session, slate, draft_id: int, name: str, outside: bool = False) -> dict:
        """Give the player to the seat on the clock. Raises ValueError when the draft is over, the player is unknown or
        taken. `outside`: record a name the slate does not know (a player without a projection)."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            sp = self.room.spec_of(rec["contest"])
            k = len(rec["picks"])
            if k >= sp.n_picks:
                raise ValueError(f"draft {draft_id} is over ({sp.n_picks} picks)")
            pool = self.pool_of(session, slate, rec, sp)
            key, shown, in_pool = self.resolve(session, pool, name, slate=slate, outside=outside)
            if any(p["player"] == key for p in rec["picks"]):
                raise ValueError(f"{shown} is already taken in draft {draft_id}")
            seat = sp.seat_of_pick(k)
            ahead = self.ready.get(self._rec_key(slate, rec))         # the values computed ahead of this pick, when they were
            if seat == int(rec["seat"]) - 1 and (rec.get("values", True) is not False or ahead is not None):   # my pick: keep what the board said (nothing when it said nothing)
                try:
                    st = ahead if ahead is not None else self.state(session, slate, rec, pool=pool)
                    rec.setdefault("boards", {})[str(k)] = [dict(player=r["key"], ev=r["ev"], gap=r["gap"], gone_after=r["gone_after"], lst=r["lst"])
                                                            for r in sorted((r for r in st["rows"] if r["ev"] is not None), key=lambda r: -r[st["value_by"]])][:BOARD_KEEP]
                except Exception:   # noqa: BLE001 - the pick is recorded whatever the board could say
                    pass
            rec["picks"].append(dict(k=k, seat=seat + 1, player=key, name=shown, at=datetime.now().isoformat(timespec="seconds")))
            if len(pool):                                             # the list this draft was made from: what drafts.fit reads it against
                rec["list"] = {n: round(float(v), 2) for n, v in zip(pool.names, room_list(pool)) if np.isfinite(v)}
                rec["list_source"] = "adp" if pool.adp is not None else "public number"
            return R.save(self.dir(slate), rec)

    def replace(self, session, slate, draft_id: int, k: int, name: str, outside: bool = False) -> dict:
        """Correct pick k (0-based) in place: the player recorded there becomes `name`, every other pick stands. For a click
        that went to the wrong row, found a few picks later: no undoing back to it."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            k = int(k)
            if not 0 <= k < len(rec["picks"]):
                raise ValueError(f"draft {draft_id} has no pick {k + 1} yet ({len(rec['picks'])} made)")
            pool = self.pool_of(session, slate, rec)
            key, shown, _ = self.resolve(session, pool, name, slate=slate, outside=outside)
            if any(p["player"] == key for i, p in enumerate(rec["picks"]) if i != k):
                raise ValueError(f"{shown} is already taken in draft {draft_id}")
            was = rec["picks"][k]["name"]
            rec["picks"][k].update(player=key, name=shown, corrected_from=was, at=datetime.now().isoformat(timespec="seconds"))
            return R.save(self.dir(slate), rec)

    def undo(self, slate, draft_id: int) -> dict:
        with self.LOCK:
            rec = self.record(slate, draft_id)
            if rec["picks"]:
                last = rec["picks"].pop()
                (rec.get("boards") or {}).pop(str(last["k"]), None)
                R.save(self.dir(slate), rec)
            return rec

    def delete(self, slate, draft_id: int) -> bool:
        with self.LOCK:
            return R.delete(self.dir(slate), int(draft_id))

    # ------------------------------------------------------------------------- the list, the games, the news
    def set_list(self, slate, text: str, source: str = "pasted") -> dict:
        """The room's list: DraftKings' rankings csv, or the room's table pasted in (drafts.lists.parse). Empty text clears it
        (the public number orders the room again). A csv's position column is the room's own position for each player: kept
        with the list and laid over the sport's set (room.positions_path). Returns {n, cleared, columns (the csv columns read,
        None for pasted lines), positions (how many read), moved ({player: (was, now)} against the kept set)}."""
        room = self.room
        with self.LOCK:
            adp = L.parse(text, room.normalize, room.list_drop)
            cols = L.columns(text)
            if cols is not None:
                source = f"{source}: {cols['names']} / " + (cols["adp_name"] if cols["adp_name"] else "the order of the rows")
            if not adp:
                if str(text or "").strip():
                    raise ValueError("no player read from the list: one player a line, his name and his ADP")
                return dict(n=0, cleared=L.clear(room.list_path(slate)), columns=None, positions=0, moved={})
            pos = L.positions(text, room.normalize)                    # the room's own position for each player (a csv's column)
            L.write(room.list_path(slate), adp, source, positions=pos)
            moved = L.keep_positions(room.positions_path(), pos) if pos and room.positions_path() else {}
            return dict(n=len(adp), cleared=False, columns=cols, positions=len(pos), moved=moved)

    def games(self, session, slate) -> List[dict]:
        """Every game the slate's pool projects: [{key, tip, players}] by tip."""
        pool = self.room.load_pool(session, slate, self.room.spec(), size=10 ** 6)
        by: Dict[str, dict] = {}
        for m in pool.meta:
            if not m.get("opponent"):
                continue
            g = by.setdefault(_game(m), dict(key=_game(m), tip=m.get("tip"), players=0))
            g["players"] += 1
        return sorted(by.values(), key=lambda g: (str(g["tip"] or ""), g["key"]))

    def set_games(self, session, slate, draft_id: int, games: Optional[List[str]]) -> dict:
        """The games this draft is over: keys as games() gives them ("BOS-NYK"); None or all of them: every game."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            have = [g["key"] for g in self.games(session, slate)]
            want = [str(g).strip().upper() for g in (games or []) if str(g).strip()]
            unknown = [g for g in want if g not in have]
            if unknown:
                raise ValueError(self.room.WORDS["no_game"].format(games=", ".join(unknown), have=" ".join(have) or "none"))
            rec["games"] = None if not want or set(want) == set(have) else [g for g in have if g in want]
            return R.save(self.dir(slate), rec)

    def set_news(self, session, slate, draft_id: int, before: Optional[float] = None, moves: Optional[Dict[str, object]] = None) -> dict:
        """before: the share (0-1) of the contest's pods that had drafted before the news. moves: {a player's name: his
        position on the list for the pods still to draft, "out" (nobody takes him now), or None to drop his move}. A player
        ruled out in the pool needs no move: he is off the list now by his status."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            if before is not None:
                if not 0.0 <= float(before) <= 1.0:
                    raise ValueError("before: a share between 0 and 1")
                rec["before"] = float(before)
            if moves:
                pool = self.pool_of(session, slate, dict(games=rec.get("games")))
                cur = dict(rec.get("moves") or {})
                for name, v in moves.items():
                    key, _, in_pool = self.resolve(session, pool, str(name), slate=slate)
                    if not in_pool:
                        raise ValueError(f"{name} is not in this draft's pool")
                    if v is None or str(v).strip() == "":
                        cur.pop(key, None)
                    elif str(v).strip().lower() == "out":
                        cur[key] = "out"
                    else:
                        cur[key] = float(v)
                rec["moves"] = cur
            return R.save(self.dir(slate), rec)

    SIMS = dict(rollouts=(4, 400), candidates=(8, 200))               # what set_sims takes

    def sims_of(self, rec: dict) -> dict:
        """What a draft's board computes at every pick: {rollouts (finished drafts rolled per candidate), candidates (the
        players valued: the next off the room's list that my roster can seat), own (the ones set on this
        draft; the rest are config battle_royale's)}."""
        st = self.room.settings()
        own = {k: int(v) for k, v in (rec.get("sims") or {}).items() if k in self.SIMS and v}
        return dict(rollouts=int(own.get("rollouts") or st["rollouts"]), candidates=int(own.get("candidates") or st["candidates"]), own=own)

    def set_sims(self, slate, draft_id: int, rollouts=None, candidates=None, reset: bool = False) -> dict:
        """This draft's own rollouts and candidates (a number each; None leaves one as it is; reset: back to the config's).
        More of either is slower by as much: the board's time is about candidates x rollouts."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            own = {} if reset else dict(rec.get("sims") or {})
            for key, v in (("rollouts", rollouts), ("candidates", candidates)):
                if v is None or str(v).strip() == "":
                    continue
                lo, hi = self.SIMS[key]
                try:
                    n = int(str(v).strip())
                except ValueError:
                    raise ValueError(f"{key}: '{v}' is not a number") from None
                if not lo <= n <= hi:
                    raise ValueError(f"{key}: {lo} to {hi}, not {n}")
                own[key] = n
            rec["sims"] = own
            return R.save(self.dir(slate), rec)

    AHEAD = (0, 6)                                                    # what set_values takes for `ahead`

    def set_values(self, slate, draft_id: int, on: Optional[bool] = None, ahead=None) -> dict:
        """Turn this draft's values off or on (None: as they are). Off: the board records picks and shows the room (the
        grid, the teams, the table in the list's order with my turns) and computes no dollars and no gone chances, so every
        pick comes back at once; on: the values of the board as it stands. `ahead` (0-6; None or '': as it is): with the
        values off, they are computed all the same once my pick is that many picks away or fewer (1: from the pick before
        mine; 0: never), so the board is ready when I am on the clock."""
        with self.LOCK:
            rec = self.record(slate, draft_id)
            if on is not None:
                rec["values"] = bool(on)
            if ahead is not None and str(ahead).strip() != "":
                try:
                    n = int(str(ahead).strip())
                except ValueError:
                    raise ValueError(f"ahead: '{ahead}' is not a number") from None
                if not self.AHEAD[0] <= n <= self.AHEAD[1]:
                    raise ValueError(f"ahead: {self.AHEAD[0]} to {self.AHEAD[1]} picks, not {n}")
                rec["ahead"] = n
            return R.save(self.dir(slate), rec)

    def _rec_key(self, slate, rec: dict) -> str:
        return hashlib.sha1(json.dumps([str(self.room.key(slate)), {k: v for k, v in rec.items() if k != "boards"}], sort_keys=True, default=str).encode()).hexdigest()

    def state_soon(self, session, slate, rec: dict) -> dict:
        """The board without waiting for values computed ahead of my pick (what the web view shows). Values on, or off
        with my pick further away than the draft's `ahead`: state() as it is. Off with my pick near: the board at once
        without values and `computing` True, the values computed behind it (a thread, its own session) and returned by the
        next call for the same record once they are ready."""
        quick = self.state(session, slate, rec, valued=False) if rec.get("values", True) is False else self.state(session, slate, rec)
        if quick.get("empty") or quick["valued"] or not quick.get("near"):
            return quick
        key = self._rec_key(slate, rec)
        if key in self.ready:
            return self.ready[key]
        if key not in self.running:
            self.running.add(key)

            def work():
                try:
                    with self.room.session(slate) as s:
                        st = self.state(s, slate, rec)
                    for old in list(self.ready)[:-3]:
                        self.ready.pop(old, None)
                    self.ready[key] = st
                except Exception as e:   # noqa: BLE001 - the page says what failed, and the board without values stays
                    self.ready[key] = dict(quick, warn=quick["warn"] + [f"values: {type(e).__name__}: {e}"])
                finally:
                    self.running.discard(key)
            threading.Thread(target=work, daemon=True).start()
        return dict(quick, computing=True)

    def book_of(self, session, slate, rec: dict, sp: D.DraftSpec, worlds: int, pool: Optional[D.Pool] = None) -> dict:
        """My finished teams of the slate's other drafts as one book: pay [W] what they are paid in each world together (each
        against its own contest's field), best [W] what the best paid of them is paid in each world (the worlds already
        covered), pay_even and best_even the same off each contest's even table (what a candidate's book $ and new $ are
        read beside: core.draft.book_value, new_dollars), fees, n."""
        W = int(worlds)
        pay = np.zeros(W); best = np.zeros(W); pay_even = np.zeros(W); best_even = np.zeros(W); fees = 0.0; n = 0
        for other in self.records(slate):
            if int(other["id"]) == int(rec["id"]):
                continue
            my = int(other["seat"]) - 1
            mine = [p for p in other["picks"] if int(p["seat"]) - 1 == my]
            if len(mine) < sp.rounds:
                continue
            same = (other.get("games") or None) == (rec.get("games") or None) and (other.get("moves") or None) == (rec.get("moves") or None)
            po = pool if (same and pool is not None) else self.pool_of(session, slate, other, sp)
            idx = po.index()
            ridx = [idx[p["player"]] for p in mine if p["player"] in idx]
            if not ridx or not len(po):
                continue
            fld = self.field_of(slate, po, C.from_dict(other["contest"]), sp, before=float(other.get("before") or 0.0))
            w = D.roster_pay(sp, po, ridx, fld); e = D.roster_pay(sp, po, ridx, fld, even=True)
            m = min(len(w), len(pay))
            pay = pay[:m] + w[:m]; pay_even = pay_even[:m] + e[:m]
            best = np.maximum(best[:m], w[:m]); best_even = np.maximum(best_even[:m], e[:m])
            fees += float(other["contest"].get("fee") or 0.0); n += 1
        return dict(pay=pay, best=best, pay_even=pay_even, best_even=best_even, fees=fees, n=n)

    # ------------------------------------------------------------------------- the board
    def state(self, session, slate, rec: dict, pool: Optional[D.Pool] = None, log: Optional[Log] = None, valued: Optional[bool] = None) -> dict:
        """
        The draft as the board shows it:
            draft, contest, seat (1-based), k (picks made), n_picks, round, over, on_clock (1-based seat or None), mine (I am on it),
            my_next (the pick I am valuing, 0-based; None when my team is full), picks_until (picks before it),
            rows     the available players in the order of rank_by: "list" (the default) as the room's list has them, else
                     the candidates by that value (book, ev or new) and the rest by our mean. best marks the candidate with
                     the highest value (value_by: book, ev or new), wherever he is in the table. Only the candidates carry
                     values (sims.candidates: the next off the list that my roster can seat); the rest have ev None. In
                     the list's order a row's turn {pick, n} says one of my turns falls above it: the room makes n picks
                     before my pick `pick`, so straight down the list the n rows above are gone by then (turns: the same)
            valued   False when nothing is valued (the draft's values are off, set_values, and my pick is not within its
                     `ahead`; or `valued` False was asked): no row has dollars, gone_next and gone_after are None
            switch, ahead, near   the draft's switch, its `ahead`, and whether my pick is within it
            sims     {rollouts, candidates, own (set on this draft), default (the config's), limits} key, name, team, opp, pos, status, pub_source, ours, pub, lst (his place on the room's list),
                     now (his place for the pods still to draft, when the news moved it; None: off it), adp (the mean pick in
                     the simulated pods), drafted (the share of pods he goes in), own (the share of the contest's teams that
                     hold him: drafted / the teams of a pod), p_on (the share of the worlds he plays in: Room.plays), on_mean
                     (our mean in those), ev (team $: the finished team's expected pay off the even table, core.draft.even_tiers; what
                     book, new and gap are read from), real (its expected pay off the contest's own table: mostly first
                     place, so a few worlds), gap, gap_se, close (gap within two standard errors), book (the team's worth
                     beside my other teams, in certain dollars: core.draft.book_value), new (what the team is paid above what
                     the best of my other finished teams is already paid in the same world: core.draft.new_dollars; equal to
                     ev with no finished team), held (my teams of the slate's other drafts he is on), covered (my finished
                     teams' pay on his big nights over their pay on all nights: core.draft.big_nights; None with no finished
                     team), cash, top (the finished team's chance of the top 1%), win (of the top 0.1%: the places that hold most of
                     the money), with_mine (what the players I hold score together on his big nights over what they score on
                     all nights, core.draft.big_nights: above 1 his ceiling comes with my team's, under 1 against it; None
                     before my first pick), first, gone_next, gone_after, legal (my roster can seat him), stack (a player of mine
                     is in his game)
            cover    my other finished teams in this draft's worlds: {n, mean (the best of them is paid this on average), paid
                     (the share of the worlds one of them is paid in), x10, x100 (... paid 10, 100 times this draft's fee),
                     big_night (the share of the worlds that is a big night), least, most ([{name, covered, held}]: of the
                     first 60 of the room's list, the players whose big nights my teams do worst and best in)} or None
            book     {n (my other finished teams), fees, ev (their expected pay), bankroll, source} or None (no bankroll known)
            games    the pool's games, each with on (in this draft's pool); before, moves: the draft's news
            lobby    the teams in the draft
            teams    its teams: seat, mine, players [{name, pos, team, seat_name, k, in_pool}]
            grid     the draft grid: [{round, forward (the order runs seat 1 -> the last), cells by seat: {k, n, seat, mine, current, name, pos, team}}]
            my       my team's value (roster_value; meaningful once `full`); my_seats: my team seat by seat, the open seats too
            info     the pool: players, worlds, projected_at; field: teams, cash line, first line
            warn     things to know (a pick outside the pool, a roster the config's seats do not fit)
        """
        t0 = time.time()
        room = self.room
        sp = room.spec_of(rec["contest"])
        st = room.settings()
        pool = pool if pool is not None else self.pool_of(session, slate, rec, sp)
        contest = C.from_dict(rec["contest"])
        my = int(rec["seat"]) - 1
        idx = pool.index()
        picks = [idx.get(p["player"], -1) for p in rec["picks"]]
        k = len(picks)
        over = k >= sp.n_picks
        out = dict(draft=int(rec["id"]), contest=rec["contest"], seat=my + 1, k=k, n_picks=sp.n_picks, lobby=sp.lobby_size, round=min(sp.rounds, k // sp.lobby_size + 1), over=over,
                   on_clock=None if over else sp.seat_of_pick(k) + 1, mine=(not over and sp.seat_of_pick(k) == my), rows=[], warn=[],
                   last=rec["picks"][-1] if rec["picks"] else None, seats=[dict(name=s.name, count=s.count, counted=s.counted) for s in sp.seats])
        info = room.pool_info(slate, pool)
        out["info"] = info
        if not len(pool):
            out.update(teams=[], my=None, my_next=None, picks_until=None, empty=room.WORDS["empty"])
            return out
        before = float(rec.get("before") or 0.0)
        fld = self.field_of(slate, pool, contest, sp, log=log, before=before)
        info.update(field_teams=fld.n_teams, field_distinct=fld.distinct, tau=float(fld.model.tau), cash_line=float(np.median(fld.cash)), first_line=float(np.median(fld.first)))
        lst = room_list(pool); now = D.pool_pos(pool)
        try:
            games_all = self.games(session, slate)
        except Exception:   # noqa: BLE001 - the picker is a convenience
            games_all = []
        on_games = set(rec.get("games") or [g["key"] for g in games_all])
        out["games"] = [dict(g, on=g["key"] in on_games) for g in games_all]
        out["before"] = before
        out["before_used"] = float(fld.before)
        out["moves"] = [dict(key=k, name=pool.meta[idx[k]]["name"] if k in idx else k, to=v) for k, v in (rec.get("moves") or {}).items()]
        if before and not fld.before:
            out["warn"].append("a share of the pods drafted before the news is set, but the list is the same before and after: move a player on the list (or wait for a status) for it to matter")
        if info.get("list") is None:
            out["warn"].append(room.WORDS["stand_in"])
        elif info["list"].get("unlisted"):
            out["warn"].append(f"not on the pasted list (placed after it): {', '.join(info['list']['unlisted'])}")
        out["warn"] += list(room.warnings(pool, lst))
        p_on, on_mean = room.plays(pool)

        # the teams
        teams = []
        for seat in range(sp.lobby_size):
            mine_ = [p for p in rec["picks"] if int(p["seat"]) - 1 == seat]
            masks = [int(pool.mask[idx[p["player"]]]) if p["player"] in idx else sp.mask([]) for p in mine_]
            names, fits = D.seating(sp, masks)
            players = []
            for p, sn in zip(mine_, names):
                m = pool.meta[idx[p["player"]]] if p["player"] in idx else {}
                players.append(dict(name=p["name"], key=p["player"], pos=m.get("position", ""), team=m.get("team", ""), seat_name=sn, k=int(p["k"]), in_pool=p["player"] in idx,
                                    ours=float(pool.ours[idx[p["player"]]]) if p["player"] in idx else None))
            if not fits:
                out["warn"].append(f"seat {seat + 1}'s players do not fit the seats in config battle_royale.seats: check the slot eligibility against DraftKings")
            teams.append(dict(seat=seat + 1, mine=seat == my, players=players, fits=fits))
        out["teams"] = teams
        # the draft grid: a row per round, a column per seat, every pick in its cell (the room's own board, to keep in step with it)
        by_k = {int(p["k"]): p for p in rec["picks"]}
        grid = []
        for r in range(sp.rounds):
            cells = [None] * sp.lobby_size
            for i in range(sp.lobby_size):
                kk = r * sp.lobby_size + i
                seat = sp.seat_of_pick(kk)
                p = by_k.get(kk)
                m = pool.meta[idx[p["player"]]] if p is not None and p["player"] in idx else {}
                cells[seat] = dict(k=kk, n=kk + 1, seat=seat + 1, mine=seat == my, current=(kk == k and not over), name=p["name"] if p else None,
                                   pos=m.get("position", ""), team=m.get("team", ""), in_pool=bool(p is not None and p["player"] in idx))
            grid.append(dict(round=r + 1, forward=r % 2 == 0, cells=cells))
        out["grid"] = grid
        outside = [p["name"] for p in rec["picks"] if p["player"] not in idx]
        if outside:
            out["warn"].append(f"{room.WORDS['outside']}: {', '.join(outside)}")
        my_idx = [idx[p["player"]] for p in rec["picks"] if int(p["seat"]) - 1 == my and p["player"] in idx]
        out["my"] = dict(D.roster_value(sp, pool, my_idx, fld), n=len(my_idx), fee=float(contest.fee), full=len(my_idx) >= sp.rounds)
        mine_team = teams[my]["players"]
        out["my_seats"] = []                                          # my team seat by seat, the open ones too
        for s in sp.seats:
            held = [p for p in mine_team if p["seat_name"] == s.name]
            out["my_seats"] += [dict(seat=s.name, counted=s.counted, player=p) for p in held] + [dict(seat=s.name, counted=s.counted, player=None)] * max(0, s.count - len(held))
        out["my_seats"] += [dict(seat="?", counted=False, player=p) for p in mine_team if p["seat_name"] is None]

        # the board's order
        seed = seed_for(f"draft/rank/{room.key(slate)}/{rec['id']}/{k}", default=(room.seed(slate) * 1000 + int(rec["id"])) * 100 + k)
        sims = self.sims_of(rec)
        out["sims"] = dict(sims, default=dict(rollouts=int(st["rollouts"]), candidates=int(st["candidates"])), limits=self.SIMS)
        at_ = D.next_pick_of(sp, my, k)
        out["ahead"] = int(rec.get("ahead") or 0)
        out["near"] = bool(out["ahead"] and at_ is not None and at_ - k <= out["ahead"])     # my pick is within the draft's `ahead`
        out["switch"] = rec.get("values", True) is not False          # the draft's own switch (set_values)
        out["valued"] = (out["switch"] or out["near"]) if valued is None else bool(valued)    # off: picks are recorded, nothing is valued
        if out["valued"]:
            rank = D.rank_candidates(sp, pool, picks, my, fld, np.random.default_rng(seed), n_cand=sims["candidates"], rollouts=sims["rollouts"])
        else:
            rank = dict(at=D.next_pick_of(sp, my, k), cand=np.zeros(0, dtype=np.int64), gone_next=None, gone_after=None)
        bank = room.bankroll()
        book_val = None
        out["book"] = None
        bk = self.book_of(session, slate, rec, sp, pool.S.shape[0], pool=pool) if out["valued"] else dict(n=0, fees=0.0, pay=np.zeros(0), best=np.zeros(0), pay_even=np.zeros(0), best_even=np.zeros(0))
        # coverage: my finished teams of the slate's other drafts, paid in the same worlds this draft is valued in
        held: Dict[str, int] = {}                                     # my teams of those drafts each player is on (finished or not)
        for other in self.records(slate):
            if int(other["id"]) != int(rec["id"]):
                for p in other["picks"]:
                    if int(p["seat"]) == int(other["seat"]):
                        held[p["player"]] = held.get(p["player"], 0) + 1
        have = bk["best"] if bk["n"] else None
        new_val = D.new_dollars(rank["pay"][:len(bk["best"])], bk["best_even"] if bk["n"] else None) if len(rank["cand"]) else None
        covered = D.big_nights(pool.S[:len(bk["best"])], have, float(st.get("big_night") or 0.1)) if have is not None and have.any() else None
        out["cover"] = None
        if have is not None:
            fee = max(float(contest.fee), 1e-9)
            lead = [int(i) for i in np.argsort(lst)[:60]]
            marks = sorted(lead, key=lambda i: float(covered[i])) if covered is not None else []
            show = lambda ii: [dict(name=pool.meta[i]["name"], covered=float(covered[i]), held=int(held.get(pool.names[i], 0)), taken=i in set(picks)) for i in ii]   # noqa: E731
            out["cover"] = dict(n=bk["n"], mean=float(have.mean()), paid=float((have > 0).mean()), x10=float((have >= 10 * fee).mean()), x100=float((have >= 100 * fee).mean()),
                                big_night=float(st.get("big_night") or 0.1), least=show(marks[:8]), most=show(marks[::-1][:8]))
        if bank is not None:
            out["book"] = dict(n=bk["n"], fees=bk["fees"], ev=float(bk["pay"].mean()) if bk["n"] else 0.0, bankroll=bank["bankroll"], source=bank["source"])
            if len(rank["cand"]):
                book_val = D.book_value(rank["pay"][:len(bk["pay"])], bk["pay_even"], bk["fees"], float(contest.fee), bank["bankroll"])
        out["my_next"] = rank["at"]
        out["picks_until"] = None if rank["at"] is None else rank["at"] - k
        want = str(st.get("rank_by") or "list")
        by = "new" if (want == "new" and bk["n"]) else "book" if (book_val is not None and want in ("book", "new", "list")) else "ev"   # no finished team: nothing is covered yet
        out["rank_by"] = "list" if want == "list" else by             # the table's order: the room's list, or the value
        out["value_by"] = by                                          # the value the best row is marked by
        cand = {int(c): j for j, c in enumerate(rank["cand"])}
        taken = set(i for i in picks if i >= 0)
        can = D.legal(sp, pool, picks, my) if rank["at"] is not None else np.zeros(len(pool), dtype=bool)
        my_games = {_game(pool.meta[i]) for i in my_idx}
        # his ceiling beside my team's: what the players I hold score together on his big nights, over what they score on all
        with_mine = D.big_nights(pool.S, pool.S[:, my_idx].sum(1).astype(np.float64), float(st.get("big_night") or 0.1)) if my_idx and out["valued"] else None
        rows = []
        for i in range(len(pool)):
            if i in taken:
                continue
            m = pool.meta[i]; j = cand.get(i)

            def val(name):
                return None if j is None else float(rank[name][j])
            gap, se = val("gap"), val("gap_se")
            rows.append(dict(key=pool.names[i], name=m["name"], team=m["team"], opp=m["opponent"], pos=m["position"], status=m["status"], pub_source=m.get("pub_source"),
                             tip=m.get("tip"), ours=float(pool.ours[i]), pub=float(pool.public[i]), adp=float(fld.adp[i]), drafted=float(fld.drafted[i]),
                             own=float(fld.own[i]), lst=float(lst[i]), now=(None if not np.isfinite(now[i]) else float(now[i])) if now[i] != lst[i] else float(lst[i]),
                             moved=bool(now[i] != lst[i]), p_on=float(p_on[i]), on_mean=float(on_mean[i]),
                             book=None if (j is None or book_val is None) else float(book_val[j]),
                             new=None if (j is None or new_val is None) else float(new_val[j]), held=int(held.get(pool.names[i], 0)),
                             covered=None if covered is None else float(covered[i]),
                             ev=val("even"), real=val("ev"), gap=gap, gap_se=se, close=bool(j is not None and gap is not None and abs(gap) <= 2.0 * (se or 0.0) + 1e-9),
                             cash=val("cash"), top=val("top"), win=val("win"), first=val("first"), mean=val("mean"),
                             with_mine=None if with_mine is None else float(with_mine[i]),
                             gone_next=None if rank["gone_next"] is None else float(rank["gone_next"][i]), gone_after=None if rank["gone_after"] is None else float(rank["gone_after"][i]), legal=bool(can[i]), stack=_game(m) in my_games))
        valued = [r for r in rows if r["ev"] is not None]
        for r in rows:
            r["best"] = False
        if valued:
            max(valued, key=lambda r: r[by])["best"] = True
        out["turns"] = []
        if out["rank_by"] == "list":                                  # as the room shows them: who goes when, the values read across
            rows.sort(key=lambda r: (r["now"] if r["now"] is not None else np.inf, -r["ours"]))
            # my turns as lines in the list: the room makes n picks before it, so straight down the list the n rows above are gone
            at = rank["at"]
            after = D.next_pick_of(sp, my, at + 1) if at is not None else None
            for pick, n in ((at, None if at is None else at - k), (after, None if after is None else after - k - 1)):
                if pick is not None and 0 < n < len(rows) and not rows[n].get("turn"):
                    rows[n]["turn"] = dict(pick=int(pick) + 1, n=int(n))
                    out["turns"].append(rows[n]["turn"])
        else:
            rows.sort(key=lambda r: (0, -r[by]) if r["ev"] is not None else (1, -r["ours"]))
        out["rows"] = rows
        out["seconds"] = round(time.time() - t0, 2)
        return out

    # ------------------------------------------------------------------------- exposure across the slate's drafts
    def exposure(self, session, slate, pool: Optional[D.Pool] = None) -> dict:
        """
        My teams across the slate's drafts, in money: per draft its fee and the team's expected winnings against its
        contest's field (once my team is full: a team still being drafted has no value yet, ev None), and per player the
        drafts he is on, the fees of those teams and the expected winnings of the finished ones (what rides on him).
            drafts   [{id, contest, seat, picks, n_picks (its lobby's), n (my players), over, full, fee, ev, cash, first}]
            players  [{name, key, team, n, share, fees, ev, in_pool}] most money first
            fees, ev, n_drafts, valued (the drafts the ev covers)
        """
        room = self.room
        sp = room.spec()
        recs = self.records(slate)
        out = dict(drafts=[], players=[], fees=0.0, ev=0.0, n_drafts=len(recs), valued=0)
        if not recs:
            return out
        whole = pool if pool is not None else room.load_pool(session, slate, sp)
        per: Dict[str, dict] = {}
        for rec in recs:
            pool = whole if not (rec.get("games") or rec.get("moves")) else self.pool_of(session, slate, rec, sp)      # the draft's own games and news
            idx = pool.index()
            my = int(rec["seat"]) - 1
            contest = C.from_dict(rec["contest"])
            n_picks = room.spec_of(contest).n_picks                   # this draft's own lobby
            mine = [p for p in rec["picks"] if int(p["seat"]) - 1 == my]
            ridx = [idx[p["player"]] for p in mine if p["player"] in idx]
            full = len(mine) >= sp.rounds                             # a team still being drafted has no value yet (its open seats score nothing)
            v = D.roster_value(sp, pool, ridx, self.field_of(slate, pool, contest, sp, before=float(rec.get("before") or 0.0))) if full and len(pool) and ridx else None
            out["drafts"].append(dict(id=int(rec["id"]), contest=rec["contest"], seat=my + 1, picks=len(rec["picks"]), n_picks=n_picks, n=len(mine), over=len(rec["picks"]) >= n_picks,
                                      full=full, fee=float(contest.fee), ev=v["ev"] if v else None, cash=v["cash"] if v else None, first=v["first"] if v else None,
                                      mean=v["mean"] if v else None))
            out["fees"] += float(contest.fee); out["ev"] += v["ev"] if v else 0.0; out["valued"] += 1 if v else 0
            for p in mine:
                m = pool.meta[idx[p["player"]]] if p["player"] in idx else {}
                row = per.setdefault(p["player"], dict(key=p["player"], name=p["name"], team=m.get("team", ""), status=m.get("status", ""), n=0, fees=0.0, ev=0.0,
                                                       in_pool=p["player"] in idx, drafts=[]))
                row["n"] += 1; row["fees"] += float(contest.fee); row["ev"] += v["ev"] if v else 0.0; row["drafts"].append(int(rec["id"]))
        for row in per.values():
            row["share"] = row["n"] / len(recs)
        out["players"] = sorted(per.values(), key=lambda r: (-r["fees"], -r["ev"], r["name"]))
        return out

    # ------------------------------------------------------------------------- a mock draft, for checking
    def mock(self, session, slate, seat: int, contest: D.Contest, seed: int = 0, log: Log = print) -> dict:
        """A whole draft with nothing written: the other seats are drafters of the pick model, my seat takes the board's first
        (by team $) at every pick. Returns {picks: [(k, seat, name, mine)], my: roster_value, seconds: [per my pick]}."""
        room = self.room
        sp = room.spec_of(contest)
        if not 1 <= int(seat) <= sp.lobby_size:
            raise ValueError(f"seat {seat}: a lobby of {sp.lobby_size} has seats 1 to {sp.lobby_size}")
        st = room.settings()
        pool = room.load_pool(session, slate, sp)
        if not len(pool):
            raise ValueError(room.WORDS["empty"])
        fld = self.field_of(slate, pool, contest, sp, log=log)
        rng = np.random.default_rng(seed)
        my = int(seat) - 1
        picks: List[int] = []
        rows, secs = [], []
        for k in range(sp.n_picks):
            s = sp.seat_of_pick(k)
            if s == my:
                t0 = time.time()
                rank = D.rank_candidates(sp, pool, picks, my, fld, np.random.default_rng(seed * 1000 + k), n_cand=int(st["candidates"]), rollouts=int(st["rollouts"]))
                secs.append(time.time() - t0)
                i = int(rank["cand"][0])
                note = f"team ${rank['even'][0]:.2f}" + (f", next ${rank['even'][1]:.2f} ({pool.meta[int(rank['cand'][1])]['name']})" if len(rank["cand"]) > 1 else "")
            else:
                i = D.pick_one(sp, pool, picks, s, fld.model, rng); note = ""
            picks.append(i)
            rows.append((k, s + 1, pool.meta[i]["name"], s == my))
            m = pool.meta[i]
            log(f"{k + 1:>2}  seat {s + 1}{' *' if s == my else '  '} {m['name']:<26} {m['position']:<6} {m['team']:<4} ours {pool.ours[i]:5.1f}  pub {pool.public[i]:5.1f}  {note}")
        mine = [i for k, i in enumerate(picks) if sp.seat_of_pick(k) == my]
        return dict(picks=rows, my=D.roster_value(sp, pool, mine, fld), seconds=secs, field=fld)
