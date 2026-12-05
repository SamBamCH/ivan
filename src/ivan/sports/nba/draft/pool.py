# src/ivan/sports/nba/draft/pool.py
"""
The draft's player pool from the night as projected (every held slate of the slate's day: the draft covers all of the
evening's games, the main slate only the early ones): every team's per-world fantasy points out of the projection store
(projection.store, `samples`: the World's draw with the hand pins and the public blend already in it), joined to the pool
rows for position, the public number and status.

Both teams of a game share their worlds (one draw of the game); two games do not (each game is drawn on its own seed), so
the columns of different games are simply set side by side. Players the draw does not hold, players ruled out and players
projected at nothing are not in the pool; the board can still record one of them as taken (he is nobody's candidate).

The room's list (draft.lists: DraftKings' ADP, pasted in) gives every player his position on it (core.draft.Pool.adp, pos).
With a list on file a player ruled out stays in the pool, scoring nothing and off the list now: the pods that drafted
before he was ruled out can hold him (pos_before, the list as it was), nobody drafting now can. `moves` are a draft's hand
moves of the list for the drafters still to come ({player key: a position, or "out"}): where the news puts a player the
ADP has not caught up with. `games` narrows the pool to a draft's games.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

from ivan.core import draft as D
from ivan.core.config import cfg, load_config
from ivan.sports.nba import slates as S
from ivan.sports.nba.models import NBAPlayer
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection import store

DEFAULT = {
    "lobby_size": 6,
    "seats": [{"name": "G", "count": 2, "positions": ["PG", "SG"]}, {"name": "F/C", "count": 2, "positions": ["SF", "PF", "C"]},
              {"name": "UTIL", "count": 2}, {"name": "BENCH", "count": 1, "counted": False}],
    "pool_size": 120, "field_lobbies": 2000, "rollouts": 48, "candidates": 24, "contest_match": "royale",
    "tau": 0.3,                       # the pick model's looseness until draft/fit.py has written data/nba/models/draft_pick.json
    "bankroll_dollars": None,         # the book column's bankroll; None: read from our results (ivan.core.bankroll)
    "rank_by": "book",                # book, ev, or new (the dollars a team adds in worlds my finished teams do not already win)
    "big_night": 0.1,                 # a player's big nights: this share of the worlds, the ones he scores most in (the board's covered column)
    "questionable": ["Q", "D", "GTD", "DTD"],
}
OUT = ("O", "OUT", "IR", "INJ", "SUSP")


def settings(config: Optional[dict] = None) -> dict:
    """config/nba.json battle_royale laid over the defaults above."""
    try:
        got = cfg(config if config is not None else load_config("nba"), "battle_royale", {}) or {}
    except Exception:   # noqa: BLE001 - no config: the defaults
        got = {}
    return {**DEFAULT, **{k: v for k, v in got.items() if not str(k).startswith("_")}}


LOBBY_MIN, LOBBY_MAX = 2, 12


def spec(config: Optional[dict] = None, lobby: Optional[int] = None) -> D.DraftSpec:
    """The format: config battle_royale's seats, in a lobby of `lobby` teams (None or 0: battle_royale.lobby_size)."""
    return D.DraftSpec.from_config(settings(config)).sized(lobby)


def lobby_of(contest) -> int:
    """The teams in each draft of a contest (a core.draft.Contest, or a draft record's contest dict): its own `lobby`, else
    battle_royale.lobby_size (the drafts and saved contests written before a contest carried it)."""
    n = contest.get("lobby") if isinstance(contest, dict) else getattr(contest, "lobby", 0)
    return int(n or 0) or int(settings()["lobby_size"])


def spec_of(contest) -> D.DraftSpec:
    """The format of one draft: the seats of the config in a lobby of its contest's size."""
    return spec(lobby=lobby_of(contest))


def check_lobby(n) -> int:
    try:
        n = int(str(n).strip())
    except (TypeError, ValueError):
        raise ValueError(f"teams: '{n}' is not a number of teams") from None
    if not LOBBY_MIN <= n <= LOBBY_MAX:
        raise ValueError(f"teams: a draft has {LOBBY_MIN} to {LOBBY_MAX} teams, not {n}")
    return n


def night_slates(dg: int) -> list:
    """The held slates of the slate's day, this one first, then by lock: the draft's pool is the whole night (DraftKings drafts
    from every game of the evening, the main slate holds only the early ones), so every held slate of the day gives its teams."""
    day = S.read_meta(dg).get("day")
    others = []
    for other, m in S.held_meta().items():
        if int(other) != int(dg) and day and m.get("day") == day:
            others.append((str(m.get("lock") or ""), int(other)))
    return [int(dg)] + [o for _, o in sorted(others)]


def stamp(dg: int) -> float:
    """The projection store's newest write for the slate: the pool (and the field built on it) is as old as this."""
    with S.using(dg):
        return float(store.stamp()[0] or 0.0)


def positions_path():
    """The draft room's position for every player a rankings csv has named, kept across slates (drafts.lists.keep_positions)."""
    from pathlib import Path
    return Path(S.SLATES_DIR).parent / "draft_positions.json"


def room_positions(dg: int) -> dict:
    """{player key: the draft room's position}: the kept set, under the positions of the slate's own list."""
    from ivan.core.drafts import lists as CL
    from ivan.sports.nba.draft import lists as L
    return {**CL.read_positions(positions_path()), **((L.read(int(dg)) or {}).get("positions") or {})}


def straddles(position: str) -> bool:
    """A slate position that is both a guard's and a forward's or center's (SG/SF): the room has him at one of the two."""
    parts = set(str(position or "").upper().split("/"))
    return bool(parts & {"PG", "SG"}) and bool(parts & {"SF", "PF", "C"})


def game_key(team: str, opponent: str) -> str:
    return "-".join(sorted([str(team or "").upper(), str(opponent or "").upper()]))


def load_pool(session, dg: int, sp: Optional[D.DraftSpec] = None, size: Optional[int] = None, games: Optional[list] = None,
              moves: Optional[dict] = None) -> D.Pool:
    """The night's pool: every team of every held slate of the day (night_slates; a team on two slates is read from the first
    that holds it, this slate first), the best `size` players by the higher of our mean and the public's number. meta per
    player: name (as the pool spells it), team, opponent, position (the draft room's own for him, one of the seats' names,
    where a rankings csv has given it: position_source "room"; else the slate's, "slate"), slate_position, status, tip, pub_source, salary, slate (the draft group
    his draws came from), p_play (the hand play chance), out (ruled out: in the pool only for the pods that drafted before).
    A game no held slate covers has no players here: load its slate to project it. `games`: only these games ("BOS-NYK"
    keys; None: all). `moves`: the list now for these players ({key: position or "out"})."""
    from ivan.sports.nba.draft import lists as L
    sp = sp or spec()
    size = int(size or settings()["pool_size"])
    listed = (L.read(int(dg)) or {}).get("adp") or {}
    room_pos = room_positions(dg)
    only ={str(g).upper() for g in games} if games else None
    parts = []                                                        # (slate, its records, its pool rows by name)
    for other in night_slates(dg):
        with S.using(other):
            recs = store.load_all(other)
        if other == int(dg):
            rows = {normalize_name(str(p.name)): p for p in session.query(NBAPlayer).all()}
        else:
            sess = S.session(other)
            try:
                rows = {normalize_name(str(p.name)): p for p in sess.query(NBAPlayer).all()}
                for p in rows.values():
                    sess.expunge(p)
            finally:
                sess.close()
        parts.append((other, recs, rows))
    cols, names, meta, pub = [], [], [], []
    n = min((int(r["samples"]["fpts"].shape[0]) for _, recs, _ in parts for r in recs.values() if r.get("samples")), default=0)
    seen_teams, seen_names = set(), set()
    for other, recs, rows in parts:
        for team in sorted(recs):
            sm = recs[team].get("samples")
            if not sm or n == 0 or team in seen_teams:
                continue
            seen_teams.add(team)
            fpts = np.asarray(sm["fpts"], dtype=np.float32)[:n]
            for j, raw in enumerate(sm["names"]):
                key = normalize_name(str(raw))
                p = rows.get(key)
                if p is None or key in seen_names:
                    continue
                if only is not None and game_key(p.team, p.opponent) not in only:
                    continue
                out = str(p.status or "").upper() in OUT
                col = fpts[:, j]
                if out:
                    if key not in listed:                             # ruled out and on no list: nobody holds him
                        continue
                    col = np.zeros_like(col)
                elif not float(col.mean()) > 0.5:
                    continue
                seen_names.add(key)
                cols.append(col); names.append(key)
                pub.append(float(p.pub_fpts or p.dk_avg_fpts or 0.0))
                meta.append(dict(name=str(p.name), team=str(p.team), opponent=str(p.opponent or ""), position=room_pos.get(key) or str(p.position or ""),
                                 position_source="room" if room_pos.get(key) else "slate", slate_position=str(p.position or ""),
                                 status=str(p.status or "") if str(p.status or "") != "None" else "", tip=p.gametime, pub_source=p.pub_source, salary=p.salary,
                                 slate=int(other), out=out, p_play=None if getattr(p, "p_play", None) is None else float(p.p_play)))
    if not cols:
        return D.Pool(names=[], mask=np.zeros(0, dtype=np.int64), ours=np.zeros(0), public=np.zeros(0), S=np.zeros((0, 0), dtype=np.float32), meta=[])
    Smat = np.stack(cols, axis=1)
    ours = Smat.mean(0).astype(float)
    pub = np.asarray(pub, dtype=float)
    adp = np.array([float(listed.get(k, np.nan)) for k in names], dtype=float)
    gone = np.array([bool(m["out"]) for m in meta])
    score = np.maximum(ours, pub)
    score[gone] = np.inf                                              # a ruled-out player on the list is kept: earlier pods hold him
    keep = np.argsort(-score, kind="stable")[:size]
    adp = adp[keep] if listed else None
    pos0 = D.list_positions(pub[keep], adp)                           # the list as the room has it
    pos = pos0.copy()
    pos[gone[keep]] = np.inf
    idx = {names[i]: j for j, i in enumerate(keep)}
    for key, v in (moves or {}).items():
        j = idx.get(str(key))
        if j is None:
            continue
        pos[j] = np.inf if str(v).strip().lower() in ("out", "inf", "") else float(v)
    changed = bool((pos != pos0).any())
    return D.Pool(names=[names[i] for i in keep], mask=np.array([sp.room_mask(meta[i]["position"]) if meta[i]["position_source"] == "room" else sp.mask(meta[i]["position"].split("/"))
                                 for i in keep], dtype=np.int64),
                  ours=ours[keep], public=pub[keep], S=np.ascontiguousarray(Smat[:, keep]), meta=[meta[i] for i in keep],
                  adp=adp, pos=pos, pos_before=pos0 if changed else None)


def pool_info(dg: int, pool: D.Pool) -> dict:
    """What the board says about the pool: its size and age, the day's held slates it was read from and the games it covers
    (a game of the night that is not listed has no projection: its slate is not held)."""
    slates = night_slates(dg)
    stamps = [t for t in (stamp(o) for o in slates) if t]
    from ivan.sports.nba.draft import lists as L
    games = sorted({game_key(m["team"], m["opponent"]) for m in pool.meta if m.get("opponent")})
    lst = L.read(int(dg))
    if lst:
        idx = pool.index()
        on = [k for k in lst["adp"] if k in idx]
        missing = sorted((k for k in lst["adp"] if k not in idx), key=lambda k: lst["adp"][k])
        # the best of ours with no place on the list: a name that did not match, or a player the room does not have
        unlisted = [pool.meta[i]["name"] for i in np.argsort(-pool.public) if pool.names[i] not in lst["adp"]][:6] if len(on) < len(pool) else []
        lst = dict(at=lst.get("at"), source=lst.get("source"), n=len(lst["adp"]), matched=len(on), missing=missing[:8], unlisted=unlisted,
                   positions=len(lst.get("positions") or {}))
    return dict(list=lst, players=len(pool), worlds=int(pool.S.shape[0]) if len(pool) else 0, projected_at=datetime.fromtimestamp(max(stamps)) if stamps else None,
                oldest_at=datetime.fromtimestamp(min(stamps)) if stamps else None, teams=sorted({m["team"] for m in pool.meta}), games=games, slates=slates)
