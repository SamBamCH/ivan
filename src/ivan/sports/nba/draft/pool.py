# src/ivan/sports/nba/draft/pool.py
"""
The draft's player pool from the night as projected (every held slate of the slate's day: the draft covers all of the
evening's games, the main slate only the early ones): every team's per-world fantasy points out of the projection store
(projection.store, `samples`: the World's draw with the hand pins and the public blend already in it), joined to the pool
rows for position, the public number and status.

Both teams of a game share their worlds (one draw of the game); two games do not (each game is drawn on its own seed), so
the columns of different games are simply set side by side. Players the draw does not hold, players ruled out and players
projected at nothing are not in the pool; the board can still record one of them as taken (he is nobody's candidate).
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
}
OUT = ("O", "OUT", "IR", "INJ", "SUSP")


def settings(config: Optional[dict] = None) -> dict:
    """config/nba.json battle_royale laid over the defaults above."""
    try:
        got = cfg(config if config is not None else load_config("nba"), "battle_royale", {}) or {}
    except Exception:   # noqa: BLE001 - no config: the defaults
        got = {}
    return {**DEFAULT, **{k: v for k, v in got.items() if not str(k).startswith("_")}}


def spec(config: Optional[dict] = None) -> D.DraftSpec:
    return D.DraftSpec.from_config(settings(config))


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


def load_pool(session, dg: int, sp: Optional[D.DraftSpec] = None, size: Optional[int] = None) -> D.Pool:
    """The night's pool: every team of every held slate of the day (night_slates; a team on two slates is read from the first
    that holds it, this slate first), the best `size` players by the higher of our mean and the public's number. meta per
    player: name (as the pool spells it), team, opponent, position, status, tip, pub_source, salary, slate (the draft group
    his draws came from). A game no held slate covers has no players here: load its slate to project it."""
    sp = sp or spec()
    size = int(size or settings()["pool_size"])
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
                if p is None or key in seen_names or str(p.status or "").upper() in OUT:
                    continue
                col = fpts[:, j]
                if not float(col.mean()) > 0.5:
                    continue
                seen_names.add(key)
                cols.append(col); names.append(key)
                pub.append(float(p.pub_fpts or p.dk_avg_fpts or 0.0))
                meta.append(dict(name=str(p.name), team=str(p.team), opponent=str(p.opponent or ""), position=str(p.position or ""),
                                 status=str(p.status or "") if str(p.status or "") != "None" else "", tip=p.gametime, pub_source=p.pub_source, salary=p.salary,
                                 slate=int(other)))
    if not cols:
        return D.Pool(names=[], mask=np.zeros(0, dtype=np.int64), ours=np.zeros(0), public=np.zeros(0), S=np.zeros((0, 0), dtype=np.float32), meta=[])
    Smat = np.stack(cols, axis=1)
    ours = Smat.mean(0).astype(float)
    pub = np.asarray(pub, dtype=float)
    keep = np.argsort(-np.maximum(ours, pub))[:size]
    return D.Pool(names=[names[i] for i in keep], mask=np.array([sp.mask(meta[i]["position"].split("/")) for i in keep], dtype=np.int64),
                  ours=ours[keep], public=pub[keep], S=np.ascontiguousarray(Smat[:, keep]), meta=[meta[i] for i in keep])


def pool_info(dg: int, pool: D.Pool) -> dict:
    """What the board says about the pool: its size and age, the day's held slates it was read from and the games it covers
    (a game of the night that is not listed has no projection: its slate is not held)."""
    slates = night_slates(dg)
    stamps = [t for t in (stamp(o) for o in slates) if t]
    games = sorted({"-".join(sorted([str(m["team"]), str(m["opponent"])])) for m in pool.meta if m.get("opponent")})
    return dict(players=len(pool), worlds=int(pool.S.shape[0]) if len(pool) else 0, projected_at=datetime.fromtimestamp(max(stamps)) if stamps else None,
                oldest_at=datetime.fromtimestamp(min(stamps)) if stamps else None, teams=sorted({m["team"] for m in pool.meta}), games=games, slates=slates)
