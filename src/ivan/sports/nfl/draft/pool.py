# src/ivan/sports/nfl/draft/pool.py
"""
The draft's player pool from the working slate as projected: every player of nfl_player (a showdown slate's captain rows
left out) with his per-world fantasy points from the contest sim's own draw (correlated_samples.
generate_correlated_samples_gaussian: one correlated draw per game, each DST built from the opponent's drawn score), so a
team is valued in the worlds the lineups are simulated in. The games of a slate are independent draws, set side by side.

The draw takes seconds (a correlation matrix per team out of the history), so it is made once per state of the slate and
kept: data/nfl/drafts/<slate key>/pool.npz holds the draws and the rows they were made from, with a stamp of the working
tables (every player's projection and status, the game lines). A changed stamp (a re-ingest, an odds refresh) draws again;
until then the board reads the file (and this process its memory). The file is also the slate's pool once the working
tables have moved on to another slate: its drafts still open, and the pick model's fit reads them against it.

The public number: nfl_player has no public projection, so a player's is what his DraftKings salary says he scores (a
straight line of our mean on salary within his position, over this slate). It is a stand-in for the room's order until the
ADP list is on file (draft.lists: the pool then takes each player's position from it); the board says which it is using.

`games` narrows the pool to a draft's games; `moves` are a draft's hand moves of the list ({player key: a position, or
"out"}); a player ruled out stays in the pool scoring nothing only when a list on file holds him (the pods that drafted
before he was ruled out can hold him).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ivan.core import draft as D
from ivan.core.drafts import lists as L
from ivan.core.drafts.room import COMMON, game_key
from ivan.core.seed import seed_for
from ivan.sports.nfl.paths import NFL_DATA_DIR

DEFAULT = dict(
    COMMON,
    seats=[{"name": "QB", "count": 1, "positions": ["QB"]}, {"name": "RB", "count": 1, "positions": ["RB"]},
           {"name": "WR", "count": 2, "positions": ["WR"]}, {"name": "TE", "count": 1, "positions": ["TE"]},
           {"name": "FLEX", "count": 1, "positions": ["RB", "WR", "TE"]},
           {"name": "BENCH", "count": 1, "positions": ["QB", "RB", "WR", "TE"], "counted": False}],
    pool_size=140,
    worlds=1000,                       # the worlds a team is valued in (one correlated draw of the slate)
)
OUT = ("O", "OUT", "IR", "INJ", "SUSP", "PUP", "NFI")
CPT_SLOT = 511
DRAFTS_DIR = NFL_DATA_DIR / "drafts"
_LOCK = threading.Lock()
_MEM: Dict[str, dict] = {}             # slate key -> the snapshot last read or drawn in this process


def slate_dir(key) -> Path:
    return DRAFTS_DIR / str(key)


def positions_path() -> Path:
    """The draft room's position for every player a rankings csv has named, kept across slates (drafts.lists.keep_positions)."""
    return DRAFTS_DIR.parent / "draft_positions.json"


def snapshot_path(key) -> Path:
    return slate_dir(key) / "pool.npz"


# ----------------------------------------------------------------------------- the working slate's rows and their stamp
def _rows(session) -> List[dict]:
    """The working slate's players, one row a player (a showdown's captain rows left out), as the snapshot keeps them."""
    from ivan.sports.nfl.models import NFLPlayer
    from ivan.core.utils import normalize_name
    out, seen = [], set()
    for p in session.query(NFLPlayer).order_by(NFLPlayer.id).all():
        if int(p.roster_slot_id or 0) == CPT_SLOT or str(p.slot_label or "") == "CPT":
            continue
        key = normalize_name(str(p.name))
        if not key or key in seen:
            continue
        seen.add(key)
        status = str(p.status or "")
        prm = list(p.fpts_dist_params) if isinstance(p.fpts_dist_params, (list, tuple)) else []
        out.append(dict(id=int(p.id), key=key, name=str(p.name), team=str(p.team or ""), opponent=str(p.opponent or ""), position=str(p.position or "").upper(),
                        slot=str(p.slot_label or ""), status="" if status == "None" else status, salary=int(p.salary or 0),
                        tip=p.gametime.isoformat() if p.gametime else None, mean=None if p.fpts_mean is None else round(float(p.fpts_mean), 4),
                        sd=round(float(prm[1]), 4) if len(prm) >= 2 and prm[1] is not None else None, volume=str(p.volume_source or "")))
    return out


def _stamp(session, rows: List[dict], worlds: int) -> str:
    """What the draws depend on: every player's row, the game lines on file, the number of worlds."""
    from sqlalchemy import text
    h = hashlib.sha1()
    h.update(json.dumps([[r["id"], r["key"], r["team"], r["opponent"], r["slot"], r["status"], r["mean"], r["sd"]] for r in rows]).encode())
    try:
        h.update(str(tuple(session.execute(text("SELECT count(*), max(id) FROM game_odds")).one())).encode())
    except Exception:   # noqa: BLE001 - no lines table: the players alone
        pass
    h.update(str(int(worlds)).encode())
    return h.hexdigest()[:16]


def _read_snapshot(key) -> Optional[dict]:
    p = snapshot_path(key)
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return dict(meta, S=np.asarray(z["S"], dtype=np.float32), mtime=p.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        return None


def _write_snapshot(key, snap: dict) -> None:
    p = snapshot_path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("pool.tmp.npz")
    meta = {k: v for k, v in snap.items() if k not in ("S", "mtime")}
    np.savez_compressed(tmp, S=np.asarray(snap["S"], dtype=np.float32), meta=np.array(json.dumps(meta)))
    tmp.replace(p)


def _draw(session, key, rows: List[dict], worlds: int, stamp: str, log=None) -> dict:
    """One correlated draw of the slate (the contest sim's sampler), as a snapshot."""
    from ivan.sports.nfl.correlated_samples import generate_correlated_samples_gaussian
    t0 = time.time()
    seed = seed_for(f"draft/worlds/{key}", default=zlib.crc32(str(key).encode("utf-8")))
    raw = generate_correlated_samples_gaussian(session, n_samples=int(worlds), seed=seed)
    cols = [np.asarray(raw[r["id"]], dtype=np.float32) if r["id"] in raw else np.zeros(int(worlds), dtype=np.float32) for r in rows]
    S = np.stack(cols, axis=1) if cols else np.zeros((int(worlds), 0), dtype=np.float32)
    snap = dict(key=str(key), stamp=stamp, drawn_at=datetime.now().isoformat(timespec="seconds"), seed=int(seed) if seed is not None else None,
                worlds=int(worlds), rows=rows, S=S, mtime=time.time())
    if log:
        log(f"draft pool: {len(rows)} players drawn in {worlds:,} worlds ({time.time() - t0:.1f}s)")
    return snap


def snapshot(session, key, worlds: int, log=None) -> Optional[dict]:
    """The slate's pool as kept: {key, stamp, drawn_at, worlds, rows, S [W, players]}. The working slate's is drawn again when
    its stamp has moved; another slate's is the file as it was left. None: the slate is not the working one and has no file."""
    from ivan.sports.nfl.working import working
    key = str(key)
    wkey = working(session)[0]
    with _LOCK:
        snap = _MEM.get(key)
        if snap is None or (snapshot_path(key).exists() and snapshot_path(key).stat().st_mtime > float(snap.get("mtime") or 0)):
            snap = _read_snapshot(key) or snap                        # another process drew it since
        if wkey is not None and str(wkey) == key:
            rows = _rows(session)
            stamp = _stamp(session, rows, worlds)
            if snap is None or snap.get("stamp") != stamp:
                snap = _draw(session, key, rows, worlds, stamp, log=log)
                try:
                    _write_snapshot(key, snap)
                    snap["mtime"] = snapshot_path(key).stat().st_mtime
                except OSError:
                    pass
        if snap is not None:
            _MEM[key] = snap
            for old in list(_MEM)[:-4]:
                _MEM.pop(old, None)
        return snap


# ----------------------------------------------------------------------------- the pool
def salary_points(rows: List[dict], ours: np.ndarray) -> np.ndarray:
    """[P] what each player's salary says he scores: our mean on salary, a straight line within his position over the slate
    (positions with fewer than four projected players share one line), never below zero."""
    sal = np.array([float(r["salary"]) for r in rows]); pos = np.array([r["position"] for r in rows])
    ok = (ours > 0.5) & (sal > 0)
    out = np.zeros(len(rows))

    def line(m):
        if m.sum() < 4 or np.ptp(sal[m]) <= 0:
            return None
        b, a = np.polyfit(sal[m], ours[m], 1)
        return a, b
    whole = line(ok)
    for p in set(pos.tolist()):
        ab = line(ok & (pos == p)) or whole
        if ab is not None:
            out[pos == p] = ab[0] + ab[1] * sal[pos == p]
    return np.clip(out, 0.0, None)


def load_pool(session, key, sp: D.DraftSpec, st: dict, size: Optional[int] = None, games: Optional[list] = None, moves: Optional[dict] = None,
              log=None) -> D.Pool:
    """The slate's pool: the best `size` players by the higher of our mean and the public number, and under them enough of
    every seat's positions for a whole lobby (a pool cut by points alone would leave a late round's position short). meta
    per player: name, team, opponent, position (the draft room's own where a rankings csv has given it, position_source
    "room"; else the slate's, "slate"), slate_position, status, tip, pub_source, salary, slate, out, volume (where an unpriced
    stat's mean came from)."""
    empty = D.Pool(names=[], mask=np.zeros(0, dtype=np.int64), ours=np.zeros(0), public=np.zeros(0), S=np.zeros((0, 0), dtype=np.float32), meta=[])
    snap = snapshot(session, key, int(st.get("worlds") or 1000), log=log)
    if snap is None or not snap["rows"]:
        return empty
    rows, S = snap["rows"], snap["S"]
    lst = L.read(slate_dir(key) / "draft_list.json") or {}
    listed = lst.get("adp") or {}
    room_pos = {**L.read_positions(positions_path()), **(lst.get("positions") or {})}   # the draft room's own position, where a csv gave it
    seats = lambda r: sp.room_mask(room_pos[r["key"]]) if r["key"] in room_pos else sp.mask([r["position"]])   # noqa: E731
    only = {str(g).upper() for g in games} if games else None
    ours_all = S.mean(0).astype(float)
    pub_all = salary_points(rows, ours_all)
    take = []
    for j, r in enumerate(rows):
        if only is not None and game_key(r["team"], r["opponent"]) not in only:
            continue
        if not seats(r):                          # no seat of the format takes his position (a DST where none is drafted)
            continue
        out = str(r["status"]).upper() in OUT
        if out and r["key"] not in listed:                            # ruled out and on no list: nobody holds him
            continue
        if not out and not ours_all[j] > 0.5:
            continue
        take.append((j, out))
    if not take:
        return empty
    jj = np.array([j for j, _ in take]); gone = np.array([o for _, o in take])
    Smat = S[:, jj].copy()
    Smat[:, gone] = 0.0
    ours = Smat.mean(0).astype(float); pub = pub_all[jj]
    mask = np.array([seats(rows[j]) for j in jj], dtype=np.int64)
    score = np.maximum(ours, pub)
    score[gone] = np.inf                                              # a ruled-out player on the list is kept: earlier pods hold him
    order = np.argsort(-score, kind="stable")
    size = int(size or st["pool_size"])
    keep = set(order[:max(size, int(np.ceil(1.5 * sp.n_picks)))].tolist())   # never fewer than the draft's picks, with room to choose
    for i, seat in enumerate(sp.seats):                               # every narrow seat can be filled by a whole lobby, with room to choose
        if seat.positions is None:
            continue
        can = [int(k) for k in order if (int(mask[k]) >> i) & 1]
        keep.update(can[:int(np.ceil(1.5 * seat.count * sp.lobby_size))])
    keep = np.array([k for k in order if int(k) in keep], dtype=np.int64)
    names = [rows[jj[k]]["key"] for k in keep]
    adp = np.array([float(listed.get(n, np.nan)) for n in names], dtype=float) if listed else None
    pos0 = D.list_positions(pub[keep], adp)                           # the list as the room has it
    pos = pos0.copy()
    pos[gone[keep]] = np.inf
    idx = {n: i for i, n in enumerate(names)}
    for name, v in (moves or {}).items():
        i = idx.get(str(name))
        if i is None:
            continue
        pos[i] = np.inf if str(v).strip().lower() in ("out", "inf", "") else float(v)
    changed = bool((pos != pos0).any())
    meta = []
    for k in keep:
        r = rows[jj[k]]
        meta.append(dict(name=r["name"], team=r["team"], opponent=r["opponent"], position=room_pos.get(r["key"]) or r["position"],
                         position_source="room" if r["key"] in room_pos else "slate", slate_position=r["position"], status=r["status"], tip=r["tip"],
                         pub_source="what his salary says (a line of our mean on salary within his position)", salary=r["salary"], slate=str(key),
                         out=bool(gone[k]), p_play=None, volume=r.get("volume") or ""))
    return D.Pool(names=names, mask=mask[keep], ours=ours[keep], public=pub[keep], S=np.ascontiguousarray(Smat[:, keep]), meta=meta,
                  adp=adp, pos=pos, pos_before=pos0 if changed else None)


def drawn_at(key) -> Tuple[Optional[datetime], Optional[str]]:
    """(when the slate's draws were made, their stamp) from memory or the file."""
    snap = _MEM.get(str(key)) or _read_snapshot(key)
    if not snap:
        return None, None
    try:
        return datetime.fromisoformat(str(snap.get("drawn_at"))), snap.get("stamp")
    except ValueError:
        return None, snap.get("stamp")
