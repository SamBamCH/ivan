# src/ivan/sports/nba/draft/board.py
"""
What the desk's Draft view (ivan.web.nba.draft) and scripts/nba/draft.py both call.

    new(session, dg, seat, contest)       start a draft in a contest from seat 1-6 -> its record
    pick(session, dg, draft_id, name)     the player goes to whoever is on the clock (the snake order says who)
    replace(session, dg, draft_id, k, name)   correct one earlier pick in place
    undo(dg, draft_id)                    take the last pick back
    state(session, dg, rec)               the board: who is on the clock, the available players in the board's order (each
                                          candidate's finished-team value when taken at my next pick), the six teams, my team
    exposure(session, dg)                 across the slate's drafts: per player the drafts I hold him in, the fees in on those
                                          teams and the expected winnings riding on them
    mock(session, dg, seat, contest)      a whole draft against the pick model, my seat taking the board's first every time

The pool is read from the projection store on every call (some tens of milliseconds), so the board is on the projection as
it stands; the field (the simulated lobbies of the contest) is kept in memory by what it was built on and rebuilt when the
projection, the public numbers or the contest change. The drafters are the ownership field's (field.public_field.field_params).
"""
from __future__ import annotations

import hashlib
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np

from ivan.core import draft as D
from ivan.core.seed import seed_for
from ivan.sports.nba.draft import contests as C
from ivan.sports.nba.draft import records as R
from ivan.sports.nba.draft.pool import load_pool, pool_info, settings, spec as _spec
from ivan.sports.nba.models import NBAPlayer
from ivan.sports.nba.names import normalize_name

Log = Callable[[str], None]
LOCK = threading.RLock()                  # one draft mutation or field build at a time in this process
_FIELDS: Dict[tuple, D.Field] = {}
FIELDS_KEEP = 6
BOARD_KEEP = 12                           # rows of the board kept in the record at each of my picks


def noise() -> D.PickNoise:
    """The drafters: the ownership field's fitted noise (data/nba/models/field_two_group.json)."""
    from ivan.sports.nba.field.public_field import field_params
    return D.PickNoise.from_params(field_params())


def _pool_key(pool: D.Pool) -> str:
    h = hashlib.sha1()
    h.update("|".join(pool.names).encode())
    h.update(np.round(pool.public, 1).tobytes()); h.update(np.round(pool.ours, 1).tobytes()); h.update(np.asarray(pool.mask).tobytes())
    h.update(str(pool.S.shape).encode())
    return h.hexdigest()[:16]


def field_of(dg: int, pool: D.Pool, contest: D.Contest, sp: Optional[D.DraftSpec] = None, log: Optional[Log] = None) -> D.Field:
    """The contest's simulated field on this pool (battle_royale.field_lobbies lobbies of the pick model), cached in memory."""
    sp = sp or _spec()
    st = settings()
    nz = noise()
    key = (int(dg), _pool_key(pool), C.key(contest), nz, int(st["field_lobbies"]), sp)
    with LOCK:
        fld = _FIELDS.get(key)
        if fld is None:
            t0 = time.time()
            rng = np.random.default_rng(seed_for(f"draft/field/{dg}", default=int(dg)))
            fld = D.build_field(sp, pool, contest, rng, n_lobbies=int(st["field_lobbies"]), noise=nz)
            _FIELDS[key] = fld
            for old in list(_FIELDS)[:-FIELDS_KEEP]:
                _FIELDS.pop(old, None)
            if log:
                log(f"field: {fld.n_teams:,} teams drafted in {int(st['field_lobbies']):,} lobbies, read at {contest.entries:,} entries ({time.time() - t0:.1f}s)")
        return fld


# ----------------------------------------------------------------------------- the draft's record
def new(session, dg: int, seat: int, contest: D.Contest) -> dict:
    with LOCK:
        return R.create(int(dg), int(seat), C.to_dict(contest), _spec().lobby_size)


def _record(dg: int, draft_id: int) -> dict:
    rec = R.load(int(dg), int(draft_id))
    if rec is None:
        raise ValueError(f"no draft {draft_id} on slate {dg} (drafts: {', '.join(str(i) for i in R.ids(int(dg))) or 'none'})")
    return rec


def resolve(session, pool: D.Pool, name: str, dg: Optional[int] = None, outside: bool = False) -> tuple:
    """A typed or clicked name -> (the pool's key, the name as shown, in the pool). The key itself, else the one pool player
    whose name holds the text, else a player of one of the night's held slates outside the pool (ruled out or projected at
    nothing: he can still be taken by somebody). `outside`: a name found nowhere is recorded as typed (a player of a game
    no held slate covers); without it that is an error, so a typo is not a pick."""
    from ivan.sports.nba import slates as S
    from ivan.sports.nba.draft.pool import night_slates
    key = normalize_name(str(name))
    idx = pool.index()
    if key in idx:
        return key, pool.meta[idx[key]]["name"], True
    hits = [n for n in pool.names if key and key in n]
    if len(hits) == 1:
        return hits[0], pool.meta[idx[hits[0]]]["name"], True
    if len(hits) > 1:
        raise ValueError(f"'{name}' is {len(hits)} players: {', '.join(hits[:6])}")
    for p in session.query(NBAPlayer).all():
        if normalize_name(str(p.name)) == key:
            return key, str(p.name), False
    for other in (night_slates(int(dg))[1:] if dg is not None else []):
        sess = S.session(other)
        try:
            for (nm,) in sess.query(NBAPlayer.name).all():
                if normalize_name(str(nm)) == key:
                    return key, str(nm), False
        finally:
            sess.close()
    if outside and key:
        return key, str(name).strip(), False
    raise ValueError(f"'{name}' is not a player on tonight's held slates (a player of a game no held slate covers: record him as not listed)")


def pick(session, dg: int, draft_id: int, name: str, outside: bool = False) -> dict:
    """Give the player to the seat on the clock. Raises ValueError when the draft is over, the player is unknown or taken.
    `outside`: record a name no held slate knows (a player of a game without a projection)."""
    with LOCK:
        rec = _record(dg, draft_id)
        sp = _spec()
        k = len(rec["picks"])
        if k >= sp.n_picks:
            raise ValueError(f"draft {draft_id} is over ({sp.n_picks} picks)")
        pool = load_pool(session, int(dg), sp)
        key, shown, in_pool = resolve(session, pool, name, dg=int(dg), outside=outside)
        if any(p["player"] == key for p in rec["picks"]):
            raise ValueError(f"{shown} is already taken in draft {draft_id}")
        seat = sp.seat_of_pick(k)
        if seat == int(rec["seat"]) - 1:                              # my pick: keep what the board said
            try:
                st = state(session, dg, rec, pool=pool)
                rec.setdefault("boards", {})[str(k)] = [dict(player=r["key"], ev=r["ev"], gap=r["gap"], gone_after=r["gone_after"])
                                                        for r in st["rows"] if r["ev"] is not None][:BOARD_KEEP]
            except Exception:   # noqa: BLE001 - the pick is recorded whatever the board could say
                pass
        rec["picks"].append(dict(k=k, seat=seat + 1, player=key, name=shown, at=datetime.now().isoformat(timespec="seconds")))
        return R.save(int(dg), rec)


def replace(session, dg: int, draft_id: int, k: int, name: str, outside: bool = False) -> dict:
    """Correct pick k (0-based) in place: the player recorded there becomes `name`, every other pick stands. For a click that
    went to the wrong row, found a few picks later: no undoing back to it."""
    with LOCK:
        rec = _record(dg, draft_id)
        k = int(k)
        if not 0 <= k < len(rec["picks"]):
            raise ValueError(f"draft {draft_id} has no pick {k + 1} yet ({len(rec['picks'])} made)")
        pool = load_pool(session, int(dg), _spec())
        key, shown, _ = resolve(session, pool, name, dg=int(dg), outside=outside)
        if any(p["player"] == key for i, p in enumerate(rec["picks"]) if i != k):
            raise ValueError(f"{shown} is already taken in draft {draft_id}")
        was = rec["picks"][k]["name"]
        rec["picks"][k].update(player=key, name=shown, corrected_from=was, at=datetime.now().isoformat(timespec="seconds"))
        return R.save(int(dg), rec)


def undo(dg: int, draft_id: int) -> dict:
    with LOCK:
        rec = _record(dg, draft_id)
        if rec["picks"]:
            last = rec["picks"].pop()
            (rec.get("boards") or {}).pop(str(last["k"]), None)
            R.save(int(dg), rec)
        return rec


def delete(dg: int, draft_id: int) -> bool:
    with LOCK:
        return R.delete(int(dg), int(draft_id))


# ----------------------------------------------------------------------------- the board
def _game(m: dict) -> str:
    return "-".join(sorted([str(m.get("team") or "").upper(), str(m.get("opponent") or "").upper()]))


def state(session, dg: int, rec: dict, pool: Optional[D.Pool] = None, log: Optional[Log] = None) -> dict:
    """
    The draft as the board shows it:
        draft, contest, seat (1-based), k (picks made), n_picks, round, over, on_clock (1-based seat or None), mine (I am on it),
        my_next (the pick I am valuing, 0-based; None when my team is full), picks_until (picks before it),
        rows     the available players, the board's order: candidates by the finished team's expected payout, then the rest by
                 our mean. key, name, team, opp, pos, status, pub_source, ours, pub, adp, drafted, ev, gap, gap_se, close (gap
                 within two standard errors), cash, top, first, gone_next, gone_after, legal (my roster can seat him), stack
                 (a player of mine is in his game)
        teams    six teams: seat, mine, players [{name, pos, team, seat_name, k, in_pool}]
        grid     the draft grid: [{round, forward (the order runs seat 1 -> 6), cells by seat: {k, n, seat, mine, current, name, pos, team}}]
        my       my team's value (roster_value; meaningful once `full`); my_seats: my team seat by seat, the open seats too
        info     the pool: players, worlds, projected_at; field: teams, cash line, first line
        warn     things to know (a pick outside the pool, a roster the config's seats do not fit)
    """
    t0 = time.time()
    sp = _spec()
    st = settings()
    pool = pool if pool is not None else load_pool(session, int(dg), sp)
    contest = C.from_dict(rec["contest"])
    my = int(rec["seat"]) - 1
    idx = pool.index()
    picks = [idx.get(p["player"], -1) for p in rec["picks"]]
    k = len(picks)
    over = k >= sp.n_picks
    out = dict(draft=int(rec["id"]), contest=rec["contest"], seat=my + 1, k=k, n_picks=sp.n_picks, round=min(sp.rounds, k // sp.lobby_size + 1), over=over,
               on_clock=None if over else sp.seat_of_pick(k) + 1, mine=(not over and sp.seat_of_pick(k) == my), rows=[], warn=[],
               last=rec["picks"][-1] if rec["picks"] else None, seats=[dict(name=s.name, count=s.count, counted=s.counted) for s in sp.seats])
    info = pool_info(int(dg), pool)
    out["info"] = info
    if not len(pool):
        out.update(teams=[], my=None, my_next=None, picks_until=None, empty="the projection store holds no draws for this slate yet (refresh or project it first)")
        return out
    fld = field_of(int(dg), pool, contest, sp, log=log)
    info.update(field_teams=fld.n_teams, cash_line=float(np.median(fld.cash)), first_line=float(np.median(fld.first)))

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
        out["warn"].append(f"taken but not in the pool (ruled out, projected at nothing, or of a game no held slate covers): {', '.join(outside)}")
    my_idx = [idx[p["player"]] for p in rec["picks"] if int(p["seat"]) - 1 == my and p["player"] in idx]
    out["my"] = dict(D.roster_value(sp, pool, my_idx, fld), n=len(my_idx), fee=float(contest.fee), full=len(my_idx) >= sp.rounds)
    mine_team = teams[my]["players"]
    out["my_seats"] = []                                              # my team seat by seat, the open ones too
    for s in sp.seats:
        held = [p for p in mine_team if p["seat_name"] == s.name]
        out["my_seats"] += [dict(seat=s.name, counted=s.counted, player=p) for p in held] + [dict(seat=s.name, counted=s.counted, player=None)] * max(0, s.count - len(held))
    out["my_seats"] += [dict(seat="?", counted=False, player=p) for p in mine_team if p["seat_name"] is None]

    # the board's order
    seed = seed_for(f"draft/rank/{dg}/{rec['id']}/{k}", default=(int(dg) * 1000 + int(rec["id"])) * 100 + k)
    rank = D.rank_candidates(sp, pool, picks, my, fld, np.random.default_rng(seed), n_cand=int(st["candidates"]), rollouts=int(st["rollouts"]))
    out["my_next"] = rank["at"]
    out["picks_until"] = None if rank["at"] is None else rank["at"] - k
    cand = {int(c): j for j, c in enumerate(rank["cand"])}
    taken = set(i for i in picks if i >= 0)
    can = D.legal(sp, pool, picks, my) if rank["at"] is not None else np.zeros(len(pool), dtype=bool)
    my_games = {_game(pool.meta[i]) for i in my_idx}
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
                         ev=val("ev"), gap=gap, gap_se=se, close=bool(j is not None and gap is not None and abs(gap) <= 2.0 * (se or 0.0) + 1e-9),
                         cash=val("cash"), top=val("top"), first=val("first"), mean=val("mean"),
                         gone_next=float(rank["gone_next"][i]), gone_after=float(rank["gone_after"][i]), legal=bool(can[i]), stack=_game(m) in my_games))
    rows.sort(key=lambda r: (0, -r["ev"]) if r["ev"] is not None else (1, -r["ours"]))
    out["rows"] = rows
    out["seconds"] = round(time.time() - t0, 2)
    return out


# ----------------------------------------------------------------------------- exposure across the slate's drafts
def exposure(session, dg: int, pool: Optional[D.Pool] = None) -> dict:
    """
    My teams across the slate's drafts, in money: per draft its fee and the team's expected winnings against its contest's
    field (once my seven are in: a team still being drafted has no value yet, ev None), and per player the drafts he is on,
    the fees of those teams and the expected winnings of the finished ones (what rides on him).
        drafts   [{id, contest, seat, picks, n (my players), over, full, fee, ev, cash, first}]
        players  [{name, key, team, n, share, fees, ev, in_pool}] most money first
        fees, ev, n_drafts, valued (the drafts the ev covers)
    """
    sp = _spec()
    recs = R.all_of(int(dg))
    out = dict(drafts=[], players=[], fees=0.0, ev=0.0, n_drafts=len(recs), valued=0)
    if not recs:
        return out
    pool = pool if pool is not None else load_pool(session, int(dg), sp)
    idx = pool.index()
    per: Dict[str, dict] = {}
    for rec in recs:
        my = int(rec["seat"]) - 1
        contest = C.from_dict(rec["contest"])
        mine = [p for p in rec["picks"] if int(p["seat"]) - 1 == my]
        ridx = [idx[p["player"]] for p in mine if p["player"] in idx]
        full = len(mine) >= sp.rounds                                 # a team still being drafted has no value yet (its open seats score nothing)
        v = D.roster_value(sp, pool, ridx, field_of(int(dg), pool, contest, sp)) if full and len(pool) and ridx else None
        out["drafts"].append(dict(id=int(rec["id"]), contest=rec["contest"], seat=my + 1, picks=len(rec["picks"]), n=len(mine), over=len(rec["picks"]) >= sp.n_picks,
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


# ----------------------------------------------------------------------------- a mock draft, for checking
def mock(session, dg: int, seat: int, contest: D.Contest, seed: int = 0, log: Log = print) -> dict:
    """A whole draft with nothing written: the other seats are drafters of the pick model (one view each), my seat takes the
    board's first at every pick. Returns {picks: [(k, seat, name, mine)], my: roster_value, seconds: [per my pick]}."""
    sp = _spec()
    st = settings()
    pool = load_pool(session, int(dg), sp)
    if not len(pool):
        raise ValueError("the projection store holds no draws for this slate")
    fld = field_of(int(dg), pool, contest, sp, log=log)
    rng = np.random.default_rng(seed)
    views = fld.noise.views(pool.public, fld.prov, sp.lobby_size, rng)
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
            note = f"ev ${rank['ev'][0]:.2f}" + (f", next ${rank['ev'][1]:.2f} ({pool.meta[int(rank['cand'][1])]['name']})" if len(rank["cand"]) > 1 else "")
        else:
            ok = D.legal(sp, pool, picks, s)
            i = int(np.where(ok, views[s], D.NEG).argmax()); note = ""
        picks.append(i)
        rows.append((k, s + 1, pool.meta[i]["name"], s == my))
        m = pool.meta[i]
        log(f"{k + 1:>2}  seat {s + 1}{' *' if s == my else '  '} {m['name']:<26} {m['position']:<6} {m['team']:<4} ours {pool.ours[i]:5.1f}  pub {pool.public[i]:5.1f}  {note}")
    mine = [i for k, i in enumerate(picks) if sp.seat_of_pick(k) == my]
    return dict(picks=rows, my=D.roster_value(sp, pool, mine, fld), seconds=secs, field=fld)
