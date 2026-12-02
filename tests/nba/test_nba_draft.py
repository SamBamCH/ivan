"""The Battle Royale draft board on a small fixture slate (ivan.sports.nba.draft): the pool out of the projection store, the
contest typed by hand, a draft's record through new / pick / undo, the board's state and the exposure in money."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from ivan.core import draft as D
from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import board as B
from ivan.sports.nba.draft import contests as C
from ivan.sports.nba.draft import pool as P
from ivan.sports.nba.draft import records as R
from ivan.sports.nba.models import NBAPlayer
from ivan.sports.nba.projection import store

DG = 990001
TEAMS = [("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "DDD"), ("DDD", "CCC")]
POS = ["PG", "SG", "SF", "PF", "C", "PG/SG", "SF/PF", "PF/C", "SG/SF", "C", "PG", "SF"]
PAYOUTS = "1:500, 2:200, 3-5:50, 6-40:10"


@pytest.fixture
def slate(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "SLATES_DIR", tmp_path / "slates")
    monkeypatch.setattr(P, "settings", lambda config=None: {**P.DEFAULT, "field_lobbies": 60, "rollouts": 8, "candidates": 10})
    monkeypatch.setattr(B, "settings", P.settings)
    monkeypatch.setattr(B, "noise", lambda: D.PickNoise())
    B._FIELDS.clear()
    hist = tmp_path / "hist.sqlite"
    S.create(DG, lock=datetime(2026, 12, 2, 18, 0), history=hist)
    session = S.session(DG, history=hist)
    rng = np.random.default_rng(0)
    pid = 0
    with S.using(DG):
        for team, opp in TEAMS:
            names, cols = [], []
            for j, pos in enumerate(POS):
                pid += 1
                name = f"{team.lower()} player{j}"
                mean = 42.0 - 2.6 * j + rng.normal(0, 1)
                session.add(NBAPlayer(id=pid, name=name, team=team, opponent=opp, position=pos, roster_slot_id=1, gametime=datetime(2026, 12, 2, 18, 0),
                                      salary=9000 - 400 * j, pub_fpts=mean * 0.95, status="OUT" if (team == "AAA" and j == 3) else None, draft_group_id=DG))
                names.append(name); cols.append(np.clip(mean + rng.normal(0, 8, 300), 0, None))
            samples = dict(names=names, pids=list(range(len(names))), fpts=np.stack(cols, axis=1).astype(np.float32), minutes=np.zeros((300, len(names)), dtype=np.float32))
            store.save(store.record(team, pd.DataFrame(index=names), pd.DataFrame(index=names), {}, DG, n_worlds=300, samples=samples))
        session.commit()
    yield session
    session.close()


def test_pool_joins_the_store_to_the_slate_and_leaves_out_the_ruled_out(slate):
    pool = P.load_pool(slate, DG)
    assert len(pool) == 47 and pool.S.shape == (300, 47)              # 48 on the slate, one ruled out
    assert "aaa player3" not in pool.names
    i = pool.index()["aaa player0"]
    assert pool.meta[i]["team"] == "AAA" and pool.mask[i] == P.spec().mask(["PG"]) and abs(pool.ours[i] - pool.S[:, i].mean()) < 1e-4
    assert (np.diff(np.maximum(pool.ours, pool.public)) <= 1e-6).all()   # best first
    assert P.pool_info(DG, pool)["worlds"] == 300


def test_contest_typed_by_hand():
    c = C.by_hand(4704, 5, PAYOUTS)
    assert c.tiers == ((1, 1, 500.0), (2, 2, 200.0), (3, 5, 50.0), (6, 40, 10.0)) and c.paid == 40 and c.prizes == 1200.0
    assert C.parse_tiers("1: $2,500; 2=1,000\n3 - 5 : 300") == ((1, 1, 2500.0), (2, 2, 1000.0), (3, 5, 300.0))
    assert C.from_dict(C.to_dict(c)) == c
    for bad in ("1:500, 1-3:50", "first:500", "5-3:10"):
        with pytest.raises(ValueError):
            C.parse_tiers(bad)
    with pytest.raises(ValueError):
        C.by_hand(30, 5, PAYOUTS)                                      # pays deeper than the contest is
    assert C.is_battle_royale("NBA $5 Battle Royale", "Snake", "royale") and not C.is_battle_royale("NBA Snake $1 12-Player", "Snake", "royale")


def test_a_draft_through_new_pick_undo_and_its_board(slate):
    rec = B.new(slate, DG, 2, C.by_hand(4704, 5, PAYOUTS))
    assert rec["id"] == 1 and R.ids(DG) == [1]
    st = B.state(slate, DG, rec)
    assert st["on_clock"] == 1 and not st["mine"] and st["my_next"] == 1 and st["picks_until"] == 1 and len(st["rows"]) == 47
    assert [s["seat"] for s in st["my_seats"]] == ["G", "G", "F/C", "F/C", "UTIL", "UTIL", "BENCH"]
    rec = B.pick(slate, DG, 1, "aaa player0")                          # seat 1's
    assert rec["picks"][0]["seat"] == 1 and rec["picks"][0]["player"] == "aaa player0"
    with pytest.raises(ValueError):
        B.pick(slate, DG, 1, "aaa player0")                            # taken
    with pytest.raises(ValueError):
        B.pick(slate, DG, 1, "player1")                                # four players hold that text
    with pytest.raises(ValueError):
        B.pick(slate, DG, 1, "nobody at all")
    st = B.state(slate, DG, R.load(DG, 1))
    assert st["mine"] and st["on_clock"] == 2 and all(r["key"] != "aaa player0" for r in st["rows"])
    ev = [r["ev"] for r in st["rows"] if r["ev"] is not None]
    assert len(ev) >= 10 and ev == sorted(ev, reverse=True) and st["rows"][0]["gap"] == 0.0
    best = st["rows"][0]["key"]
    rec = B.pick(slate, DG, 1, best)                                   # mine: the board is kept in the record
    assert rec["picks"][1]["seat"] == 2 and rec["boards"]["1"][0]["player"] == best
    rec = B.pick(slate, DG, 1, "aaa player3")                          # ruled out, not in the pool: recorded all the same
    st = B.state(slate, DG, rec)
    assert st["on_clock"] == 4 and any("not in the pool" in w for w in st["warn"])
    assert [p["name"] for p in st["teams"][1]["players"]] == [rec["picks"][1]["name"]] and st["teams"][1]["mine"]
    rec = B.undo(DG, 1); rec = B.undo(DG, 1)
    assert len(rec["picks"]) == 1 and "1" not in rec["boards"] and R.load(DG, 1)["picks"] == rec["picks"]
    assert B.delete(DG, 1) and R.ids(DG) == []


def test_exposure_is_in_money_and_values_finished_teams_only(slate):
    contest = C.by_hand(4704, 5, "1:500, 2:200, 3-5:50, 6-2000:8")     # pays deep, so a middling team has a value
    sp = P.spec()
    B.new(slate, DG, 1, contest)
    while len(R.load(DG, 1)["picks"]) < sp.n_picks:                    # a whole draft: every seat takes the board's first legal player
        st = B.state(slate, DG, R.load(DG, 1))
        rows = [r for r in st["rows"] if r["legal"]] if st["mine"] else st["rows"]
        pool = P.load_pool(slate, DG, sp); idx = pool.index()
        picks = [idx.get(p["player"], -1) for p in R.load(DG, 1)["picks"]]
        ok = D.legal(sp, pool, picks, sp.seat_of_pick(len(picks)))
        B.pick(slate, DG, 1, next(r["key"] for r in rows if ok[idx[r["key"]]]))
    B.new(slate, DG, 3, C.by_hand(1000, 20, "1:5000, 2-10:200"))
    B.pick(slate, DG, 2, "ccc player0"); B.pick(slate, DG, 2, "ddd player0"); B.pick(slate, DG, 2, "bbb player0")      # the third is mine
    ex = B.exposure(slate, DG)
    assert ex["n_drafts"] == 2 and ex["fees"] == 25.0 and ex["valued"] == 1
    d1, d2 = ex["drafts"]
    assert d1["full"] and d1["over"] and d1["n"] == 7 and d1["ev"] > 0 and d2["ev"] is None and d2["n"] == 1
    by = {r["key"]: r for r in ex["players"]}
    assert len(by) in (7, 8) and by["bbb player0"]["fees"] >= 20.0
    mine = [r for r in ex["players"] if 1 in r["drafts"]]
    assert all(abs(r["ev"] - d1["ev"]) < 1e-9 for r in mine if r["drafts"] == [1]) and abs(ex["ev"] - d1["ev"]) < 1e-9
    st = B.state(slate, DG, R.load(DG, 1))
    assert st["over"] and st["on_clock"] is None and st["my"]["full"] and all(t["fits"] and len(t["players"]) == 7 for t in st["teams"])


def test_seating_reports_a_team_the_seats_do_not_fit():
    sp = P.spec({})
    names, fits = D.seating(sp, [sp.mask(["C"]), sp.mask(["PG"]), sp.mask(["PG", "SF"]), sp.mask(["C"]), sp.mask(["C"])])
    assert fits and names.count("F/C") == 2 and names[1] == "G" and "UTIL" in names
    six_guards = [sp.mask(["PG"])] * 6
    names, fits = D.seating(sp, six_guards)                            # 2 G + 2 UTIL + the bench hold five
    assert not fits and names.count(None) == 1
