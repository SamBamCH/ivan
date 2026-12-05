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
    monkeypatch.setattr(B, "model", lambda: D.PickModel(tau=0.3))
    monkeypatch.setattr(B, "bankroll", lambda: dict(bankroll=400.0, source="test"))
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
    lst = [r["lst"] for r in st["rows"]]
    top = [r for r in st["rows"] if r["best"]]
    assert len(ev) >= 10 and st["rank_by"] == "list" and lst == sorted(lst) and len(top) == 1 and top[0][st["value_by"]] == max(r[st["value_by"]] for r in st["rows"] if r["ev"] is not None)
    best = top[0]["key"]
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


def test_the_pool_is_the_whole_night_and_a_player_of_no_held_slate_can_be_recorded(slate, tmp_path):
    late, other_day = DG + 1, DG + 2                                   # a later slate of the same evening, and one of another day
    rng = np.random.default_rng(1)
    for dg, lock, pairs in ((late, datetime(2026, 12, 2, 21, 0), [("EEE", "FFF"), ("FFF", "EEE"), ("AAA", "BBB")]),
                            (other_day, datetime(2026, 12, 3, 18, 0), [("GGG", "HHH")])):
        S.create(dg, lock=lock, history=tmp_path / "hist.sqlite")
        sess = S.session(dg, history=tmp_path / "hist.sqlite")
        with S.using(dg):
            for t, (team, opp) in enumerate(pairs):
                names = [f"{team.lower()} late{j}" for j in range(4)]
                for j, name in enumerate(names):
                    sess.add(NBAPlayer(id=1000 * (dg - DG) + 10 * t + j, name=name, team=team, opponent=opp, position=POS[j], roster_slot_id=1, gametime=lock,
                                       salary=8000, pub_fpts=60.0 - j, draft_group_id=dg))
                fpts = np.clip(60.0 - np.arange(4) + rng.normal(0, 5, (250, 4)), 0, None).astype(np.float32)
                store.save(store.record(team, pd.DataFrame(index=names), pd.DataFrame(index=names), {}, dg, n_worlds=250, samples=dict(names=names, pids=[0, 1, 2, 3], fpts=fpts, minutes=fpts * 0)))
            sess.commit()
        sess.close()
    assert P.night_slates(DG) == [DG, late]
    pool = P.load_pool(slate, DG)
    teams = {m["team"] for m in pool.meta}
    assert {"EEE", "FFF"} <= teams and "GGG" not in teams and pool.S.shape[0] == 250          # the night's worlds: the fewest any slate holds
    assert "eee late0" in pool.names and "aaa late0" not in pool.names and "aaa player0" in pool.names   # AAA is read from this slate, not the later one
    assert pool.meta[pool.index()["eee late0"]]["slate"] == late
    info = P.pool_info(DG, pool)
    assert info["slates"] == [DG, late] and "EEE-FFF" in info["games"] and len(info["games"]) == 3
    B.new(slate, DG, 1, C.by_hand(4704, 5, PAYOUTS))
    with pytest.raises(ValueError):
        B.pick(slate, DG, 1, "Somebody Unlisted")                      # on no held slate: not a pick unless said so
    rec = B.pick(slate, DG, 1, "Somebody Unlisted", outside=True)
    assert rec["picks"][0]["name"] == "Somebody Unlisted"
    rec = B.pick(slate, DG, 1, "eee late0")
    st = B.state(slate, DG, rec)
    assert st["k"] == 2 and any("Somebody Unlisted" in w for w in st["warn"]) and all(r["key"] != "eee late0" for r in st["rows"])


def test_the_board_template_renders_the_state_and_posts_plain_json(slate):
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    import ivan.web as web
    rec = B.new(slate, DG, 1, C.by_hand(4704, 5, PAYOUTS))
    st = B.state(slate, DG, rec)
    env = Environment(loader=FileSystemLoader(Path(web.__file__).parent / "templates"), autoescape=True)
    html = env.get_template("_draft_board.html").render(root="/nba/2026-12-02/990001", draft=dict(st=st, error=None, drafts=[1], open_id=1))
    assert "MY PICK" in html and html.count('hx-post="/nba/2026-12-02/990001/draft/1/pick"') == len(st["rows"]) + 1      # every row, and the not-listed box
    assert "hx-vals='{\"player\": \"" + st["rows"][0]["key"] + "\"}'" in html and 'hx-target="#draft-board"' in html and "js:" not in html
    assert f"{len(st['info']['games'])} games" in html and 'name="outside" value="1"' in html
    # the draft grid: a cell per pick, the one on the clock marked; a filled cell opens the correction mode
    assert html.count('<span class="pn">') == 42 and html.count("current") >= 1 and "?fix=" not in html
    rec = B.pick(slate, DG, 1, st["rows"][0]["key"]); rec = B.pick(slate, DG, 1, st["rows"][1]["key"])
    st = B.state(slate, DG, rec)
    assert [c["name"] for c in st["grid"][0]["cells"][:3]] == [rec["picks"][0]["name"], rec["picks"][1]["name"], None] and st["grid"][0]["cells"][2]["current"]
    assert [c["n"] for c in st["grid"][1]["cells"]] == [12, 11, 10, 9, 8, 7] and not st["grid"][1]["forward"]      # the second round runs back
    html = env.get_template("_draft_board.html").render(root="/r", draft=dict(st=st, error=None, drafts=[1], open_id=1, fix=1))
    assert "Correcting pick 1" in html and '{"at": 1, "player": ' in html and html.count("?fix=") == 2
    # correcting pick 1 in place: the others stand, a taken player is refused
    third = st["rows"][0]["key"]
    with pytest.raises(ValueError):
        B.replace(slate, DG, 1, 0, rec["picks"][1]["player"])
    with pytest.raises(ValueError):
        B.replace(slate, DG, 1, 5, third)
    rec2 = B.replace(slate, DG, 1, 0, third)
    assert rec2["picks"][0]["player"] == third and rec2["picks"][0]["corrected_from"] == rec["picks"][0]["name"] and rec2["picks"][1] == rec["picks"][1] and len(rec2["picks"]) == 2
    st = B.state(slate, DG, rec2)
    assert any(r["key"] == rec["picks"][0]["player"] for r in st["rows"]) and all(r["key"] != third for r in st["rows"])


def test_the_night_lists_the_lobbys_slates_of_the_day_not_held(slate):
    from ivan.sports.nba.draft import night as N
    lobby = [dict(id=DG, lock=datetime(2026, 12, 2, 18, 0), games=2), dict(id=DG + 7, lock=datetime(2026, 12, 2, 21, 0), games=3, title="Night"),
             dict(id=DG + 8, lock=datetime(2026, 12, 3, 18, 0), games=5), dict(id=DG + 9, lock=None)]
    assert [(m["id"], m["games"], m["title"]) for m in N.missing(DG, lobby)] == [(DG + 7, 3, "Night")]


def test_seating_reports_a_team_the_seats_do_not_fit():
    sp = P.spec({})
    names, fits = D.seating(sp, [sp.mask(["C"]), sp.mask(["PG"]), sp.mask(["PG", "SF"]), sp.mask(["C"]), sp.mask(["C"])])
    assert fits and names.count("F/C") == 2 and names[1] == "G" and "UTIL" in names
    six_guards = [sp.mask(["PG"])] * 6
    names, fits = D.seating(sp, six_guards)                            # 2 G + 2 UTIL + the bench hold five
    assert not fits and names.count(None) == 1


def test_the_rooms_list_is_pasted_and_a_ruled_out_player_on_it_stays_for_the_earlier_pods(slate):
    from ivan.sports.nba.draft import lists as L
    got = L.parse("Bbb Player0\tPG\tBOS\t1.4\n2.2, Aaa Player0\nAaa Player3 PF 6.0\nO.G. Someone SF/PF NYK 31.5\nCcc Player0\n")
    assert got == {"bbb player0": 1.4, "aaa player0": 2.2, "aaa player3": 6.0, "og someone": 31.5, "ccc player0": 32.5}
    assert B.set_list(DG, "Bbb Player0 1.4\nAaa Player0 2.2\nAaa Player3 6.0\nCcc Player5 3.0")["n"] == 4
    pool = P.load_pool(slate, DG)
    idx = pool.index()
    assert len(pool) == 48 and "aaa player3" in idx                    # ruled out, but on the list: the earlier pods can hold him
    i = idx["aaa player3"]
    assert pool.S[:, i].max() == 0.0 and pool.meta[i]["out"] and np.isinf(pool.pos[i]) and pool.pos_before[i] == 6.0
    assert pool.pos[idx["bbb player0"]] == 1.4 and pool.pos[idx["ccc player5"]] == 3.0 and pool.pos[idx["ccc player0"]] > 6.0
    info = P.pool_info(DG, pool)["list"]
    assert info["n"] == 4 and info["matched"] == 4 and info["unlisted"]
    c = C.by_hand(1200, 5, PAYOUTS)
    rec = B.new(slate, DG, 2, c)
    B.set_news(slate, DG, rec["id"], before=0.5)
    st = B.state(slate, DG, R.load(DG, rec["id"]))
    assert st["before_used"] == 0.5 and "aaa player3" not in {r["key"] for r in st["rows"] if r["legal"]}
    row = {r["key"]: r for r in st["rows"]}
    assert abs(row["aaa player3"]["own"] - 0.5 / 6) < 0.03 and row["aaa player3"]["now"] is None and row["aaa player3"]["moved"]
    assert row["ccc player5"]["lst"] == 3.0 and row["ccc player5"]["own"] > 0.15
    assert B.set_list(DG, "")["cleared"] and P.load_pool(slate, DG).adp is None and len(P.load_pool(slate, DG)) == 47
    with pytest.raises(ValueError):
        B.set_list(DG, "1 2 3")


def test_a_draft_over_some_games_and_its_news(slate):
    c = C.by_hand(1200, 5, PAYOUTS)
    rec = B.new(slate, DG, 1, c)
    games = B.night_games(slate, DG)
    assert [g["key"] for g in games] == ["AAA-BBB", "CCC-DDD"] and games[0]["players"] == 23
    B.set_games(slate, DG, rec["id"], ["ccc-ddd"])
    rec = R.load(DG, rec["id"])
    assert rec["games"] == ["CCC-DDD"]
    st = B.state(slate, DG, rec)
    assert st["info"]["players"] == 24 and {r["team"] for r in st["rows"]} == {"CCC", "DDD"} and [g["on"] for g in st["games"]] == [False, True]
    with pytest.raises(ValueError):
        B.set_games(slate, DG, rec["id"], ["XXX-YYY"])
    assert B.set_games(slate, DG, rec["id"], None)["games"] is None
    # the news: a player moved up the list for the pods still to draft, half the contest drafted before
    base = {r["key"]: r for r in B.state(slate, DG, R.load(DG, rec["id"]))["rows"]}
    B.set_news(slate, DG, rec["id"], before=0.5, moves={"ddd player9": 1, "aaa player0": "out"})
    st = B.state(slate, DG, R.load(DG, rec["id"]))
    row = {r["key"]: r for r in st["rows"]}
    assert st["before_used"] == 0.5 and {m["key"]: m["to"] for m in st["moves"]} == {"ddd player9": 1.0, "aaa player0": "out"}
    assert row["ddd player9"]["own"] > base["ddd player9"]["own"] and row["ddd player9"]["now"] == 1.0      # 42 of the 47 are drafted anyway: a small rise
    assert row["aaa player0"]["own"] < base["aaa player0"]["own"] - 0.04 and not row["aaa player0"]["legal"]
    B.set_news(slate, DG, rec["id"], moves={"ddd player9": None, "aaa player0": None})
    assert R.load(DG, rec["id"])["moves"] == {}
    with pytest.raises(ValueError):
        B.set_news(slate, DG, rec["id"], before=1.5)


def test_the_board_carries_ownership_the_play_chance_the_book_and_the_coverage(slate, monkeypatch):
    c = C.by_hand(1200, 5, PAYOUTS)
    one = B.new(slate, DG, 1, c)
    names = [p for p in P.load_pool(slate, DG).names]
    for k in range(42):                                                # a whole draft: my seat-1 team is finished
        B.pick(slate, DG, one["id"], names[k])
    two = B.new(slate, DG, 1, c)
    st = B.state(slate, DG, R.load(DG, two["id"]))
    assert st["book"]["n"] == 1 and st["book"]["fees"] == 5.0 and st["book"]["bankroll"] == 400.0 and st["rank_by"] == "list" and st["value_by"] == "book"
    cand = [r for r in st["rows"] if r["ev"] is not None]
    assert all(r["book"] is not None and r["book"] <= r["ev"] + 1e-6 for r in cand)          # risk only takes away
    # coverage: my finished team paid in this draft's worlds; a candidate's new $ is what it wins above that team, world by world
    assert all(0.0 <= r["new"] <= r["ev"] + 1e-9 for r in cand) and any(r["new"] < r["ev"] - 1e-6 for r in cand)
    assert [r["lst"] for r in st["rows"]] == sorted(r["lst"] for r in st["rows"]) and max(cand, key=lambda r: r["book"])["best"]   # the room's order, the best book $ marked
    mine = {p["player"] for p in R.load(DG, one["id"])["picks"] if p["seat"] == 1}
    row = {r["key"]: r for r in st["rows"]}
    assert all(row[k]["held"] == 1 for k in mine) and sum(r["held"] for r in st["rows"]) == 7
    assert np.mean([row[k]["covered"] for k in mine]) > 1.2 > np.mean([r["covered"] for r in st["rows"] if not r["held"]])   # my team wins on its own players' big nights
    cv = st["cover"]
    assert cv["n"] == 1 and 0 <= cv["x100"] <= cv["x10"] <= cv["paid"] < 1 and cv["mean"] > 0 and len(cv["most"]) == 8 and cv["most"][0]["covered"] >= cv["least"][0]["covered"]
    monkeypatch.setattr(B, "settings", lambda config=None: {**P.settings(), "rank_by": "new"})
    by_new = [r["new"] for r in B.state(slate, DG, R.load(DG, two["id"]))["rows"] if r["ev"] is not None]
    assert by_new == sorted(by_new, reverse=True)
    solo = B.state(slate, DG, dict(R.load(DG, one["id"]), picks=[]))   # the first draft at its start: the second holds no finished team
    assert solo["cover"] is None and solo["value_by"] == "book" and all(r["covered"] is None and abs(r["new"] - r["ev"]) < 1e-3 for r in solo["rows"] if r["ev"] is not None)
    assert all(0.0 <= r["own"] <= 1 / 6 + 1e-9 and r["p_on"] > 0.9 for r in st["rows"])
    kept = R.load(DG, one["id"])
    assert kept["list_source"] == "public number" and len(kept["list"]) == 47
    from ivan.sports.nba.draft import fit as F
    out = F.fit(write=False, log=lambda m: None)                       # one draft, 35 picks of the others: too few to move tau
    assert out["fitted"] is False and out["picks"] == 35


def test_the_rankings_csv_is_read_by_its_headers(slate):
    from ivan.sports.nba.draft import lists as L
    dk = '\ufeffRank,Name,Position,Team,ADP,FPPG\n1,"Bbb Player0",PG,BBB,1.4,52.1\n2,Aaa Player0,PG,AAA,2.2,50.0\n3,"Jr., Some Player",SF,NYK,,31.0\n4,Ccc Player5,PG/SG,CCC,3.0,40\n'
    assert L.columns(dk)["names"] == "name" and L.columns(dk)["adp_name"] == "adp" and L.columns(dk)["by"] == "adp"
    assert L.parse(dk) == {"bbb player0": 1.4, "aaa player0": 2.2, "ccc player5": 3.0, L.normalize_name("Jr., Some Player"): 4.0}     # no ADP yet: after the rest
    ranks = "Player Name\tTeam\tPre-Draft Rank\nAaa Player0\tAAA\t2\nBbb Player0\tBBB\t1\n"
    assert L.columns(ranks)["by"] == "rank" and L.parse(ranks) == {"aaa player0": 2.0, "bbb player0": 1.0}
    split = "First Name,Last Name,Avg Draft Position (ADP)\nAaa,Player0,5.5\nBbb,Player0,1.5\n"
    assert L.parse(split) == {"aaa player0": 5.5, "bbb player0": 1.5} and L.columns(split)["names"] == "first name + last name"
    order = "Name,Team\nBbb Player0,BBB\nAaa Player0,AAA\n"
    assert L.columns(order)["by"] == "order" and L.parse(order) == {"bbb player0": 1.0, "aaa player0": 2.0}
    assert L.columns("Bbb Player0 1.4\nAaa Player0 2.2") is None            # pasted lines, not a csv
    out = B.set_list(DG, dk, source="DkPreDraftRankings.csv")
    assert out["n"] == 4 and out["columns"]["adp_name"] == "adp" and L.read(DG)["source"] == "DkPreDraftRankings.csv: name / adp"
    pool = P.load_pool(slate, DG)
    assert pool.pos[pool.index()["bbb player0"]] == 1.4 and pool.pos[pool.index()["ccc player5"]] == 3.0


def test_a_contest_is_saved_when_its_draft_starts_and_picked_afterwards(slate):
    assert C.saved() == []
    c = C.by_hand(4116, 20, "1:20000, 2:7500, 3-10:500", name="NBA Battle Royale $20", contest_id=111)
    one = B.new(slate, DG, 2, c)
    kept = C.saved()
    assert len(kept) == 1 and kept[0]["name"] == "NBA Battle Royale $20" and kept[0]["first"] == 20000.0 and kept[0]["paid"] == 10
    B.new(slate, DG, 3, c)                                             # the same shape again: still one
    B.new(slate, DG, 1, C.by_hand(900, 5, PAYOUTS, name="small one"))
    assert [r["name"] for r in C.saved()] == ["small one", "NBA Battle Royale $20"] or len(C.saved()) == 2
    again = C.from_saved("royale", contest_id=222)                     # by a piece of its name; tonight's id
    assert again.contest_id == 222 and again.entries == 4116 and again.tiers == c.tiers and C.from_saved(kept[0]["key"]).contest_id == 0
    with pytest.raises(ValueError):
        C.from_saved("nothing like it")
    assert C.forget(kept[0]["key"]) and [r["name"] for r in C.saved()] == ["small one"] and not C.forget("nope")
    C.saved_path().unlink()                                            # no file: the list is seeded from the drafts on file
    assert {r["name"] for r in C.saved()} == {"small one", "NBA Battle Royale $20"}
    assert R.load(DG, one["id"])["contest"]["contest_id"] == 111


def test_a_draft_has_its_contests_number_of_teams(slate, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "saved_path", lambda: tmp_path / "draft_contests.json")
    six = C.by_hand(4704, 5, PAYOUTS, name="royale")
    four = C.with_lobby(six, 4)
    assert C.from_dict(C.to_dict(four)) == four and P.lobby_of(six) == 6 and P.lobby_of(four) == 4 and P.spec_of(four).n_picks == 28
    assert C.shape_key(C.with_lobby(six, 6)) == C.shape_key(six) != C.shape_key(four)     # the config's size keeps its old key
    for bad in (1, 13, "four"):
        with pytest.raises(ValueError):
            C.with_lobby(six, bad)
    with pytest.raises(ValueError):
        B.new(slate, DG, 5, four)                                      # a lobby of 4 has no seat 5
    rec = B.new(slate, DG, 4, four)
    old = B.new(slate, DG, 6, six)
    assert rec["contest"]["lobby"] == 4 and old["contest"]["lobby"] == 6
    assert {r["lobby"] for r in C.saved()} == {4, 6} and C.from_saved(C.shape_key(four)).lobby == 4
    st = B.state(slate, DG, rec)
    assert st["lobby"] == 4 and st["n_picks"] == 28 and len(st["teams"]) == 4 and all(len(g["cells"]) == 4 for g in st["grid"])
    assert st["info"]["field_teams"] == 60 * 4 and max(r["own"] for r in st["rows"]) <= 0.25 + 1e-9
    assert st["my_next"] == 3 and st["picks_until"] == 3
    sp4 = P.spec_of(four)
    seats = []
    while len(R.load(DG, rec["id"])["picks"]) < 28:                    # the whole draft: the order turns after every 4 picks
        r = R.load(DG, rec["id"])
        pool = B.pool_of(slate, DG, r)
        picks = [pool.index()[p["player"]] for p in r["picks"]]
        ok = D.legal(sp4, pool, picks, sp4.seat_of_pick(len(picks)))
        i = next(i for i in range(len(pool)) if ok[i] and i not in picks)
        seats.append(B.pick(slate, DG, rec["id"], pool.names[i])["picks"][-1]["seat"])
    assert seats[:9] == [1, 2, 3, 4, 4, 3, 2, 1, 1]
    with pytest.raises(ValueError):
        B.pick(slate, DG, rec["id"], "ccc player9")                    # over at 28 picks, not 42
    st = B.state(slate, DG, R.load(DG, rec["id"]))
    assert st["over"] and st["my"]["full"] and st["my"]["n"] == 7
    legacy = R.load(DG, old["id"]); legacy["contest"].pop("lobby"); R.save(DG, legacy)   # a record written before the contest carried it
    assert B.state(slate, DG, R.load(DG, old["id"]))["lobby"] == 6
    ex = B.exposure(slate, DG)
    assert [(d["n_picks"], d["over"], d["full"]) for d in ex["drafts"]] == [(28, True, True), (42, False, False)]


def test_the_draft_room_has_its_own_position_for_a_player(slate):
    from ivan.sports.nba.draft.room import ROOM
    sp = P.spec()
    g, fc = [i for i, s in enumerate(sp.seats) if s.name == "G"][0], [i for i, s in enumerate(sp.seats) if s.name == "F/C"][0]
    pool = P.load_pool(slate, DG); i = pool.index()["aaa player8"]      # SG/SF on the slate: both seats until the room says which
    assert pool.meta[i]["position_source"] == "slate" and (pool.mask[i] >> g) & 1 and (pool.mask[i] >> fc) & 1
    assert any("aaa player8" in w.lower() and "G and F/C" in w for w in ROOM.warnings(pool, pool.pos))
    out = B.set_list(DG, "Name,Position,Team,ADP\nAaa Player8,F/C,AAA,9\nBbb Player8,G,BBB,10\nAaa Player0,G,AAA,1\n", source="DkPreDraftRankings.csv")
    assert out["positions"] == 3 and out["moved"] == {} and out["columns"]["position_name"] == "position"
    pool = P.load_pool(slate, DG); idx = pool.index(); i, j = idx["aaa player8"], idx["bbb player8"]
    assert pool.meta[i]["position"] == "F/C" and pool.meta[i]["slate_position"] == "SG/SF" and pool.meta[i]["position_source"] == "room"
    assert not (pool.mask[i] >> g) & 1 and (pool.mask[i] >> fc) & 1 and pool.mask[i] == sp.room_mask("F/C")   # F/C, UTIL and the bench
    assert (pool.mask[j] >> g) & 1 and not (pool.mask[j] >> fc) & 1
    assert P.pool_info(DG, pool)["list"]["positions"] == 3
    assert B.set_list(DG, "")["cleared"]                               # the list is gone, the kept set still seats him
    pool = P.load_pool(slate, DG); i = pool.index()["aaa player8"]
    assert pool.adp is None and pool.meta[i]["position"] == "F/C" and not (pool.mask[i] >> g) & 1
    assert not any("G and F/C" in w and "aaa player8" in w.lower() for w in ROOM.warnings(pool, pool.pos))
    out = B.set_list(DG, "Name,Position,ADP\nAaa Player8,G,9\n")       # the room moved him: the newest reading wins
    assert out["moved"] == {"aaa player8": ("F/C", "G")} and P.room_positions(DG)["aaa player8"] == "G" and P.room_positions(DG)["bbb player8"] == "G"


def test_a_room_position_takes_the_seat_of_its_name_and_the_seats_that_take_it():
    from ivan.sports.nfl.draft import pool as NP
    sp = D.DraftSpec.from_config(NP.DEFAULT)
    seat = {s.name: i for i, s in enumerate(sp.seats)}
    bits = lambda m, names: {n for n, i in names.items() if (m >> i) & 1}       # noqa: E731
    assert bits(sp.room_mask("WR"), seat) == {"WR", "FLEX", "BENCH"} and bits(sp.room_mask("TE"), seat) == {"TE", "FLEX", "BENCH"} and bits(sp.room_mask("QB"), seat) == {"QB", "BENCH"}
    assert bits(sp.room_mask("WR/TE"), seat) == {"WR", "TE", "FLEX", "BENCH"}
    nba = P.spec({}); seat = {s.name: i for i, s in enumerate(nba.seats)}
    assert bits(nba.room_mask("G"), seat) == {"G", "UTIL", "BENCH"} and bits(nba.room_mask("PG/SF"), seat) == {"G", "F/C", "UTIL", "BENCH"}

