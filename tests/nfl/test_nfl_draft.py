"""The NFL Battle Royale draft board on a small working slate (ivan.sports.nfl.draft over the shared ivan.core.drafts): the
pool out of the working tables and the sim's draw (stubbed here), kept per slate; a draft through new / pick / undo; the
board's state, the exposure, the list, the games; the shared template in the NFL's words."""
from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ivan.core import archive
from ivan.core import draft as D
from ivan.core.drafts import contests as C
from ivan.core.drafts import fit as F
from ivan.core.drafts import records as R
from ivan.sports.nfl import correlated_samples as CS
from ivan.sports.nfl.draft import pool as P
from ivan.sports.nfl.draft import room as RM
from ivan.sports.nfl.models import NFLBase, NFLPlayer

KEY = "990077"
LOCK = datetime(2026, 12, 6, 13, 0)
GAMES = [("AAA", "BBB"), ("CCC", "DDD")]
ROSTER = [("QB", 20.0, 7000), ("QB", 12.0, 5200), ("RB", 19.0, 8000), ("RB", 13.0, 6000), ("RB", 8.0, 4800), ("WR", 18.0, 7800), ("WR", 14.0, 6500),
          ("WR", 11.0, 5500), ("WR", 7.0, 4200), ("WR", 4.0, 3300), ("TE", 11.0, 5000), ("TE", 5.0, 3000), ("DST", 7.0, 3000)]
PAYOUTS = "1:500, 2:200, 3-5:50, 6-40:10"
BOARD, ROOM = RM.BOARD, RM.ROOM


@pytest.fixture
def slate(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'nfl.sqlite'}", future=True)
    NFLBase.metadata.create_all(engine)
    archive.ensure_tables(engine)
    session = sessionmaker(bind=engine)()
    pid = 0
    for a, b in GAMES:
        for team, opp in ((a, b), (b, a)):
            for j, (pos, mean, sal) in enumerate(ROSTER):
                pid += 1
                bump = 1.0 if team in ("AAA", "CCC") else -1.0
                session.add(NFLPlayer(id=pid, roster_slot_id=70, name=f"{team.lower()} {pos.lower()}{j}", team=team, opponent=opp, position=pos, slot_label=pos,
                                      gametime=LOCK, salary=sal, status="Q" if (team == "AAA" and j == 5) else "None", fpts_mean=mean + bump,
                                      fpts_dist_name="norm", fpts_dist_params=[mean + bump, 6.0]))
    session.add(NFLPlayer(id=900, roster_slot_id=P.CPT_SLOT, name="aaa qb0", team="AAA", opponent="BBB", position="QB", slot_label="CPT", gametime=LOCK, salary=10500,
                          fpts_mean=31.0, fpts_dist_params=[31.0, 9.0]))       # a showdown's captain row: not a player of the draft
    session.commit()
    archive.archive_slate(session, sport="nfl", slate_key=KEY, lock=LOCK, mode="classic", source="ingest", players=[], odds=[], game_lines=[])
    draws = {"n": 0}

    def fake(sess, n_samples=1000, seed=None, **kw):
        draws["n"] += 1
        rng = np.random.default_rng(seed)
        return {int(p.id): (float(p.fpts_mean) + rng.normal(0, 6.0, n_samples)).astype(np.float32) for p in sess.query(NFLPlayer).all()}

    monkeypatch.setattr(CS, "generate_correlated_samples_gaussian", fake)
    monkeypatch.setattr(P, "DRAFTS_DIR", tmp_path / "drafts")
    monkeypatch.setattr(RM, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(RM, "_ENGINE", engine)
    monkeypatch.setattr(ROOM, "settings", lambda: {**P.DEFAULT, "field_lobbies": 60, "rollouts": 8, "candidates": 10, "worlds": 300, "pool_size": 40})
    monkeypatch.setattr(ROOM, "bankroll", lambda: dict(bankroll=400.0, source="test"))
    monkeypatch.setattr(ROOM, "model", lambda: D.PickModel(tau=0.3))
    P._MEM.clear(); BOARD.fields.clear()
    session.draws = draws
    yield session
    session.close()


def test_the_pool_is_the_working_slates_players_in_the_sims_draw_kept_per_slate(slate):
    assert RM.slate_key(slate) == KEY and RM.slate_key(slate, "123") == "123"
    pool = ROOM.load_pool(slate, KEY)
    n = len(pool)
    assert pool.S.shape == (300, n) and 40 <= n <= 48 and "aaa qb0" in pool.names and len(set(pool.names)) == n                 # the captain row is no second player
    assert not any(m["position"] == "DST" for m in pool.meta)                                                    # no seat of the format takes a DST
    i = pool.index()["aaa rb2"]
    sp = ROOM.spec()
    assert pool.meta[i]["team"] == "AAA" and pool.mask[i] == sp.mask(["RB"]) and bin(int(pool.mask[i])).count("1") == 3 and abs(pool.ours[i] - 20.0) < 1.5
    assert (pool.public >= 0).all() and pool.public[pool.index()["aaa rb2"]] > pool.public[pool.index()["aaa rb4"]]   # the salary's line
    assert slate.draws["n"] == 1 and P.snapshot_path(KEY).exists()
    ROOM.load_pool(slate, KEY); P._MEM.clear(); again = ROOM.load_pool(slate, KEY)                               # memory, then the file: no new draw
    assert slate.draws["n"] == 1 and again.names == pool.names and np.allclose(again.S, pool.S)
    slate.query(NFLPlayer).filter(NFLPlayer.id == 3).one().fpts_mean = 25.0; slate.commit()                      # a projection moved: drawn again
    assert abs(ROOM.load_pool(slate, KEY).ours[ROOM.load_pool(slate, KEY).index()["aaa rb2"]] - 25.0) < 1.5 and slate.draws["n"] == 2
    info = ROOM.pool_info(KEY, pool)
    assert info["games"] == ["AAA-BBB", "CCC-DDD"] and info["worlds"] == 300 and info["projected_at"] is not None and info["list"] is None
    # the working tables move on to another slate: this one's pool is the file as it was left
    slate.query(NFLPlayer).delete(); slate.commit()
    kept = ROOM.load_pool(slate, KEY)
    assert len(kept) == n and slate.draws["n"] == 2 and len(ROOM.load_pool(slate, "no-such-slate")) == 0
    assert ROOM.slates() == [KEY]


def test_every_narrow_seat_can_be_filled_by_a_whole_lobby(slate):
    sp = ROOM.spec(lobby=4)
    pool = P.load_pool(slate, KEY, sp, {**P.DEFAULT, "worlds": 300, "pool_size": 12})
    by = {}
    for m in pool.meta:
        by[m["position"]] = by.get(m["position"], 0) + 1
    assert by["QB"] >= 6 and len(pool) == 42                              # 1.5 players a pick of the draft (28 picks), six quarterbacks at least: the best 12 alone would not fill it
    rosters, taken = D.simulate(sp, pool, [], 20, np.random.default_rng(0), model=D.PickModel(tau=0.3))
    assert (rosters >= 0).mean() > 0.95                                   # nearly every seat of every pod is filled from the small fixture


def test_a_draft_through_new_pick_undo_and_its_board(slate):
    rec = BOARD.new(slate, KEY, 2, C.with_lobby(ROOM, C.by_hand(4704, 5, PAYOUTS, name="NFL Battle Royale $5"), 4))
    assert rec["id"] == 1 and rec["slate"] == KEY and rec["contest"]["lobby"] == 4 and R.ids(ROOM.drafts_dir(KEY)) == [1]
    assert [r["name"] for r in C.saved(ROOM)] == ["NFL Battle Royale $5"] and ROOM.saved_path().parent == P.DRAFTS_DIR.parent
    st = BOARD.state(slate, KEY, rec)
    assert st["n_picks"] == 28 and st["on_clock"] == 1 and not st["mine"] and st["my_next"] == 1 and len(st["rows"]) >= 40
    assert [s["name"] for s in st["seats"]] == ["QB", "RB", "WR", "TE", "FLEX", "BENCH"] and len(st["my_seats"]) == 7
    assert all(r["p_on"] == 1.0 for r in st["rows"]) and any("questionable" in w and "aaa wr5" in w for w in st["warn"]) and any("no list on file" in w for w in st["warn"])
    assert st["rank_by"] == "list" and [t["pick"] for t in st["turns"]] == [2, 7] and [t["n"] for t in st["turns"]] == [1, 5]   # my turns as lines in the list
    assert st["rows"][1]["turn"] == st["turns"][0] and st["rows"][5]["turn"]["pick"] == 7 and sum(1 for r in st["rows"] if r.get("turn")) == 2
    assert st["sims"]["candidates"] == 10 and st["sims"]["rollouts"] == 8 and st["sims"]["own"] == {} and sum(r["ev"] is not None for r in st["rows"]) < len(st["rows"])
    more = BOARD.state(slate, KEY, BOARD.set_sims(KEY, 1, candidates=30, rollouts=4))                   # this draft's own: more players valued
    assert more["sims"]["own"] == {"candidates": 30, "rollouts": 4} and sum(r["ev"] is not None for r in more["rows"]) > sum(r["ev"] is not None for r in st["rows"])
    with pytest.raises(ValueError):
        BOARD.set_sims(KEY, 1, rollouts=100000)
    assert BOARD.sims_of(BOARD.set_sims(KEY, 1, reset=True))["own"] == {}
    off = BOARD.state(slate, KEY, BOARD.set_values(KEY, 1, False))                                      # values off: the room and my turns, no dollars
    assert st["valued"] and not off["valued"] and all(r["ev"] is None and r["gone_next"] is None and not r["best"] for r in off["rows"])
    assert [r["key"] for r in off["rows"]] == [r["key"] for r in st["rows"]] and off["turns"] == st["turns"] and off["my_next"] == st["my_next"]
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    import ivan.web as web
    from ivan.web import drafts
    env = Environment(loader=FileSystemLoader(Path(web.__file__).parent / "templates"), autoescape=True)
    html = env.get_template("_draft_board.html").render(root="/r", draft=dict(st=off, error=None, drafts=[1], open_id=1, w=drafts.words(BOARD)))
    assert "values off" in html and ">Values on</button>" in html and 'name="on" value="1"' in html
    BOARD.pick(slate, KEY, 1, off["rows"][0]["key"]); mine = BOARD.pick(slate, KEY, 1, off["rows"][1]["key"])                    # picks are recorded all the same; mine keeps no board
    assert len(mine["picks"]) == 2 and not mine.get("boards")
    BOARD.undo(KEY, 1); BOARD.undo(KEY, 1)
    import time as _t
    rec = BOARD.set_values(KEY, 1, False, ahead=1)                                                      # off, but valued from the pick before mine
    st1 = BOARD.state(slate, KEY, rec)
    assert st1["near"] and st1["valued"] and not st1["switch"] and st1["ahead"] == 1 and any(r["ev"] is not None for r in st1["rows"])
    soon = BOARD.state_soon(slate, KEY, rec)                                                            # the web's: at once without values, computed behind it
    assert soon["computing"] and not soon["valued"] and len(soon["rows"]) == len(st1["rows"])
    html = env.get_template("_draft_board.html").render(root="/r", draft=dict(st=soon, error=None, drafts=[1], open_id=1, w=drafts.words(BOARD)))
    assert "computing the values" in html and 'hx-get="/r/draft/1/board"' in html and 'name="ahead"' in html
    for _ in range(200):
        got = BOARD.state_soon(slate, KEY, rec)
        if not got.get("computing"):
            break
        _t.sleep(0.05)
    assert got["valued"] and not got.get("computing") and [r["ev"] for r in got["rows"]] == [r["ev"] for r in st1["rows"]]
    BOARD.pick(slate, KEY, 1, off["rows"][0]["key"])                                                    # my pick is next: the board is asked for, then kept with the pick
    rec = BOARD.record(KEY, 1)
    for _ in range(200):
        if not BOARD.state_soon(slate, KEY, rec).get("computing"):
            break
        _t.sleep(0.05)
    assert "1" in BOARD.pick(slate, KEY, 1, off["rows"][1]["key"])["boards"]
    BOARD.undo(KEY, 1); BOARD.undo(KEY, 1)
    far = BOARD.state_soon(slate, KEY, BOARD.set_values(KEY, 1, ahead=0))                               # 0: never
    assert not far["valued"] and not far.get("computing") and not far["near"]
    with pytest.raises(ValueError):
        BOARD.set_values(KEY, 1, ahead=40)
    assert BOARD.state(slate, KEY, BOARD.set_values(KEY, 1, True))["valued"]
    with pytest.raises(ValueError):
        BOARD.pick(slate, KEY, 1, "nobody at all")
    rec = BOARD.pick(slate, KEY, 1, "aaa rb2")
    rec = BOARD.pick(slate, KEY, 1, st["rows"][0]["key"] if st["rows"][0]["key"] != "aaa rb2" else st["rows"][1]["key"])
    assert [p["seat"] for p in rec["picks"]] == [1, 2] and "1" in rec["boards"] and rec["list_source"] == "public number"
    with pytest.raises(ValueError):
        BOARD.pick(slate, KEY, 1, "aaa rb2")                              # taken
    rec = BOARD.pick(slate, KEY, 1, "aaa dst12")                          # known to the slate, not in the pool: recorded, nobody's candidate
    st = BOARD.state(slate, KEY, rec)
    cand = [r for r in st["rows"] if r["ev"] is not None]
    assert all(0.0 <= r["win"] <= r["top"] <= 1.0 for r in cand) and all(r["with_mine"] is not None and r["with_mine"] > 0 for r in st["rows"])
    assert st["k"] == 3 and any("not in the pool" in w for w in st["warn"]) and st["my"]["n"] == 1
    assert len(BOARD.undo(KEY, 1)["picks"]) == 2
    while len(BOARD.record(KEY, 1)["picks"]) < 28:                        # the whole draft: every seat takes its best legal player
        r = BOARD.record(KEY, 1)
        sp = ROOM.spec_of(r["contest"])
        pool = BOARD.pool_of(slate, KEY, r, sp)
        picks = [pool.index()[p["player"]] for p in r["picks"]]
        ok = D.legal(sp, pool, picks, sp.seat_of_pick(len(picks)))
        BOARD.pick(slate, KEY, 1, pool.names[int(np.where(ok)[0][0])])
    st = BOARD.state(slate, KEY, BOARD.record(KEY, 1))
    assert st["over"] and st["my"]["full"] and st["my"]["n"] == 7 and all(t["fits"] for t in st["teams"])
    ex = BOARD.exposure(slate, KEY)
    assert ex["n_drafts"] == 1 and ex["valued"] == 1 and ex["fees"] == 5.0 and len(ex["players"]) == 7 and ex["ev"] > 0
    two = BOARD.new(slate, KEY, 1, C.with_lobby(ROOM, C.by_hand(4704, 5, PAYOUTS, name="NFL Battle Royale $5"), 4))
    st2 = BOARD.state(slate, KEY, two)                                    # a second draft beside the finished one: the book and the coverage
    assert st2["mine"] and st2["cover"]["n"] == 1 and st2["book"]["n"] == 1 and st2["rank_by"] == "list" and st2["value_by"] == "book" and any(r["held"] == 1 for r in st2["rows"])
    out = F.fit(ROOM, write=False, log=lambda m: None)                    # 30 picks of the others in one draft: too few to move tau
    assert out["fitted"] is False and out["picks"] == 21 and ROOM.tau_path().name == "draft_pick.json"


def test_the_list_the_games_and_the_news(slate):
    rec = BOARD.new(slate, KEY, 1, C.by_hand(900, 5, PAYOUTS))
    out = BOARD.set_list(KEY, "Ccc Rb2  RB  DET  1.5\nAaa Qb0 QB KC 2.5\nAaa Wr5 WR/FLEX SF Q 4\nBbb Te10 TE 3.0\n")
    assert out["n"] == 4 and ROOM.list_drop("WR/FLEX") and ROOM.list_drop("DST") and ROOM.list_drop("KC") and not ROOM.list_drop("Brown")
    pool = ROOM.load_pool(slate, KEY)
    idx = pool.index()
    assert pool.pos[idx["ccc rb2"]] == 1.5 and pool.pos[idx["aaa wr5"]] == 4.0 and pool.pos[idx["bbb te10"]] == 3.0 and (np.sort(pool.pos)[4:] >= 5.0).all()
    assert ROOM.pool_info(KEY, pool)["list"]["matched"] == 4
    csv = "Rank,Name,Position,Team,ADP\n1,Aaa Rb2,RB,DET,1.1\n2,Ccc Qb0,QB,KC,2.0\n"
    assert BOARD.set_list(KEY, csv, source="DkPreDraftRankings.csv")["columns"]["adp_name"] == "adp"
    assert [g["key"] for g in BOARD.games(slate, KEY)] == ["AAA-BBB", "CCC-DDD"]
    rec = BOARD.set_games(slate, KEY, rec["id"], ["CCC-DDD"])
    st = BOARD.state(slate, KEY, rec)
    assert rec["games"] == ["CCC-DDD"] and {r["team"] for r in st["rows"]} == {"CCC", "DDD"} and [g["on"] for g in st["games"]] == [False, True]
    with pytest.raises(ValueError):
        BOARD.set_games(slate, KEY, rec["id"], ["XXX-YYY"])
    rec = BOARD.set_news(slate, KEY, rec["id"], before=0.5, moves={"ccc qb0": "out"})
    st = BOARD.state(slate, KEY, rec)
    assert st["before_used"] == 0.5 and next(r for r in st["rows"] if r["key"] == "ccc qb0")["now"] is None
    assert BOARD.set_list(KEY, "")["cleared"] and ROOM.pool_info(KEY, ROOM.load_pool(slate, KEY))["list"] is None


def test_the_shared_template_renders_the_board_in_the_nfls_words(slate):
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    import ivan.web as web
    from ivan.web import drafts
    rec = BOARD.new(slate, KEY, 1, C.by_hand(4704, 5, PAYOUTS))
    st = BOARD.state(slate, KEY, rec)
    w = drafts.words(BOARD, pub="what his salary says")
    assert w["script"] == "scripts/nfl/draft.py" and not w["plays"]
    env = Environment(loader=FileSystemLoader(Path(web.__file__).parent / "templates"), autoescape=True)
    html = env.get_template("_draft_board.html").render(root="/nfl/2026-12-06/990077", draft=dict(st=st, error=None, drafts=[1], open_id=1, w=w))
    assert "MY PICK" in html and html.count('hx-post="/nfl/2026-12-06/990077/draft/1/pick"') == len(st["rows"]) + 1
    assert "scripts/nfl/draft.py undo" not in html and "scripts/nfl/draft.py games 1 KEYS" in html and "scripts/nba" not in html
    assert html.count('class="turnlab"') == len(st["turns"]) >= 1 and 'draft/1/sims' in html
    assert ">win</th>" in html and ">with mine</th>" in html and ">Values off</button>" in html and "draft/1/values" in html
    assert ">plays</th>" not in html and "what his salary says" in html and html.count('<span class="pn">') == 42
    sec = env.get_template("_draft.html").render(root="/r", draft=drafts.draft_ctx(BOARD, KEY, w=w)["draft"])
    assert "scripts/nfl/draft.py new --teams N" in sec and "Tonight" not in sec and "Load every game tonight" not in sec and "NFL Battle Royale $20" in sec
    assert "Find contests in the lobby" in sec


def test_on_a_consumer_the_board_has_the_laptops_contests_no_bankroll_and_asks_draftkings_nothing(slate, monkeypatch):
    """The server (a consumer: IVAN_FEED_SSH set) drafts on its own data: the laptop's saved contests under its own, a laptop
    contest forgotten there stays gone, no book column, and the section offers no lobby search."""
    import json
    from pathlib import Path
    from jinja2 import Environment, FileSystemLoader
    import ivan.web as web
    from ivan.core import feed
    from ivan.core.drafts.room import Room
    from ivan.web import drafts
    monkeypatch.setenv(feed.SSH_ENV, "sam@laptop")
    monkeypatch.setattr(ROOM, "bankroll", lambda: Room.bankroll(ROOM))   # the fixture's figure off: the Room's own answer
    assert ROOM.consumer() and ROOM.bankroll() is None
    lap = C.by_hand(4704, 20, PAYOUTS, name="Laptop $20")
    ROOM.published_path().parent.mkdir(parents=True, exist_ok=True)
    R.write_json(ROOM.published_path(), {C.shape_key(ROOM, lap): dict(C.to_dict(lap), saved_at="2026-12-06T09:00:00")})
    rec = BOARD.new(slate, KEY, 2, C.from_saved(ROOM, "Laptop"))      # started in the laptop's contest
    assert rec["contest"]["entries"] == 4704
    mine = C.by_hand(100, 5, "1:300", name="His own")
    C.save(ROOM, mine)
    rows = {r["name"]: r for r in C.saved(ROOM)}
    assert set(rows) == {"Laptop $20", "His own"} and not rows["His own"].get("laptop")
    assert C.shape_key(ROOM, mine) in json.loads(ROOM.saved_path().read_text())
    assert C.forget(ROOM, C.shape_key(ROOM, lap)) and [r["name"] for r in C.saved(ROOM)] == ["His own"]
    assert json.loads(ROOM.published_path().read_text())              # the laptop's file is not written here
    st = BOARD.state(slate, KEY, rec)
    assert st["book"] is None
    env = Environment(loader=FileSystemLoader(Path(web.__file__).parent / "templates"), autoescape=True)
    sec = env.get_template("_draft.html").render(root="/r", draft=drafts.draft_ctx(BOARD, KEY, w=drafts.words(BOARD))["draft"])
    assert "Find contests in the lobby" not in sec and "draft/contests" not in sec and "His own" in sec and "this desk fetches nothing" in sec
