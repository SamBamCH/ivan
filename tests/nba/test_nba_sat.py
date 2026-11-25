"""Who sat a game (ivan.sports.nba.data_fetch.sat): the feed's payload parsed into out / available and not used, stored, read back,
and listed under a played game's rows on the desk."""
from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ivan.sports.nba.data_fetch import sat as S
from ivan.sports.nba.models import NBABase, NBAStat


def player(first, family, played="0", status="ACTIVE", reason=None, note=None):
    p = {"firstName": first, "familyName": family, "name": f"{first[0]}. {family}", "played": played, "status": status, "statistics": {"minutes": ""}}
    if reason:
        p["notPlayingReason"] = reason
    if note:
        p["notPlayingDescription"] = note
    return p


GAME = {"gameStatus": 3,
        "homeTeam": {"teamTricode": "AAA", "players": [
            player("Al", "Played", played="1"),
            player("Ben", "Bench"),                                                              # active, no reason: available, not used
            player("Cal", "Coach", reason="DNP_COACH"),
            player("Dan", "Dressed Jr.", reason="DND_INJURY", note="Right Knee; Soreness"),       # on the active list, held out
            player("Ed", "Hurt", status="INACTIVE", reason="INACTIVE_INJURY", note="Left Ankle; Sprain"),
            player("Fy", "Twoway", status="INACTIVE", reason="INACTIVE_GLEAGUE_TWOWAY"),
            player("Gil", "Bare", status="INACTIVE")]},
        "awayTeam": {"teamTricode": "BBB", "players": [player("Hal", "Away", status="INACTIVE", reason="INACTIVE_COACH")]}}


def test_parse_splits_out_from_available_and_not_used():
    rows = {r["player_name"]: r for r in S.parse_sat(GAME)}
    assert "al played" not in rows and len(rows) == 7
    assert rows["ben bench"]["kind"] == "dnp" and rows["cal coach"]["kind"] == "dnp"
    assert all(rows[n]["kind"] == "out" for n in ("dan dressed", "ed hurt", "fy twoway", "gil bare", "hal away"))    # the suffix dropped: the NBA key
    assert rows["dan dressed"]["display"] == "Dan Dressed Jr." and rows["hal away"]["team"] == "BBB"
    assert S.reason_text(rows["ed hurt"]["reason"], rows["ed hurt"]["note"]) == "left ankle sprain"
    assert S.reason_text("INACTIVE_GLEAGUE_TWOWAY") == "two-way, not active" and S.reason_text("DNP_COACH") == "coach's decision"
    assert S.reason_text("SOMETHING_NEW") == "something new" and S.reason_text(None) == ""


def test_a_game_in_progress_says_nothing():
    assert S.parse_sat(dict(GAME, gameStatus=2)) == []


def test_store_read_and_what_is_left(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 't.sqlite'}", future=True)
    NBABase.metadata.create_all(engine)
    s = sessionmaker(bind=engine)()
    for gid, d in (("g1", date(2026, 11, 1)), ("g2", date(2026, 11, 3))):
        s.add(NBAStat(game_id=gid, game_date=d, player_name="al played", team_abbreviation="AAA", minutes=30))
    s.commit()
    assert S.games_without_sat(s) == ["g2", "g1"] and S.games_without_sat(s, since=date(2026, 11, 2)) == ["g2"]
    monkeypatch.setattr(S, "load_raw", lambda gid: GAME)
    assert S.process_game(s, "g1", log=lambda m: None) == 7
    assert S.process_game(s, "g1", log=lambda m: None) == 7                    # again: replaced, not doubled
    assert S.games_without_sat(s) == ["g2"]
    home = S.game_sat(s, "g1", "AAA")
    assert [r["player_name"] for r in home] == ["ben bench", "cal coach", "dan dressed", "ed hurt", "fy twoway", "gil bare"]
    assert home[3]["why"] == "left ankle sprain" and home[0]["why"] == "" and len(S.game_sat(s, "g1")) == 7
    monkeypatch.setattr(S, "load_raw", lambda gid: None)
    monkeypatch.setattr(S.live, "boxscore", lambda gid: dict(GAME, gameStatus=2))
    assert S.process_game(s, "g2", log=lambda m: None) == 0 and S.games_without_sat(s) == ["g2"]     # not final: asked again next time


def test_no_table_reads_as_no_rows(tmp_path):
    s = sessionmaker(bind=create_engine(f"sqlite:///{tmp_path / 'e.sqlite'}", future=True))()
    assert S.game_sat(s, "g1", "AAA") == []


def test_the_desk_lists_them_under_the_players_available_first():
    from ivan.sports.nba.desk.rotation import RotationMixin as D
    on = [True] * 10 + [False] * 38
    rows = [dict(key="two", minutes=0, cells=[False] * 48, spots=[-1] * 48, sat="out", sat_minor=True, hist=None, salary=None),
            dict(key="hurt", minutes=0, cells=[False] * 48, spots=[-1] * 48, sat="out", sat_minor=False, hist=30.0, salary=9000),
            dict(key="dnp", minutes=0, cells=[False] * 48, spots=[-1] * 48, sat="dnp", sat_minor=False, hist=4.0, salary=3000),
            dict(key="bench", minutes=10, cells=on, spots=[1] * 48, starter=False),
            dict(key="start", minutes=10, cells=on, spots=[0] * 48, starter=True)]
    out = D.mark_starter_rule(D.order_rows(rows, ["start"]))
    assert [r["key"] for r in out] == ["start", "bench", "dnp", "hurt", "two"]
    assert [r["sat_first"] for r in out] == [False, False, True, False, False] and out[0]["sep"]
