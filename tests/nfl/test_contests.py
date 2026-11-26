"""Contests the lobby no longer lists, added by id from the contest detail (ivan.sports.nfl.contests)."""
from datetime import datetime

import requests
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ivan.sports.nfl import contests as C
from ivan.sports.nfl.models import ContestPayout, HistoricalContest, NFLBase


def detail(dg=123, start="2026-11-26T01:15:00.0000000Z"):
    return {"contestDetail": {"draftGroupId": dg, "name": "NFL Showdown $60K mini-MAX", "contestStartTime": start, "entryFee": 3.0,
                              "maximumEntries": 23781, "maximumEntriesPerUser": 150, "gameType": "Showdown Captain Mode",
                              "payoutSummary": [{"minPosition": 1, "maxPosition": 1, "payoutDescriptions": [{"value": 5000.0, "payoutDescription": "$5,000.00"}]},
                                                {"minPosition": 2, "maxPosition": 5, "payoutDescriptions": [{"value": 500.0, "payoutDescription": "$500.00"}]},
                                                {"minPosition": 6, "maxPosition": 9, "payoutDescriptions": []}]}}


def db(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.sqlite'}", future=True)
    NFLBase.metadata.create_all(engine, tables=[HistoricalContest.__table__, ContestPayout.__table__])
    return sessionmaker(bind=engine)()


def test_row_and_payouts_from_the_detail():
    row = C.contest_from_detail(7, detail())
    assert (row.contest_id, row.draft_group_id, row.entry_fee, row.total_entries, row.multi_entry) == (7, 123, 3.0, 23781, 150)
    assert row.date == datetime(2026, 11, 26, 1, 15) and row.contest_type == "Showdown Captain Mode"
    assert C.contest_from_detail(7, detail(start="/Date(1795655700000)/")).date == datetime.utcfromtimestamp(1795655700)
    assert C.contest_from_detail(7, {"contestDetail": {}}) is None and C.contest_from_detail(7, None) is None
    tiers = C.payout_rows(7, detail())
    assert [(t.min_position, t.max_position, t.payout_amount) for t in tiers] == [(1, 1, 5000.0), (2, 5, 500.0)]


def test_add_fills_what_is_missing_and_asks_for_nothing_else(tmp_path):
    s = db(tmp_path)
    s.add(HistoricalContest(contest_id=1, draft_group_id=123, name="has both", entry_fee=1, total_entries=10, multi_entry=1))
    s.add(ContestPayout(contest_id=1, min_position=1, max_position=1, payout_amount=5.0))
    s.add(HistoricalContest(contest_id=2, draft_group_id=123, name="row only", entry_fee=1, total_entries=10, multi_entry=1))
    s.commit()
    asked = []

    def fetch(cid):
        asked.append(cid)
        if cid == 4:
            raise requests.ConnectionError("down")
        return {"contestDetail": {}} if cid == 5 else detail()

    r = C.add_contests(s, [3, 1, 2, 4, 5, 3], log=lambda m: None, fetch=fetch)
    assert asked == [2, 3, 4, 5]
    assert r["had"] == [1] and r["added"] == [3] and r["payouts"] == [2, 3] and set(r["failed"]) == {4, 5}
    assert s.get(HistoricalContest, 3).total_entries == 23781 and s.get(HistoricalContest, 2).name == "row only"
    assert s.get(HistoricalContest, 3).contest_type == "Showdown Captain Mode"                 # the detail's own
    untyped = detail(dg=555); untyped["contestDetail"].pop("gameType")
    C.add_contests(s, [6], log=lambda m: None, fetch=lambda cid: untyped)
    assert s.get(HistoricalContest, 6).contest_type == "Showdown Captain Mode"                 # no sibling in the draft group: off the name
    s.add(HistoricalContest(contest_id=8, draft_group_id=777, name="x", entry_fee=1, total_entries=10, multi_entry=1, contest_type="Classic")); s.commit()
    untyped = detail(dg=777); untyped["contestDetail"].pop("gameType")
    C.add_contests(s, [9], log=lambda m: None, fetch=lambda cid: untyped)
    assert s.get(HistoricalContest, 9).contest_type == "Classic"                               # the draft group's other contest says
    assert s.query(ContestPayout).filter_by(contest_id=3).count() == 2 and s.query(ContestPayout).filter_by(contest_id=2).count() == 2
    assert C.add_contests(s, [1, 2, 3], log=lambda m: None, fetch=fetch)["had"] == [1, 2, 3] and asked == [2, 3, 4, 5]     # again: nothing asked


def test_contest_ids_of_an_entries_file(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("Entry ID,Contest Name,Contest ID,Entry Fee,CPT,FLEX,FLEX,FLEX,FLEX,FLEX\n"
                 "1,A,900,$3,,,,,,\n2,A,900,$3,,,,,,\n3,B,800,$5,,,,,,\n,,,,,,,,,\nInstructions,,,,,,,,,\n")
    assert C.entry_contest_ids(p) == [900, 800]
