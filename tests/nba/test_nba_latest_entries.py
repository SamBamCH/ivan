"""Our entries as they stand now (ivan.sports.nba.desk.entries): per entry the newest lineup the chooser, the entries file or a late swap gave it."""
import json
from datetime import datetime

import pandas as pd

from ivan.sports.nba.desk import entries as E

A, B, C = list(range(1, 9)), list(range(11, 19)), list(range(21, 29))


def _choose(out, stamp, rows):
    (out / f"chosen_entries.classic.{stamp}.csv").write_text("x\n")
    pd.DataFrame([dict(entry_id=eid, contest_name=f"c{cid}", contest_id=cid, player_id=p, projection=30.0 + k)
                  for eid, cid, ids in rows for k, p in enumerate(ids)]).to_csv(out / f"chosen_entries.lineups.{stamp}.csv", index=False)


def _swap(out, stamp, cid, rows):
    rep = dict(contests=[dict(contest_id=cid, name=f"c{cid}", entries=[dict(entry_id=eid, improved=imp, best=dict(ids=best), original=dict(ids=A)) for eid, imp, best in rows])])
    (out / f"lateswap.{stamp}.json").write_text(json.dumps(rep))


def _file(monkeypatch, when, rows):
    monkeypatch.setattr(E, "_from_file", lambda session, path, mine: dict(source="file", when=when, entries={
        eid: dict(contest_id=cid, contest=f"c{cid}", ids=ids, then={}) for eid, cid, ids in rows if mine is None or cid in mine}) if rows else None)


def test_nothing_written(tmp_path, monkeypatch):
    _file(monkeypatch, None, [])
    assert E.latest_entries(None, None, out_dir=tmp_path, entries_csv=tmp_path / "entries.csv") is None


def test_the_chooser_beats_an_older_entries_file(tmp_path, monkeypatch):
    _file(monkeypatch, datetime(2026, 12, 2, 15, 0), [("100", 7, B), ("101", 7, B)])       # reservations as downloaded before the choose
    _choose(tmp_path, "20261202-170000", [(100, 7, A), (101, 7, C)])
    le = E.latest_entries(None, {7}, out_dir=tmp_path, entries_csv=tmp_path / "entries.csv")
    assert le["entries"]["100"]["ids"] == A and le["entries"]["101"]["ids"] == C
    assert le["sources"] == {"choose": 2} and le["entries"]["100"]["then"][1] == 30.0
    assert le["contests"] == [(7, "c7", 2)] and le["when"] == datetime(2026, 12, 2, 17, 0)


def test_a_swap_changes_only_the_entries_it_improved_and_a_newer_file_wins_again(tmp_path, monkeypatch):
    _choose(tmp_path, "20261202-170000", [(100, 7, A), (101, 7, A), (200, 8, A)])
    _file(monkeypatch, datetime(2026, 12, 2, 18, 5), [("100", 7, A), ("101", 7, A), ("200", 8, A)])
    _swap(tmp_path, "20261202-183000", 7, [("100", True, B), ("101", False, C)])            # contest 8 was not swapped
    le = E.latest_entries(None, {7, 8}, out_dir=tmp_path, entries_csv=tmp_path / "entries.csv")
    assert le["entries"]["100"]["ids"] == B and le["entries"]["100"]["source"] == "swap"
    assert le["entries"]["101"]["ids"] == A and le["entries"]["101"]["source"] == "file"
    assert le["entries"]["200"]["source"] == "file" and le["sources"] == {"file": 2, "swap": 1}
    assert "2 entries file" in le["label"] and "1 late swap" in le["label"]
    _file(monkeypatch, datetime(2026, 12, 2, 19, 5), [("100", 7, C), ("101", 7, A), ("200", 8, A)])   # downloaded again after the upload
    le = E.latest_entries(None, {7, 8}, out_dir=tmp_path, entries_csv=tmp_path / "entries.csv")
    assert le["entries"]["100"]["ids"] == C and le["sources"] == {"file": 3}


def test_another_slates_contests_are_dropped(tmp_path, monkeypatch):
    _file(monkeypatch, None, [])
    _choose(tmp_path, "20261202-170000", [(100, 7, A), (300, 9, B)])
    le = E.latest_entries(None, {7}, out_dir=tmp_path, entries_csv=tmp_path / "entries.csv")
    assert list(le["entries"]) == ["100"]
