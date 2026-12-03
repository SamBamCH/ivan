"""Stop a build and keep what is done (ivan.sports.nba.slate.stop): the request file, and the late swap ending between contests."""
from types import SimpleNamespace

import pytest

from ivan.sports.nba import slates as S
from ivan.sports.nba.slate import stop as STOP


@pytest.fixture
def slate(tmp_path, monkeypatch):
    monkeypatch.setattr(STOP.S, "paths", lambda dg=None: SimpleNamespace(root=tmp_path / str(dg or 1)))
    return tmp_path


def test_request_is_a_file_per_step_and_slate(slate):
    assert not STOP.requested("lateswap")
    p = STOP.request("lateswap")
    assert p.exists() and STOP.requested("lateswap") and not STOP.requested("generate") and not STOP.requested("lateswap", 2)
    STOP.clear("lateswap"); STOP.clear("lateswap")
    assert not STOP.requested("lateswap")
    with pytest.raises(ValueError):
        STOP.request("sim")


def test_watcher_looks_rarely_and_stays_stopped(slate):
    w = STOP.watcher("generate", every=3600)
    assert w() is False
    STOP.request("generate")
    assert w() is False                                   # looked a moment ago: not again for an hour
    w2 = STOP.watcher("generate", every=0)
    assert w2() is True
    STOP.clear("generate")
    assert w2() is True                                   # once stopped, stopped


def test_late_swap_stops_between_contests_and_lists_what_is_left(monkeypatch):
    from ivan.sports.nba.lateswap import swap as LS
    entries = {11: ["a", "b"], 12: ["c"], 13: ["d", "e", "f"]}
    monkeypatch.setattr(LS, "slate_players", lambda session: {})
    monkeypatch.setattr(LS, "name_map", lambda session: {})
    monkeypatch.setattr(LS, "our_entries", lambda session, f: entries)
    monkeypatch.setattr(LS, "lock_status", lambda session, now: dict(games_started=1, games_total=3, next_tip=None))
    monkeypatch.setattr(LS.S, "current_or_none", lambda: None)
    done = []
    monkeypatch.setattr(LS, "lateswap_contest", lambda session, cid, group, *a, **k: done.append(cid) or dict(contest_id=cid, entries=[]))
    logs = []
    rep = LS.lateswap_entries(None, "x.csv", shared_field=False, log=logs.append, should_stop=lambda: len(done) >= 1)
    assert done == [11] and [c["contest_id"] for c in rep["contests"]] == [11]
    assert rep["stopped"]["left"] == [dict(contest_id=12, entries=1), dict(contest_id=13, entries=3)]
    assert any("STOPPED on request after 1 of 3" in m for m in logs)
    done.clear()
    rep = LS.lateswap_entries(None, "x.csv", shared_field=False, log=lambda m: None, should_stop=lambda: False)
    assert done == [11, 12, 13] and "stopped" not in rep
