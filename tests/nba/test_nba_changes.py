"""changes.diff: what a refresh moved, per team."""
from datetime import datetime
from types import SimpleNamespace

from ivan.sports.nba.slate import changes as CH


def _snap(players, starters, confirmed=None, dg=1):
    return dict(at=datetime.now(), draft_group=dg, starters=starters, confirmed=confirmed or {},
                players={n: dict(raw=n.title(), team=t, status=st, fpts=f) for n, (t, st, f) in players.items()})


def test_diff():
    b = _snap({"a one": ("AAA", "Q", 30.0), "b two": ("AAA", "", 20.0), "c three": ("BBB", "", 10.0)}, {"AAA": {"a one", "b two"}})
    a = _snap({"a one": ("AAA", "OUT", 0.0), "b two": ("AAA", "", 26.5), "d four": ("BBB", "", 5.0)}, {"AAA": {"b two", "e five"}}, {"AAA": True})
    news = [SimpleNamespace(player_name="b two", player_raw="B Two", headline="Will start Thursday")]
    d = CH.diff(b, a, news)
    texts = [x["text"] for x in d["AAA"]]
    assert "A One: Q → OUT" in texts and "B Two: projection 20.0 → 26.5" in texts
    assert "a one out of the starting five" in " ".join(texts).lower() and "lineup confirmed" in texts
    assert "B Two: Will start Thursday" in texts
    assert {x["text"] for x in d["BBB"]} == {"D Four added to the pool", "C Three left the pool"}


def test_another_slate_is_not_a_change():
    assert CH.diff(_snap({}, {}, dg=1), _snap({"x": ("AAA", "", 1.0)}, {}, dg=2)) == {}


def test_status_moves_against_the_last_game_and_the_last_refresh(tmp_path):
    """Whose minutes are open tonight: out after playing the last game, back after being out for it, newly questionable, moved at the refresh."""
    from datetime import date

    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from ivan.sports.nba.models import NBABase, NBASat
    engine = create_engine(f"sqlite:///{tmp_path / 't.sqlite'}", future=True)
    NBABase.metadata.create_all(engine)
    s = sessionmaker(bind=engine)()
    for name, kind, reason in (("hurt then", "out", "INACTIVE_INJURY"), ("two way", "out", "INACTIVE_GLEAGUE_TWOWAY"), ("street clothes", "out", "INACTIVE_COACH"), ("not used", "dnp", None)):
        s.add(NBASat(game_id="g2", game_date=date(2026, 11, 3), team="AAA", player_name=name, kind=kind, reason=reason, note="Left Ankle; Sprain" if kind == "out" else None))
    s.commit()
    box = pd.DataFrame([dict(player_name=n, team="AAA", game_id=g, game_date=d, minutes=m) for g, d, mins in
                        (("g1", date(2026, 11, 1), {"star": 36.0, "hurt then": 30.0, "steady": 20.0}), ("g2", date(2026, 11, 3), {"star": 34.0, "steady": 22.0, "wobbly": 18.0, "not used": 0.0}))
                        for n, m in mins.items()])
    P = lambda n, st="": SimpleNamespace(name=n, status=st, team="AAA")   # noqa: E731
    players = [P("star", "OUT"), P("hurt then"), P("steady"), P("wobbly", "Q"), P("two way"), P("street clothes"), P("not used"), P("late call", "GTD")]
    mv = CH.status_moves(s, box, players, "AAA", refresh=[dict(kind="status", player="steady", text="Steady: Q → active"), dict(kind="status", player="star", text="Star: Q → OUT"),
                                                          dict(kind="projection", player="wobbly", text="x")], refreshed_at=datetime(2026, 11, 5, 18, 30))
    assert {k: v["kind"] for k, v in mv["by"].items()} == {"star": "newout", "hurt then": "back", "wobbly": "newq", "steady": "moved"}
    assert [x["key"] for x in mv["list"]] == ["star", "hurt then", "wobbly", "steady"] and mv["freed"] == 34.0 and mv["game_date"] == "2026-11-03"
    assert mv["by"]["star"]["fresh"] and "18:30" in mv["by"]["star"]["tip"] and "34 minutes" in mv["by"]["star"]["tip"] and not mv["by"]["wobbly"]["fresh"]
    assert "left ankle sprain" in mv["by"]["hurt then"]["tip"]
    assert CH.status_moves(s, box.iloc[:0], players, "AAA")["list"] == []                                # no game on file: nothing to compare with
