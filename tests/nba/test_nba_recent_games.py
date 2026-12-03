"""A player's recent games (Desk.recent_games): his team's last games whether he played them or not, each sat game out or DNP."""
from datetime import date

import pandas as pd

from ivan.sports.nba.desk import Desk


def _box(rows):
    df = pd.DataFrame([dict(game_id=g, game_date=date.fromisoformat(d), player_name=n, team=t, minutes=float(m), dk_fpts=float(m), starter=0) for g, d, n, t, m in rows])
    df["played"] = df.minutes > 0
    return df


def test_the_teams_games_he_missed_are_listed_out_or_dnp():
    box = _box([("g1", "2026-11-01", "star", "AAA", 34), ("g1", "2026-11-01", "mate", "AAA", 20),
                ("g2", "2026-11-03", "mate", "AAA", 22),                                              # star: in no box score, the feed lists him out
                ("g3", "2026-11-05", "mate", "AAA", 25), ("g3", "2026-11-05", "star", "AAA", 0),      # star: on the active list, not used
                ("g4", "2026-11-07", "mate", "AAA", 21),                                              # star: in no box score, the feed never fetched
                ("g5", "2026-11-09", "star", "AAA", 30), ("g5", "2026-11-09", "mate", "AAA", 18)])
    sat = {("g2", "star"): dict(kind="out", why="left ankle sprain", team="AAA", date="2026-11-03"),
           ("g3", "star"): dict(kind="dnp", why="coach's decision", team="AAA", date="2026-11-05")}
    got = Desk.recent_games(box, n=10, sat=sat)["star"]
    assert [g["game_id"] for g in got] == ["g5", "g4", "g3", "g2", "g1"]
    assert [g["kind"] for g in got] == ["played", "out", "dnp", "out", "played"]
    assert got[3]["why"] == "left ankle sprain" and got[1]["why"] == "in no box score of this game" and got[2]["why"] == "coach's decision"
    assert not got[1]["played"] and got[1]["minutes"] == 0.0 and got[1]["team"] == "AAA"
    assert [g["kind"] for g in Desk.recent_games(box, n=10)["mate"]] == ["played"] * 5


def test_a_man_traded_in_does_not_show_the_teams_games_before_him():
    box = _box([("a1", "2026-11-01", "mate", "AAA", 20), ("b1", "2026-11-01", "mover", "BBB", 30),
                ("a2", "2026-11-03", "mate", "AAA", 20),
                ("a3", "2026-11-05", "mate", "AAA", 20), ("a3", "2026-11-05", "mover", "AAA", 28),
                ("a4", "2026-11-07", "mate", "AAA", 20)])
    got = Desk.recent_games(box, n=10)["mover"]
    assert [(g["game_id"], g["kind"]) for g in got] == [("a4", "out"), ("a3", "played"), ("b1", "played")]


def test_the_last_n_only():
    box = _box([(f"g{i}", f"2026-11-{i:02d}", "mate", "AAA", 20) for i in range(1, 9)] + [("g1", "2026-11-01", "star", "AAA", 30)])
    got = Desk.recent_games(box, n=3)["star"]
    assert [g["game_id"] for g in got] == ["g8", "g7", "g6"] and all(g["kind"] == "out" for g in got)
