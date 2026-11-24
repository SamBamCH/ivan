"""The minutes by the state of a man's night (ivan.sports.nba.projection.minutes_states): his history by state, the fit, tonight's targets."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ivan.sports.nba.projection import minutes_states as MS


def _box():
    """'al' started six games at 30 then came off the bench four times at 18; 'bo' has two bench games and a night he did not play."""
    d0 = date(2026, 11, 1); rows = []
    for i in range(6):
        rows.append(("Al", d0 + timedelta(days=i), 30.0, 1.0, True))
    for i in range(6, 10):
        rows.append(("Al", d0 + timedelta(days=i), 18.0, 0.0, True))
    rows += [("Bo", d0, 12.0, 0.0, True), ("Bo", d0 + timedelta(days=1), 0.0, 0.0, False), ("Bo", d0 + timedelta(days=2), 16.0, 0.0, True)]
    return pd.DataFrame(rows, columns=["player_name", "game_date", "minutes", "starter", "played"])


def test_history_is_by_state_and_cut_at_the_day():
    h = MS.StateHistory(_box())
    al = h.at("al", date(2026, 11, 20))
    assert al["start"] == pytest.approx(30.0) and al["n_start"] == 6 and al["bench"] == pytest.approx(18.0) and al["n_bench"] == 4
    early = h.at("al", date(2026, 11, 4))                       # only the first three games are before the day
    assert early["n_start"] == 3 and early["bench"] is None and early["n_bench"] == 0
    bo = h.at("bo", date(2026, 11, 20))
    assert bo["n_bench"] == 2 and 12.0 < bo["bench"] < 16.0 and bo["bench"] > 14.0      # the night he sat is not a bench game; the later game weighs more
    assert h.at("nobody", date(2026, 11, 20)) == dict(start=None, n_start=0, bench=None, n_bench=0)


def _rows(n=600, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        state = "start" if i % 2 else "bench"
        pin = rng.uniform(22, 36) if state == "start" else rng.uniform(4, 28)
        own = pin + rng.normal(0, 3)
        true = (2.0 + 0.4 * pin + 0.5 * own) if state == "start" else (3.0 + 0.45 * pin + 0.35 * own)
        dnp = state == "bench" and rng.random() < 1.0 / (1.0 + np.exp(-(1.5 - 0.2 * pin)))
        out.append(dict(slate=i % 6, day=date(2026, 11, 1), pin=pin, state=state, minutes=0.0 if dnp else max(1.0, true + rng.normal(0, 1.0)),
                        own=np.nan if i % 10 == 0 else own, n_own=0 if i % 10 == 0 else 8))
    return pd.DataFrame(out)


def test_fit_recovers_the_centres_and_the_dnp_chance_falls_with_the_pin():
    t = MS.fit(_rows())
    a, b, c = t["centre"]["start"]["own"]
    assert b == pytest.approx(0.4, abs=0.06) and c == pytest.approx(0.5, abs=0.06)
    a, b, c = t["centre"]["bench"]["own"]
    assert b == pytest.approx(0.45, abs=0.06) and c == pytest.approx(0.35, abs=0.06)
    assert MS.dnp_chance(t, 6) > MS.dnp_chance(t, 14) > MS.dnp_chance(t, 24) and MS.dnp_chance(t, 6) == pytest.approx(1.0 / (1.0 + np.exp(-0.3)), abs=0.12)
    # a man without games in the state gets the pin-only line; with them, his own minutes pull the centre
    assert MS.centre(t, "bench", 24.0, None, 0) == pytest.approx(t["centre"]["bench"]["pin"][0] + t["centre"]["bench"]["pin"][1] * 24.0)
    assert MS.centre(t, "bench", 24.0, 16.0, 8) < MS.centre(t, "bench", 24.0, 24.0, 8)
    assert MS.centre(t, "bench", 24.0, 16.0, 2) == MS.centre(t, "bench", 24.0, None, 0)        # under MIN_GAMES: not used
    assert MS.centre(t, "start", 400.0, None, 0) == MS.CENTRE_HI


def test_fit_refuses_a_thin_sample():
    with pytest.raises(ValueError):
        MS.fit(_rows(40))


def test_planned_starters_are_the_mapped_five_then_the_most_minutes():
    st = MS.planned_starters([30, 28, 26, 24, 22, 20, 18], [True, True, True, True, False, False, True])
    assert list(st) == [True, True, True, True, False, False, True]
    st = MS.planned_starters([30, 28, 26, 24, 22, 20], [False] * 6)
    assert list(st) == [True, True, True, True, True, False]


def test_targets_for_a_team():
    t = MS.fit(_rows())
    tg = MS.Targets(t, MS.StateHistory(_box()), date(2026, 11, 20))
    out = tg.of(["al", "bo", "cy"], [24.0, 14.0, 0.0], [False, False, False])
    assert out["centre"][2] == 0.0 and out["dnp"][2] == 0.0 and out["as_starter"][2] == 0.0          # no pin: left to the draw
    assert out["centre"][0] == pytest.approx(MS.centre(t, "bench", 24.0, 18.0, 4)) and out["as_starter"][0] == pytest.approx(MS.centre(t, "start", 24.0, 30.0, 6))
    assert out["as_starter"][0] > out["centre"][0] and 0.0 < out["dnp"][0] < out["dnp"][1]
    started = tg.of(["al"], [24.0], [True])
    assert started["dnp"][0] == 0.0 and started["centre"][0] == started["as_starter"][0]


def test_table_round_trips_and_a_missing_one_is_none(tmp_path):
    t = MS.fit(_rows())
    p = MS.save_table(t, tmp_path / "s.json")
    assert MS.load_table(p)["centre"] == t["centre"] and MS.load_table(tmp_path / "none.json") is None
