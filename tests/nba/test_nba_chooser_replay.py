"""The chooser replay's two rules: the top-n pick and a book put into a real field (ivan.sports.nba.backtest.choosers)."""
import numpy as np

from ivan.sports.nba.backtest import choosers as CH
from ivan.sports.nba.backtest import tails as TA


def _pool():
    # six lineups of eight players; lineup 1 is lineup 0 with its players in another order
    base = np.arange(1, 9)
    return np.array([base, base[::-1], base + 1, base + 2, base + 10, base + 20])


def test_top_by_takes_the_highest_once_per_composition():
    pool = _pool()
    vals = np.array([10.0, 10.0, 9.0, 8.0, 7.0, 6.0])
    assert CH.top_by(vals, pool, 3) == [0, 2, 3]            # 1 is the same eight players as 0
    assert CH.top_by(vals, pool, 0) == []
    assert len(CH.top_by(vals, pool, 99)) == 5              # five distinct compositions in all


def test_top_by_cap_passes_a_lineup_that_puts_a_player_over():
    pool = _pool()
    vals = np.array([10.0, 10.0, 9.0, 8.0, 7.0, 6.0])
    # two lineups, no player in more than max(1, ceil(0.5 x 2)) = 1: lineups 2 and 3 share players with 0, 4 does not
    assert CH.top_by(vals, pool, 2, cap=0.5) == [0, 4]


def test_score_book_ranks_and_pays_the_whole_field_again():
    pay = np.array([10.0, 6.0, 4.0, 0.0, 0.0, 0.0])
    field = np.array([300.0, 280.0, 250.0, 200.0])
    s = CH.score_book(field, np.array([290.0, 100.0]), pay, fee=1.0)
    assert s["n"] == 2 and s["fees"] == 2.0
    assert s["won"] == 6.0 and s["net"] == 4.0 and s["cashed"] == 1 and s["best_rank"] == 2


def test_score_book_a_copy_of_a_field_lineup_splits_the_places():
    pay = np.array([10.0, 6.0, 4.0, 0.0, 0.0])
    field = np.array([300.0, 280.0, 250.0, 200.0])
    s = CH.score_book(field, np.array([300.0]), pay, fee=1.0)          # tied for first with a field entry: (10 + 6) / 2
    assert s["won"] == 8.0 and s["best_rank"] == 1
    two = CH.score_book(field, np.array([280.0, 280.0]), pay, fee=1.0)  # our two copies and the field's: places 2-4 shared three ways
    assert abs(two["won"] - 2 * (6.0 + 4.0 + 0.0) / 3) < 1e-9


def test_score_book_empty():
    assert CH.score_book(np.array([1.0]), np.zeros(0), np.array([1.0]), 1.0)["net"] == 0.0


def test_band_of():
    assert TA.band_of(0.0) == "fringe (0)"
    assert TA.band_of(12.0) == "deep (<=12)"
    assert TA.band_of(18.0) == "bench (12-22)"
    assert TA.band_of(30.0) == "mid (22-30)"
    assert TA.band_of(36.0) == "star (30+)"
