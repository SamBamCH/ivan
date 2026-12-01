"""The public (Stokastic-like) projection replica: priced from the props, unpriced from history and salary."""

from ivan.sports.nba.field import public_projection as PP


def test_prop_sum_needs_the_core_markets_and_scales():
    assert PP.prop_sum({"points": 20.0, "rebounds": 5.0}, 2.0) is None
    s = PP.prop_sum({"points": 20.0, "rebounds": 8.0, "assists": 4.0, "fg3m": 2.0}, 2.0)
    assert s == 20 + 10 + 6 + 1 - 1.0
    assert abs((PP.PRICED_SCALE * s + PP.PRICED_SHIFT) - 35.0) < 1.0      # 36 raw -> ~35.5: the replica shrinks the top a little


def test_unpriced_rookie_falls_back_on_salary():
    h = PP.history_features(None, {})
    x = dict(h, salary_k=6.0)
    v = max(0.0, PP.UNPRICED_INTERCEPT + sum(PP.UNPRICED[k] * x[k] for k in PP.UNPRICED))
    assert 5.0 < v < 8.0


def test_missing_minor_market_counts_as_zero_not_nan():
    s = PP.prop_sum({"points": 20.0, "rebounds": 8.0, "assists": 4.0, "fg3m": float("nan"), "steals": None}, 0.0)
    assert s == 20 + 10 + 6


def test_a_missing_core_market_is_filled_from_history_per_point():
    rates = {"points": 0.5, "rebounds": 0.25, "assists": 0.1}
    filled = PP.fill_core({"points": 10.0, "rebounds": 7.0}, rates)
    assert filled["rebounds"] == 7.0 and abs(filled["assists"] - 2.0) < 1e-9          # the priced one stays, the missing one = 10 x 0.1 / 0.5
    assert PP.prop_sum(filled, 0.0) == 10 + 1.25 * 7 + 1.5 * 2
    assert PP.fill_core({"rebounds": 7.0}, rates) is None                              # no points prop: nothing to scale by
    assert PP.fill_core({"points": 10.0, "rebounds": 7.0, "assists": 3.0}, rates) is None


def test_an_unpriced_starter_is_marked_and_a_bench_player_is_history():
    import pandas as pd

    class H:
        league_rates = dict({k: 0.0 for k in PP.STATS}, points=0.45, rebounds=0.18, assists=0.1)
        def before(self, on):
            return pd.DataFrame()
    players = pd.DataFrame([dict(player_name="a", salary=3000, starter="confirmed"), dict(player_name="b", salary=3000, starter="bench")])
    d = PP.project_detail(players, pd.DataFrame(), H(), None)
    assert d.loc["a", "source"] == "starter" and d.loc["b", "source"] == "history"
    assert d.loc["a", "pub"] == d.loc["b", "pub"] < 2.0                # the ridge stands until the projection writes ours
    assert PP.project_detail(players[["player_name", "salary"]], pd.DataFrame(), H(), None).loc["a", "source"] == "history"   # no label given


def test_the_worlds_mean_becomes_an_unpriced_starters_public_number():
    import pandas as pd
    from types import SimpleNamespace as NS
    from ivan.sports.nba.projection import worlds as WS
    frame = pd.DataFrame({"fpts_mean": [23.3, 30.0, 18.0]}, index=["ryan nembhard", "nikola jokic", "tyus jones"])
    rows = [NS(name="Ryan Nembhard", pub_source="starter", minutes_proj=25.0, pub_fpts=4.8),
            NS(name="Nikola Jokic", pub_source="props", minutes_proj=36.0, pub_fpts=57.0),
            NS(name="Tyus Jones", pub_source="starter", minutes_proj=0.0, pub_fpts=5.0)]          # not projected: left alone
    assert WS.write_ours_as_public(rows, frame) == 1
    assert abs(rows[0].pub_fpts - WS.OURS_AS_PUBLIC_SCALE * 23.3) < 1e-9 and rows[1].pub_fpts == 57.0 and rows[2].pub_fpts == 5.0
