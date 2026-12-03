"""Layer 2 of the projection (ivan.sports.nba.projection.worlds): a synthetic game drawn through simulate_game, the seed, the fpts pin."""
from datetime import date

import numpy as np
import pandas as pd

from ivan.sports.nba.gamesim import profiles as PR, rotation as RO, script as SC, world as W
from ivan.sports.nba.projection import store as PS
from ivan.sports.nba.projection import worlds as WS


def _box():
    rows = []
    for g in range(6):
        for nm, m, fga, fg3a, fta, fgm, fg3m, ftm in (("a", 34, 16, 6, 5, 8, 2, 4), ("b", 20, 8, 4, 2, 3, 1, 2)):
            rows.append(dict(game_id=f"g{g}", game_date=date(2026, 1, 1 + g), player=nm, team="AAA", minutes=m, fga=fga, fg3a=fg3a, fta=fta, fgm=fgm, fg3m=fg3m, ftm=ftm, rebounds_off=1, rebounds_def=4))
    return pd.DataFrame(rows)


def _players(team, pid0):
    out = []
    for i in range(10):
        row = [0] * 48
        if i < 5:
            row[0:18] = [1] * 18; row[24:42] = [1] * 18
        else:
            row[18:24] = [1] * 6; row[42:48] = [1] * 6
        mins = 36.0 if i < 5 else 12.0
        rates = {"points": 0.5 if i < 5 else 0.4, "rebounds": 0.19, "assists": 0.1, "steals": 0.03, "blocks": 0.02, "turnovers": 0.055, "fg3m": 0.06}
        out.append(W.PlayerIn(pid=pid0 + i, name=f"{team.lower()}{i}", team=team, minutes=mins, rates=rates, cells=row, boundary_sd=1.5, p_out=0.0, fpts_mean=mins, fpts_std=8.0))
    return out


def _ctx(garbage=False):
    pr = PR.ShootingProfiles.build(_box())
    fr = RO.FoulRates(pd.DataFrame(columns=["player", "game_date", "game_id", "f_num", "m_den"]))
    fs = fr.rows.set_index("player") if len(fr.rows) else pd.DataFrame(columns=["f_num", "m_den"])
    params = dict(SC.DEFAULTS, pace_a=0.0, pace_b=1.0, kappa=0.0, lambda_pace=0.0, q_tie=0.0, garbage=garbage)
    return W.WorldContext(params=params, teams=W.LEAGUE_DEFAULTS, groups={}, profiles=pr, prof_state=pr.latest(), foul_rates=fr, foul_state=fs)


def _game():
    return W.GameIn(home="AAA", away="BBB", spread_home=-20.0, total=230.0, pace_home=100.0, pace_away=100.0,
                    players={"AAA": _players("AAA", 1), "BBB": _players("BBB", 100)})


def test_simulate_game_reads_every_player_back_and_is_seeded_by_the_pair():
    ctx = _ctx()
    sim = WS.simulate_game(None, ctx, _game(), n=300)
    assert sim.seed == WS.game_seed("BBB", "AAA") == WS.game_seed("aaa", "bbb") and sim.n == 300
    for t in ("AAA", "BBB"):
        f = sim.frames[t]
        assert len(f) == 10 and set(f.columns) >= {"fpts_mean", "fpts_std", "quantiles", "minutes_sim", "minutes_p10", "minutes_p90", "sim_points", "sim_rebounds"}
        q = np.array(f.loc["aaa0" if t == "AAA" else "bbb0", "quantiles"])
        assert len(q) == 101 and (np.diff(q) >= 0).all() and q[0] <= f["fpts_mean"].iloc[0] <= q[-1]
        s = sim.samples[t]
        assert s["fpts"].shape == (300, 10) and s["minutes"].shape == (300, 10) and s["fpts"].dtype == np.float32
        assert np.allclose(s["fpts"].mean(axis=0), f["fpts_mean"].to_numpy(), atol=0.05)          # the frame is the samples' summary
        assert abs(f["minutes_sim"].sum() - 240.0) < 3.0                                            # five on the floor for 48 minutes
        cover = np.array(f["cover"].tolist())                                                       # the card's heatmap: the share of worlds on the floor, minute by minute
        assert cover.shape == (10, 48) and np.allclose(cover.sum(axis=0), 5.0, atol=0.02) and cover.min() >= 0 and cover.max() <= 1
        assert abs(cover[0].sum() - f["minutes_sim"].iloc[0]) < 1.5                                 # a row's shares add up to his drawn minutes
        d = f["minutes_dist"].iloc[0]
        assert abs(sum(d) - 1.0) < 1e-3 and abs(sum(i * x for i, x in enumerate(d)) - f["minutes_sim"].iloc[0]) < 0.6 and f["minutes_p10"].iloc[0] <= f["minutes_med"].iloc[0] <= f["minutes_p90"].iloc[0]
    assert 0.0 <= sim.game["blowout"] <= 1.0 and 0.0 <= sim.game["p_home"] <= 1.0
    assert sim.game["garbage"] == 0.0 and not sim.game["garbage_on"]                                 # off: a 20-point spread pulls nobody
    again = WS.simulate_game(None, ctx, _game(), n=300)
    assert np.array_equal(again.samples["AAA"]["fpts"], sim.samples["AAA"]["fpts"])                 # the same inputs draw the same worlds


def test_garbage_time_off_keeps_the_starters_on_the_plan():
    on = WS.simulate_game(None, _ctx(garbage=True), _game(), n=400).frames["AAA"]
    off = WS.simulate_game(None, _ctx(garbage=False), _game(), n=400).frames["AAA"]
    starters = [f"aaa{i}" for i in range(5)]
    assert abs(off.loc[starters, "minutes_sim"].mean() - 36.0) < 1.0
    assert on.loc[starters, "minutes_sim"].mean() < off.loc[starters, "minutes_sim"].mean()         # with it on, a 20-point favourite's closers sit


def test_fpts_pin_moves_the_mean_and_scales_the_samples():
    sim = WS.simulate_game(None, _ctx(), _game(), n=200)
    f, s = sim.frames["AAA"], sim.samples["AAA"]
    old = float(f.loc["aaa0", "fpts_mean"]); old_sd = float(f.loc["aaa0", "fpts_std"])
    WS.apply_fpts_pin(f, s, "aaa0", old * 1.5)
    assert abs(f.loc["aaa0", "fpts_mean"] - old * 1.5) < 1e-9 and abs(f.loc["aaa0", "fpts_std"] - old_sd * 1.5) < 1e-6
    assert abs(f.loc["aaa0", "fpts_model"] - old) < 1e-9 and abs(float(s["fpts"][:, 0].mean()) - old * 1.5) < 0.1
    assert abs(f.loc["aaa1", "fpts_mean"] - float(s["fpts"][:, 1].mean())) < 0.05                     # nobody else moved


def test_store_merged_lays_the_draw_over_the_mapping():
    frame = pd.DataFrame({"minutes": [30.0, 20.0, 5.0], "fpm": [1.0, 1.0, 1.0], "fpts_mean": [30.0, 20.0, 5.0]}, index=pd.Index(["a", "b", "c"], name="player_name"))
    rec = PS.record("AAA", frame, frame.copy(), {}, 1, 0)
    m0 = PS.merged(rec)
    assert list(m0["fpts_mean"]) == [30.0, 20.0, 5.0] and m0["fpts_std"].isna().all()
    sim = pd.DataFrame({"fpts_mean": [33.0, 18.0], "fpts_std": [10.0, 8.0], "quantiles": [[1.0] * 101, [2.0] * 101], "minutes_sim": [29.0, 21.0],
                        "minutes_p10": [20.0, 10.0], "minutes_p90": [38.0, 30.0], "sim_points": [15.0, 8.0]}, index=pd.Index(["a", "b"], name="player_name"))
    PS.set_sim(rec, sim, {"names": ["a", "b"]}, {"factor": {}}, 500)
    m = PS.merged(rec)
    assert list(m["fpts_mean"]) == [33.0, 18.0, 5.0] and m.loc["c", "fpts_std"] != m.loc["c", "fpts_std"] and m.loc["a", "minutes_p90"] == 38.0
    assert rec["n_worlds"] == 500 and m.loc["c", "quantiles"] is None


def test_level_of_a_hand_pin_wins_and_the_rest_is_pulled_toward_the_public_number():
    assert WS.blended(24.0, 20.0, 0.6) == 20.0 + 0.6 * 4.0 and WS.blended(18.0, 22.0, 0.5) == 20.0
    assert WS.blended(24.0, 20.0, 1.0) == 24.0                                                      # weight 1: the World's number alone
    assert WS.blended(24.0, None, 0.6) == 24.0 and WS.blended(24.0, 0.0, 0.6) == 24.0 and WS.blended(0.0, 20.0, 0.6) == 0.0     # nothing to pull toward
    pins, pubs = {"a": 30.0}, {"a": 10.0, "b": 20.0}
    assert WS.level_of("a", 24.0, pins, pubs, 0.6) == 30.0                                          # a hand fpts pin is never blended
    assert abs(WS.level_of("b", 24.0, pins, pubs, 0.6) - 22.4) < 1e-9 and WS.level_of("c", 24.0, pins, pubs, 0.6) == 24.0
    assert WS.public_weight({"projection": {"public_weight": 0.6}}) == 0.6 and WS.public_weight({}) == 1.0
    assert WS.public_weight({"projection": {"public_weight": 7}}) == 1.0


def test_the_lineups_draw_scales_every_player_to_his_level(monkeypatch):
    """gamesim.draw.generate_player_samples (the generator, the contest sim, the late swap): a hand fpts pin and the public
    blend reach the samples, as they reach the projection the desk shows."""
    from ivan.sports.nba.gamesim import draw as D
    rng = np.random.default_rng(0)
    raw = {1: rng.gamma(4.0, 6.0, 500), 2: rng.gamma(4.0, 6.0, 500), 3: rng.gamma(4.0, 6.0, 500), 4: np.zeros(500)}

    class _World:
        pids = [1, 2, 3, 4]; names = ["pinned", "blended", "nopub", "zero"]
        def to_player_samples(self):
            return {k: v.copy() for k, v in raw.items()}

    monkeypatch.setattr(W.World, "draw", classmethod(lambda cls, session, n=1000, seed=None, **kw: _World()))
    monkeypatch.setattr(WS, "fpts_levels", lambda session, overrides=None: ({"pinned": 40.0}, {"pinned": 10.0, "blended": 14.0, "zero": 9.0}))
    monkeypatch.setattr(WS, "public_weight", lambda config=None: 0.5)
    out = D.generate_player_samples(None, n_samples=500, randomness=1.0, seed=3)
    assert abs(out[1].mean() - 40.0) < 1e-6                                                         # the pin, not the blend
    assert abs(out[2].mean() - (14.0 + 0.5 * (raw[2].mean() - 14.0))) < 1e-6                        # halfway to the public number
    assert abs(out[2].std() / out[2].mean() - raw[2].std() / raw[2].mean()) < 1e-9                  # the shape of his night stays
    assert np.allclose(out[3], raw[3]) and not out[4].any()                                         # no public number, or nothing drawn: untouched
    monkeypatch.setattr(WS, "public_weight", lambda config=None: 1.0)
    off = D.generate_player_samples(None, n_samples=500, randomness=1.0, seed=3)
    assert np.allclose(off[2], raw[2]) and abs(off[1].mean() - 40.0) < 1e-6                         # weight 1: only the pin moves anything


def test_level_ratio_reads_the_level_over_every_world_or_over_the_worlds_he_plays():
    """gamesim.level_basis: a man at 15 when he plays who sits 40% of the worlds, public number 20, weight 0.5. "all": his mean over every
    world (9) is pulled to 14.5, so he scores 24.2 when he plays. "played": his 15 is pulled to 17.5 and his mean is 17.5 x 0.6."""
    fpts = np.array([15.0] * 60 + [0.0] * 40); mins = np.array([20.0] * 60 + [0.0] * 40)
    r_all = WS.level_ratio("b", fpts, mins, {}, {"b": 20.0}, 0.5, basis="all"); r_on = WS.level_ratio("b", fpts, mins, {}, {"b": 20.0}, 0.5, basis="played")
    assert abs((fpts * r_all).mean() - 14.5) < 1e-9 and abs((fpts * r_all)[:60].mean() - 14.5 / 0.6) < 1e-9
    assert abs((fpts * r_on)[:60].mean() - 17.5) < 1e-9 and abs((fpts * r_on).mean() - 17.5 * 0.6) < 1e-9
    # a hand fpts pin is the same level: what he scores when he plays under "played", his mean under "all"
    assert abs((fpts * WS.level_ratio("b", fpts, mins, {"b": 30.0}, {}, 0.5, basis="played"))[:60].mean() - 30.0) < 1e-9
    assert abs((fpts * WS.level_ratio("b", fpts, mins, {"b": 30.0}, {}, 0.5, basis="all")).mean() - 30.0) < 1e-9
    # a man who always plays: the two are one; nothing drawn or never on the floor: left alone
    full = np.full(50, 24.0)
    assert WS.level_ratio("b", full, np.full(50, 30.0), {}, {"b": 20.0}, 0.6, basis="played") == WS.level_ratio("b", full, np.full(50, 30.0), {}, {"b": 20.0}, 0.6, basis="all")
    assert WS.level_ratio("b", np.zeros(10), np.zeros(10), {}, {"b": 20.0}, 0.6, basis="played") == 1.0 and WS.level_ratio("b", [], [], {}, {}, 0.6) == 1.0
    # a public number built from history is a mean over every night: he is pulled on the every-world mean under either basis; a pin is not
    assert WS.level_ratio("b", fpts, mins, {}, {"b": 20.0}, 0.5, basis="played", all_nights={"b"}) == r_all
    assert WS.level_ratio("b", fpts, mins, {"b": 30.0}, {}, 0.5, basis="played", all_nights={"b"}) == WS.level_ratio("b", fpts, mins, {"b": 30.0}, {}, 0.5, basis="played")
    assert WS.played_mean(fpts, mins) == 15.0 and WS.played_mean(np.zeros(5), np.zeros(5)) is None


def test_target_mean_by_basis_and_the_setting():
    from ivan.sports.nba.projection import market as M
    cal = {"target": {"points": {"start": [0.0, 0.9], "bench": [0.0, 0.8]}}, "target_played": {"points": {"start": [0.0, 0.95], "bench": [0.0, 0.9]}}}
    assert M.target_mean("points", 10.0, cal, starter=False) == 8.0 and M.target_mean("points", 10.0, cal, starter=False, basis="played") == 9.0
    assert M.target_mean("points", 10.0, {}, starter=False, basis="played") > M.target_mean("points", 10.0, {}, starter=False)     # the nights he sits are not in it
    assert M.level_basis({"gamesim": {"level_basis": "played"}}) == "played" and M.level_basis({}) == "all" and M.level_basis({"gamesim": {"level_basis": "x"}}) == "all"


def test_draw_checks_list_the_players_whose_worlds_the_page_does_not_show():
    """projection.checks: a priced man out of 40% of the worlds and scoring half again his mapped number when he plays is two warnings;
    a man drawn as mapped is none; a typed play chance is the user's own number, not a surprise."""
    from ivan.sports.nba.projection import checks as CK
    frame = pd.DataFrame({"minutes": [19.0, 30.0, 4.0], "fpm": [1.0, 1.0, 1.0], "fpts_mean": [19.0, 30.0, 4.0], "priced": [True, True, False], "fringe": [False, False, False]},
                         index=pd.Index(["cheap", "solid", "deep"], name="player_name"))
    n = 100
    fp = np.c_[np.r_[np.full(60, 30.0), np.zeros(40)], np.full(n, 30.5), np.full(n, 4.0)]; mn = np.c_[np.r_[np.full(60, 21.0), np.zeros(40)], np.full(n, 30.0), np.full(n, 4.0)]
    rec = dict(frame=frame, samples=dict(names=["cheap", "solid", "deep"], fpts=fp.astype(np.float32), minutes=mn.astype(np.float32)))
    out = CK.draw_checks(rec, {"cheap": 20.0})
    assert [(x["name"], x["kind"]) for x in out] == [("cheap", "draw sits"), ("cheap", "draw level")] or [(x["name"], x["kind"]) for x in out] == [("cheap", "draw level"), ("cheap", "draw sits")]
    assert all(x["level"] == "warn" for x in out) and "40%" in next(x["text"] for x in out if x["kind"] == "draw sits")
    assert [x["kind"] for x in CK.draw_checks(rec, {"cheap": 20.0}, typed_play={"cheap"})] == ["draw level"]
    assert CK.draw_checks(None) == [] and CK.draw_checks(dict(frame=frame, samples=None)) == []
