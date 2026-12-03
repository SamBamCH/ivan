"""The World (ivan.sports.nba.gamesim.world) and the shooting profiles (gamesim.profiles) on a synthetic two-team game."""
from datetime import date

import numpy as np
import pandas as pd

from ivan.sports.nba.gamesim import profiles as PR, rotation as RO, script as SC, world as W


def _box():
    rows = []
    for g in range(6):
        for nm, m, fga, fg3a, fta, fgm, fg3m, ftm in (("a", 34, 16, 6, 5, 8, 2, 4), ("b", 20, 8, 4, 2, 3, 1, 2)):
            rows.append(dict(game_id=f"g{g}", game_date=date(2026, 1, 1 + g), player=nm, team="AAA", minutes=m, fga=fga, fg3a=fg3a, fta=fta, fgm=fgm, fg3m=fg3m, ftm=ftm, rebounds_off=1, rebounds_def=4))
    return pd.DataFrame(rows)


def test_profiles_shrink_and_fit_to_rates():
    pr = PR.ShootingProfiles.build(_box())
    st = pr.latest()
    a = pr.profile(st, "a"); z = pr.profile(st, "zz")
    assert z == pr.league and 0.3 < a["fga_pm"] < 0.5 and 0.4 < a["fg2_pct"] < 0.6 and 0.1 < a["oreb_frac"] < 0.4
    q = PR.fit_to_rates(a, points_pm=0.9, fg3m_pm=0.1)
    assert abs(PR.points_per_minute(q) - 0.9) < 1e-6 and abs(q["fg3a_pm"] * q["fg3_pct"] - 0.1) < 1e-6
    q2 = PR.fit_to_rates(a, points_pm=5.0, fg3m_pm=None)                       # an impossible target is clipped at the factor's ceiling
    assert q2["fta_pm"] == a["fta_pm"] * 2.0


def _players(team, pid0, home):
    names = [f"{team.lower()}{i}" for i in range(10)]
    cells = []
    for i in range(10):
        row = [0] * 48
        if i < 5:
            row[0:18] = [1] * 18; row[24:42] = [1] * 18
        else:
            row[18:24] = [1] * 6; row[42:48] = [1] * 6
        cells.append(row)
    out = []
    for i, nm in enumerate(names):
        mins = 36.0 if i < 5 else 12.0
        rates = {"points": 0.5 if i < 5 else 0.4, "rebounds": 0.19, "assists": 0.1, "steals": 0.03, "blocks": 0.02, "turnovers": 0.055, "fg3m": 0.06}
        out.append(W.PlayerIn(pid=pid0 + i, name=nm, team=team, minutes=mins, rates=rates, cells=cells[i], boundary_sd=1.5, p_out=0.0, fpts_mean=mins * 1.0, fpts_std=8.0))
    return out


def test_world_draws_a_game_that_adds_up():
    game = W.GameIn(home="AAA", away="BBB", spread_home=-5.0, total=230.0, pace_home=100.0, pace_away=100.0,
                    players={"AAA": _players("AAA", 1, True), "BBB": _players("BBB", 100, False)})
    pr = PR.ShootingProfiles.build(_box()); st = pr.latest()
    fr = RO.FoulRates(pd.DataFrame(columns=["player", "game_date", "game_id", "f_num", "m_den"])); fs = fr.rows.set_index("player") if len(fr.rows) else pd.DataFrame(columns=["f_num", "m_den"])
    params = dict(SC.DEFAULTS, pace_a=0.0, pace_b=1.0, kappa=0.0, lambda_pace=0.0, q_tie=0.0)
    rng = np.random.default_rng(0)
    d = W.draw_game(game, 400, rng, params, W.LEAGUE_DEFAULTS, st, pr, fs, fr, {}, None)
    n = 400
    pts = {t: d["accs"][t].pts().sum(axis=1) for t in ("AAA", "BBB")}
    assert abs(d["total"].mean() - 230.0) < 6.0 and abs(d["margin"].mean() - 5.0) < 3.0           # the reconciliation puts the means on the lines
    assert np.allclose(d["total"], pts["AAA"] + pts["BBB"]) and np.allclose(d["margin"], pts["AAA"] - pts["BBB"])
    for t in ("AAA", "BBB"):
        a = d["accs"][t]
        assert np.allclose(a.minutes.sum(axis=1), 240.0 + 25.0 * d["overtime"], atol=1e-6)        # five on the floor every minute, plus overtime
        assert (a.fg2m <= a.fg2a).all() and (a.fg3m <= a.fg3a).all() and (a.ftm <= a.fta).all()
        assert a.minutes[:, :5].mean() > a.minutes[:, 5:].mean()
    # the misses of one team are the rebounds of both, the turnovers the other team's steals, the missed shots its blocks
    miss = {t: ((d["accs"][t].fg2a + d["accs"][t].fg3a) - (d["accs"][t].fg2m + d["accs"][t].fg3m)).sum(axis=1) for t in ("AAA", "BBB")}
    reb_total = sum((d["accs"][t].oreb + d["accs"][t].dreb).sum(axis=1) for t in ("AAA", "BBB"))
    assert (reb_total <= miss["AAA"] + miss["BBB"] + (d["accs"]["AAA"].fta - d["accs"]["AAA"].ftm).sum(axis=1) + (d["accs"]["BBB"].fta - d["accs"]["BBB"].ftm).sum(axis=1) + 1e-9).all()
    assert (d["accs"]["BBB"].stl.sum(axis=1) <= d["accs"]["AAA"].tov.sum(axis=1)).all() and (d["accs"]["AAA"].blk.sum(axis=1) <= miss["BBB"]).all()
    # a miss the offence does not rebound is a defender's at the defence's share, never all of them: the rest are team rebounds
    for off, de in (("AAA", "BBB"), ("BBB", "AAA")):
        p = d["setups"][de].pie["p_dreb"]
        assert W.P_DREB_LO <= p <= W.P_DREB_HI
        left = miss[off] + (d["accs"][off].fta - d["accs"][off].ftm).sum(axis=1) - d["accs"][off].oreb.sum(axis=1)       # every missed free throw: an upper bound
        got = d["accs"][de].dreb.sum(axis=1)
        assert (got <= left).all() and got.mean() < p * left.mean() + 0.5
        plan = float((d["setups"][de].w_dreb * d["setups"][de].base).sum())
        if W.P_DREB_LO < p < W.P_DREB_HI:                                                           # unclipped: the draw's mean is the plan's
            assert abs(got.mean() - plan) < 0.08 * plan + 1.0
    assert 0.0 <= (d["garbage_at"] >= 0).mean() <= 1.0


def test_dk_points_and_bonuses():
    stats = {s: np.zeros((2, 1)) for s in ("pts", "fg3m", "reb", "ast", "stl", "blk", "tov")}
    stats["pts"][0, 0] = 20; stats["reb"][0, 0] = 10; stats["ast"][0, 0] = 10; stats["fg3m"][0, 0] = 2; stats["tov"][0, 0] = 2
    fp = W.dk_points(stats)
    assert abs(fp[0, 0] - (20 + 1 + 12.5 + 15 - 1 + 1.5 + 3.0)) < 1e-9 and fp[1, 0] == 0.0


def _stint_params():
    from ivan.sports.nba.gamesim import stints as ST
    zeros = lambda terms: {"|".join(t): np.zeros([len(ST.DOMAINS[c]) for c in t]).tolist() for t in terms}   # noqa: E731
    return {"out": {"intercept": -2.6, "terms": zeros(ST.OUT_TERMS)}, "in": {"intercept": -1.5, "terms": zeros(ST.IN_TERMS)},
            "brk": {"intercept": 0.0, "terms": zeros(ST.BRK_TERMS)}, "flow": {g: {h: 1.0 for h in ST.DOMAINS["group"]} for g in ST.DOMAINS["group"]}}


def test_world_with_the_rotation_drawn_stint_by_stint():
    """gamesim.rotation = stints: the coverage is filled minute by minute by the stint draw, steered to each man's minutes; the game still adds up."""
    from ivan.sports.nba.gamesim import stints as ST
    home = _players("AAA", 1, True); away = _players("BBB", 100, False)
    home[0].p_out = 1.0                                                    # a starter scratched in every world: his minutes go to teammates
    game = W.GameIn(home="AAA", away="BBB", spread_home=-5.0, total=230.0, pace_home=100.0, pace_away=100.0, players={"AAA": home, "BBB": away})
    pr = PR.ShootingProfiles.build(_box()); st = pr.latest()
    fr = RO.FoulRates(pd.DataFrame(columns=["player", "game_date", "game_id", "f_num", "m_den"])); fs = pd.DataFrame(columns=["f_num", "m_den"])
    params = dict(SC.DEFAULTS, pace_a=0.0, pace_b=1.0, kappa=0.0, lambda_pace=0.0, q_tie=0.0, rotation="stints")
    ctx = ST.Context(_stint_params(), {}, {})
    d = W.draw_game(game, 300, np.random.default_rng(0), params, W.LEAGUE_DEFAULTS, st, pr, fs, fr, {}, None, ctx)
    for t in ("AAA", "BBB"):
        a = d["accs"][t]; s = d["setups"][t]
        assert np.allclose(a.minutes.sum(axis=1), 240.0 + 25.0 * d["overtime"], atol=1e-6)        # five on the floor every minute, plus overtime
        assert np.allclose(s.F.sum(axis=1), 5.0)
    b = d["accs"]["BBB"].minutes
    assert abs(np.median(b[:, :5], axis=0) - 36.0).max() < 3.0 and abs(np.median(b[:, 5:], axis=0) - 12.0).max() < 3.0   # steered to the pool's minutes
    a = d["accs"]["AAA"].minutes
    assert a[:, 0].max() == 0.0 and a[:, 5:].mean() > b[:, 5:].mean() + 3.0                        # the scratched man never plays; the bench takes his minutes
    assert (d["garbage_at"] < 0).all()                                                             # no separate garbage pull on this path


def test_prop_targets_put_the_priced_on_their_props_and_the_rest_on_what_is_left():
    """gamesim.prop_targets: a priced player's drawn mean of each priced stat is his target whatever his minutes, the team is never pushed over
    the line, and the players without a prop are held at what unpriced players really produce once most of the team is priced."""
    home = _players("AAA", 1, True); away = _players("BBB", 100, False)
    home[0].targets = {"points": 26.0, "rebounds": 9.0, "assists": 2.0}          # the plan has him near 19 points
    home[1].targets = {"points": 12.0}
    home[5].targets = {"points": 2.0}                                            # a bench man the books have low
    game = W.GameIn(home="AAA", away="BBB", spread_home=-5.0, total=230.0, pace_home=100.0, pace_away=100.0, players={"AAA": home, "BBB": away})
    pr = PR.ShootingProfiles.build(_box()); st = pr.latest()
    fr = RO.FoulRates(pd.DataFrame(columns=["player", "game_date", "game_id", "f_num", "m_den"])); fs = pd.DataFrame(columns=["f_num", "m_den"])
    params = dict(SC.DEFAULTS, pace_a=0.0, pace_b=1.0, kappa=0.0, lambda_pace=0.0, q_tie=0.0)
    draw = lambda p: W.draw_game(game, 1500, np.random.default_rng(0), p, W.LEAGUE_DEFAULTS, st, pr, fs, fr, {}, None)      # noqa: E731
    off = draw(params); on = draw(dict(params, prop_targets=True))
    assert off["prop_mult"] is None and not any(on["prop_mult"]["BBB"][s] for s in W.PROP_STATS) and not on["prop_mult"]["BBB"]["team"]     # nobody on BBB is priced: left as it was
    a0, a1 = off["accs"]["AAA"], on["accs"]["AAA"]; m = on["prop_mult"]["AAA"]
    pts0, pts1 = a0.pts().mean(axis=0), a1.pts().mean(axis=0)
    assert abs(pts1[0] - 26.0) < 0.9 and abs(pts1[1] - 12.0) < 0.7 and abs(pts1[5] - 2.0) < 0.4 and abs(pts0[0] - 26.0) > 3.0
    assert abs((a1.oreb + a1.dreb).mean(axis=0)[0] - 9.0) < 0.5 and abs(a1.ast.mean(axis=0)[0] - 2.0) < 0.3
    rest = [2, 3, 4, 6, 7, 8, 9]
    # the books have priced little of this team (three men): the ones without a prop keep what their own rates drew, among themselves as before
    assert m["cover"] < W.PROP_COVER_LO and abs(pts1[rest].sum() - m["own"]["points"]) < 2.5
    assert np.allclose(pts1[[2, 3, 4]] / pts1[[2, 3, 4]].sum(), pts0[[2, 3, 4]] / pts0[[2, 3, 4]].sum(), atol=0.03)
    assert a1.pts().sum(axis=1).mean() <= a0.pts().sum(axis=1).mean() + 1.0      # never pushed over the line
    assert abs(on["accs"]["BBB"].pts().mean(axis=0) - off["accs"]["BBB"].pts().mean(axis=0)).max() < 1.5
    # most of the team priced: the men without a prop come down toward PROP_REST_LEVEL of their own, and the team with them
    for i in (2, 3, 6, 7, 8):
        home[i].targets = {"points": float(round(pts0[i] * 0.9, 1))}
    most = draw(dict(params, prop_targets=True)); m2 = most["prop_mult"]["AAA"]; p2 = most["accs"]["AAA"].pts().mean(axis=0)
    assert m2["cover"] >= W.PROP_COVER_HI - 1e-9 and p2[[4, 9]].sum() < 0.93 * pts0[[4, 9]].sum() and p2.sum() < pts0.sum() - 5.0


def test_level_basis_played_puts_the_prop_on_the_worlds_he_plays():
    """gamesim.level_basis: under "all" a priced man the draw sits is solved to his prop over every world, so he scores more than it in the
    worlds he plays; under "played" the worlds he plays hold the prop and the worlds he sits take their share off his mean."""
    home = _players("AAA", 1, True); away = _players("BBB", 100, False)
    home[5].targets = {"points": 8.0}; home[5].p_out = 0.4                      # a bench man with a prop, scratched in 40% of the worlds
    home[0].targets = {"points": 24.0}                                           # a starter who always plays: the same either way
    game = W.GameIn(home="AAA", away="BBB", spread_home=-5.0, total=230.0, pace_home=100.0, pace_away=100.0, players={"AAA": home, "BBB": away})
    pr = PR.ShootingProfiles.build(_box()); st = pr.latest()
    fr = RO.FoulRates(pd.DataFrame(columns=["player", "game_date", "game_id", "f_num", "m_den"])); fs = pd.DataFrame(columns=["f_num", "m_den"])
    params = dict(SC.DEFAULTS, pace_a=0.0, pace_b=1.0, kappa=0.0, lambda_pace=0.0, q_tie=0.0, prop_targets=True)
    draw = lambda b: W.draw_game(game, 2000, np.random.default_rng(0), dict(params, level_basis=b), W.LEAGUE_DEFAULTS, st, pr, fs, fr, {}, None)      # noqa: E731
    out = {}
    for b in ("all", "played"):
        a = draw(b)["accs"]["AAA"]; on = a.minutes[:, 5] > 0; pts = a.pts()
        out[b] = (float(on.mean()), float(pts[:, 5].mean()), float(pts[on, 5].mean()), float(pts[:, 0].mean()))
    share, mean_all, mean_on, star = out["all"]
    assert 0.5 < share < 0.7 and abs(mean_all - 8.0) < 1.2 and mean_on > 11.5              # the prop over every world: 8 / 0.6 when he plays
    share, mean_all2, mean_on2, star2 = out["played"]
    assert abs(mean_on2 - 8.0) < 1.2 and abs(mean_all2 - 8.0 * share) < 0.8                # the prop when he plays; his mean is the prop x his play share
    assert mean_on > 1.3 * mean_on2
    assert abs(star - 24.0) < 0.9 and abs(star2 - 24.0) < 0.9


def test_priced_play_is_the_hand_chance_then_the_books():
    """A typed play chance always wins; a man with a points prop and no status gets the configured share; a status, a starter, no prop or
    the setting off leave the draw's own chance."""
    tg = {"points": 9.0}
    assert W.priced_play(0.4, None, tg, 0.987) == 0.4 and W.priced_play(None, "None", tg, 0.987) == 0.987 and W.priced_play(None, "", tg, 0.987) == 0.987
    assert W.priced_play(None, "Q", tg, 0.987) is None and W.priced_play(None, None, {"rebounds": 4.0}, 0.987) is None and W.priced_play(None, None, None, 0.987) is None
    assert W.priced_play(None, None, tg, None) is None and W.priced_play(None, None, tg, 0.987, starter=True) is None


def test_status_scratch_raises_a_questionable_mans_chance_by_role():
    t = {"Q": {"start": 0.15, "bench": 0.45}}
    assert W.status_scratch(0.0, "Q", False, t) == 0.45 and W.status_scratch(0.0, "q", True, t) == 0.15 and W.status_scratch(0.6, "Q", False, t) == 0.6
    assert W.status_scratch(0.1, None, False, t) == 0.1 and W.status_scratch(0.1, "P", False, t) == 0.1 and W.status_scratch(0.2, "Q", False, None) == 0.2


def test_live_targets_hold_the_prop_against_a_pin_and_move_only_on_news():
    """The prop is the total whatever the pin; a priced teammate ruled out after the fetch makes the team's props stale, and they move with the minutes."""
    from types import SimpleNamespace as NS
    from ivan.sports.nba.projection import market as M

    def rate(name, stat, mean, basis):
        return NS(player_name=name, stat=stat, market_mean=mean, basis_minutes=basis)

    class _Ses:
        def __init__(self, rows): self.rows = rows
        def query(self, _): return NS(all=lambda: self.rows)

    start = [1] + [0] * 47; bench = [0] * 48
    rows = [rate("a one", "points", 20.0, 30.0), rate("a one", "turnovers", 3.0, 30.0), rate("a two", "points", 10.0, 20.0), rate("a three", "points", 15.0, 28.0),
            rate("b one", "points", 20.0, 30.0), rate("b two", "points", 12.0, 28.0), rate("b deep", "points", 4.0, 9.0)]
    pl = lambda name, team, mins, cells: NS(name=name, team=team, minutes_proj=mins, rotation_cells=cells)     # noqa: E731
    players = [pl("A One", "AAA", 36.0, start), pl("A Two", "AAA", 20.0, bench), pl("A Three", "AAA", 28.0, start),
               pl("B One", "BBB", 36.0, start), pl("B Two", "BBB", 0.0, None), pl("B Deep", "BBB", 5.0, bench)]
    cal = M.load_calibration()
    t = W.live_targets(_Ses(rows), players)
    assert t["a one"] == {"points": M.target_mean("points", 20.0, cal, True)}                      # pinned 36 against 30 at the fetch: the prop holds; turnovers are never a target
    assert t["a two"]["points"] == M.target_mean("points", 10.0, cal, False) < t["a one"]["points"]  # the bench's own line
    assert abs(t["b one"]["points"] - M.target_mean("points", 20.0, cal, True) * 1.2) < 1e-9        # B Two (28 at the fetch) is out: stale, moves with his minutes
    assert "b two" not in t and "b deep" not in t                                                   # out; under the minutes floor
    assert W.live_targets(_Ses([]), players) == {}
