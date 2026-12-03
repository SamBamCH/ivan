"""The stint measurements (ivan.sports.nba.gamesim.stints): panels, swap sets, the EM over them, the star-out nights."""
import numpy as np
import pandas as pd

from ivan.sports.nba.gamesim import stints as T


def _game(gid="g1", date="2026-01-05"):
    """One team: five starters play 0-360 and 720-2880; at 360 'a' and 'b' go out for 'x' and 'y', who play to the break."""
    rows = []
    for nm in ("a", "b"):
        rows += [(nm, 1, 0.0, 360.0, 0, 1), (nm, 2, 720.0, 2880.0, 1, 1)]
    for nm in ("c", "d", "e"):
        rows += [(nm, 1, 0.0, 2880.0, 1, 1)]
    for nm in ("x", "y"):
        rows += [(nm, 1, 360.0, 720.0, 0, 0)]
    df = pd.DataFrame(rows, columns=["player_name", "stint_no", "start_sec", "end_sec", "to_buzzer", "starter"])
    df["game_id"] = gid; df["game_date"] = pd.Timestamp(date); df["team"] = "AAA"
    return df


def _empty_fouls():
    return pd.DataFrame(columns=["game_id", "player_name", "elapsed"])


def _scores(gid="g1"):
    return pd.DataFrame({"game_id": gid, "elapsed": [100.0, 400.0], "home_margin": [2.0, -3.0], "home": "AAA"})


def test_on_panel_has_five_on_the_floor_every_step_and_marks_the_exits():
    st = _game()
    usual = pd.DataFrame({"game_id": "g1", "player_name": list("abcdexy"), "usual": [30, 30, 30, 30, 30, 10, 10]})
    on = T.on_panel(st, _empty_fouls(), _scores(), usual, {})
    assert (on.groupby("step").size() == 5).all() and on.step.nunique() == T.N_STEPS
    a = on[on.player_name == "a"]
    assert a.out.sum() == 1 and a[a.out == 1].step.iloc[0] == 17 and a[a.out == 1].tis.iloc[0] == 360.0   # out in the step that ends at 360 s
    x = on[on.player_name == "x"]
    assert x.out.sum() == 1 and x[x.out == 1].brk.iloc[0] == 1                                            # x leaves at the period break
    assert on[on.player_name == "c"].out.sum() == 0                                                       # to the buzzer: never an exit
    assert on[(on.player_name == "c") & (on.step == 25)].margin.iloc[0] == -3.0                           # the home margin after the last score


def test_bench_panel_counts_rest_from_the_exit_and_from_the_tip():
    st = _game()
    usual = pd.DataFrame({"game_id": "g1", "player_name": list("abcdexy"), "usual": [30, 30, 30, 30, 30, 10, 10]})
    be = T.bench_panel(st, _empty_fouls(), _scores(), usual, {})
    a = be[be.player_name == "a"]
    assert a.enter.sum() == 1 and a[a.enter == 1].rest.iloc[0] == 360.0 and a.fresh.max() == 0
    x = be[be.player_name == "x"]
    assert x[x.fresh == 1].enter.sum() == 1 and x[x.enter == 1].rest.iloc[0] == 360.0                     # not yet used: rest runs from the tip
    assert x[x.fresh == 0].enter.sum() == 0 and x.step.max() == T.N_STEPS - 1                             # never returned: on the bench to the end


def test_swap_moments_are_sets_with_the_bench_that_was_there():
    mo = T.swap_moments(_game())
    assert list(mo.t) == [360.0, 720.0]
    first = mo.iloc[0]
    assert set(first.outs) == {"a", "b"} and set(first.ins) == {"x", "y"} and set(first.bench) == {"x", "y"} and not first.brk
    second = mo.iloc[1]
    assert set(second.outs) == {"x", "y"} and set(second.ins) == {"a", "b"} and second.brk
    assert dict(zip(second.bench, second.rest)) == {"a": 360.0, "b": 360.0}


def test_em_splits_a_double_swap_by_what_the_single_swaps_say():
    # x always replaces a, y always replaces b in single swaps; the scorer types the double swap the wrong way round
    singles = [(("a",), ("x",))] * 6 + [(("b",), ("y",))] * 6
    counts = T.em_pairs(singles + [(("a", "b"), ("y", "x"))] * 4)
    assert counts[("a", "x")] > 9.5 and counts[("b", "y")] > 9.5
    assert counts.get(("a", "y"), 0.0) < 0.5 and counts.get(("b", "x"), 0.0) < 0.5
    even = T.em_pairs([(("a", "b"), ("x", "y"))] * 4)                     # nothing to tell them apart: an even split
    assert np.isclose(even[("a", "x")], even[("a", "y")])
    lop = T.em_pairs([(("a",), ("x", "y"))])                              # one out, two in: half a credit each
    assert np.isclose(lop[("a", "x")], 0.5) and np.isclose(lop[("a", "y")], 0.5)


def _box():
    """Twelve games; the star 's' (34 min) sits the last one and the deep man 'z' takes 30 of his minutes."""
    rows = []
    for g in range(12):
        gid = f"g{g:02d}"; date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=g)
        last = g == 11
        mins = {"s": 0 if last else 34, "p1": 34, "p2": 34, "p3": 34, "p4": 34, "r1": 20, "r2": 20, "r3": 14 if not last else 18, "r4": 12, "z": 30 if last else 4}
        for nm, m in mins.items():
            rows.append(dict(game_id=gid, game_date=date, player_name=nm, team="AAA", minutes=float(m), dk_fpts=float(m), played=m > 0,
                             starter=1.0 if nm in ("s", "p1", "p2", "p3", "p4") and m > 0 else (1.0 if last and nm == "r1" else 0.0)))
    b = pd.DataFrame(rows); b["season"] = 2025
    return b


def test_star_out_finds_the_night_and_who_took_the_minutes():
    nights, heirs = T.star_out(_box(), {})
    assert len(nights) == 1
    n = nights.iloc[0]
    assert n.star == "s" and n.freed == 34.0 and n.top == "z" and np.isclose(n.top_gain, 26.0) and n.night == 1
    assert n.has_new_starter and not n.top_is_new_starter                 # r1 starts in his place, z takes the minutes
    assert np.isclose(heirs.gain.sum(), 34.0 - 4.0)                       # the gains add up to what he left (the team played 236 without him)
    quiet = T.quiet_nights(_box())
    assert len(quiet) == 3 and quiet.top_gain.max() < 1e-9                # the three nights before, nobody sat, nobody gained


# ----------------------------------------------------------------------------- the model
def _params(out=-2.2, enter=-1.5, brk=0.0):
    """Flat tables: every on-floor man has the same out-chance per step, every bench man the same return chance."""
    zeros = lambda terms: {"|".join(t): np.zeros([len(T.DOMAINS[c]) for c in t]).tolist() for t in terms}   # noqa: E731
    return {"out": {"intercept": out, "terms": zeros(T.OUT_TERMS)}, "in": {"intercept": enter, "terms": zeros(T.IN_TERMS)},
            "brk": {"intercept": brk, "terms": zeros(T.BRK_TERMS)}, "flow": {g: {h: 1.0 for h in T.DOMAINS["group"]} for g in T.DOMAINS["group"]}}


def _team(k=9, pairs=None):
    names = [f"p{i}" for i in range(k)]
    return T.TeamIn(names, [1] * 5 + [0] * (k - 5), [30] * 5 + [15] * (k - 5), ["guard", "guard", "wing", "wing", "big"] + ["guard", "wing", "big", "wing"][:k - 5], pairs)


def test_draw_keeps_five_on_the_floor_and_240_minutes():
    d = T.draw(_team(), _params(), 200, np.random.default_rng(0))
    assert (d["on"].sum(axis=1) == 5).all()
    assert np.allclose(d["minutes"].sum(axis=1), 240.0)
    assert d["on"][:, :5, 0].all() and not d["on"][:, 5:, 0].any()         # the starters open the game
    again = T.draw(_team(), _params(), 200, np.random.default_rng(0))
    assert (again["on"] == d["on"]).all()                                  # one seed, one draw


def test_replacement_follows_the_pair_history_and_falls_through_when_the_usual_man_is_gone():
    k = 9; pairs = np.zeros((k, k)); pairs[0, 5] = 1.0                    # p5 always comes in for p0
    p = _params()
    s = T.Stepper(_team(pairs=pairs), p, 4000, np.random.default_rng(1))
    s.step(0, np.zeros(4000))
    came = s.on[:, 5:] & (~s.on[:, 0])[:, None]                           # worlds where p0 went out in the first step
    only = (~s.on[:, 0]) & (s.on[:, :5].sum(axis=1) == 4)
    assert only.sum() > 100 and came[only, 0].mean() > 0.65               # mostly p5 (one in four by chance)
    gone = T.Stepper(_team(pairs=pairs), p, 4000, np.random.default_rng(1))
    gone.fouls[:, 5] = 6                                                  # p5 unavailable: someone else must come in
    gone.step(0, np.zeros(4000))
    assert (gone.on.sum(axis=1) == 5).all() and not gone.on[:, 5].any()


def test_calibrate_puts_the_minutes_on_the_targets():
    team = _team(); p = _params()
    targets = [36, 34, 30, 28, 26, 24, 22, 20, 20]
    c = T.calibrate(team, p, targets)
    assert np.isclose(c["scale"], 1.0) and np.abs(c["resid"]).max() < 1.5
    d = T.draw(team, p, 600, np.random.default_rng(3))
    assert np.abs(np.median(d["minutes"], axis=0) - np.array(targets)).max() < 2.5
    short = T.calibrate(_team(), p, [30, 30, 28, 26, 24, 20, 18, 16, 8])   # 200 minutes asked for: scaled to the 240 the team plays
    assert np.isclose(short["scale"], 1.2) and np.abs(short["tilt"]).max() < 6.0


def _man(i, minutes, **kw):
    from ivan.sports.nba.gamesim.world import PlayerIn
    cells = [1] * 24 + [0] * 24 if i < 5 else [0] * 48
    return PlayerIn(pid=i, name=f"p{i}", team="AAA", minutes=minutes, rates={}, cells=cells, boundary_sd=1.5, fpts_mean=minutes, fpts_std=8.0, **{"p_out": 0.0, **kw})


def _played(side, n):
    """The share of the worlds each man gets on the floor, the side stepped through the whole game."""
    on = np.zeros((n, len(side.team.names)), dtype=bool)
    for j in range(T.N_STEPS):
        on |= side.stepper.step(j, np.zeros(n))
    return on.mean(axis=0)


def test_a_hand_play_chance_is_the_share_of_the_worlds_the_man_gets_on_the_floor():
    """The desk's play box (the pool's p_play): 100 plays him in every world whatever his cut history and his status, 40 in 40% of them."""
    mins = [34, 32, 30, 28, 26, 22, 20, 18, 16, 8, 6]; n = 1500
    share = {f"p{i}": 0.5 for i in range(11)}
    ctx = T.Context(_params(), {}, {})
    hist = [_man(i, m, p_cut=0.0 if i < 5 else 0.6) for i, m in enumerate(mins)]
    base = _played(ctx.side("AAA", hist, n, np.random.default_rng(0), 0.0, 13.0, {}, dnp_share=share, pool=True, pool_scale=1.0), n)
    assert base[:5].min() == 1.0 and base[9] < 0.72 and base[10] < 0.72                                # the history: 30% of nights sat whole, and a short man is not always reached
    said = [_man(i, m, p_cut=0.0 if i < 5 else 0.6, p_out=0.3 if i == 9 else 0.0, p_play={9: 1.0, 10: 0.4, 6: 0.25}.get(i)) for i, m in enumerate(mins)]
    got = _played(ctx.side("AAA", said, n, np.random.default_rng(0), 0.0, 13.0, {}, dnp_share=share, pool=True, pool_scale=1.0), n)
    assert got[9] > 0.985                                                                              # 'he plays tonight': every world, the 60% cut rate and the 30% scratch chance set aside
    assert abs(got[10] - 0.4) < 0.05 and abs(got[6] - 0.25) < 0.05                                     # a chance is the chance
    assert got[:5].min() == 1.0 and abs(got[7] - base[7]) < 0.06                                       # nobody else's night is rewritten
    off = _played(ctx.side("AAA", said, n, np.random.default_rng(0), 0.0, 13.0, {}, pool=False), n)
    assert off[9] > 0.985 and abs(off[10] - 0.4) < 0.05                                                # the rotation not drawn per world: a hand chance still holds


def test_his_own_sit_chance_is_the_share_of_the_worlds_he_never_gets_on():
    """The pool's p_sit (projection.cuts.sit_probability): the whole of his chance of sitting while available, the worlds the stint draw
    leaves him off by itself counted in it; the table's rate and the scale are not applied to him, and a man without one keeps them."""
    mins = [34, 32, 30, 28, 26, 22, 20, 18, 16, 14]; n = 2000
    share = {f"p{i}": 0.5 for i in range(10)}
    ctx = T.Context(_params(), {}, {})
    men = [_man(i, m, p_cut=0.0 if i < 5 else 0.6, p_sit={6: 0.4, 7: 0.0, 8: 0.15}.get(i)) for i, m in enumerate(mins)]
    got = _played(ctx.side("AAA", men, n, np.random.default_rng(0), 0.0, 13.0, {}, dnp_share=share, pool=True, pool_scale=0.7), n)
    assert abs(got[6] - 0.6) < 0.05 and abs(got[8] - 0.85) < 0.05 and got[7] > 0.97                    # 40% and 15% of the worlds off; a man who never sits plays
    assert abs(got[9] - (1 - 0.7 * 0.6 * 0.5)) < 0.06 and got[:5].min() == 1.0                         # no p_sit: scale x p_cut x the DNP share, as before


def test_minutes_by_state_steer_the_man_to_his_centre_and_sit_him_with_the_state_chance():
    """gamesim.minutes_states: the stint draw steers to the state's centre instead of the pin, and a man off the bench does not play with the state's chance."""
    mins = [34, 32, 30, 28, 26, 24, 20, 18, 14, 8]; n = 1500

    class _States:
        def of(self, names, pins, starter):
            pins = np.asarray(pins, dtype=float); centre = pins.copy(); centre[5] = 18.0; centre[0] = 31.0          # p5 pinned at 24 plays 18 off the bench
            dnp = np.where(np.asarray(starter), 0.0, 0.0); dnp = dnp.astype(float); dnp[9] = 0.5; dnp[8] = 0.2
            return dict(centre=centre, as_starter=centre + 4.0, dnp=dnp)

    def minutes(states):
        ctx = T.Context(_params(), {}, {}); ctx.states = _States()
        side = ctx.side("AAA", [_man(i, m) for i, m in enumerate(mins)], n, np.random.default_rng(0), 0.0, 13.0, {}, pool=True, pool_scale=1.0, states=states)
        on = np.zeros((n, len(mins)))
        for j in range(T.N_STEPS):
            on += side.stepper.step(j, np.zeros(n))
        return on * T.STEP / 60.0

    off, on = minutes(False), minutes(True)
    assert np.median(on[:, 5]) < np.median(off[:, 5]) - 3.0                                             # the centre, not the pin
    assert np.median(on[:, 0]) < np.median(off[:, 0]) - 1.0
    assert abs((on[:, 9] <= 0).mean() - 0.5) < 0.06 and abs((on[:, 8] <= 0).mean() - 0.2) < 0.06        # the state's chance is the whole of it
    assert (on[:, :5] > 0).all() and np.allclose(on.sum(axis=1), 240.0)
    ctx = T.Context(_params(), {}, {})                                                                  # no table on file: the pins as before
    a = ctx.side("AAA", [_man(i, m) for i, m in enumerate(mins)], 50, np.random.default_rng(0), 0.0, 13.0, {}, pool=True, states=True)
    b = ctx.side("AAA", [_man(i, m) for i, m in enumerate(mins)], 50, np.random.default_rng(0), 0.0, 13.0, {}, pool=True, states=False)
    assert (a.avail == b.avail).all() and np.allclose(a.team.tilt, b.team.tilt)


def test_minute_caps_from_the_targets():
    assert T.minute_caps([36, 20], None) is None and T.minute_caps([36, 20], False) is None
    caps = T.minute_caps([10, 20, 27, 32, 36, 43, 47])
    assert list(caps) == [34.0, 40.0, 42.0, 42.5, 44.0, 46.0, 48.0]         # target + the band's headroom, 44 at most; a pin near it keeps 3 over, 48 the game
    own = T.minute_caps([32, 20], {"abs": 40, "headroom": [[99, 5]]})
    assert list(own) == [37.0, 25.0]


def test_a_man_at_his_ceiling_comes_off_and_stays_off():
    team = _team(); p = _params()
    targets = [36, 34, 30, 28, 26, 24, 22, 20, 20]
    T.calibrate(team, p, targets)
    free = T.draw(team, p, 1500, np.random.default_rng(3))
    assert (free["minutes"][:, 0] > 44.0).mean() > 0.002                   # without a ceiling the draw leaves him on past 44 some nights
    team.cap = T.minute_caps(targets)
    capped = T.draw(team, p, 1500, np.random.default_rng(3))
    assert (capped["on"].sum(axis=1) == 5).all() and np.allclose(capped["minutes"].sum(axis=1), 240.0)
    over = capped["minutes"] - team.cap[None, :]
    assert (over <= T.STEP / 60.0 + 1e-6).mean() > 0.9995 and over.max() < 3.0   # nobody past his ceiling by more than the step he reached it in (bar a bench with nobody left to send on)
    assert abs(np.median(capped["minutes"][:, 0]) - np.median(free["minutes"][:, 0])) < 1.0     # the middle of his night is where it was


def test_a_hand_ceiling_is_the_mans_whatever_the_table_says():
    """The desk's max box (the pool's min_cap): his ceiling in place of the table's, and a ceiling with the table off."""
    mins = [34, 32, 30, 28, 26, 22, 20, 18, 16, 8, 6]; n = 400
    ctx = T.Context(_params(), {}, {})
    side = lambda cap, setting: ctx.side("AAA", [_man(i, m, min_cap=cap if i == 0 else None) for i, m in enumerate(mins)], n,   # noqa: E731
                                         np.random.default_rng(0), 0.0, 13.0, {}, minute_cap=setting)
    assert side(None, None).team.cap is None                                   # table off, nobody typed: no ceiling
    off = side(30.0, None).team.cap
    assert off[0] == 30.0 and (off[1:] == 48.0).all()                          # table off: his alone
    on = side(30.0, True).team.cap; table = side(None, True).team.cap
    assert on[0] == 30.0 and table[0] > 40.0 and (on[1:] == table[1:]).all()   # table on: his replaced, the others' kept
    s30 = side(30.0, True); secs = np.zeros((n, len(mins)))
    for j in range(T.N_STEPS):
        secs += s30.stepper.step(j, np.zeros(n)) * T.STEP
    assert secs[:, 0].max() / 60.0 <= 30.0 + T.STEP / 60.0 + 1e-6              # he never passes it by more than the step he reached it in

