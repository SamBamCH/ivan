"""The draft engine (ivan.core.draft) on synthetic draws: the snake order, roster legality, best 6 of 7, the field lookup, the board's order."""
import time
from itertools import combinations

import numpy as np

from ivan.core import draft as D

SPEC = D.DraftSpec.from_config({"lobby_size": 6, "seats": [
    {"name": "G", "count": 2, "positions": ["PG", "SG"]}, {"name": "F/C", "count": 2, "positions": ["SF", "PF", "C"]},
    {"name": "UTIL", "count": 2}, {"name": "BENCH", "count": 1, "counted": False}]})
POS = ["PG", "SG", "SF", "PF", "C", "PG/SF", "SG/PF"]


def make_pool(P=90, W=400, seed=0):
    rng = np.random.default_rng(seed)
    mean = np.sort(rng.uniform(12, 55, P))[::-1].copy()
    S = np.clip(mean + rng.normal(0, 9, (W, P)), 0, None).astype(np.float32)
    pos = [POS[i % len(POS)] for i in range(P)]
    public = mean + rng.normal(0, 2.0, P)
    return D.Pool(names=[f"p{i}" for i in range(P)], mask=np.array([SPEC.mask(p.split("/")) for p in pos]), ours=S.mean(0).astype(float),
                  public=public, S=S, meta=[dict(position=p) for p in pos])


CONTEST = D.Contest(contest_id=1, name="test", entries=5000, fee=5.0,
                    tiers=((1, 1, 2500.0), (2, 2, 1000.0), (3, 5, 300.0), (6, 20, 60.0), (21, 100, 20.0), (101, 1000, 10.0)))


def test_snake_order_and_counts():
    assert SPEC.rounds == 7 and SPEC.n_counted == 6 and SPEC.n_picks == 42
    assert [SPEC.seat_of_pick(k) for k in range(13)] == [0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0]
    assert SPEC.picks_of(0) == [0, 11, 12, 23, 24, 35, 36]
    assert D.next_pick_of(SPEC, 0, 1) == 11 and D.next_pick_of(SPEC, 0, 37) is None


def test_masks_and_legality():
    assert SPEC.mask(["PG"]) == 0b1101 and SPEC.mask(["C"]) == 0b1110 and SPEC.mask(["PG", "SF"]) == 0b1111
    hall = D._Hall(SPEC, counted_only=False)
    cnt = np.zeros(hall.n, dtype=np.int64)
    cnt[SPEC.mask(["PG"])] = 5                                         # 2 G + 2 UTIL + the bench hold five guards
    assert hall.fits(cnt) and not hall.can_add(cnt)[SPEC.mask(["SG"])] and hall.can_add(cnt)[SPEC.mask(["C"])]
    counted = D._Hall(SPEC, counted_only=True)
    assert not counted.fits(cnt)                                       # only four of them can score


def test_simulate_fills_legal_rosters_without_repeats():
    pool = make_pool()
    rosters, taken = D.simulate(SPEC, pool, [], 50, np.random.default_rng(1))
    assert rosters.shape == (50, 6, 7) and (rosters >= 0).all()
    hall = D._Hall(SPEC, counted_only=False)
    for lobby in rosters:
        flat = lobby.ravel()
        assert len(set(flat.tolist())) == 42
        for team in lobby:
            cnt = np.bincount(pool.mask[team], minlength=hall.n)
            assert hall.fits(cnt)
    assert ((taken < 42).sum(1) == 42).all()


def test_public_order_drives_the_other_seats():
    pool = make_pool()
    _, taken = D.simulate(SPEC, pool, [], 400, np.random.default_rng(2), model=D.PickModel(tau=0.25))
    adp = taken.mean(0)
    top, low = np.argsort(-pool.public)[:10], np.argsort(-pool.public)[60:70]
    assert adp[top].mean() < 10 and adp[low].mean() > 38


def brute_best(pool, team):
    hall = D._Hall(SPEC, counted_only=True)
    best = np.full(pool.S.shape[0], -np.inf)
    for keep in combinations(range(len(team)), 6):
        idx = [team[i] for i in keep]
        if hall.fits(np.bincount(pool.mask[idx], minlength=hall.n)):
            best = np.maximum(best, pool.S[:, idx].sum(1))
    return best


def test_team_scores_is_the_best_legal_six():
    pool = make_pool()
    rosters, _ = D.simulate(SPEC, pool, [], 8, np.random.default_rng(3))
    teams = rosters.reshape(-1, 7)
    got = D.team_scores(SPEC, pool, teams)
    for t in range(0, len(teams), 5):
        np.testing.assert_allclose(got[:, t], brute_best(pool, teams[t].tolist()), rtol=1e-5)
    g5 = [i for i in range(len(pool)) if pool.meta[i]["position"] in ("PG", "SG")][:5]      # five guards: the four best legal count with two bigs
    bigs = [i for i in range(len(pool)) if pool.meta[i]["position"] == "C"][:2]
    one = D.team_scores(SPEC, pool, np.array([g5 + bigs]))[:, 0]
    np.testing.assert_allclose(one, brute_best(pool, g5 + bigs), rtol=1e-5)
    assert (one < pool.S[:, g5 + bigs].sum(1) - 1e-3).all()


def test_field_value_is_monotone_and_sums_to_the_prizes():
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(4), n_lobbies=300)
    W = pool.S.shape[0]
    lo, hi = np.full((W, 1), 0.0, dtype=np.float32), np.full((W, 1), 1e6, dtype=np.float32)
    assert fld.value(lo)["ev"][0] < 1e-9 and fld.value(lo)["cash"][0] < 1e-9
    best = fld.value(hi)
    assert best["cash"][0] > 0.999 and best["top"][0] > 0.999
    assert CONTEST.tiers[1][2] < best["ev"][0] <= CONTEST.tiers[0][2] and 0.0 < best["first"][0] < 1.0   # beats every simulated team: first unless one of the contest's others does better still
    # the field's own teams, paid by the lookup, take about the prize pool per entry
    rosters, _ = D.simulate(SPEC, pool, [], 300, np.random.default_rng(4))
    ev = fld.value(D.team_scores(SPEC, pool, rosters.reshape(-1, 7)))["ev"].mean()
    assert abs(ev - CONTEST.prizes / CONTEST.entries) / (CONTEST.prizes / CONTEST.entries) < 0.25
    assert fld.adp.shape == (len(pool),) and fld.adp[np.argmax(pool.public)] < 6


def test_rank_puts_a_dominant_player_first_and_is_quick():
    pool = make_pool()
    pool.S[:, 40] = pool.S[:, :10].max(1) + 25.0                       # better than anyone in every world; the public has him 41st
    pool.ours = pool.S.mean(0).astype(float)
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=300)
    t0 = time.time()
    out = D.rank_candidates(SPEC, pool, [], 0, fld, np.random.default_rng(6))
    assert time.time() - t0 < 5.0
    # the public has him 41st, so he comes back at pick 12: taking someone else first is worth more, and the board says so
    assert out["at"] == 0 and out["cand"][0] != 40 and out["gone_after"][40] < 0.2
    assert (np.diff(out["even"]) <= 1e-9).all() and out["gone_next"].max() == 0.0 and out["pay"].shape == (pool.S.shape[0], len(out["cand"]))
    assert np.allclose(out["pay"].mean(0), out["even"]) and (np.diff(D.rank_candidates(SPEC, pool, [], 0, fld, np.random.default_rng(6), by="ev")["ev"]) <= 1e-9).all()
    pool.public[40] = pool.public.max() + 5.0                          # the public wants him first too: he does not come back
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=300)
    out = D.rank_candidates(SPEC, pool, [], 0, fld, np.random.default_rng(6))
    assert out["cand"][0] == 40 and out["gone_after"][40] > 0.9
    pool.public[40] = pool.public.min()
    assert out["gone_after"][np.argmax(pool.public)] > 0.6             # the list's next best rarely comes back at pick 12
    # mid-draft, off the clock: the value is of my next pick, and taken players are not candidates
    picks = [int(i) for i in np.argsort(-pool.public)[:3]]
    out = D.rank_candidates(SPEC, pool, picks, 0, fld, np.random.default_rng(7))
    assert out["at"] == 11 and not set(picks) & set(out["cand"].tolist())
    assert out["gone_next"][np.argsort(-pool.public)[3]] > 0.6


def test_the_even_table_pays_the_same_prizes_with_the_top_sharing_theirs():
    tiers = D.even_tiers(CONTEST)
    n = round(CONTEST.entries * D.TOP_SHARE)
    assert tiers[0][:2] == (1, n) and abs(sum((hi - lo + 1) * p for lo, hi, p in tiers) - CONTEST.prizes) < 1e-6
    assert tiers[0][2] < CONTEST.tiers[0][2] and all(lo > n for lo, _, _ in tiers[1:])
    two = D.even_tiers(CONTEST, (0.001, 0.01))                                      # two bands: the top 0.1% share theirs, the rest of the top 1% theirs
    assert [t[:2] for t in two[:2]] == [(1, 5), (6, n)] and two[0][2] > tiers[0][2] > two[1][2] and abs(sum((hi - lo + 1) * p for lo, hi, p in two) - CONTEST.prizes) < 1e-6
    assert D.even_tiers(CONTEST, (1e-9,))[:len(CONTEST.tiers)] == tuple((a, b, float(p)) for a, b, p in CONTEST.tiers)   # a band of one place: the contest's own table
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(4), n_lobbies=300)
    rosters, _ = D.simulate(SPEC, pool, [], 300, np.random.default_rng(4))
    sc = D.team_scores(SPEC, pool, rosters.reshape(-1, 7))
    v = fld.value(sc)
    per = CONTEST.prizes / CONTEST.entries
    assert abs(v["even"].mean() - per) / per < 0.1                                  # the same dollars over the field
    assert fld.payout(sc, even=True).std(0).mean() < fld.payout(sc).std(0).mean()         # a team's pay moves less from world to world
    hi = np.full((pool.S.shape[0], 1), 1e6, dtype=np.float32)
    assert (v["win"] <= v["top"] + 1e-12).all() and 0.0005 < v["win"].mean() < 0.002 and fld.value(hi)["win"][0] > 0.9
    assert fld.value(hi)["even"][0] <= tiers[0][2] + 1e-6 and np.allclose(fld.payout(hi, even=True)[:, 0], fld.value(hi)["even"][0], atol=1e-3)


def test_my_later_picks_follow_the_order_given_and_fill_the_starting_seats_first():
    pool = make_pool()
    order = D.my_order(pool, [30, 20, 10], [1.0, 3.0, 2.0])
    assert list(np.argsort(-order)[:3]) == [20, 10, 30] and np.argsort(-order)[3] == int(np.argsort(-pool.ours)[0])   # the candidates by value, then our mean
    rosters, _ = D.simulate(SPEC, pool, [], 40, np.random.default_rng(3), my_seat=0, mine=order)
    assert (rosters[:, 0, 0] == 20).all()                                           # my first pick: the order's first, not our mean's
    mine = rosters[:, 0]
    starts = D._Hall(SPEC, counted_only=True)
    onehot = (pool.mask[mine[:, :SPEC.n_counted]][..., None] == np.arange(starts.n)).sum(1)
    assert starts.fits(onehot).all()                                                # the first six fit the starting seats: the bench is the last pick


def test_roster_value_of_a_partial_team():
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(8), n_lobbies=200)
    part = D.roster_value(SPEC, pool, [0, 1], fld)
    full = D.roster_value(SPEC, pool, [0, 1, 2, 3, 4, 7, 8], fld)
    assert part["mean"] < full["mean"] and full["ev"] > part["ev"] >= 0.0


def test_the_pick_model_follows_the_list_and_tau_sets_how_closely():
    pool = make_pool()
    order = np.argsort(-pool.public)
    np.testing.assert_allclose(D.list_positions(pool.public)[order], np.arange(1, len(pool) + 1))
    adp = np.full(len(pool), np.nan); adp[order[5]] = 1.0; adp[order[0]] = 2.5       # a list of two: the rest follow it by the public number
    pos = D.list_positions(pool.public, adp)
    assert pos[order[5]] == 1.0 and pos[order[0]] == 2.5 and pos[order[1]] == 3.5 and pos[order[2]] == 4.5
    exact, _ = D.simulate(SPEC, pool, [], 3, np.random.default_rng(0), model=D.PickModel(tau=0.0))
    assert (exact[:, 0, 0] == order[0]).all() and (exact[:, 1, 0] == order[1]).all() and (exact[0] == exact[1]).all()
    tight, _ = D.simulate(SPEC, pool, [], 600, np.random.default_rng(1), model=D.PickModel(tau=0.25))
    loose, _ = D.simulate(SPEC, pool, [], 600, np.random.default_rng(1), model=D.PickModel(tau=0.8))
    first = lambda r: float((r[:, 0, 0] == order[0]).mean())
    assert first(tight) > 0.8 > first(loose)                           # the first pick is the top of the list, nearly always when tight
    same_seat = lambda r: np.mean([len(set(a) & set(b)) for a, b in zip(r[:300, 0].tolist(), r[300:, 0].tolist())])
    assert same_seat(tight) > same_seat(loose)                         # the same seat of two pods shares more players
    # a pasted list moves the room: the public's 30th put first on the list goes first
    pool.adp = np.full(len(pool), np.nan); pool.adp[order[29]] = 0.9
    moved, _ = D.simulate(SPEC, pool, [], 200, np.random.default_rng(2), model=D.PickModel(tau=0.25))
    assert (moved[:, 0, 0] == order[29]).mean() > 0.8


def test_tau_is_recovered_from_recorded_picks():
    pool = make_pool()
    taus = np.round(np.arange(0.06, 1.0, 0.02), 2)
    for true in (0.2, 0.5):
        ro, _ = D.simulate(SPEC, pool, [], 12, np.random.default_rng(3), model=D.PickModel(tau=true))
        ll = np.zeros(len(taus)); n = 0
        for lobby in ro:
            picks = [int(lobby[SPEC.seat_of_pick(k), k // SPEC.lobby_size]) for k in range(SPEC.n_picks)]
            a, m = D.pick_loglik(SPEC, pool, picks, taus, skip_seat=2)
            ll += a; n += m
        assert n == 12 * 35 and abs(taus[ll.argmax()] - true) <= 0.08


def test_ownership_is_per_team_and_the_field_knows_its_copies():
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(4), n_lobbies=300, model=D.PickModel(tau=0.2))
    assert abs(fld.own.sum() - SPEC.rounds) < 1e-9 and fld.own.max() <= 1 / SPEC.lobby_size + 1e-9      # seven players a team; nobody on more than 1 team in 6
    top = np.argsort(-pool.public)[:6]
    np.testing.assert_allclose(fld.own[top], 1 / 6, atol=0.01)         # the top of the list goes in every pod
    edge = (fld.own > 0.01) & (fld.own < 0.15)
    assert edge.sum() >= 5 and 0 < fld.distinct <= fld.n_teams         # the fringe: drafted in some pods only


def test_a_tie_shares_the_places_and_the_rank_is_binomial():
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(4), n_lobbies=300)
    t = D.rank_tables(CONTEST, 1800)
    assert abs(t["pay"].mean() - CONTEST.prizes / CONTEST.entries) / (CONTEST.prizes / CONTEST.entries) < 0.02      # a random team's pay is its share of the prizes
    assert (np.diff(t["pay"]) <= 1e-9).all() and 0.2 < t["p_first"][0] < 0.5 and t["p_first"][50] < 1e-6     # above all 1,800 simulated teams: about 1,800 / 5,000 to be first
    # a team level with a simulated one is paid between the place above and the place below
    w = 0
    s = np.array([[float(fld.asc[w, -3])]], dtype=np.float32)
    one = D.Field(**{**fld.__dict__, "asc": fld.asc[w:w + 1]})
    hi, lo = one.above(s)
    assert lo[0, 0] - hi[0, 0] >= 1
    pay = one.payout(s)[0, 0]
    assert one.pay[lo[0, 0]] - 1e-6 <= pay <= one.pay[hi[0, 0]] + 1e-6 and pay < one.pay[hi[0, 0]]


def test_pods_that_drafted_before_the_news_hold_what_nobody_can_take_now():
    pool = make_pool()
    order = np.argsort(-pool.public)
    out, riser = int(order[3]), int(order[45])
    pos0 = D.list_positions(pool.public)
    pos = pos0.copy(); pos[out] = np.inf; pos[riser] = 4.0
    pool.pos, pool.pos_before = pos, pos0
    assert not D.legal(SPEC, pool, [], 0)[out]
    m = D.PickModel(tau=0.2)
    now = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=200, model=m)
    half = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=200, model=m, before=0.5)
    assert now.own[out] == 0.0 and now.own[riser] > 0.16
    assert abs(half.own[out] - 0.5 / 6) < 0.01 and 0.06 < half.own[riser] < 0.125 and half.before == 0.5
    pool.pos_before = None                                             # no earlier list: the share has nothing to act on
    assert D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=50, model=m, before=0.5).before == 0.0


def test_book_value_is_the_expected_pay_for_a_deep_bankroll_and_less_beside_the_same_worlds():
    rng = np.random.default_rng(6)
    W = 2000
    win = rng.random(W) < 0.02
    same = np.where(win, 1000.0, 0.0)                                  # pays in the worlds the book pays in
    other = np.where(rng.permutation(win), 1000.0, 0.0)                # the same pay in other worlds
    pay = np.stack([same, other], axis=1)
    book = np.where(win, 1000.0, 0.0)
    deep = D.book_value(pay, book, 20.0, 20.0, 1e9)
    np.testing.assert_allclose(deep, pay.mean(0), rtol=1e-3)
    thin = D.book_value(pay, book, 20.0, 20.0, 500.0)
    assert thin[0] < thin[1] < pay.mean(0)[1] + 1e-9                   # the team that wins with my others adds less
    alone = D.book_value(pay, None, 0.0, 20.0, 500.0)
    assert abs(alone[0] - alone[1]) < 1e-6 * pay.mean()                # with no book the two are the same team


def test_new_dollars_and_big_nights_read_a_team_against_the_worlds_already_won():
    have = np.array([0.0, 0.0, 100.0, 100.0])                          # the best of my teams: paid in worlds 2 and 3
    pay = np.array([[50.0, 0.0], [0.0, 0.0], [0.0, 120.0], [0.0, 80.0]])   # a team paid where I have nothing; one paid where I am paid
    assert D.new_dollars(pay, None).tolist() == [12.5, 50.0]           # no team of mine: all of it is new
    assert D.new_dollars(pay, have).tolist() == [12.5, 5.0]            # the second adds only the 20 above my 100 in world 2
    S = np.array([[9.0, 1.0, 5.0], [8.0, 2.0, 5.0], [1.0, 9.0, 5.0], [2.0, 8.0, 5.0]])
    cov = D.big_nights(S, have, top=0.5)
    assert cov[0] == 0.0 and cov[1] == 2.0                             # my teams win on the second player's big nights, not the first's
    assert (D.big_nights(S, np.zeros(4), top=0.5) == 1).all()
