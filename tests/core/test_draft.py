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
    _, taken = D.simulate(SPEC, pool, [], 400, np.random.default_rng(2), noise=D.PickNoise(optimizer_share=1.0))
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
    assert fld.value(lo)["ev"][0] == 0.0 and fld.value(lo)["cash"][0] == 0.0
    best = fld.value(hi)
    assert best["cash"][0] == 1.0 and best["top"][0] == 1.0
    assert 0 < best["ev"][0] <= CONTEST.tiers[0][2]                    # beats every simulated team: the average prize of the ranks finer than the field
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
    assert (np.diff(out["ev"]) <= 1e-9).all() and out["gone_next"].max() == 0.0
    pool.public[40] = pool.public.max() + 5.0                          # the public wants him first too: he does not come back
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(5), n_lobbies=300)
    out = D.rank_candidates(SPEC, pool, [], 0, fld, np.random.default_rng(6))
    assert out["cand"][0] == 40 and out["gone_after"][40] > 0.9
    pool.public[40] = pool.public.min()
    assert out["gone_after"][np.argmax(pool.public)] > 0.6             # the public's next best rarely comes back at pick 12 (the drafters on their own are loose)
    # mid-draft, off the clock: the value is of my next pick, and taken players are not candidates
    picks = [int(i) for i in np.argsort(-pool.public)[:3]]
    out = D.rank_candidates(SPEC, pool, picks, 0, fld, np.random.default_rng(7))
    assert out["at"] == 11 and not set(picks) & set(out["cand"].tolist())
    assert out["gone_next"][np.argsort(-pool.public)[3]] > 0.6


def test_roster_value_of_a_partial_team():
    pool = make_pool()
    fld = D.build_field(SPEC, pool, CONTEST, np.random.default_rng(8), n_lobbies=200)
    part = D.roster_value(SPEC, pool, [0, 1], fld)
    full = D.roster_value(SPEC, pool, [0, 1, 2, 3, 4, 7, 8], fld)
    assert part["mean"] < full["mean"] and full["ev"] > part["ev"] >= 0.0


def test_a_drafter_keeps_one_view_and_providers_are_shared():
    pool = make_pool()
    noise = D.PickNoise(optimizer_share=1.0, sigma_personal=0.0, sigma_provider=0.2, providers=2)
    rng = np.random.default_rng(9)
    prov = noise.provider_draw(len(pool), rng)
    v = noise.views(pool.public, prov, 200, rng)
    assert len({tuple(np.round(r, 3)) for r in v}) == 2                # no personal noise: every drafter holds one of the two providers' numbers
    loose = D.PickNoise(optimizer_share=0.0).views(pool.public, prov, 400, rng)
    rel = loose / pool.public - 1.0
    assert abs(rel.std() - 0.45) < 0.02 and abs(rel.mean()) < 0.01
    assert D.PickNoise.from_params({"optimizer_share": 0.3, "providers": 4, "fitted_at": "x"}) == D.PickNoise(optimizer_share=0.3, providers=4)
