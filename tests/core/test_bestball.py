"""Best ball over rounds (ivan.core.bestball) on synthetic draws: the round's best lineup, who survives, a team's value."""
import numpy as np

from ivan.core import bestball as B
from ivan.core import draft as D

SPEC = D.DraftSpec.from_config({"lobby_size": 6, "seats": [
    {"name": "QB", "count": 1, "positions": ["QB"]}, {"name": "RB", "count": 1, "positions": ["RB"]}, {"name": "WR", "count": 2, "positions": ["WR"]},
    {"name": "TE", "count": 1, "positions": ["TE"]}, {"name": "FLEX", "count": 1, "positions": ["RB", "WR", "TE"]},
    {"name": "BENCH", "count": 6, "positions": ["QB", "RB", "WR", "TE"], "counted": False}]})
POS = ["QB", "RB", "WR", "WR", "TE", "RB", "WR"]
TOUR = B.Tournament(pod=6, rounds=4, final_size=50, tiers=((1, 1, 10000.0), (2, 5, 1000.0), (6, 50, 100.0)), fee=5.0)


def world(P=120, W=60, G=4, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.array([SPEC.mask([POS[i % len(POS)]]) for i in range(P)])
    S = np.clip(rng.normal(12, 7, (W, G, P)), 0, None).astype(np.float32)
    S *= rng.random((W, G, P)) > np.linspace(0, 0.6, G)[None, :, None]          # more players out of it as the rounds go
    return rng, mask, S


def test_a_round_is_the_best_lineup_that_fits_the_seats():
    rng, mask, S = world()
    spec9 = D.DraftSpec(lobby_size=6, seats=SPEC.seats[:-1] + (D.Seat("BENCH", 3, SPEC.seats[-1].positions, False),))     # 9 picks: small enough to try every bench
    rosters = np.stack([rng.permutation(len(mask))[:9] for _ in range(40)])
    rosters[0, 3] = -1                                                           # a hole scores nothing
    got = B.round_scores(spec9, mask, S, rosters)
    for g in range(S.shape[1]):
        pool = D.Pool(names=[str(i) for i in range(len(mask))], mask=mask, ours=S[:, g].mean(0).astype(float), public=np.zeros(len(mask)), S=S[:, g], meta=[{}] * len(mask))
        want = D.team_scores(spec9, pool, rosters)
        legal = [t for t in range(1, len(rosters)) if want[:, t].max() > 0]          # the teams that can fill every seat
        assert len(legal) > 10 and np.allclose(got[:, g, legal], want[:, legal], atol=1e-3)
    two = B.round_scores(spec9, mask, S, rosters, rounds=[0, 0, 1, 1])           # a round of several game weeks is their sum
    assert two.shape[1] == 2 and np.allclose(two[:, 0], got[:, 0] + got[:, 1], atol=1e-3)


def test_a_sixth_of_the_field_is_left_after_every_round_and_an_average_team_is_worth_its_share():
    rng = np.random.default_rng(1)
    W, R, F = 100, 4, 6000
    X = rng.normal(100, 20, (W, R, F))
    alive = B.survive(X, 6)
    assert np.allclose(alive[:, 1].sum(1), F / 6) and np.allclose(alive[:, 2].sum(1), F / 36) and np.allclose(alive[:, 3].sum(1), F / 216)
    assert (alive[:, 2] <= alive[:, 1] + 1e-12).all() and (alive[:, 3] <= alive[:, 2] + 1e-12).all()
    Y = rng.normal(100, 20, (W, R, 400))
    v = B.value(Y, X, alive, TOUR)
    assert np.allclose(v["reach"].mean(1), [1, 1 / 6, 1 / 36, 1 / 216], rtol=0.1)
    prizes = sum((hi - lo + 1) * p for lo, hi, p in TOUR.tiers)
    assert TOUR.entries == 50 * 216 and abs(v["ev"].mean() - prizes / TOUR.entries) / (prizes / TOUR.entries) < 0.25
    assert v["win"].mean() < 3 / TOUR.entries


def test_a_team_with_nobody_left_stops_where_its_players_do():
    rng = np.random.default_rng(2)
    W, R, F = 100, 4, 600
    X = rng.normal(100, 20, (W, R, F))
    alive = B.survive(X, 6)
    strong = np.full((W, R, 1), 200.0)
    early = strong.copy(); early[:, 2:] = 0.0                                    # every player's team is out after two rounds
    v = B.value(np.concatenate([strong, early], axis=2), X, alive, TOUR, first=np.full((W, 2), 150.0))
    assert np.allclose(v["reach"][:, 0], 1.0) and v["win"][0] > 0.05 and v["ev"][0] > 500.0      # over every finalist of a small sample: near the top, not surely first
    assert np.allclose(v["reach"][:3, 1], 1.0) and v["reach"][3, 1] < 1e-6 and v["ev"][1] < 1e-3
    paid = B.value(early, X, alive, B.Tournament(pod=6, rounds=4, final_size=50, tiers=TOUR.tiers, reach=(0, 10.0, 50.0, 0)), first=np.full((W, 1), 150.0))
    assert abs(paid["ev"][0] - 60.0) < 1e-6                                      # what reaching rounds 2 and 3 pays
    lost = B.value(strong, X, alive, TOUR, first=np.full((W, 1), 250.0))         # beaten in its own pod: out in round 1
    assert lost["reach"][1, 0] == 0.0 and lost["ev"][0] == 0.0
