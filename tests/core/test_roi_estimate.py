"""The ROI rows a chooser ranks on (ivan.core.chooser.estimate_rows): the sim's own, shrunk toward the pool, or with a share of each lineup's swing believed."""
import numpy as np
import pytest

from ivan.core import chooser as C


def world(n=400, worlds=300, seed=0):
    """Lineups with medians spread over 240..300 and their own swing; each world pays the top 1% 50x, the next 19% 2x (ROI rows)."""
    rng = np.random.default_rng(seed)
    med = np.linspace(240, 300, n)
    F = med[:, None] + rng.normal(0, 25, size=(n, worlds))
    R = np.full((n, worlds), -1.0)
    for w in range(worlds):
        o = np.argsort(-F[:, w])
        R[o[:n // 100], w] = 49.0; R[o[n // 100:n // 5], w] = 1.0
    return R.astype(np.float32), F.astype(np.float32), med


def test_swing_one_is_the_sims_own_row_and_zero_ranks_by_median():
    R, F, med = world()
    assert np.array_equal(C.swing_rows(R, F, 1.0), R)
    z = C.swing_rows(R, F, 0.0)
    m = z.mean(axis=1)
    order = np.argsort(np.median(F, axis=1))
    assert (np.diff(m[order]) >= -1e-9).all()                     # a higher median never earns less
    assert m[order[-1]] > m[order[len(order) // 2]]
    # every lineup is paid, in each world, what a lineup scoring its median was paid there
    w = 5; i = order[-1]
    below = np.flatnonzero(F[:, w] <= np.median(F[i]))
    assert z[i, w] == R[below, w].max()


def test_a_lineup_living_on_three_firsts_falls_behind_a_steady_one():
    R, F, _ = world()
    F = F.copy(); R = R.copy()
    F[0] = 235.0; R[0] = -1.0                                      # the lowest median of the pool...
    F[0, :3] = 400.0; R[0, :3] = 400.0                             # ...and three first places worth everything
    steady = int(np.argmax(np.median(F, axis=1)))
    assert R[0].mean() > R[steady].mean()                          # the sim's own number likes the three firsts
    q = C.swing_rows(R, F, 0.25).mean(axis=1)
    assert q[steady] > q[0]
    assert q[0] > -1.0 or q[0] == -1.0                             # and it is still a row of the same worlds
    assert C.swing_rows(R, F, 0.25).shape == R.shape


def test_estimate_rows_by_name_and_what_it_reports():
    R, F, _ = world()
    raw, info = C.estimate_rows(R, F, {"roi_estimate": "raw"})
    assert np.array_equal(raw, R) and info["estimate"] == "raw" and info["swing"] is None
    assert info["top_mean_before"] == pytest.approx(info["top_mean_after"])
    sw, info = C.estimate_rows(R, F, {"roi_estimate": "swing", "swing": 0.5})
    assert info["estimate"] == "swing" and info["swing"] == 0.5 and sw.shape == R.shape
    assert info["top_mean_after"] != pytest.approx(info["top_mean_before"])
    sh, info = C.estimate_rows(R, F, {})                           # nothing named: the shrinkage, as before
    ref, _ = C.shrink_rows(R)
    assert info["estimate"] == "shrunk" and np.array_equal(sh, ref) and "tau" in info
    assert C.roi_estimate_of({"roi_estimate": "swing"}) == ("swing", C.DEFAULT_SWING) and C.roi_estimate_of({"roi_estimate": "swing", "swing": 7})[1] == 1.0
    with pytest.raises(ValueError, match="unknown roi_estimate"):
        C.estimate_rows(R, F, {"roi_estimate": "median"})
    with pytest.raises(ValueError, match="simulated points"):
        C.estimate_rows(R, None, {"roi_estimate": "swing"})


def test_scaled_moves_the_mean_and_keeps_the_rows_shape():
    R, F, _ = world(worlds=1000)
    R = R.copy()
    R[0] = -1.0; R[0, :3] = 2000.0                                 # three first places worth everything: the best raw mean, the least believable
    out, info = C.scale_rows(R)
    assert info["tau"] > 0 and info["centre"] is not None
    assert np.array_equal(out <= -1.0 + 1e-6, R <= -1.0)           # it loses the fee in exactly the worlds it lost
    paid = R[0] > -1.0
    assert np.allclose((1 + out[0, paid]) / (1 + R[0, paid]), (1 + out[0, paid][0]) / (1 + R[0, paid][0]), rtol=1e-4)   # one factor per row
    m = out.mean(axis=1)
    assert int(np.argmax(R.mean(axis=1))) == 0 and m[0] < np.percentile(m, 90)      # the three firsts no longer lead
    shrunk, _ = C.shrink_rows(R)
    assert (shrunk[0] <= -0.999).mean() < (R[0] <= -1.0).mean()    # the pool blend pays it in worlds it lost; scaled does not
    assert (out[0] <= -0.999).mean() == (R[0] <= -1.0).mean()
    named, info2 = C.estimate_rows(R, F, {"roi_estimate": "scaled"})
    assert np.array_equal(named, out) and info2["estimate"] == "scaled"


def test_scaled_ranks_the_truly_better_lineups_and_a_never_paid_row_does_not_carry_the_pool():
    R, F, med = world(worlds=1000)
    R = R.copy(); R[:3] = -1.0                                     # the pool holds rows never paid in these worlds
    out, info = C.scale_rows(R)
    top = np.argsort(-out.mean(axis=1))[:20]
    assert np.median(med[top]) > np.percentile(med, 90)            # the top of the estimate is the top of the pool's medians
    assert info["centre"] > -0.9                                   # not dragged to the never-paid row's -100%


def test_scaled_with_nothing_to_tell_lineups_apart_gives_every_row_the_centre_mean():
    rng = np.random.default_rng(3)
    R = np.where(rng.random((60, 400)) < 0.2, 4.0, -1.0)            # the same lineup sixty times over
    out, info = C.scale_rows(R)
    if info["tau"] == 0.0:
        assert np.ptp(out.mean(axis=1)) < 1e-4 and abs(out.mean() - info["centre"]) < 1e-4
    else:                                                           # a little spread found by chance: every row is still pulled most of the way
        assert np.ptp(out.mean(axis=1)) < 0.5 * np.ptp(R.mean(axis=1))
