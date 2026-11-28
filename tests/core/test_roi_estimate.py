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
