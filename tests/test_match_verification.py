"""Independent checks for calibration and the controlled teacher-forced arms."""
import numpy as np
import pytest

from benchmarks import matched_quality as matched
from luckyroute import mass_guard
from scripts import match_verification as mv


def test_equal_scores_at_boundary_favor_lower_id():
    hot = np.array([False, True, False])
    keys = np.array([[5., 4., 0.], [0., 4., 5.]], dtype=np.float32)
    curve = mass_guard.frontier(keys, np.ones_like(keys), hot, 1)
    np.testing.assert_array_equal(mv._crossing_steps(keys, hot, curve, 2), [1001, 1000])
    keys[:, :] = 5.
    curve = mass_guard.frontier(keys, np.ones_like(keys), hot, 1)
    np.testing.assert_array_equal(mv._crossing_steps(keys, hot, curve, 2), [1])


def test_random_grid_sweep_versus_direct_union():
    rng = np.random.default_rng(20261229)
    width, k = 4, 3
    hot = np.array([True, False, True, False, False, True, False, True])
    for _ in range(10):
        keys = rng.integers(0, 6, size=(width * 2, len(hot))).astype(np.float32)
        scores = rng.random(keys.shape).astype(np.float32)
        curve = mass_guard.frontier(keys, scores, hot, k)
        steps = mv._crossing_steps(keys, hot, curve, width)
        counts = np.bincount(steps, minlength=len(mv.GRID) + 1)
        counts = (counts.sum() - counts.cumsum())[:-1]
        limits = mass_guard.critical_thresholds(curve, len(hot), width)
        res = mv.match(limits, counts, .25, .2)
        # Check every delta with a dense sort, independent of rank-gap algebra.
        adjusted = keys - mv.GRID.astype(np.float32)[:, None, None] * ~hot
        top = np.argsort(-adjusted, axis=-1, kind="stable")[:, :, :k]
        flags = (top[..., None] == np.arange(len(hot))).reshape(len(mv.GRID), 2, -1, len(hot))
        direct = (flags.any(axis=2) & ~hot).sum(axis=(1, 2))
        np.testing.assert_array_equal(counts, direct)
        for name in ("uniform", "uniform_match"):
            assert res[name]["union"] == direct[round(res[name]["delta"] * mv.SCALE)]


def test_bidirectional_matching_and_invalid_controls():
    limits = np.array([.05, .15, .30, .50, .70])
    counts = np.full(len(mv.GRID), len(limits), dtype=np.int64)
    counts[100:], counts[250:], counts[600:], counts[1200:] = 3, 2, 1, 0
    res = mv.match(limits, counts, .25, .2)
    assert res["uniform_match"] == {"delta": .1, "union": res["mass_guard"]["union"]} == {"delta": .1, "union": 3}
    assert res["mass_match"] == {"tau": .3, "union": res["uniform"]["union"]} == {"tau": .3, "union": 2}
    for c, delta, tau in [(counts[:-1], .1, .2), (counts+1, .1, .2),
                          (counts, .1234, .2), (counts, .1, 1), (counts, .1, np.nan)]:
        with pytest.raises(ValueError):
            mv.match(limits, c, delta, tau)
    for invalid in [np.nan, -1, 1.1]:
        with pytest.raises(ValueError):
            mv.match(np.where(limits == .05, invalid, limits), counts, .1, .2)


def test_matched_uniform_recovery_preserves_each_prefix_and_exact_overlap():
    rng = np.random.default_rng(754)
    plan = mv.read()
    hot = np.arange(24) % 2 == 1
    g = rng.uniform(.01, 1., (48, len(hot))).astype(np.float32)
    z = g + rng.uniform(-.4, .4, size=len(hot)).astype(np.float32)
    outputs = {name: matched.route(np, name, z, g, hot, 0., 1., plan["mass_guard"]["tau"], plan=plan)
               for name in matched.MODES}
    exact = mass_guard.membership(outputs["exact"], len(hot))
    for name in ("uniform", "uniform_match"):
        a, b = outputs[name], outputs[name + "_recover"]
        before, after = (mass_guard.visible_prefix(ids, len(hot), mv.WIDTH) & ~hot for ids in (a, b))
        np.testing.assert_array_equal(before, after)
        old, new = (mass_guard.membership(ids, len(hot)) for ids in (a, b))
        assert ((old & exact) <= new).all() and ((new & ~exact) <= old).all()
        assert (new & ~old).any()

