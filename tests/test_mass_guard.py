"""Direct set enumeration and dense probability oracles for the mass constraint."""
import numpy as np
import pytest

from luckyroute.mass_guard import critical_thresholds, frontier, match_union, select


def reference(z, g, hot, k, threshold, paid):
    order = list(np.argsort(-z, kind="stable"))
    exact = order[:k]
    cold_ids = [e for e in exact if not hot[e]]
    residents = [e for e in order if hot[e]]

    def distribution(s):
        p = np.zeros(len(g))
        p[s] = g[s]
        return p / p.sum()

    def tv(candidate):
        if set(candidate) == set(exact):
            return 0.
        if g[exact].sum() == 0:
            return np.inf
        if g[candidate].sum() == 0:
            return 1.
        return np.abs(distribution(candidate) - distribution(exact)).sum() / 2.

    distances = []
    for j in range(len(cold_ids) + 1):
        proposal = cold_ids[:j] + residents[:k-j]
        distances.append(tv(proposal) if len(proposal) == k else np.inf)
    count = next(i for i, v in enumerate(distances) if v <= threshold)
    paid.update(cold_ids[:count])
    result = [e for e in order if hot[e] or (e in paid and e in exact)][:k]
    assert tv(result) <= threshold + 1e-12
    return result, distances


def test_frontier_and_block_cost_survival_identity():
    rng = np.random.default_rng(680)
    for k in (1, 3, 5, 7):
        for h in range(8):
            z = rng.integers(-3, 5, size=(8, 7)).astype(float)
            g = rng.uniform(.01, 1., size=z.shape)
            hot = rng.permutation(7) < h
            curve = frontier(z, g, hot, k)
            limits = critical_thresholds(curve, z.shape[-1], 4)
            for threshold in (0., .1, .25, .4, .75, .9999):
                ids = select(z, curve, threshold, 4)
                cost = 0
                for i, row in enumerate(ids):
                    if i % 4 == 0:
                        paid = set()
                    correct, tv = reference(z[i], g[i], hot, k, threshold, paid)
                    np.testing.assert_allclose(curve.tv[i, :len(tv)], tv, atol=1e-12)
                    assert all(b <= a + 1e-12 for a, b in zip(tv, tv[1:]))
                    assert correct == row.tolist()
                    if i % 4 == 3:
                        cost += len(paid)
                assert (limits > threshold).sum() == cost
            for target in (0, 1, 5, 20):
                threshold = match_union(limits, target)
                candidates = np.unique(np.r_[0., limits[limits < 1]])
                obj = lambda t: (abs(int((limits > t).sum()) - target), t)
                assert threshold == min(candidates, key=obj)


def test_zero_scores_and_paid_exact_recovery_are_causal():
    z = np.array([[5., 4., 3.]] * 4)
    g = np.array([[6., 4., 0.1], [1., 4., 1.], [1., 4., 1.], [0., 0., 0.]])
    hot = np.array([False, True, True])
    curves = frontier(z, g, hot, 2)
    ids = select(z, curves, .25, 2)
    assert ids.tolist() == [[0, 1], [0, 1], [1, 2], [0, 1]]
    assert select(z[:1], frontier(z[:1], g[:1], hot, 2), .25, 1).tolist() == [[0, 1]]
    assert match_union([np.inf, .3, .3, 1.], 3) == 0.
    with pytest.raises(ValueError):
        select(z, curves, 1., 2)
    with pytest.raises(ValueError):
        select(z, curves, .1, 3)
    with pytest.raises(ValueError):
        frontier(z, -g, hot, 2)


def test_zero_mass_candidate_keeps_the_frontier_monotone():
    # Adding the highest-key cold ID removes the only positive resident,
    # but the lower ranked cold ID carries all the original mass.
    z = np.array([[4., 3., 2., 1.]])
    g = np.array([[0., 1., 0., 1.]])
    hot = np.array([False, False, True, True])
    rows = frontier(z, g, hot, 2)
    np.testing.assert_array_equal(rows.tv, [[1., 1., 0.]])
    np.testing.assert_array_equal(select(z, rows, .9999, 1), [[0, 1]])
    np.testing.assert_array_equal(critical_thresholds(rows, 4, 1), [1., 1.])
