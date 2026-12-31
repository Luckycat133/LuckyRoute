import numpy as np
import pytest

from luckyroute import mass_guard
from luckyroute.paid_guard import select_paid


def _oracle_select_paid(keys, scores, resident, k, threshold, width):
    """Direct sequential simulation with dense probability vectors."""
    rows = []
    for t, (z, g) in enumerate(zip(keys, scores)):
        if t % width == 0:
            paid = set()
        order = sorted(range(len(z)), key=lambda i: (-float(z[i]), i))
        original = order[:k]
        exact = set(original)
        keep = {e for e in exact if resident[e] or e in paid}
        unpaid = [e for e in original if e not in keep]
        spare = [e for e in order[k:] if resident[e]]
        p = np.zeros(len(z))
        p[original] = g[original]
        if p.sum() > 0:
            p /= p.sum()
            for j in range(len(unpaid) + 1):
                cand = keep | set(unpaid[:j]) | set(spare[:len(unpaid)-j])
                if len(cand) != k:
                    continue
                q = np.zeros(len(z))
                q[list(cand)] = g[list(cand)]
                if q.sum() > 0 and np.abs(q/q.sum() - p).sum() / 2 <= threshold + 1e-12:
                    break
        else:
            cand = exact
        rows.append([e for e in order if e in cand])
        paid.update(e for e in cand if not resident[e])
    return np.asarray(rows)


def test_strict_gain_example():
    keys = np.array([[1., 0., 3., 2., 0.], [1., 0., 2., 0., 3.]])
    scores = np.ones_like(keys)
    resident = np.array([True, True, False, False, False])
    got = select_paid(keys, scores, resident, 2, .51, 2)
    assert got.tolist() == [[2, 0], [2, 0]]
    front = mass_guard.frontier(keys, scores, resident, 2)
    parallel = mass_guard.select(keys, front, .51, 2)
    assert parallel.tolist() == [[2, 0], [4, 2]]


@pytest.mark.parametrize("width", [1, 2, 3, 8])
def test_oracle_and_union_prefix(width):
    rng = np.random.default_rng(7)
    for k in (1, 3, 5, 8):
        for n_hot in (0, 2, 4, 8):
            for tau in (0., .231, .517, .9):
                keys = rng.integers(-2, 4, (width*3, 8)).astype(float)
                scores = rng.random(keys.shape)
                scores[scores < .1] = 0
                scores[1, :] = 0.
                hot = rng.permutation(8) < n_hot
                got = select_paid(keys, scores, hot, k, tau, width)
                expected = _oracle_select_paid(keys, scores, hot, k, tau, width)
                np.testing.assert_array_equal(got, expected)
                front = mass_guard.frontier(keys, scores, hot, k)
                parallel = mass_guard.select(keys, front, tau, width)
                a, b = (mass_guard.visible_prefix(ids, 8, width) for ids in (got, parallel))
                assert not (a & ~b & ~hot).any()
                # Truncating a suffix cannot affect earlier positions.
                for i in range(1, width):
                    prefix = select_paid(keys[:i], scores[:i], hot, k, tau, i)
                    np.testing.assert_array_equal(got[:i], prefix)


def test_invalid_inputs():
    scores = np.ones((3, 5))
    hot = np.ones(5, dtype=bool)
    for threshold, width in [(1., 3), (0., 2), (np.nan, 1), (.2, 0)]:
        with pytest.raises(ValueError):
            select_paid(scores, scores, hot, 2, threshold, width)
