"""Small independent optima for finite-horizon pricing and the adversarial game."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute import finite_price as fp, priced_oracle as oracle, priced_reuse as pr
from scripts import audit_price_game as game


def brute(z, hot, k, price):
    # Enumerate cold purchases without folding singletons or any pruning.
    native = np.argsort(-z, kind="stable", axis=1)[:, :k]
    pool = set(native.ravel()) - set(np.flatnonzero(hot))
    resident = set(np.flatnonzero(hot))
    costs = []
    for n in range(len(pool)+1):
        for buy in combinations(pool, n):
            total = F(float(price))*n
            for row, ids in zip(z, native):
                options = resident.union(set(buy).intersection(ids))
                best = sorted((F(float(row[e])) for e in options), reverse=True)[:k]
                total += sum(F(float(row[e])) for e in ids)-sum(best)
            costs.append(total)
    return min(costs)


def reference_game(k, width, units):
    @lru_cache(None)
    def value(left, remaining, bought, rent, total):
        best = F(units*bought+rent, min(total, units)) if total else F(0)
        if not remaining or not left:
            return best
        # A zero row can be skipped. A buy at zero is dominated.
        for c in range(1, units+1):
            best = max(best, min(value(left-1, remaining-s, bought+s, rent+(0 if s else c),
                                       min(units, total+c)) for s in range(remaining+1)))
        return best
    return value(width, k, 0, 0, 0)


@pytest.mark.parametrize("k", (1, 2, 3))
def test_grid_against_ratio_tree(k):
    for w, m in product(range(1, 6), (1, 2, 3, 5)):
        r = game.grid_ratio(k, w, m)
        assert r == reference_game(k, w, m)
        assert game.excess(k, w, m, r) == 0
        assert game.excess(k, w, m, r-F(1, 1000)) > 0
        assert r <= fp.schedule(k, w).ratio


def test_exact_schedule_certificates():
    for k, width, flat in product((1, 2, 4, 6, 16), range(1, 18), (True, False)):
        plan = fp.schedule(k, width, flat=flat)
        assert len(plan.factors) == width
        assert plan.verify(k) <= 1
        if not flat:
            assert plan.ratio <= min(width, k+1)
    assert F(67696, 10000) < fp.schedule(6, 8).ratio < F(67697, 10000)
    assert fp.schedule(6, 8, flat=True).ratio == F(893, 128)
    with pytest.raises(ValueError):
        fp.Schedule(F(2), ((F(0), F(1)),)*2).verify(1)
    with pytest.raises(ValueError):
        fp.Schedule(F(2), ((F(1), F(1)),)).verify(2)


@pytest.mark.parametrize("k", (1, 2, 3, 4))
def test_exact_binary_cost_and_online_intervals(k):
    rng = np.random.default_rng(37+k)
    for w, dtype in product((1, 2, 3, 4, 8), (np.float32, np.float64)):
        for j in range(4):
            z = (rng.integers(-3, 6, (w, k+4)) if j%2 else rng.normal(size=(w, k+4))).astype(dtype)
            price = (0., .5, .21, 1.)[j]
            hot = rng.permutation(k+4) < k
            result = oracle.solve(z, hot, k, price)
            assert result.cost == brute(z, hot, k, price)
            assert result.leaves == result.branches + 1
            ids = result.ids
            native = np.argsort(-z, kind="stable", axis=1)[:, :k]
            assert all(len(set(y)) == k and set(y).issubset(set(x) | set(np.flatnonzero(hot)))
                       for x, y in zip(native, ids))
            for flat in (False, True):
                choices = fp.route(z, hot, k, price, w, flat=flat)
                c = pr.certificate(z, hot, choices, price, w)
                lo, hi = c["lower"][0], c["objective"][0]
                assert lo-1e-6 <= float(result.cost) <= hi+1e-6
                assert hi <= float(fp.schedule(k, w, flat=flat).ratio)*lo+5.e-6


def test_exhaustive_short_blocks():
    # All two-level key masks on two positions, including boundary ties.
    hot = np.array([False, False, True, True])
    for bits in product((0., 1.), repeat=8):
        z = np.array(bits).reshape(2, 4)
        assert oracle.solve(z, hot, 2, .875).cost == brute(z, hot, 2, .875)


def test_singleton_fold_and_shared_branch():
    hot = np.array([False, False, True, True])
    z = np.array([[2., 2., 2., 1.], [2., 2., 2., 1.]])
    # Buying either item saves both losses. Neither is forced on its own.
    opt = oracle.solve(z, hot, 2, 1.5)
    assert opt.branches > 0 and opt.cost == F(3, 2)
    z[1, 1] = 0.
    assert oracle.solve(z, hot, 2, 1.5).cost == brute(z, hot, 2, 1.5)


def test_prefix_invariance_in_batched_plans():
    rng = np.random.default_rng(324)
    z = rng.random((40, 32))
    hot = np.arange(32) >= 16
    out = fp.route(z, hot, 6, .2, 8)
    for i in range(40):
        changed = z.copy()
        changed[i:] = rng.random(changed[i:].shape)
        new = fp.route(changed, hot, 6, .2, 8)
        for a, b in zip(out, new):
            assert np.array_equal(a[:i], b[:i])


@pytest.mark.parametrize("k,w", [(0, 1), (True, 1), (1, 0), (1, 65)])
def test_invalid_inputs(k, w):
    with pytest.raises(ValueError):
        fp.schedule(k, w)



def test_prepaid_can_never_become_a_nonnative_substitute():
    hot = np.array([False, False, True, True])
    z = np.array([[10., 9., 0., 0.], [9., 10., 0., 0.]])
    # Only the first cold ID has been bought so far. For k=1 that ID
    # is unavailable as a replacement on the second row.
    opt = oracle.solve(z, hot, 1, 8., prepaid=(0,))
    assert opt.cost == 8 and opt.ids.ravel().tolist() == [0, 1]
    with pytest.raises(ValueError):
        oracle.solve(z, hot, 1, 1., prepaid=(2,))


def test_oracle_keeps_small_costs_and_binary_price_ties():
    hot = np.array([True, True, False])
    keys = np.array([[1e20, 0., .21], [1e20, 0., 0.]])
    # This loss disappears if summing row keys in floating point first.
    below = np.nextafter(.21, 0.)
    above = np.nextafter(.21, 1.)
    buy, skip = (oracle.solve(keys, hot, 2, p) for p in (below, above))
    assert buy.cost == F(below) and skip.cost == F(.21)
    assert buy.ids[0].tolist() == [0, 2] and skip.ids[0].tolist() == [0, 1]

