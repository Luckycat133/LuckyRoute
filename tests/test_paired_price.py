from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from luckyroute import paired_price as paired
from scripts import audit_paired_price as audit


def test_exact_inequalities_and_rounding_direction():
    for k in range(3, 17):
        rule = paired.schedule(k)
        assert rule.verify() >= 56
        assert (k < rule.ratio < audit.finite.schedule(k, k+2).ratio)
        with pytest.raises(ValueError):
            paired.Schedule(k, rule.ratio-F(1, 1 << 32)).verify()
    assert paired.schedule(6).verify() == 248
    assert paired.schedule(6).ratio == F(14497376353, 2147483648)
    for k in (True, 2, 17, 3.):
        with pytest.raises(ValueError):
            paired.schedule(k)


def test_every_prefix_and_invariance_under_a_suffix_change():
    rng = np.random.default_rng(1369)
    for k, tie in product((3, 4, 6, 8, 16), (True, False)):
        width = k+2
        fee = 1.5 if tie else .19
        z = rng.normal(size=(16*width, 3*k))
        if tie:
            z = np.round(z*2)/2
        hot = np.arange(3*k) < k
        result = paired.route(z, hot, k, fee)
        audit.check_prefixes(z, hot, k, fee, result, float(paired.schedule(k).ratio))
        assert np.array_equal(paired.route(z, hot, k, 0).ids, result.native)
        t = np.arange(len(z)) % width
        for end in (1, 2, width-1):
            other = z.copy()
            other[t >= end] *= -5
            alt = paired.route(other, hot, k, fee)
            for old, new in zip(result, alt):
                assert np.array_equal(old[t < end], new[t < end])


def test_pricing_and_full_reservation_release():
    k = 6
    plan = paired.schedule(k)
    x, z = float(plan.first/plan.ratio), float(plan.cumulative/plan.ratio)
    hot = np.arange(2*k) >= k
    keys = np.zeros((8, 2*k))
    keys[:, :k] = 10.
    keys[0, :k] = .2
    keys[1, :k] = .04
    result = paired.route(keys, hot, k, 1.)
    np.testing.assert_allclose(result.charge[:2, 0], [.2, .04])
    np.testing.assert_allclose(result.charge[2], (1-.24)/k)
    assert not result.charge[3:].any()
    keys[:2, :k] = x*.99
    result = paired.route(keys, hot, k, 1.)
    np.testing.assert_allclose(result.charge[1], z-x*.99)
    assert not result.charge[2:].any()


@pytest.mark.parametrize("k", [3, 6])
def test_unreduced_lp_independent_of_breakpoint_enumeration(k):
    """Allow heterogeneous first charges and positive losses on purchase rows.

    Check all overlap counts for k=3, and additionally the tight purchase
    counts for k=6. In each of three omission categories the same charge
    limits apply to every ID. A maximizing assignment takes identical
    charges there, or uses no such IDs if their deficit would be negative.
    """
    scipy = pytest.importorskip("scipy.optimize")
    plan = paired.schedule(k)
    r, x, z = map(float, (plan.ratio, plan.first, plan.cumulative))
    d = r-k
    # u,v = scaled losses; a,b = charges on first-only/second-only;
    # c,e = charges on both; f = first charge of a later purchase.
    peak = -np.inf
    for h, l in product(range(k+1) if k == 3 else (0, 1), repeat=2):
        for p in range(min(l, k-h)+1):
            for o in range(min(k-h-p, k-l)+1):
                first, second = k-h-p-o, k-l-o
                for i, j, m in product({first, 0}, {second, 0}, {o, 0}):
                    matrix = [
                        [-1, 0, 1, 0, 0, 0, 0], [-1, 0, 0, 0, 1, 0, 0],
                        [-1, 0, 0, 0, 0, 0, 1], [0, -1, 0, 1, 0, 0, p],
                        [0, -1, 0, 0, 0, 1, p], [0, 0, 0, 0, 1, 1, 0],
                    ]
                    cost = [k*(1-1/r)]*2 + [-i, -j, -m, -m, -k*p]
                    lp = scipy.linprog(cost, A_ub=matrix, b_ub=[h*x]*3+[l*z]*2+[z],
                                        bounds=[(0, None)]*2+[(0, a) for a in (x, z, x, z, x)],
                                        method="highs")
                    assert lp.success
                    excess = -lp.fun - (i+j+m)*d - k*(h*(x-1) + l*(z-1))
                    peak = max(peak, excess)
    assert abs(peak) < 1.e-8

