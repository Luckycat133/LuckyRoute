"""Small offline optima and adversarial cases for priced causal reuse."""
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute import priced_reuse as router


def _oracle(z, g, hot, k, fee, power=0):
    """Enumerate every feasible set independently of the online algorithm."""
    native = np.argsort(-z, axis=1, kind="stable")[:, :k]
    options = []
    for row, scores, exact in zip(z, g, native):
        allowed = sorted(set(exact) | set(np.flatnonzero(hot)))
        terms = []
        for option in combinations(allowed, k):
            if power:
                denominator = scores[exact].sum()
                loss = sum((scores[j]/denominator)**power for j in exact if j not in option)
            else:
                loss = row[exact].sum() - sum(row[j] for j in option)
            terms.append((set(j for j in option if not hot[j]), loss))
        options.append(terms)
    return min(sum(cost for _, cost in path) + fee*len(set().union(*(s for s, _ in path)))
               for path in product(*options))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_offline_objectives(k):
    rng = np.random.default_rng(311)
    for _ in range(18):
        z = rng.integers(-2, 5, (3, k+2)).astype(float)
        g = rng.integers(1, 8, z.shape).astype(float)
        hot = rng.permutation(k+2) < k
        price = rng.integers(0, 9).item() / 4
        optimum = _oracle(z, g, hot, k, price)
        d = router.residual_price(z, hot, k, price, 3)
        c = router.certificate(z, hot, d, price, 3)
        assert c["lower"][0] <= optimum <= c["objective"][0] <= (k+1) * c["lower"][0]
        for power in (1, 2):
            lower = _oracle(z, g, hot, k, price, power)
            d = router.omission(z, g, hot, k, price, 3, power=power)
            assert d.charge.sum() == pytest.approx(lower)
            loads = len(set(d.ids.flat) - set(np.flatnonzero(hot)))
            paid = price*loads
            for row, original, chosen in zip(g, d.native, d.ids):
                paid += sum((row[j]/row[original].sum())**power for j in original if j not in chosen)
            assert lower - 1e-12 <= paid <= 2*lower + 1e-12


@pytest.mark.parametrize("k", [1, 2, 4, 6])
def test_limit_is_tight_even_against_the_offline_optimum(k):
    # First lose one unit between k omissions. Every omitted ID accrues
    # one unit. A small next-row benefit triggers k full-priced loads.
    eps = 2.**-20
    z = np.array([[1.]*(2*k-1)+[0.], [2*eps]*k+[0.]*k])
    hot = np.arange(2*k) >= k
    result = router.residual_price(z, hot, k, 1+eps, 2)
    c = router.certificate(z, hot, result, 1+eps, 2)
    never_load = 1+2*k*eps  # Upper bound on offline optimum.
    assert c["objective"][0] / never_load > k+1-1e-4
    assert c["objective"][0] <= (k+1)*c["lower"][0]


def test_omission_tie_waits_and_restarts_at_block_boundary():
    z = np.tile([3., 2., 1.], (6, 1))
    hot = np.array([False, True, True])
    result = router.omission(z, np.ones_like(z), hot, 2, 1., 3)
    assert result.ids.tolist() == [[1, 2], [1, 2], [0, 1]] * 2
    assert np.all(result.charge[:, 1] == 0)
    assert np.array_equal(result.charge[:, 0], [.5, .5, 0]*2)


@pytest.mark.parametrize("carry", [False, True])
@pytest.mark.parametrize("power", [0, 1, 2])
def test_every_prefix_and_order(carry, power):
    rng = np.random.default_rng(410)
    hot = np.arange(9) < 4
    z = rng.normal(size=(16, 9))
    g = rng.random(z.shape)

    def run(start, stop, width):
        if power:
            return router.omission(z[start:stop], g[start:stop], hot, 3, .33, width,
                                   power=power, carry=carry)
        return router.residual_price(z[start:stop], hot, 3, .33, width, carry=carry)
    full = run(0, 16, 8)
    assert np.all(np.diff(np.take_along_axis(z, full.ids, axis=1), axis=1) <= 0)
    for start in (0, 8):
        for width in range(1, 9):
            prefix = run(start, start+width, width)
            for whole, part in zip(full, prefix):
                np.testing.assert_array_equal(whole[start:start+width], part)


def test_reject_overspent_charge_and_bad_inputs():
    a = np.array([[3., 2., 1.], [3., 2., 1.]])
    h = np.array([False, True, True])
    for price in (True, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            router.residual_price(a, h, 2, price, 2)
    for mask in (~h, h.astype(int), h[:2]):
        with pytest.raises(ValueError):
            router.omission(a, a, mask, 2, 1., 2)
    with pytest.raises(ValueError):
        router.omission(a, a*0, h, 2, 1., 2)
    d = router.residual_price(a, h, 2, 1., 2)
    d.charge[1, 0] += 1.
    with pytest.raises(ValueError, match="overspent"):
        router.certificate(a, h, d, 1., 2)
