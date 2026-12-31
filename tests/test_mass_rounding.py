from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from luckyroute import mass_rounding as mr


@pytest.mark.parametrize("w", (1, 2, 3, 4, 8, 16))
def test_tight_cases_and_finite_ratio(w):
    r = 1/(1-F(w-1, w)**w)
    assert mr.ratio(w) == r
    cost = np.full((1, w, 2), 1./w)
    cost[0, -1, 0] = 1.
    q = mr.survival(cost, 1., w)
    total = 1-q+(q*cost).cumsum(1)
    expected = float(r)*np.minimum(1., cost.cumsum(1))
    np.testing.assert_allclose(total, expected, atol=1e-14)
    np.testing.assert_allclose(q[:, -1], 0., atol=1e-14)
    d = mr.deterministic_ratio(w)
    assert 1 <= d < 2
    assert sum(d**(-i) for i in range(1, w+1)) <= 1
    if w > 1:
        assert sum((d-F(1, 2**32))**(-i) for i in range(1, w+1)) > 1


@pytest.mark.parametrize("w", (1, 2, 3, 4, 5))
def test_all_small_rent_prefixes(w):
    grid = [0, 1, 2, 3, 4, 5, 12]
    cost = np.asarray(list(product(grid, repeat=w)))[..., None]
    fee = 4
    # Product formula is independent of the conditional-hazard implementation.
    p = np.maximum(1-cost/fee, 0.).cumprod(1)
    a = float(F(w-1, w)**w)
    expected = np.maximum(0, (1-a/np.where(p > 0, p, 1.))/(1-a))
    expected[p == 0] = 0
    for mode, bound in (("random", mr.ratio(w)), ("deterministic", mr.deterministic_ratio(w)),
                        ("cumulative", 2)):
        q = mr.survival(cost, fee, w, mode=mode)
        if mode == "random":
            np.testing.assert_allclose(q, expected, atol=1e-14)
        assert (np.diff(q, axis=1) <= 0).all()
        assert np.all((q >= 0) & (q <= 1))
        actual = fee*(1-q)+(q*cost).cumsum(1)
        offline = np.minimum(fee, cost.cumsum(1))
        assert (actual <= float(bound)*offline + 1e-13).all()


def test_systematic_marginals_all_prefix_counts_and_range():
    # Integer hundredths, so midpoint integration is exact here.
    p = np.array([[.9, .6, .4, .1], [1., .5, .25, .05], [0., 0., .6, .88]])
    u = np.broadcast_to(((np.arange(100)+.5)/100)[:, None], (100, len(p)))
    x = mr.systematic(np.broadcast_to(p, (100,)+p.shape), u)
    np.testing.assert_allclose(x.mean(0), p, atol=1e-15)
    np.testing.assert_array_equal(x.cumsum(-1), np.floor(p.cumsum(-1)+u[..., None]))
    weights = np.array([.42, .39, .18, .01])
    assert np.all(np.ptp(x@weights, axis=0) <= weights[0]+1e-14)
    np.testing.assert_array_equal(mr.systematic(np.array([1., 0., 1.]), np.nextafter(1., 0.)),
                                  [True, False, True])


def test_sparse_and_dense_agree_on_reappearing_ids():
    rng = np.random.default_rng(44)
    shape = (15, 8, 10)
    offers = rng.uniform(size=shape)
    ids = np.argsort(offers, axis=-1)[..., :4]
    selected = np.take_along_axis(offers, ids, -1)
    dense = np.zeros_like(offers)
    np.put_along_axis(dense, ids, selected, axis=-1)
    for mode in ("random", "deterministic", "cumulative"):
        rates = mr._rates(selected, .84, 8, mode, positions=ids, experts=10)
        full = mr._rates(dense, .84, 8, mode)
        for compressed, ref in zip(rates, full):
            np.testing.assert_allclose(compressed, np.take_along_axis(ref, ids, -1))
        for balanced in (True, False):
            u = rng.random(ids.shape[:-1] if balanced else ids.shape)
            mask = mr.draw(rates, ids, selected, 10, u, balanced=balanced)
            new = np.zeros_like(offers)
            np.put_along_axis(new, ids, mask, axis=-1)
            assert np.all(new.sum(1) <= 1)


@pytest.mark.parametrize("balanced", (True, False))
def test_no_sensitivity_to_suffix_with_same_draws_and_no_cross_block_credit(balanced):
    hot = np.array([True, True, False, False, False])
    keys = np.array([[.4, .5, 1., .3, .21], [.3, .5, .4, .9, .25],
                     [.3, .9, .5, .21, .2], [.1, .5, .3, .6, .7]]*2)
    u = np.full((2, 4) if balanced else (2, 4, 2), .3)
    u[1] = 1-u[0]
    def call(z, fee, draws):
        return mr.route(z, z, hot, 2, fee, 4, draws, balanced=balanced)
    baseline = call(keys, .85, u)
    z2 = keys.copy()
    z2[2:4] = z2[2:4, ::-1]
    np.testing.assert_array_equal(call(z2, .85, u)[:2], baseline[:2])
    np.testing.assert_array_equal(call(keys[4:], .85, u[1:]), baseline[4:])
    np.testing.assert_array_equal(call(keys, 0, u), np.argsort(-keys)[:, :2])


def test_reject_incidental_casts_and_nonprobabilities():
    bad = (True, 1., 0, -1, 65)
    for n in bad:
        with pytest.raises(ValueError):
            mr.ratio(n)
    for value in (np.inf, np.nan, -.1):
        with pytest.raises(ValueError):
            mr.survival(np.array([[[value]]]), 1., 1)
        with pytest.raises(ValueError):
            mr.systematic([value], .2)
    with pytest.raises(ValueError):
        mr.systematic([.1], 1.)
    with pytest.raises(ValueError):
        mr.survival(np.ones((2, 1, 2)), 1., 2)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_every_short_offer_and_advice_sequence(width):
    # Every history of prices and arbitrary binary advice, including hostile
    # recommendations to buy absent or worthless experts.
    pairs = list(product((0., .01, .25, .5, .9, 1., 2.), (0, 1)))
    data = np.array(list(product(pairs, repeat=width)))
    costs = data[..., :1]
    answers = data[..., 1:].astype(bool)
    for mode, advice in (("project", answers), ("project", None), ("delay", None)):
        q = mr.survival(costs, 1., width, mode=mode, advice=advice)
        old = np.concatenate((np.ones_like(q[:, :1]), q[:, :-1]), axis=1)
        assert (q <= old).all() and (0 <= q).all()
        assert np.all(q[costs == 0] == old[costs == 0])
        rent = np.cumsum(q*costs, axis=1)
        opt = np.minimum(1., costs.cumsum(axis=1))
        assert np.all(1-q+rent <= float(mr.ratio(width))*opt+1e-12)


@pytest.mark.parametrize("w", (1, 2, 4, 8, 16))
def test_lower_bound_via_independent_fractional_program(w):
    # Optimal fractional buying policy on the w fixed sequences that stop
    # after a short prefix or charge one at the last offer. This program
    # uses no rule-specific transition, cap formula or dual certificate.
    scipy = pytest.importorskip("scipy.optimize")
    cost = np.r_[np.full(w-1, 1./w), 1.]
    # Variables q_t (unbought mass) and trial ratio. C=1-q+sum c*q.
    monotone = np.diff(np.eye(w), axis=0)
    rows = np.tril(np.broadcast_to(cost, (w, w))) - np.eye(w)
    opt = np.minimum(1., cost.cumsum())
    ineq = np.block([[rows, -opt[:, None]], [monotone, np.zeros((w-1, 1))]])
    result = scipy.linprog(np.r_[np.zeros(w), 1.], A_ub=ineq,
                           b_ub=np.r_[-np.ones(w), np.zeros(w-1)],
                           bounds=[(0, 1)]*w+[(1, None)], method="highs")
    assert result.success and result.fun == pytest.approx(float(mr.ratio(w)), abs=2e-10)


@pytest.mark.parametrize("n", (1, 2, 4, 8))
def test_rent_allowance_matches_uniform_future_optimization(n):
    scipy = pytest.importorskip("scipy.optimize")
    r = float(mr.ratio(n+5))
    for s in (0., .18, .71, 1.):
        c = np.r_[np.full(n-1, (1-s)/n), 1.]
        # q_t, A. Maximize past rental debt subject to every prefix
        # against just this one future trajectory, plus possible stopping.
        rows = np.tril(np.broadcast_to(c, (n, n))) - np.eye(n)
        ineq = np.block([[rows, np.ones((n, 1))],
                         [np.diff(np.eye(n), axis=0), np.zeros((n-1, 1))]])
        result = scipy.linprog(np.r_[np.zeros(n), -1.], A_ub=ineq,
                               b_ub=np.r_[r*np.minimum(1., s+c.cumsum())-1, np.zeros(n-1)],
                               bounds=[(0, 1)]*n+[(None, None)], method="highs")
        assert result.success
        assert -result.fun == pytest.approx(mr._allowance(s, n, r), abs=2.e-10)


def test_bought_at_most_once_even_if_expert_temporarily_disappears():
    rng = np.random.default_rng(42)
    ids = np.array([[[0, 1], [1, 3], [4, 2], [0, 2]]])
    costs = rng.uniform(0, 1, size=ids.shape)
    dense = np.zeros((1, 4, 5))
    np.put_along_axis(dense, ids, costs, axis=-1)
    for mode in ("delay", "project"):
        sparse = mr._rates(costs, .9, 4, mode, positions=ids, experts=5)
        ref = mr.survival(dense, .9, 4, mode=mode)
        np.testing.assert_allclose(sparse.after, np.take_along_axis(ref, ids, -1), atol=1e-14)
    with pytest.raises(ValueError):
        mr.survival(dense, .9, 4, mode="project", advice=costs)
    with pytest.raises(ValueError):
        mr.survival(dense, .9, 4, mode="delay", advice=dense > .2)
