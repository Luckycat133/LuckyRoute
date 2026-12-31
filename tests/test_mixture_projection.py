"""Independent dense and exhaustive checks for probability projection."""
from itertools import combinations

import numpy as np
import pytest

from luckyroute.mixture_projection import RULES, coefficients, critical_fees, select


def dense(ids, values, size):
    result = np.zeros((len(ids), size))
    np.put_along_axis(result, ids, values, -1)
    return result


def native_probabilities(keys, score, k):
    ids = np.argsort(-keys, kind="stable")[:, :k]
    p = dense(ids, np.take_along_axis(score, ids, -1), keys.shape[1])
    return ids, p / p.sum(-1, keepdims=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rule", RULES)
def test_coefficients_against_dense(dtype, rule):
    rng = np.random.default_rng(43)
    x = rng.uniform(0.01, 3., (40, 10)).astype(dtype)
    ids, p = native_probabilities(rng.normal(size=x.shape), x, 4)
    selected = rng.normal(size=x.shape).argsort(axis=1)[:, :4]
    selected[:5] = ids[:5, ::-1]
    out, tv = coefficients(ids, x, selected, rule)
    q = dense(selected, out, 10)
    on = dense(selected, 1., 10) > 0
    u = np.sum(p * ~on, axis=1, keepdims=True)
    raw = x * on
    if rule == "gate":
        target = raw/raw.sum(-1, keepdims=True)
    else:
        if rule == "uniform":
            raw = on.astype(float)
        if rule == "substitutes":
            raw = raw * (p == 0)
        denom = raw.sum(axis=1, keepdims=True)
        target = p*on + u*raw/np.where(denom, denom, 1.)
        np.testing.assert_allclose(tv, u[:, 0], atol=2e-7)
    assert out.dtype == dtype and np.all(out >= 0)
    np.testing.assert_allclose(q, target, atol=2e-7)
    np.testing.assert_allclose(q.sum(1), 1., atol=2e-7)
    np.testing.assert_allclose(tv, 0.5*np.abs(q-p).sum(1), atol=2e-7)
    # Pythagoras for every other point on this support.
    opt = p*on + u*on/4
    np.testing.assert_allclose(((q-p)**2).sum(1),
                               ((q-opt)**2).sum(1)+((p-opt)**2).sum(1), atol=2e-7)


@pytest.mark.parametrize("cap", [0., 0.235, 0.5, 1.])
def test_single_row_selection_minimizes_over_every_support(cap):
    e, k, n = 9, 4, 32
    rng = np.random.default_rng(5)
    keys = rng.normal(size=(n, e))
    score = rng.uniform(0.01, 3., size=keys.shape)
    native, p = native_probabilities(keys, score, k)
    hot = np.arange(e) % 2 == 1
    for fee in (0., 0.005, 0.032, 0.16, 0.5, 2.):
        opt = np.full(n, np.inf)
        for support in combinations(range(e), k):
            on = np.zeros(e, dtype=bool)
            on[list(support)] = True
            missing = p[:, ~on].sum(1, keepdims=True)
            candidate = on*(p+missing/k)
            cost = ((candidate-p)**2).sum(1) + fee*(on & ~hot).sum()
            opt = np.minimum(opt, np.where(missing[:, 0] <= cap+1e-14, cost, np.inf))
        ids = select(keys, score, hot, k, fee, 1, cap)
        q, tv = coefficients(native, score, ids)
        assert np.all(tv <= cap + 1.e-14)
        cost = ((dense(ids, q, e)-p)**2).sum(1)+fee*(~hot[ids]).sum(1)
        np.testing.assert_allclose(cost, opt, atol=1.e-14)


def test_prefix_union_threshold_and_recovery():
    rng = np.random.default_rng(16)
    z = rng.integers(-2, 4, (64, 13)).astype(float)
    g = rng.integers(1, 6, z.shape).astype(float)
    hot = np.arange(13) < 6
    native, _ = native_probabilities(z, g, 6)
    for cap in (0., 0.31, 1.):
        critical = critical_fees(z, g, hot, 6, 8, cap)
        for fee in (0., 0.05, 0.25, *np.unique(critical[np.isfinite(critical)])):
            first = select(z, g, hot, 6, fee, 1, cap)
            route = select(z, g, hot, 6, fee, 8, cap)
            seen = dense(first, 1, 13).reshape(-1, 8, 13).cumsum(1).reshape(-1, 13)
            expected = (seen > 0) & ~hot & (dense(native, 1, 13) > 0)
            actual = (dense(route, 1, 13) > 0) & ~hot
            assert np.array_equal(actual, expected)
            assert actual.reshape(-1, 8, 13).any(1).sum() == np.sum(critical > fee)
            assert np.all(coefficients(native, g, route)[1] <= cap + 1.e-14)


def test_zero_refill_unchanged_and_invalid_cases():
    s = np.array([[3., 1., 0., 0.]])
    ids, alt = np.array([[0, 1]]), np.array([[0, 2]])
    for mode in RULES:
        assert np.array_equal(coefficients(ids, s, ids, mode)[0], [[.75, .25]])
        assert np.isfinite(coefficients(ids, s, alt, mode)[0]).all()
    assert np.array_equal(coefficients(ids, s, alt, "substitutes")[0], [[.75, .25]])
    for bad in (np.array([[0, 0]]), np.array([[0, -1]]), np.array([[4, 1]]), ids.astype(float)):
        with pytest.raises(ValueError):
            coefficients(ids, s, bad)
    with pytest.raises(ValueError):
        coefficients(ids, s*0., ids)
    with pytest.raises(ValueError):
        select(s, s, np.array([True, False, False, False]), 2, .1, 1)
    for fee in (-1., False, np.nan, np.inf):
        with pytest.raises(ValueError):
            select(s, s, np.ones(4, bool), 2, fee, 1)
