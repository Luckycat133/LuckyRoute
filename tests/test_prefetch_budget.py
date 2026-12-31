from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from luckyroute import block_cache, prefetch_budget as pf


def test_staging_abort_and_failed_retry():
    budget = pf.StagingBudget(3, Fraction(1, 2))
    first = budget.reserve([42])
    assert not first.experts
    budget.settle(first, range(5))
    assert budget.available == 2
    next_ = budget.reserve([8, 3, 4])
    assert next_.experts == (8, 3) and budget.available == 0
    with pytest.raises(RuntimeError):
        budget.reserve([])
    with pytest.raises(ValueError):
        budget.settle(pf.Reservation(next_.experts), [8, 3])
    with pytest.raises(ValueError):
        budget.settle(next_, [8, 8])
    assert budget.settled == pf.Cost(5, 0, 0)
    assert budget.cancel(next_) == pf.Cost(0, 0, 2)
    with pytest.raises(ValueError):
        budget.cancel(next_)
    assert not budget.reserve([5]).experts
    assert budget.settled == pf.Cost(5, 0, 2)


@pytest.mark.parametrize("capacity,rate", [(1, .1), (True, Fraction(0)), (-1, Fraction(0)), (1, Fraction(-1, 2))])
def test_staging_requires_exact_inputs(capacity, rate):
    with pytest.raises(ValueError):
        pf.StagingBudget(capacity, rate)


@pytest.mark.parametrize("bad", [[True], [1, 1], [-1], [1.1], ["bad"]])
def test_invalid_suggestions_do_not_consume_a_ticket(bad):
    budget = pf.StagingBudget(2, Fraction(1))
    with pytest.raises(ValueError):
        budget.reserve(bad)
    budget.settle(budget.reserve([]), [1])
    assert budget.reserve([np.int64(4)]).experts == (4,)


def test_charge_every_prefix_even_with_wrong_predictions():
    cases = ((), (1,), (0, 1, 2), (3, 4, 5), None)
    for rate in map(Fraction, ("0", "1/3", "2/5", "1")):
        for stream in product(cases, repeat=5):
            b = pf.StagingBudget(2, rate)
            total = demand = waste = covered = 0
            for need in stream:
                prefix_cap = int(demand * rate)
                r = b.reserve([1, 2, 0])
                assert len(r.experts) + waste <= prefix_cap
                assert b.available >= 0
                row = b.cancel(r) if need is None else b.settle(r, need)
                got = set(need or ())
                paid = set(r.experts)
                demand += len(got)
                covered += len(paid & got)
                waste += len(paid - got)
                total += len(paid | got)
                assert row.exposed == len(got - paid)
                assert b.settled.total == total
                assert b.settled == pf.Cost(demand, covered, waste)
                assert waste <= rate * demand


def test_lfu_matches_mandatory_cache():
    rng = np.random.default_rng(150)
    for decay in (.96, 1., .01):
        for _ in range(4):
            a = rng.random((121, 6, 25)) < .08
            hot = rng.random((6, 25)) < .72
            states = pf.lfu_residents(a, hot, decay)
            assert np.array_equal(states[0], hot)
            assert np.all(states.sum(axis=-1) == hot.sum(axis=-1))
            assert not (a[:-1] & ~states[1:]).any()
            assert np.array_equal((a & ~states).sum(axis=-1), block_cache.replay(a, hot, decay=decay)["lfu"])


def test_no_future_votes_or_cache_information():
    a = np.random.default_rng(8).random((12, 3, 19)) < .32
    initial = np.ones(a.shape[1:], bool)
    initial[:, :2] = False
    f, w = pf.history_scores(a, 5)
    assert not f[0].any() and not w[0].any()
    for t, layer in product(range(len(a)), (1, 2)):
        b = a.copy()
        b[t+1:] = False
        b[t, layer:] = False
        m = pf.lfu_residents(a, initial)
        n = pf.lfu_residents(b, initial)
        assert np.array_equal(m[:t+1], n[:t+1])
        u, v = pf.history_scores(b, 5)
        assert np.array_equal(f[t, :layer], u[t, :layer])
        assert np.array_equal(w[t, :layer], v[t, :layer])
        assert np.array_equal(f[t, layer-1], a[max(0, t-5):t, layer].sum(axis=0))
        z = np.zeros(19, dtype=int)
        q = a[t, layer-1]
        for j in range(max(0, t-5), t):
            r = a[j, layer-1]
            z += a[j, layer] * (256 * (q & r).sum() // max(1, (q | r).sum()))
        assert np.array_equal(z, w[t, layer-1])

