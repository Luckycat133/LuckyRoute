"""CPU-only property checks for the two prefix guards."""
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute import advice_guard as dual, priced_reuse, shadow_guard as shadow
from scripts import replay_advice


def _top(row, k):
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]


def _actions(row, hot, k):
    native = set(_top(row, k))
    return list(combinations(sorted(native | set(np.flatnonzero(hot))), k))


def _stream(seed=13):
    random = np.random.default_rng(seed)
    z = random.integers(-4, 12, (7, 6)).astype(np.float64)/8
    hot = np.arange(6) % 2 == 0
    candidates = [_actions(row, hot, 2) for row in z]
    sets = [np.array([choices[random.integers(len(choices))] for choices in candidates])
            for _ in range(2)]
    return z, hot, candidates, *sets


def _advance(history, y, hot, z, value, fee):
    purchases, total = history
    cold = {i for i in y if not hot[i]}
    return purchases | cold, total+value-sum(z[i] for i in y)+fee*len(cold-purchases)


def _optimum(prev, choices, hot, z, value, fee):
    future = {}
    for history, y in product(prev.items(), choices):
        bought, score = _advance(history, y, hot, z, value, fee)
        future[frozenset(bought)] = min(score, future.get(frozenset(bought), np.inf))
    return future


@pytest.mark.parametrize("flat", [True, False])
def test_all_prefixes_against_independent_dynamic_program(flat):
    accepted = dropped = 0
    for seed in range(36):
        z, hot, candidates, _, proposals = _stream(seed)
        fee = .375
        result = dual.route(z, hot, 2, fee, len(z), proposals, flat=flat)
        ratio = float(dual.finite_price.schedule(2, len(z), flat=flat).ratio)
        dp = {frozenset(): 0}
        history = set(), 0.
        for t, row in enumerate(z):
            target = sum(row[_top(row, 2)])
            dp = _optimum(dp, candidates[t], hot, row, target, fee)
            take = result.decision.ids[t]
            assert tuple(sorted(take)) in candidates[t]
            history = _advance(history, take, hot, row, target, fee)
            d = priced_reuse.Decision(*(x[:t+1] for x in result.decision))
            cert = priced_reuse.certificate(z[:t+1], hot, d, fee, t+1)
            assert history[1] == cert["objective"][0]
            assert history[1]+result.slack[t] <= ratio*cert["lower"][0]+1.e-10
            assert cert["lower"][0] <= min(dp.values())+1.e-10
            if result.accepted[t]:
                accepted += 1
                assert set(take) == set(proposals[t])
            else:
                dropped += 1
    assert accepted and dropped


@pytest.mark.parametrize("cap", [1., 1.25])
def test_projection_retains_most_feasible_ids_at_each_row(cap):
    for seed in range(30):
        z, hot, choices, reference, prop = _stream(seed)
        fee = .5
        route = shadow.route(z, hot, 2, fee, len(z), reference, prop, ratio=cap)
        ref = prev = (set(), 0.)
        for t, row in enumerate(z):
            target = sum(row[_top(row, 2)])
            ref = _advance(ref, reference[t], hot, row, target, fee)
            possible = []
            for y in choices[t]:
                seen, cost = _advance(prev, y, hot, row, target, fee)
                if cost+fee*len(ref[0]-seen) <= cap*ref[1]:
                    possible.append(len(set(y) & set(prop[t])))
            assert max(possible) == route.retained[t]
            take = route.ids[t]
            prev = _advance(prev, take, hot, row, target, fee)
            assert (route.objective[t], route.reference[t]) == (prev[1], ref[1])
            assert route.liability[t] == fee*len(ref[0]-prev[0])
            assert prev[1]+route.liability[t] <= cap*ref[1]


def test_advice_only_affects_future_after_a_difference():
    z, hot, _, ref, proposal = _stream()
    for fee in (0., .19, 1.):
        altered = z.copy()
        altered[4:] *= 3
        advice = proposal.copy()
        advice[4:] = ref[4:]
        a, b = [dual.route(x, hot, 2, fee, len(z), y) for x, y in
                ((z, proposal), (altered, advice))]
        assert np.array_equal(a.decision.ids[:4], b.decision.ids[:4])
        assert np.array_equal(a.decision.charge[:4], b.decision.charge[:4])
        left, right = [shadow.route(x, hot, 2, fee, len(z), ref, y) for x, y in
                       ((z, proposal), (altered, advice))]
        assert np.array_equal(left.ids[:4], right.ids[:4])


def test_shadow_liability_prevents_impossible_future_switch():
    # A cost-only check would allow renting at .75 in row 1 since the
    # reference spends 1. That leaves too little to buy in row 2.
    hot = np.array([True, False])
    z = np.array([[0., .75], [0., 2.]])
    ref = np.array([[1], [1]])
    prop = np.array([[0], [1]])
    ans = shadow.route(z, hot, 1, 1., 2, ref, prop)
    assert ans.ids.tolist() == [[1], [1]]
    assert ans.objective.tolist() == [1., 1.]
    assert ans.retained.tolist() == [0, 1]


def test_block_reset_is_exact_even_after_bad_advice():
    z, hot, _, ref, prop = _stream(28)
    twice = np.tile(z, (2, 1))
    hints = np.vstack((ref, prop))
    a = dual.route(twice, hot, 2, .21, len(z), hints)
    b = dual.route(z, hot, 2, .21, len(z), prop)
    assert np.array_equal(a.decision.ids[len(z):], b.decision.ids)
    ratio = float(dual.finite_price.schedule(2, len(z)).ratio)
    replay_advice.check_prefixes(twice, hot, .21, a, ratio, width=len(z))
    x = shadow.route(twice, hot, 2, .21, len(z), hints.copy(), hints)
    assert (x.retained == 2).all() and (x.liability == 0).all()


def test_reject_ineligible_and_nonsets():
    z, hot, _, ref, prop = _stream()
    for bad in (np.zeros_like(prop), prop.astype(float), prop+100, prop[:, :1],
                np.broadcast_to([3, 5], prop.shape)):
        with pytest.raises(ValueError):
            dual.route(z, hot, 2, .5, len(z), bad)
        with pytest.raises(ValueError):
            shadow.route(z, hot, 2, .5, len(z), ref, bad)
    for r in (True, 0.9, np.inf):
        with pytest.raises(ValueError):
            shadow.route(z, hot, 2, .5, len(z), ref, prop, ratio=r)



def test_simultaneous_limits_and_inadmissible_allowances():
    for seed in range(18):
        z, hot, _, _, prop = _stream(seed)
        w, fee = len(z), .5
        b = dual.route(z, hot, 2, fee, w)
        assert (np.diff(b.slack) >= 0).all()
        x = shadow.route(z, hot, 2, fee, w, b.decision.ids, prop,
                         ratio=1.125, extra_budget=b.slack)
        ratio = float(dual.finite_price.schedule(2, w).ratio)
        for t in range(1, w+1):
            cert = priced_reuse.Decision(*(a[:t] for a in b.decision))
            lower = priced_reuse.certificate(z[:t], hot, cert, fee, t)["lower"][0]
            cost = x.objective[t-1]+x.liability[t-1]
            assert cost <= min(1.125*x.reference[t-1], ratio*lower+1.e-10)
    for allowance in (np.linspace(1, 0, w), np.full(w, np.nan), -np.ones(w),
                      np.zeros(w+1), np.zeros(w, dtype=int)):
        with pytest.raises(ValueError):
            shadow.route(z, hot, 2, fee, w, b.decision.ids, prop, extra_budget=allowance)

