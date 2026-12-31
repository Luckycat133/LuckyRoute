"""An independent one-step oracle and a worst-possible continuation."""
from itertools import combinations, permutations
import random

import pytest

from luckyroute.interval_guard import IntervalGuard, _choose


def subsets(ids, size):
    return [frozenset(v) for v in combinations(sorted(ids), size)]


def test_best_safe_protection_complete_small_states():
    # All full states and all possible reference targets for one visit.
    # For each attainable budget, enumerate the exact set of safe decisions.
    ids = set(range(4))
    last = {0: 1, 2: 0}
    cases = 0
    for cap in (2, 3):
        for actual in subsets(ids, cap):
            for target in subsets(ids, cap):
                for n in range(1, cap+1):
                    for demand in subsets(target, n):
                        m = len(demand-actual)
                        for room in range(m+1):
                            choices = [v for v in subsets(actual-demand, m) if len(v & target) <= room]
                            for p in range(cap+1):
                                for pins in permutations(sorted(actual), p):
                                    weights = {e: len(pins)-i for i, e in enumerate(pins)}

                                    def objective(chosen):
                                        return (len(chosen & weights.keys()), sum(weights.get(e, 0) for e in chosen),
                                                len(chosen & target), sum(last.get(e, -1) for e in chosen), sum(chosen))

                                    chosen = _choose(actual, target, demand, pins, last, m, room)
                                    assert chosen in choices and objective(chosen) == min(map(objective, choices))
                                    cases += 1
    assert cases == 3460


@pytest.mark.parametrize("limit", [0, 1, 2, 7, 20])
def test_every_interval_and_necessary_reserve(limit):
    # Use two independent layers and partial caches. After every prefix,
    # construct a continuation with just reference hits costing one extra
    # actual miss per displaced ID. Recompute all interval excesses directly.
    import copy

    rng = random.Random(8192+limit)
    policy = IntervalGuard([[0, 3], []], [3, 5], limit)
    total = 0
    prefixes = [0]
    for t in range(150):
        layer, cap = t % 2, [3, 5][t % 2]
        _, b = policy.caches(layer)
        d = frozenset(rng.sample(range(8), rng.randint(1, cap)))
        v = rng.sample(sorted(b-d), max(0, len(b | d)-cap))
        result = policy.visit(layer, d, v, pins=rng.sample(range(8), 4))
        total += result.misses-result.reference_misses
        prefixes.append(total)
        assert result.excess == max(total-p for p in prefixes)
        h = sum(len(ref-cache) for cache, ref in map(policy.caches, (0, 1)))
        assert h == result.displaced and result.excess+h <= limit
        if not limit:
            assert h == 0 and result.victims == frozenset(v)
        check = copy.deepcopy(policy)
        extra = 0
        for layer in range(2):
            a, b = check.caches(layer)
            if b-a:
                step = check.visit(layer, b-a, [])
                assert step.reference_misses == 0
                extra += step.misses
        assert extra == h
        assert max(total+extra-p for p in prefixes) == result.excess+h


def test_single_pin_fills_budget_then_yields():
    policy = IntervalGuard([[0, 1]], [2], 1)
    # Reference evicts 0, protected alternative evicts 1.
    a = policy.visit(0, [2], [0], pins=[0])
    assert (a.victims, a.displaced, a.excess) == ({1}, 1, 0)
    b = policy.visit(0, [1], [], pins=[0])
    assert (b.pin_victims, b.displaced, b.excess) == (1, 0, 1)
    c = policy.visit(0, [0], [2], pins=[2])
    assert c.victims == {2}
    assert policy.caches(0)[0] == policy.caches(0)[1]


def test_rejected_input_does_not_change_state():
    for invalid in (True, 0.5, -1):
        with pytest.raises(ValueError):
            IntervalGuard([[]], [1], invalid)
    guard = IntervalGuard([[2]], [1], 1)
    for args in [(0, [3], []), (0, [2], [2]), (0, [3], [9]), (1, [3], [2]), (0, [1, 1], [2])]:
        with pytest.raises(ValueError):
            guard.visit(*args)
        assert guard.caches(0) == ({2}, {2})
    with pytest.raises(ValueError):
        guard.visit(0, [0], [2], pins=[1, 1])

