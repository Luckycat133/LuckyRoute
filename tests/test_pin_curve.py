"""Literal list simulations and exhaustive future-aware retention."""
from itertools import combinations, permutations, product
from random import Random

import pytest

from luckyroute.pin_curve import _rank_after, offline_curve, stack_curve


def online(rows, p):
    saved = []
    misses = 0
    for x, b in rows:
        touched = [i for i in x if i in b or i in saved]
        misses += len(x)-len(touched)
        saved = (touched+[i for i in saved if i not in x])[:p]
    return misses, saved


def oracle(rows, p):
    costs = {frozenset(): 0}
    for x, b in rows:
        after = {}
        for active, cost in costs.items():
            new = cost+len(set(x)-set(b)-active)
            available = active.union(b)
            for n in range(min(len(available), p)+1):
                for ids in combinations(available, n):
                    kept = frozenset(ids)
                    after[kept] = min(after.get(kept, new), new)
        costs = after
    return min(costs.values())


def check(rows):
    size = len({i for _, b in rows for i in b})
    rank = {}
    for x, b in rows:
        rank = _rank_after(rank, x, b)
    assert sorted(rank.values()) == list(range(1, size+1))
    opt = offline_curve(rows)
    sim = stack_curve(rows)
    assert len(opt) == len(sim) == size+1
    for p in range(size+1):
        missed, pins = online(rows, p)
        assert [i for i in rank if rank[i] <= p] == pins
        assert sim[p] == missed
        assert opt[p] == oracle(rows, p) <= missed
    assert opt[-1] == sim[-1]


def test_small_exhaustive():
    alphabet = [(x, b) for k in (1, 2) for x in permutations(range(3), k)
                for size in range(k+1) for b in combinations(x, size)]
    for rows in product(alphabet, repeat=3):
        check(rows)


def test_random_longer():
    rng = Random(61243)
    for _ in range(130):
        rows = []
        for _ in range(rng.randrange(5, 16)):
            native = rng.sample(range(5), rng.randrange(0, 5))
            paid = [i for i in native if rng.random() < .33]
            rows.append((native, paid))
        check(rows)


def test_endpoints():
    # One hit and a new purchase on the same row can share the same slot.
    rows = [((3,), (3,)), ((3, 4), (4,)), ((4,), ())]
    assert offline_curve(rows) == (2, 0, 0)
    assert stack_curve(rows) == (2, 1, 0)
    # Unpaid requests cannot open an interval. A new purchase can.
    rows = [((1,), ()), ((1,), ()), ((1,), (1,)), ((1,), ())]
    assert offline_curve(rows) == stack_curve(rows) == (3, 2)
    assert offline_curve([]) == stack_curve([]) == (0,)


@pytest.mark.parametrize("x,b", [([0], [1]), ([0, 0], []), ([1], [1, 1]),
                                 ([1.0], []), ([-1], []), ([], [1]), ([False], [])])
def test_bad_ids(x, b):
    for method in [stack_curve, offline_curve]:
        with pytest.raises(ValueError):
            method([(x, b)])

