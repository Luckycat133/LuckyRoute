"""Independent state-space checks for a physical cache with a mandatory core."""
from itertools import combinations, permutations, product

import numpy as np
import pytest

from luckyroute.strict_cache import preview


def _sets(universe, n):
    return [set(p) for p in combinations(universe, n)]


def _phi(slots, other):
    return sum(len(slots)-j for j, item in enumerate(slots) if item not in other)


@pytest.mark.parametrize("h,s", [(3, 0), (2, 1), (1, 2)])
def test_potential_for_all_single_transitions_including_extra_reads(h, s):
    # Fix H and ordered P by symmetry. Let an oracle choose any possible
    # intermediate cache and any legal endpoint, even with prefetching.
    c = h+s
    ids = set(range(c+2))
    core = set(range(h))
    spare = tuple(range(h, c))
    fills = _sets(ids, c)
    spent = 0
    for size in range(1, c+1):
        for demand in _sets(ids, size):
            new = demand-core
            a = len(new-set(spare))
            for target in _sets(core | demand, h):
                released = (core | demand)-target
                assert len(released) == len(new)
                repairs = max(0, len(demand-target)-s)
                survivors = tuple(i for i in spare if i not in new)
                online = [(prefix+survivors)[:s]
                          for prefix in permutations(released, min(s, len(released)))]
                for q in _sets(ids-core, s):
                    before = _phi(spare, q)
                    for q_next in _sets(ids-target, s):
                        off = min(len(mid-(core | q))+len((target | q_next)-mid)
                                  for mid in fills if demand <= mid)
                        extra = len(q_next-(core | demand | q))
                        assert off >= len(new-q)+repairs+extra
                        for end in online:
                            assert len(set(end)) == s
                            assert a+_phi(end, q_next)-before <= (s+1)*(off-repairs)
                            spent += 1
    assert spent > 0


def _mtf(stack, x):
    return x+[i for i in stack if i not in x]


def test_every_acceptance_uses_one_placement():
    initial = np.tile(np.arange(8), (3, 1))
    cap = [4, 6, 7]
    slack = [0, 2, 3]
    rng = np.random.default_rng(331)
    for _ in range(22):
        rows = np.array([[rng.choice(8, 2, replace=False) for _ in cap] for _ in range(2)])
        plan = preview(initial, rows, cap, slack)
        for kept in [1, 2]:
            result = plan.finish(kept)
            for l, (c, s) in enumerate(zip(cap, slack)):
                stack = initial[l].tolist()
                demand = set(rows[:, l].ravel())
                for t, selection in enumerate(rows[:, l], 1):
                    stack = _mtf(stack, selection.tolist())
                    if t == kept:
                        target = stack[:c-s]
                assert set(np.flatnonzero(plan.during[l])) == set(stack[:c])
                assert set(np.flatnonzero(plan.demand[l])) == demand
                assert set(np.flatnonzero(result.target[l])) == set(target)
                assert plan.loads[l] == len(demand-set(initial[l, :c]))
                assert result.order[l].tolist() == _mtf(stack, target)
                assert result.repairs[l] == max(0, len(demand | set(target))-c)
                assert result.repairs[l] == len(set(result.order[l, :c])-set(stack[:c]))
        initial = plan.finish(rng.integers(1, 3).item()).order


def test_entry_order_and_capacity_are_not_referenced_after_planning():
    start = np.arange(5)[None]
    cap = np.array([3])
    rows = np.array([[[0]], [[3]], [[4]]])
    plan = preview(start, rows, cap, 1)
    for x in (start, rows, cap):
        x.fill(0)
    result = plan.finish(1)
    assert result.order.tolist() == [[0, 1, 4, 3, 2]]
    assert plan.loads[0] == 2 and result.repairs[0] == 1
    for x in (plan.demand, plan.during, plan.loads, result.order, result.target, result.repairs):
        assert not x.flags.writeable
    for length in (0, 4, True, 1.0):
        with pytest.raises(ValueError):
            plan.finish(length)


@pytest.mark.parametrize("k,slack", list(product((1, 3), (0, 1, 3))))
def test_tight_cycle_with_padding(k, slack):
    from luckyroute.block_cache import replay
    # The online order misses each new variable ID. Next use for the last
    # displaced member of the compulsory roster is exactly s+1 calls away.
    c = k+slack+1
    pad = list(range(k-1))
    start = np.arange(c+1)[None]
    step = start
    serial = []
    for t in range((slack+1)*8):
        item = c - t % (c+2-k)
        plan = preview(step, np.array([[pad+[item]]]), [c], slack)
        end = plan.finish(1)
        assert plan.loads[0] == 1 and end.repairs[0] == 0
        step = end.order
        serial.extend((plan.demand, end.target))
    assert replay(np.stack(serial), start < c)["offline"].sum() == 8


@pytest.mark.parametrize("rows,c,s", [
    ([[[0, 0]]], [4], 1), ([[[5]]], [4], 1), ([[[-1]]], [4], 1),
    ([[[1.]]], [4], 1), ([[[0]], [[1]], [[2]]], [2], 0), ([[[1]]], [0], 0),
    ([[[0, 1]]], [4], 3), ([[[0]]], [6], 2), ([[[0]]], [3], -1),
    ([[[0]]], [3], True), ([[[0]]], [3], 1.), ([[[0]]], [3, 4], [1, 1])])
def test_invalid_shapes_and_counts(rows, c, s):
    with pytest.raises(ValueError):
        preview(np.arange(5)[None], np.array(rows), c, s)

