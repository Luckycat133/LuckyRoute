"""Check a common placement against a separate optimum for each outcome."""
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute.cache_restore import move_to_front, repair_curve, reserve


def mask(size, members):
    return np.isin(np.arange(size), list(members))[None, :]


def test_all_three_prefix_chains_vs_every_compute_placement():
    # Outside demand, each of the two residents survives 0..3 steps.
    # Inside demand, include every way to keep the size at two.
    physical = mask(5, [0, 1, 2])
    demand = mask(5, [2, 3])
    options = np.stack([mask(5, used) for used in combinations(range(5), 3) if {2, 3} <= set(used)])
    for lifetimes in product(range(4), repeat=2):
        choices = []
        for length in (1, 2, 3):
            outside = [x for x, last in enumerate(lifetimes) if last >= length]
            choices.append([mask(5, outside+list(extra)) for extra in combinations([2, 3], 2-len(outside))])
        for path in product(*choices):
            plan = reserve(physical, demand, np.stack(path))
            assert plan.loads.tolist() == [1]
            assert plan.during.sum() == 3 and plan.during[demand].all()
            assert np.all(plan.during <= (physical | demand))
            for i, target in enumerate(path, 1):
                after, reads = plan.finish(i)
                assert after.sum() == 3 and after[target].all()
                assert reads[0] == (after & ~plan.during).sum()
                assert reads[0] == min((target & ~c).sum() for c in options)
                assert reads[0] == max(0, (demand | target).sum()-3)


def test_survival_order_matters_and_caller_cannot_change_future():
    old = mask(6, [0, 1, 2, 3])
    demand = mask(6, [1, 4, 5])
    targets = np.stack([mask(6, s) for s in [[0, 2, 3, 4], [1, 2, 3, 4], [1, 3, 4, 5]]])
    plan = reserve(old, demand, targets)
    targets[:] = False
    assert np.array_equal(plan.during, mask(6, [1, 3, 4, 5]))
    assert [plan.finish(i)[1][0] for i in (1, 2, 3)] == [2, 1, 0]
    with pytest.raises(ValueError):
        plan.during[0, 0] = True


def test_lru_curve_matches_explicit_repairs_for_every_prefix():
    rng = np.random.default_rng(13042)
    size = 21
    cap = np.array([12, 13, 17])
    experts = np.arange(size)
    row = np.arange(3)[:, None]

    def resident(order, s):
        return order.argsort(1) < (cap-s)[:, None]

    for _ in range(12):
        start = rng.random((3, size)).argsort(1)
        orders = []
        stack = start
        demand = np.zeros_like(stack, dtype=bool)
        for _ in range(4):
            ids = rng.random((3, size)).argsort(1)[:, :3]
            demand[row, ids] = True
            stack = move_to_front(stack, ids)
            assert np.array_equal(stack[:, :3], ids)
            assert (np.sort(stack, axis=1) == experts).all()
            orders.append(stack)
        per_prefix = np.stack([repair_curve(t, demand, cap, 9) for t in orders])
        assert np.all(np.diff(per_prefix, axis=0) <= 0)
        assert np.all(np.isin(np.diff(per_prefix, axis=-1), [-1, 0]))
        assert not per_prefix[:, :, -1].any()
        for s in range(10):
            targets = np.stack([resident(t, s) for t in orders])
            plan = reserve(resident(start, 0), demand, targets)
            for m in range(1, 5):
                after, n = plan.finish(m)
                assert np.array_equal(n, per_prefix[m-1, :, s])
                assert after[targets[m-1]].all()
                assert (after.sum(1) == cap).all()


def test_worst_case_needs_every_spare_slot():
    # Cache capacity 48, k=6. The anchor hits, every other ID is new.
    stack = np.arange(90)[None, :]
    demand = mask(90, [*range(6), *range(48, 90)])
    assert repair_curve(stack, demand, [48], 42).tolist() == [list(range(42, -1, -1))]


def test_rejects_unsupported_updates():
    phys = mask(5, [0, 1, 2])
    demand = mask(5, [3, 4])
    targets = np.stack([mask(5, [0, 3]), mask(5, [1, 4])])
    with pytest.raises(ValueError, match="nested"):
        reserve(phys, demand, targets)
    for physical, requested, future in [(phys, demand.astype(int), targets), (phys, demand, targets[:0]),
                                         (~phys, phys, targets), (phys, demand, targets[:, :, :2]),
                                         (phys & False, demand, targets)]:
        with pytest.raises(ValueError):
            reserve(physical, requested, future)
    plan = reserve(phys, demand, targets[:1])
    for bad in [True, 0, 1.0, 2]:
        with pytest.raises(ValueError):
            plan.finish(bad)
    stack = np.arange(5)[None, :]
    for bad in ([-1], [5], [1, 1], [0.]):
        with pytest.raises(ValueError):
            move_to_front(stack, np.array([bad]))
    with pytest.raises(ValueError):
        move_to_front(stack*0, stack)
    for capacity, maximum in (([1], 0), ([3], 3), ([6], 2), ([3], -1), ([3], True)):
        with pytest.raises(ValueError):
            repair_curve(stack, demand, capacity, maximum)


def test_every_cache_and_demand_for_small_tolerant_example():
    # A cache missing one or more logical entries. Enumerate all possible
    # two-row continuations, including duplicates and a rejected last row.
    n, cap = 5, 3
    entry = mask(n, range(cap))
    caches = [mask(n, c) for c in combinations(range(n), cap)]
    for limit in [0, 1, 2]:
        for before in caches:
            debt = int((entry & ~before).sum())
            if debt > limit:
                continue
            for anchor, draft in product(range(n), repeat=2):
                order = list(range(n))
                demand = mask(n, [anchor, draft])
                targets = []
                for expert in [anchor, draft]:
                    order.remove(expert)
                    order.insert(0, expert)
                    targets.append(mask(n, order[:cap]))
                plan = reserve(before, demand, np.stack(targets), tolerance=limit)
                for kept, h in enumerate(targets, 1):
                    after, refill = plan.finish(kept)
                    oracle = min(max(0, int((h & ~other).sum())-limit)
                                 for other in caches if other[demand].all())
                    overlap = int((h & ~(before | demand)).sum())
                    suffix = int((demand & ~h).sum())
                    assert int((h & ~plan.during).sum()) == max(overlap, suffix)
                    assert refill[0] == oracle == max(0, suffix-limit)
                    assert (after & ~plan.during).sum() == oracle
                    assert after.sum() == cap and after[h & plan.during].all()
                    outstanding = int((h & ~after).sum())
                    assert outstanding <= limit
                    cold = (demand & ~entry).sum()
                    assert plan.loads[0]+oracle+outstanding <= cold+suffix+debt
                    assert suffix <= cold


@pytest.mark.parametrize("limit", [0, 1])
def test_amortized_factor_two_is_tight(limit):
    logical = mask(4, [0, 1])
    real = logical
    paid = 0
    # Keep only a hot anchor. The other distinct draft is always dropped.
    for i in range(20):
        demand = mask(4, [i % 2, 2+i % 2])
        plan = reserve(real, demand, np.stack([logical, demand]), tolerance=limit)
        real, refill = plan.finish(1)
        paid += plan.loads[0]+refill[0]
        assert (demand & ~logical).sum() == 1
        assert paid == 2*(i+1)-limit


def test_tolerance_validation():
    physical = mask(5, [1, 2])
    demand = mask(5, [0])
    targets = mask(5, [0, 4])[None, ...]
    for bad in [False, 1., -1, 3, 0]:
        with pytest.raises(ValueError):
            reserve(physical, demand, targets, tolerance=bad)
    plan = reserve(physical, demand, targets, tolerance=1)
    assert plan.finish(1)[1].tolist() == [0]


def test_observed_vs_worst_prefix_and_comparator():
    from scripts.replay_cache_restore import evaluate
    from scripts.audit_epochs import Call
    ranking = np.arange(90)[None, :]
    old = ranking < 48
    selected = np.array([*range(6), *range(48, 90)], dtype=np.uint16).reshape(8, 1, 6)
    calls = [Call(*([selected]*4), 3), Call(*([selected[:1]]*4), 1)]
    report, fixed, worst, loose = evaluate(calls, old, ranking, False)
    assert fixed[0, 0] == 30 and worst[0, 0] == 42
    assert np.all(loose <= fixed) and not fixed[:, -1].any()
    assert report["counts"]["deferred_42"]["repairs"] == 0
    assert report["counts"]["reserved_0"]["repairs"] == 30


def test_allocation_is_fitted_without_the_held_out_question():
    from scripts.replay_cache_restore import allocate, held_out
    cost = np.array([[9, 6, 4], [5, 1, 0], [11, 10, 4]])
    choices = allocate(cost, 3)
    assert cost[np.arange(3), choices].sum() == min(
        cost[np.arange(3), s].sum() for s in product(range(3), repeat=3) if sum(s) == 3)
    for test in (cost[::-1], cost*2, cost*0):
        report = held_out({"a": cost, "b": test}, 1)
        assert report["prompts"]["b"]["slack"] == choices.tolist()
    with pytest.raises(ValueError):
        held_out({"a": cost}, 1)
