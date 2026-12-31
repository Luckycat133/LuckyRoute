"""Differential tests against exhaustive lazy cache histories on tiny traces."""
from dataclasses import replace
from itertools import combinations
import random

import pytest

from luckyroute import unit_displacement as unit
from luckyroute.eviction_intervals import maximum_saves
from luckyroute.return_schedule import Return, ReturnSchedule


def enumerate_caches(initial, caps, visits, jobs=None, *, limit=1, losses=()):
    """Keep every reachable physical state. No event tags or optimized recurrence."""
    ref = list(map(frozenset, initial))
    states = {(tuple(ref), 0): 0}
    low = []
    for tick, (layer, need, eviction) in enumerate(visits):
        need = set(need)
        old = ref[layer]
        ref[layer] = (old-set(eviction)) | need
        reserved = {j.expert for j in (jobs or ()) if j.start <= tick < j.end
                    and visits[j.start][0] == layer}
        next_states = {}
        for (banks, debt), value in states.items():
            present = banks[layer]
            if jobs is not None and any((tick, x) not in losses for x in (old-present) & need):
                continue
            benefit = len(need-old)-len(need-present)
            new_debt = max(0, debt-benefit)
            for victims in combinations(present-need, max(0, len(present | need)-caps[layer])):
                bank = (present | need)-set(victims)
                new = banks[:layer]+(bank,)+banks[layer+1:]
                holes = sum(len(u-v) for u, v in zip(ref, new))
                if not reserved <= bank or (jobs is None and holes+new_debt > limit):
                    continue
                state = new, new_debt
                next_states[state] = max(next_states.get(state, -2), value+benefit)
        states = next_states
        if not states:
            return None
        low.append(min(sum(len(u-v) for u, v in zip(ref, banks)) for banks, _ in states))
    return max(states.values()) if jobs is None else tuple(low)


def _cases(seed, n):
    rnd = random.Random(seed)
    for _ in range(n):
        caps = [rnd.randint(1, 4) for _ in range(rnd.randint(1, 3))]
        initial = [rnd.sample(range(6), rnd.randint(0, c)) for c in caps]
        banks = list(map(set, initial))
        events = []
        for _ in range(rnd.randint(2, 11)):
            l = rnd.randrange(len(caps))
            demand = set(rnd.sample(range(6), rnd.randint(1, caps[l])))
            count = max(0, len(demand | banks[l])-caps[l])
            victims = set(rnd.sample(sorted(banks[l]-demand), count))
            banks[l] = banks[l]-victims | demand
            events.append((l, demand, victims))
        yield initial, caps, events


def test_unit_optimum_and_witness_match_full_state_search():
    for initial, caps, visits in _cases(8276, 600):
        best = unit.optimal(initial, caps, iter(visits))
        assert best.saved == enumerate_caches(initial, caps, visits)
        assert unit.verify(initial, caps, visits, best) == best.reference-best.saved
        with pytest.raises(ValueError, match="saving"):
            unit.verify(initial, caps, visits, replace(best, saved=best.saved+1))


def test_every_subset_of_sparse_returns_has_the_minimum_profile():
    for initial, caps, visits in _cases(41072, 160):
        planner = ReturnSchedule(initial, caps, visits)
        jobs = planner.returns[:4]
        for n in range(len(jobs)+1):
            for targets in combinations(jobs, n):
                heights = enumerate_caches(initial, caps, visits, targets)
                assert planner.profile(targets) == heights
                if heights is None:
                    with pytest.raises(ValueError, match="conflict"):
                        planner.realize(targets, sum(caps))
                else:
                    plan = planner.realize(targets, max(heights))
                    assert plan.saved >= n
        for reverse in (False, True):
            selected, result = planner.greedy(1, backwards=reverse)
            assert len(selected) == result.saved <= unit.optimal(initial, caps, visits).saved


def test_disjoint_returns_can_share_neither_credit_nor_slot():
    caps, initial = [2]*6, [(1, 2)]*6
    visits = [(layer, (d,), (v,)) for layer in range(6) for d, v in [(3, 1), (1, 3)]]
    problem = ReturnSchedule(initial, caps, visits)
    assert maximum_saves([(r.start, r.end) for r in problem.returns], 1) == 6
    assert problem.profile(problem.returns) == (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6)
    with pytest.raises(ValueError, match="budget"):
        problem.realize(problem.returns, 5)
    bad = problem.realize(problem.returns, 6)
    with pytest.raises(ValueError, match="limit"):
        unit.verify(initial, caps, visits, bad)
    assert unit.optimal(initial, caps, visits).saved == 1


def test_allowing_one_lost_hit_can_enable_many_savings():
    visits = [(0, (x,), (2-x,)) for x in (2, 0, 2, 0, 2, 0)] + [(0, (1,), ())]
    initial, caps = [(0, 1)], [2]
    plan = unit.optimal(initial, caps, visits)
    assert plan.saved == 4
    with pytest.raises(ValueError, match="lost"):
        unit.verify(initial, caps, visits, plan, preserve_hits=True)
    problem = ReturnSchedule(initial, caps, visits)
    assert problem.greedy(1)[1].saved == 0
    assert problem.certificate(problem.returns, losses=problem.hits) == 1
    assert problem.realize(problem.returns, 1, losses=problem.hits).saved == plan.saved


def test_all_hit_targets_recover_exact_optimum_at_each_limit():
    for initial, caps, visits in _cases(202612, 72):
        visits = visits[:4]
        problem = ReturnSchedule(initial, caps, visits)
        choices = problem.returns + problem.hits
        if len(choices) > 9:
            continue
        best = [0]*4
        for subset in range(1 << len(choices)):
            jobs = [job for j, job in enumerate(problem.returns) if subset >> j & 1]
            at = len(problem.returns)
            losses = [h for j, h in enumerate(problem.hits, at) if subset >> j & 1]
            heights = enumerate_caches(initial, caps, visits, jobs, losses=losses)
            assert heights == problem.profile(jobs, losses=losses)
            limit = problem.certificate(jobs, losses=losses)
            if heights is None:
                assert limit is None
                continue
            candidate = problem.realize(jobs, limit, losses=losses)
            assert candidate.saved >= len(jobs)-len(losses)
            for n in range(limit, len(best)):
                best[n] = max(best[n], len(jobs)-len(losses))
        for n, value in enumerate(best):
            assert value == enumerate_caches(initial, caps, visits, limit=n)


def test_unused_loss_permission_is_a_conservative_charge():
    problem = ReturnSchedule([[0]], [1], [(0, (0,), ())])
    assert problem.certificate((), losses=[(0, 0)]) == 1
    assert problem.certificate(()) == 0
    with pytest.raises(ValueError, match="hits"):
        problem.certificate((), losses=[(0, 1)])
    with pytest.raises(ValueError, match="hits"):
        problem.certificate((), losses=[(0, 0)]*2)


def test_greedy_orders_need_not_find_an_optimal_subset():
    visits = [(0, (x,), (y,)) for x, y in zip((3, 4, 1, 0, 3, 4, 2), (1, 0, 4, 3, 0, 2, 4))]
    problem = ReturnSchedule([(0, 1, 2)], [3], visits)
    for reverse in (False, True):
        assert problem.greedy(1, backwards=reverse)[1].saved == 2
    better = [Return(0, 2, 1), Return(2, 5, 4), Return(5, 6, 2)]
    assert problem.realize(better, 1).saved == 3
    assert unit.optimal([(0, 1, 2)], [3], visits).saved == 3


def test_empty_trace_invalid_targets_and_bad_schedules():
    assert unit.optimal([[]], [1], []) == unit.Schedule(0, 0, ())
    empty = ReturnSchedule([[]], [1], [])
    assert empty.profile([]) == ()
    assert empty.greedy(0)[1].reference == 0
    with pytest.raises(ValueError, match="returns"):
        empty.profile([Return(1, 2, 3)])
    with pytest.raises(ValueError, match="limit"):
        empty.greedy(True)
    with pytest.raises(ValueError, match="invalid reference"):
        ReturnSchedule([[0]], [1], [(0, [1], [])])
    with pytest.raises(ValueError, match="invalid scheduled"):
        unit.verify([[0]], [1], [(0, [1], [0])], unit.Schedule(1, 0, ((1,),)))


def test_verifier_rejects_tampered_and_realize_stays_consistent_after_failure():
    visits = [(0, (2,), (0,)), (0, (0,), (1,))]
    initial, caps = [[0, 1]], [2]
    planner = ReturnSchedule(initial, caps, visits)
    plan = planner.realize(planner.returns, 1)
    assert plan.saved == 1
    assert unit.verify(initial, caps, visits, plan, limit=1) == plan.reference - plan.saved

    with pytest.raises(ValueError):
        unit.verify(initial, caps, visits, replace(plan, reference=plan.reference + 1), limit=1)

    bad_victims = ((0,),) + plan.victims[1:]
    with pytest.raises(ValueError):
        unit.verify(initial, caps, visits, replace(plan, victims=bad_victims), limit=1)

    with pytest.raises(ValueError, match="budget"):
        planner.realize(planner.returns, 0)
    assert planner.realize(planner.returns, 1) == plan

    mut_initial = [[0, 1]]
    mut_visits = [(0, {2}, {0}), (0, {0}, {1})]
    guarded = ReturnSchedule(mut_initial, caps, mut_visits)
    mut_initial[0].clear()
    mut_visits[0][1].add(99)
    assert guarded.realize(guarded.returns, 1) == plan


def test_weighted_packing_and_its_witness_match_exhaustive_choices():
    from itertools import product
    from luckyroute._interval_flow import max_rewards
    rnd = random.Random(3965)
    for _ in range(100):
        groups = []
        for i in range(rnd.randrange(1, 7)):
            t = rnd.randrange(5)
            opts = [(end, rnd.randrange(50)) for end in
                    rnd.sample(range(t+1, 7), rnd.randint(1, min(3, 6-t)))]
            groups.append((t, opts))
        expected = [0]*4
        for choices in product(*(range(-1, len(opts)) for _, opts in groups)):
            selected = [(a, *opts[j]) for j, (a, opts) in zip(choices, groups) if j != -1]
            depth = max(sum(a <= t < b for a, b, _ in selected) for t in range(6))
            for size in range(depth, 4):
                expected[size] = max(expected[size], sum(w for _, _, w in selected))
        values, chosen = max_rewards(groups, 3)
        assert values == expected
        assert len(dict(chosen)) == len(chosen)
        assert all(sum(groups[i][0] <= t < groups[i][1][j][0] for i, j in chosen) <= 3
                   for t in range(6))
        assert sum(groups[i][1][j][1] for i, j in chosen) == expected[3]
