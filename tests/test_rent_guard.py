"""CPU unit tests for luckyroute.rent_guard via public APIs only."""
from __future__ import annotations

from itertools import combinations

import pytest

from luckyroute import interval_guard, rent_guard


def _exhaustive_victims(
    actual: frozenset[int],
    ref_post: frozenset[int],
    demand: frozenset[int],
    adjusted_values: list[int],
    last_step: dict[int, int],
    cap: int,
    room: int,
    premium: int,
) -> tuple[int, frozenset[int]]:
    """Brute-force single-step minimizer with exact IntervalGuard tie order."""
    count = max(0, len(actual) + len(demand - actual) - cap)
    if count == 0:
        return 0, frozenset()
    eligible = sorted(actual - demand)
    max_inside = min(count, max(0, room))
    best_key = None
    best_set: frozenset[int] = frozenset()
    for comb in combinations(eligible, count):
        cand = frozenset(comb)
        inside = cand & ref_post
        if len(inside) > max_inside:
            continue
        outside = cand - ref_post
        cost = sum(adjusted_values[e] for e in cand) + len(inside) * premium
        out_order = tuple(sorted((adjusted_values[e], last_step.get(e, -1), e) for e in outside))
        in_order = tuple(sorted((adjusted_values[e], last_step.get(e, -1), e) for e in inside))
        order_key = (cost, len(inside), out_order, in_order)
        if best_key is None or order_key < best_key:
            best_key = order_key
            best_set = cand
    if best_key is None:
        raise AssertionError("no feasible victim subset")
    return best_key[0], best_set


def test_exhaustive_public_api_across_occupancies_and_modes():
    assert not hasattr(rent_guard, "exhaustive_min_cost")
    priors1 = [170, 180, 115, 111, 140, 108]
    demand1 = frozenset({6, 7})
    victims1 = frozenset({0, 1})
    shortlist1 = (2, 3, 4, 5)

    chosen_by_mode: dict[str, list[frozenset[int]]] = {m: [] for m in rent_guard.MODES}
    for mode in rent_guard.MODES:
        for k in range(5):
            guard = rent_guard.RentGuard([set(range(8)), set(range(6))], [8, 6], 4, mode=mode)
            if k > 0:
                prep_priors = [900 if i < k else 0 for i in range(12)]
                prep = guard.visit(
                    0,
                    set(range(8, 8 + k)),
                    set(range(k)),
                    prior_values=prep_priors,
                    reference_survivors=(4, 5, 6, 7),
                )
                assert prep.visit.displaced == k
                assert prep.visit.excess == 0

            actual, ref = guard.caches(1)
            rv = guard.visit(
                1,
                demand1,
                victims1,
                prior_values=priors1,
                reference_survivors=shortlist1,
            )
            assert isinstance(rv.visit, interval_guard.Visit)
            assert rv.post_occupancy == k
            assert rv.visit.displaced + rv.visit.excess <= 4

            adjusted = list(priors1)
            for idx, e in enumerate(shortlist1, start=1):
                if mode == "fixed":
                    surcharge = 0
                elif mode == "occupancy_only":
                    surcharge = (64 * k * 2) // (16 * 4)
                else:
                    surcharge = (64 * k * idx) // (16 * 4)
                adjusted[e] += surcharge

            ref_post = (ref - victims1) | demand1
            _, expected = _exhaustive_victims(
                actual,
                ref_post,
                demand1,
                adjusted,
                last_step={},
                cap=6,
                room=4 - k,
                premium=rent_guard.BASELINE_PREMIUM,
            )
            assert rv.visit.victims == expected
            chosen_by_mode[mode].append(rv.visit.victims)

    # Full mode shifts from long-lived {0, 5} (k=0,1) to shorter-lived {0, 3} (k=2),
    # then to zero-displacement {0, 1} (k=3 with room=1 > 0, and k=4 at full budget).
    assert chosen_by_mode["full"] == [
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 3}),
        frozenset({0, 1}),
        frozenset({0, 1}),
    ]
    assert chosen_by_mode["occupancy_only"] == [
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 1}),
    ]
    assert chosen_by_mode["fixed"] == [
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 5}),
        frozenset({0, 1}),
    ]


def test_rank_gaps_and_absent_true_reference_survivors():
    guard = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 2, mode="full")
    rv1 = guard.visit(
        0,
        {5},
        {0},
        prior_values=[300, 100, 200, 200, 200],
        reference_survivors=(1, 2, 3, 4),
    )
    assert rv1.visit.victims == frozenset({1})

    actual1, ref1 = guard.caches(0)
    assert 1 not in actual1 and 1 in ref1

    # Item 1 is absent from actual cache but remains a true reference survivor in ref1 - {6} - {5}.
    # Gap g=1 shifts survivor 2 from steps=1 (surcharge=2) to steps=2 (surcharge=4),
    # making 133 + 4 + 64 = 201 > 200 (outside item 5), whereas without the gap 199 < 200.
    rv2 = guard.visit(
        0,
        {6},
        {5},
        prior_values=[300, 100, 133, 133, 133, 200],
        reference_survivors=(1, 2, 3, 4),
    )
    assert rv2.effective_ranks == {2: 1, 3: 2, 4: 3}
    assert rv2.rank_gaps == 1
    assert rv2.surcharge == 8
    assert rv2.visit.victims == frozenset({5})

    # All 4 shortlist survivors absent from actual cache -> effective_ranks == {}, rank_gaps == 4.
    wide = rent_guard.RentGuard([set(range(9))], [9], 4, mode="full")
    wide.visit(
        0,
        {9, 10, 11, 12},
        {0, 1, 2, 3},
        prior_values=[500, 500, 500, 500, 0, 0, 0, 0, 500],
        reference_survivors=(4, 5, 6, 7),
    )
    rv_all_gaps = wide.visit(
        0,
        {13},
        {9},
        prior_values=[200] * 13,
        reference_survivors=(4, 5, 6, 7),
    )
    assert rv_all_gaps.effective_ranks == {}
    assert rv_all_gaps.rank_gaps == 4


def test_invalid_inputs_insufficient_supply_and_zero_state_mutation():
    for bad_mode in ("discount", "free", "", None, 1):
        with pytest.raises(ValueError):
            rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 1, mode=bad_mode)  # type: ignore[arg-type]

    for bad_init, bad_caps, bad_limit in [
        ([{0, 1}], [2], -1),
        ([{0, 1}], [2], True),
        ([{0, 1}], [0], 1),
        ([{0, 1}], [True], 1),
        ([{0, 1, 2}], [2], 1),
        ([{0: 1}], [2], 1),
        ([[0, 0]], [2], 1),
        ([{True, 0}], [2], 1),
        ([{-1, 0}], [2], 1),
        ([{0, 1}], [2, 2], 1),
    ]:
        with pytest.raises(ValueError):
            rent_guard.RentGuard(bad_init, bad_caps, bad_limit)

    # Extra switches / dead formal kwargs must not exist on public signatures.
    with pytest.raises(TypeError):
        rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 1, pressure_num=1)  # type: ignore[call-arg]

    # Insufficient survivor supply (< 4 true reference survivors) must always reject.
    small = rent_guard.RentGuard([{0, 1, 2, 3}], [4], 2, mode="full")
    snap_small = small.caches(0)
    for bad_surv in [(1, 2, 3), (1, 2, 3, 4), (0, 1, 2, 3), (1, 2, 3, 99)]:
        with pytest.raises(ValueError):
            small.visit(0, {4}, {0}, prior_values=[100] * 100, reference_survivors=bad_surv)
    assert small.caches(0) == snap_small

    burst = rent_guard.RentGuard([set(range(6))], [6], 2, mode="full")
    with pytest.raises(ValueError):
        burst.visit(0, {6, 7, 8}, {0, 1, 2}, prior_values=[100] * 10, reference_survivors=(3, 4, 5, 0))

    # Atomicity against an untouched twin after an active displacement.
    g1 = rent_guard.RentGuard([set(range(6))], [6], 2, mode="full")
    g2 = rent_guard.RentGuard([set(range(6))], [6], 2, mode="full")
    step0 = dict(prior_values=[300, 100, 200, 200, 200, 200], reference_survivors=(1, 2, 3, 4))
    assert g1.visit(0, {6}, {0}, **step0) == g2.visit(0, {6}, {0}, **step0)
    before = g1.caches(0)
    assert 0 in before[0] - before[1] and 1 in before[1] - before[0]

    with pytest.raises(TypeError):
        g1.visit(0, {7}, {2}, prior_values=[100] * 8, reference_survivors=(1, 3, 4, 5), pins=())  # type: ignore[call-arg]

    for bad_layer in (-1, 1, True, "0"):
        with pytest.raises(ValueError):
            g1.caches(bad_layer)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            g1.visit(bad_layer, {7}, {2}, prior_values=[100] * 8, reference_survivors=(1, 3, 4, 5))  # type: ignore[arg-type]

    # Demand / victim errors.
    for bad_d, bad_v in [
        (set(), set()),
        ({7, 8, 9, 10, 11, 12, 13}, {1, 2, 3, 4, 5, 6}),
        ({-1}, {2}),
        ({True}, {2}),
        ([7, 7], {2}),
        ({7: 1}, {2}),
        ({7}, set()),
        ({7}, {99}),
        ({7}, {7}),
        ({7}, {2, 3}),
        ({7}, [2, 2]),
    ]:
        with pytest.raises(ValueError):
            g1.visit(0, bad_d, bad_v, prior_values=[100] * 10, reference_survivors=(1, 3, 4, 5))

    # Survivor errors: wrong length, duplicates, unordered set, victim 2, demand 7,
    # outside resident 0 (in actual - ref!), unknown 9, bool, negative, float.
    for bad_surv in [
        (1, 3, 4),
        (1, 3, 4, 5, 6),
        (1, 1, 3, 4),
        {1, 3, 4, 5},
        (2, 3, 4, 5),
        (7, 3, 4, 5),
        (0, 3, 4, 5),
        (9, 3, 4, 5),
        (True, 3, 4, 5),
        (-1, 3, 4, 5),
        (1.0, 3, 4, 5),
    ]:
        with pytest.raises(ValueError):
            g1.visit(0, {7}, {2}, prior_values=[100] * 10, reference_survivors=bad_surv)

    # Forecast table errors: missing ID 6 (never zero-pad!), even on m==0 cache hit (missing ID 5),
    # plus negative, bool, float, dict.
    with pytest.raises(ValueError):
        g1.visit(0, {7}, {2}, prior_values=[100] * 6, reference_survivors=(1, 3, 4, 5))
    with pytest.raises(ValueError):
        g1.visit(0, {6}, set(), prior_values=[100] * 5, reference_survivors=(1, 2, 3, 4))
    for bad_priors in [
        [100, -1, 100, 100, 100, 100, 100],
        [True, 100, 100, 100, 100, 100, 100],
        [100.0, 100, 100, 100, 100, 100, 100],
        {i: 100 for i in range(7)},
    ]:
        with pytest.raises(ValueError):
            g1.visit(0, {7}, {2}, prior_values=bad_priors, reference_survivors=(1, 3, 4, 5))

    # Missing forecast entry for an absent true reference survivor (in ref - actual) must also reject.
    high_id = rent_guard.RentGuard([{0, 1, 2, 3, 8}], [5], 2, mode="full")
    high_id.visit(
        0,
        {5},
        {0},
        prior_values=[300, 200, 200, 200, 0, 0, 0, 0, 100],
        reference_survivors=(1, 2, 3, 8),
    )
    high_id_snap = high_id.caches(0)
    assert 8 not in high_id_snap[0] and 8 in high_id_snap[1]
    with pytest.raises(ValueError):
        high_id.visit(0, {6}, {5}, prior_values=[100] * 8, reference_survivors=(1, 2, 3, 8))
    assert high_id.caches(0) == high_id_snap

    assert g1.caches(0) == before
    follow = dict(prior_values=[180] * 8, reference_survivors=(1, 3, 4, 5))
    assert g1.visit(0, {7}, {2}, **follow) == g2.visit(0, {7}, {2}, **follow)


def test_persistent_state_and_exact_rational_eviction_rates():
    # Case 1: evictions < visits (rate = 1/2 after 1 warm-up admission and 1 eviction).
    g_sub = rent_guard.RentGuard([{0, 1, 2, 3, 4}, set(range(6))], [6, 6], 4, mode="full")
    g_sub.visit(1, {6}, {0}, prior_values=[300, 0, 200, 200, 200, 200], reference_survivors=(1, 2, 3, 4))
    g_sub.visit(0, {5}, set(), prior_values=[100] * 5, reference_survivors=(0, 1, 2, 3))
    g_sub.visit(0, {6}, {0}, prior_values=[100] * 6, reference_survivors=(1, 2, 3, 4))

    # Layer 0 now has visits=2, evictions=1 (rate 1/2), post_occupancy=1, limit=4.
    # Item 4 has steps=3 -> ceil(3 * 2 / 1) = 6 -> surcharge=6, so 100 + 6 + 64 = 170 > 169 (evicts outside 1).
    priors_sub = [300, 169, 300, 300, 100, 300, 300]
    rv_sub = g_sub.visit(0, {7}, {1}, prior_values=priors_sub, reference_survivors=(2, 3, 4, 5))
    assert rv_sub.surcharge == 10  # unranked survivor 6: steps=5 -> ceil(10/1)=10
    assert rv_sub.visit.victims == frozenset({1})

    # Case 2: evictions > visits non-integer ratio (rate = 3/2 after 2+1 evictions across 2 visits).
    g_sup = rent_guard.RentGuard([set(range(6)), set(range(6))], [6, 6], 4, mode="full")
    g_sup.visit(1, {6}, {0}, prior_values=[300, 0, 200, 200, 200, 200], reference_survivors=(1, 2, 3, 4))
    g_sup.visit(0, {6, 7}, {0, 1}, prior_values=[100] * 6, reference_survivors=(2, 3, 4, 5))
    g_sup.visit(0, {8}, {2}, prior_values=[100] * 8, reference_survivors=(3, 4, 5, 6))

    # Layer 0 now has visits=2, evictions=3 (exact rate 3/2, NOT 3//2 == 1).
    # Item 7 has steps=4 -> ceil(4 * 2 / 3) = ceil(8/3) = 3 -> surcharge=3, so 100 + 3 + 64 = 167 < 168 (evicts 7).
    # Truncating 3//2 to 1 would give life=4, surcharge=4, 168 == 168, wrongly evicting outside 3.
    priors_sup = [300, 300, 300, 168, 300, 300, 300, 100, 300]
    rv_sup = g_sup.visit(0, {9}, {3}, prior_values=priors_sup, reference_survivors=(4, 5, 6, 7))
    assert rv_sup.surcharge == 4  # unranked survivor 8: steps=5 -> ceil(10/3)=4
    assert rv_sup.visit.victims == frozenset({7})


def test_zero_and_full_budget_boundaries():
    for mode in rent_guard.MODES:
        zero = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 0, mode=mode)
        rv = zero.visit(
            0,
            {5},
            {0},
            prior_values=[1000, 0, 0, 0, 0],
            reference_survivors=(1, 2, 3, 4),
        )
        assert rv.surcharge == 0
        assert rv.visit.victims == frozenset({0})
        assert rv.visit.displaced == 0 and rv.visit.excess == 0
        assert zero.caches(0)[0] == zero.caches(0)[1]

    # Full budget (limit=1) blocks displacement on Visit 2, then releases on Visit 3 when ref evicts hole 1.
    full = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 1, mode="full")
    rv1 = full.visit(0, {5}, {0}, prior_values=[500, 0, 200, 200, 200], reference_survivors=(1, 2, 3, 4))
    assert rv1.visit.victims == frozenset({1}) and rv1.visit.displaced == 1

    rv2 = full.visit(
        0,
        {6},
        {2},
        prior_values=[1000, 0, 1000, 0, 0, 0],
        reference_survivors=(1, 3, 4, 5),
    )
    assert rv2.post_occupancy == 1
    assert rv2.visit.new_displacements == 0
    assert rv2.visit.victims == frozenset({0})

    rv3 = full.visit(
        0,
        {7},
        {1},
        prior_values=[0, 0, 500, 0, 200, 200, 200],
        reference_survivors=(3, 4, 5, 6),
    )
    assert rv3.post_occupancy == 0
    assert rv3.visit.victims == frozenset({3})
    assert rv3.visit.displaced == 1


def test_strict_baseline_64_distinction_and_two_step_counterexample():
    # Exact baseline=64 threshold holds across all three modes when post_occupancy == 0.
    for mode in rent_guard.MODES:
        for out_val, expected in [(163, {0}), (164, {0}), (165, {1})]:
            g = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 2, mode=mode)
            rv = g.visit(
                0,
                {5},
                {0},
                prior_values=[out_val, 100, 100, 100, 100],
                reference_survivors=(1, 2, 3, 4),
            )
            assert rv.visit.victims == frozenset(expected)

    # Strict multi-visit separation from fixed=64 with positive remaining room (room=1 > 0):
    # At Visit 2, post_occupancy=1 gives survivor 5 surcharge +8 in full mode (100+8+64=172 > 167),
    # whereas fixed=64 sees 100+64=164 < 167 and prematurely evicts 5, suffering an extra miss at Visit 3.
    g_full = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 2, mode="full")
    g_fixed = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 2, mode="fixed")

    m_full = m_fixed = 0
    for g_mode, acc in [(g_full, "full"), (g_fixed, "fixed")]:
        s1 = g_mode.visit(0, {5}, {0}, prior_values=[400, 100, 300, 300, 300], reference_survivors=(1, 2, 3, 4))
        s2 = g_mode.visit(
            0,
            {6},
            {2},
            prior_values=[500, 100, 167, 300, 300, 100],
            reference_survivors=(1, 3, 4, 5),
        )
        s3 = g_mode.visit(
            0,
            {5},
            set(),
            prior_values=[300, 100, 100, 300, 300, 300, 300],
            reference_survivors=(1, 3, 4, 6),
        )
        total = s1.visit.misses + s2.visit.misses + s3.visit.misses
        if acc == "full":
            assert s2.visit.victims == frozenset({2})
            m_full = total
        else:
            assert s2.visit.victims == frozenset({5})
            m_fixed = total
    assert m_full == 2 and m_fixed == 3

    # Explicit 2-step counterexample showing single-step optimality is not globally optimal.
    greedy = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 1, mode="full")
    ref_only = rent_guard.RentGuard([{0, 1, 2, 3, 4}], [5], 0, mode="full")
    c1 = greedy.visit(0, {5}, {0}, prior_values=[200, 100, 300, 300, 300], reference_survivors=(1, 2, 3, 4))
    c2 = greedy.visit(0, {1}, set(), prior_values=[200, 100, 300, 300, 300, 300], reference_survivors=(2, 3, 4, 5))
    r1 = ref_only.visit(0, {5}, {0}, prior_values=[200, 100, 300, 300, 300], reference_survivors=(1, 2, 3, 4))
    r2 = ref_only.visit(0, {1}, set(), prior_values=[200, 100, 300, 300, 300, 300], reference_survivors=(2, 3, 4, 5))
    assert c1.visit.victims == frozenset({1})
    assert c1.visit.misses + c2.visit.misses == 2
    assert r1.visit.misses + r2.visit.misses == 1
    assert greedy.caches(0) == ref_only.caches(0)
