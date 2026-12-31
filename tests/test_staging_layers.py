from __future__ import annotations

import itertools
import random
import pytest

from luckyroute.staging_layers import Event, compare, choose


def _literal_reference_compare(events, layers: int, active):
    active_set = set(active)
    demand_cum = 0
    full_hits = 0
    full_waste = 0
    active_hits = 0
    active_waste = 0
    retained_floor = 0
    by_layer = [0] * layers
    full_projections = 0
    projections = 0

    for ev in events:
        cap_full = (demand_cum // 20) - full_waste
        if cap_full < 0:
            cap_full = 0
        k_full = min(len(ev.success), cap_full)
        h_full = sum(ev.success[:k_full])
        w_full = k_full - h_full

        is_active = ev.layer in active_set
        if ev.layer > 0:
            full_projections += 1
            by_layer[ev.layer - 1] += h_full
            if is_active:
                projections += 1
                retained_floor += h_full
                cap_act = (demand_cum // 20) - active_waste
                if cap_act < 0:
                    cap_act = 0
                k_act = min(len(ev.success), cap_act)
            else:
                k_act = 0
        else:
            k_act = 0

        h_act = sum(ev.success[:k_act])
        w_act = k_act - h_act

        full_hits += h_full
        full_waste += w_full
        active_hits += h_act
        active_waste += w_act
        demand_cum += ev.demand

    return {
        "demand": demand_cum,
        "full_hits": full_hits,
        "full_waste": full_waste,
        "hits": active_hits,
        "waste": active_waste,
        "retained_floor": retained_floor,
        "by_layer": by_layer,
        "full_projections": full_projections,
        "projections": projections,
    }


def test_compare_random_histories_against_literal_reference():
    rng = random.Random(20261231)
    num_layers = 4
    for _ in range(240):
        n_events = rng.randint(1, 25)
        demand_cum = 0
        events = []
        for step in range(n_events):
            layer = rng.randint(0, num_layers)
            if layer == 0:
                demand = rng.randint(0, 60)
                success = ()
            else:
                k_len = rng.randint(0, 3)
                pattern = rng.choice([
                    (),
                    (False,),
                    (False, False),
                    (False, False, False),
                    (False, True),
                    (False, False, True),
                    (True, False, False),
                    (True, True, False),
                    (True, True, True),
                ])[:k_len]
                hits = sum(1 for x in pattern if x)
                demand = rng.randint(hits, hits + 60)
                success = pattern
            if step == 0:
                # First step has no prior demand credit
                assert demand_cum == 0
            events.append(Event(demand=demand, layer=layer, success=success))
            demand_cum += demand

        masks = list(itertools.product([False, True], repeat=num_layers))
        for mask in masks:
            active = [i + 1 for i, flag in enumerate(mask) if flag]
            got = compare(events, num_layers, active)
            exp = _literal_reference_compare(events, num_layers, active)
            assert got == exp
            assert got["hits"] >= got["retained_floor"]
            assert got["waste"] <= got["full_waste"]


def test_layer_zero_first_step_failures_and_retained_floor():
    events = [
        Event(demand=0, layer=0, success=()),
        Event(demand=100, layer=1, success=(False, False, True)),
        Event(demand=100, layer=2, success=(False, True)),
        Event(demand=100, layer=0, success=()),
        Event(demand=100, layer=3, success=()),
    ]
    res_none = compare(events, 3, [])
    assert res_none["retained_floor"] == 0
    assert res_none["hits"] == 0
    assert res_none["waste"] == 0

    res_l1 = compare(events, 3, [1])
    # Layer 2 hit is excluded from retained_floor because layer 2 is not active
    assert res_l1["retained_floor"] == res_l1["full_hits"] - 1
    assert res_l1["hits"] >= res_l1["retained_floor"]
    assert res_l1["waste"] <= res_l1["full_waste"]


def test_strict_validation_errors():
    with pytest.raises(TypeError):
        compare([Event(demand=True, layer=1, success=())], 2, [1])
    with pytest.raises(ValueError):
        compare([Event(demand=1, layer=3, success=())], 2, [1])
    with pytest.raises(ValueError):
        compare([Event(demand=1, layer=-1, success=())], 2, [1])
    with pytest.raises(TypeError):
        compare([Event(demand=1, layer=1, success=())], 2, [True])
    with pytest.raises(ValueError):
        compare([Event(demand=1, layer=1, success=())], 2, [3])
    with pytest.raises(ValueError):
        compare([Event(demand=0, layer=0, success=(True,))], 2, [1])
    with pytest.raises(ValueError):
        compare([Event(demand=1, layer=1, success=(True, True))], 2, [1])


def _exhaustive_choose_reference(counts, percent: int):
    n = len(counts)
    total = sum(counts)
    if percent == 0 or total == 0:
        return ()
    best_key = None
    best_cand = ()
    for r in range(1, n + 1):
        for comb in itertools.combinations(range(1, n + 1), r):
            s = sum(counts[i - 1] for i in comb)
            if s * 100 >= percent * total:
                cand = tuple(sorted(comb))
                key = (len(cand), -s, cand)
                if best_key is None or key < best_key:
                    best_key = key
                    best_cand = cand
        if best_key is not None:
            return best_cand
    return ()


def test_no_credit_on_first_event():
    events = [
        Event(demand=20, layer=1, success=(False,)),
        Event(demand=20, layer=2, success=(True,)),
    ]
    summary = compare(events, 2, [2])
    assert summary["full_hits"] == 1
    assert summary["retained_floor"] == 1
    assert summary["full_waste"] == 0
    assert summary["waste"] == 0
    assert summary["hits"] == 1


def test_choose_exhaustive_small_arrays():
    assert choose([], 95) == ()
    assert choose([0, 0, 0], 95) == ()
    assert choose([10, 20, 30], 0) == ()

    arrays = [
        [10, 10, 10],
        [50, 50],
        [5, 15, 25, 55],
        [0, 30, 30, 40],
        [1, 1, 1, 1, 96],
    ]
    percents = [1, 25, 50, 75, 90, 95, 100]
    for arr in arrays:
        for pct in percents:
            got = choose(arr, pct)
            exp = _exhaustive_choose_reference(arr, pct)
            assert got == exp


def test_skipped_waste_can_improve_retained_floor():
    events = [
        Event(demand=20, layer=0, success=()),
        Event(demand=0, layer=1, success=(False,)),
        Event(demand=1, layer=2, success=(True,)),
    ]
    summary = compare(events, 2, [2])
    assert summary["hits"] == 1
    assert summary["full_hits"] == 0
    assert summary["retained_floor"] == 0
    assert summary["full_waste"] == 1
    assert summary["waste"] == 0
    assert summary["full_projections"] == 2
    assert summary["projections"] == 1
