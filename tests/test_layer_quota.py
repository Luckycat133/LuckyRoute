from __future__ import annotations

from itertools import combinations, product
import numpy as np
import pytest

from luckyroute.interval_guard import IntervalGuard
from luckyroute.layer_quota import allocate, curve, restrict


def test_curve_interleaved_empty_and_ties() -> None:
    visits = [
        (0, {1}, set()),
        (2, {10, 12}, set()),
        (0, {2}, {1}),
        (2, {11, 13}, {10, 12}),
        (0, {1}, {2}),
        (2, {10, 12}, {11, 13}),
    ]
    out = curve(iter(visits), layers=3, limit=2)
    assert out.dtype == np.int64
    assert out.tolist() == [[0, 1, 1], [0, 0, 0], [0, 1, 2]]
    with pytest.raises(ValueError):
        curve(visits, layers=2, limit=1)


def test_allocate_vs_bruteforce_and_validation() -> None:
    rng = np.random.default_rng(7)
    for _ in range(30):
        layers = int(rng.integers(1, 4))
        steps = int(rng.integers(2, 5))
        max_g = int(rng.integers(1, 5))
        gains = np.zeros((layers, steps + 1), dtype=np.uint32 if rng.random() < 0.5 else np.int64)
        for l in range(layers):
            vals = sorted((int(rng.integers(0, max_g + 1)) for _ in range(steps)), reverse=True)
            acc = 0
            for i, g in enumerate(vals):
                acc += g
                gains[l, i + 1] = acc
        budget = int(rng.integers(0, layers * steps + 1))
        got = allocate(gains, budget)
        possible = (t for t in product(range(steps+1), repeat=layers) if sum(t) == budget)
        best = max((sum(int(gains[l, q]) for l, q in enumerate(t)), t) for t in possible)
        assert got == best[1]

    tied = np.array([[0, 3, 5], [0, 3, 5]], dtype=np.int64)
    assert allocate(tied, 1) == (1, 0)
    assert allocate(tied, 2) == (1, 1)

    bad_uint = np.array([[0, 4, 3]], dtype=np.uint32)
    with pytest.raises(ValueError):
        allocate(bad_uint, 1)
    with pytest.raises(ValueError):
        allocate(np.array([[1, 2]]), 0)
    with pytest.raises(ValueError):
        allocate(np.array([[0, 2, 3]]), -1)


@pytest.mark.parametrize("limit", [0, 1, 2, 4])
def test_restrict_bruteforce_price_and_hole_constraints(limit):
    import random
    rng = random.Random(19)
    initial, caps = [{0, 1, 2}, {2, 3, 4}], (3, 3)
    for quotas in ((0, 0), (1, 1), (1, 2), (3, 3)):
        guard = IntervalGuard(initial, caps, limit)
        last = [[-1]*7 for _ in caps]
        excess = holes = 0
        for t in range(120):
            layer = rng.randrange(2)
            actual, ref = guard.caches(layer)
            need = set(rng.sample(range(7), rng.randint(1, 3)))
            victims = set(rng.sample(sorted(ref-need), len(need-ref)))
            after = (ref-victims) | need
            values = [rng.randrange(7) for _ in range(7)]
            premium = rng.randrange(3)
            adjusted = restrict(actual, ref, need, victims, quotas[layer], values, last[layer])
            step = guard.visit(layer, need, victims, values=adjusted, premium=premium)

            def cost(chosen):
                return sum(values[e] for e in chosen) + premium*len(chosen & after)

            excess = max(0, excess+len(need-actual)-len(need-ref))
            other = holes-len(ref-actual)
            options = []
            for selected in combinations(sorted(actual-need), len(need-actual)):
                choice = set(selected)
                missing = len(after-((actual-choice) | need))
                if missing <= quotas[layer] and excess+other+missing <= limit:
                    options.append(cost(choice))
            a, b = guard.caches(layer)
            holes = other+len(b-a)
            assert b == after and len(b-a) <= quotas[layer]
            assert step.excess == excess and step.displaced == holes
            assert excess+holes <= limit and cost(step.victims) == min(options)
            for e in need:
                last[layer][e] = t


def test_no_permission_when_old_holes_exceed_local_quota():
    with pytest.raises(ValueError, match="existing holes"):
        restrict({1, 2}, {2, 3}, {2}, set(), 0, [0]*4, [-1]*4)


def test_one_extra_unit_only_in_active_layers():
    from scripts.replay_layer_quota import profiles

    limits = profiles(np.array([[0, 9, 15, 16], [0, 8, 13, 14], [0, 4, 8, 12]]), 3)
    assert limits["pool"] == limits["split"] == [2, 1, 0]
    assert limits["extra"] == [3, 2, 0]
    assert limits["wide"] == [2, 2, 1]


def test_shared_replay_recovers_original_and_counts_every_visit():
    from luckyroute.eviction_duration import fit, events
    from luckyroute.pin_runtime import Event
    from scripts import replay_layer_quota as study, replay_eviction_duration as reference

    rng = np.random.default_rng(1188)
    layers = 20
    blocks = rng.integers(0, 20, (layers, 13))
    cfg = dict(caps=[7]*layers, hot=blocks > 10)
    cache = [set(range(7)) for _ in range(layers)]
    stream, visits = [], []
    for t in range(18):
        rows = []
        for l, bank in enumerate(cache):
            ids = tuple(rng.choice(13, size=4, replace=False).tolist())
            misses = len(set(ids)-bank)
            victims = tuple(rng.choice(sorted(bank-set(ids)), size=misses, replace=False).tolist())
            rows.append(Event(ids, (4, misses), tuple(sorted(bank)) if t == 0 else (), victims))
            visits.append((l, ids, victims))
            bank.difference_update(victims)
            bank.update(ids)
        stream.append((2, 1, rows))
    limits = study.profiles(curve(visits, layers, study.LIMIT), study.LIMIT)
    estimate = fit(blocks, cfg["hot"], [events(stream, blocks.shape)])
    table = estimate.plain
    base = reference.replay(stream, cfg, blocks, estimate.prices(), table)
    obs = study.replay(stream, cfg, blocks, limits, table)
    assert obs["shared"] == base["original"]
    for name in study.METHODS:
        row = obs[name]
        assert row["saved"] == obs["reference"]-row["misses"]
        assert row["saved"] == row["favorable"]-row["unfavorable"]
        assert 0 <= row["worst_interval"] <= row["peak"] <= study.LIMIT
        assert row["opened"] <= row["area"] <= study.LIMIT*len(stream)
