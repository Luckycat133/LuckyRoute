"""Scalar predictions, exact constrained decisions and interval limits."""
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from luckyroute import eviction_forecast as ev
from luckyroute.interval_guard import IntervalGuard, _priced


def _python_reference_fit(blocks, hot, streams):
    layers, experts = blocks.shape
    bins = ev._BINS
    coarse = ev._COARSE
    n = coarse * bins
    counts = [0] * n
    positives = [0] * n

    base = np.empty((layers, experts), dtype=np.int64)
    for layer in range(layers):
        order = sorted(range(experts), key=lambda e: (-int(blocks[layer, e]), e))
        rank = [0] * experts
        for pos, exp_id in enumerate(order):
            rank[exp_id] = pos
        for exp_id in range(experts):
            octile = (rank[exp_id] * bins) // experts
            bit = 1 if hot[layer, exp_id] else 0
            base[layer, exp_id] = bit * 35 * bins + octile

    def age_bucket(delta, seen):
        if not seen:
            return 0
        for idx, bound in enumerate((1, 2, 4, 8, 16), start=1):
            if delta <= bound:
                return idx
        return 6

    def freq_bucket(cnt):
        for idx, bound in enumerate((0, 1, 3, 7)):
            if cnt <= bound:
                return idx
        return 4

    for stream in streams:
        calls = stream.shape[0]
        last = [[0] * experts for _ in range(layers)]
        freq = [[0] * experts for _ in range(layers)]
        for t in range(calls):
            future_any = np.zeros((layers, experts), dtype=bool)
            for d in range(1, min(calls - t, ev.HORIZON + 1)):
                future_any |= stream[t + d]
            for layer in range(layers):
                for exp_id in range(experts):
                    if stream[t, layer, exp_id]:
                        continue
                    age = age_bucket(t + 1 - last[layer][exp_id], last[layer][exp_id] != 0)
                    fb = freq_bucket(freq[layer][exp_id])
                    cell = int(base[layer, exp_id]) + (5 * age + fb) * bins
                    counts[cell] += 1
                    if future_any[layer, exp_id]:
                        positives[cell] += 1
            for layer in range(layers):
                for exp_id in range(experts):
                    if stream[t, layer, exp_id]:
                        freq[layer][exp_id] += 1
                        last[layer][exp_id] = t + 1

    pool_counts = [0] * coarse
    pool_pos = [0] * coarse
    for c in range(coarse):
        sl = slice(c * bins, (c + 1) * bins)
        pool_counts[c] = sum(counts[sl])
        pool_pos[c] = sum(positives[sl])

    expected = np.empty(n, dtype=np.int64)
    for cell in range(n):
        c = cell // bins
        cnt = counts[cell]
        pos = positives[cell]
        p_cnt = pool_counts[c]
        p_pos = pool_pos[c]
        prior = Fraction(p_pos + 1, p_cnt + 2)
        posterior = (pos + ev.SMOOTH * prior) / (cnt + ev.SMOOTH)
        scaled = posterior * ev.SCALE
        whole, frac = divmod(scaled.numerator, scaled.denominator)
        if 2 * frac >= scaled.denominator:
            whole += 1
        expected[cell] = whole
    return expected


def test_fit_matches_python_scalar_and_fraction_rounding():
    rng = np.random.default_rng(7)
    layers, experts = 2, 16
    blocks = rng.integers(0, 5, size=(layers, experts), dtype=np.int64)
    blocks[0, 3] = blocks[0, 11] = 10  # explicit tie -> smaller ID first
    hot = rng.random((layers, experts)) < 0.35

    s1 = rng.random((28, layers, experts)) < 0.25
    s2 = rng.random((10, layers, experts)) < 0.25
    table, meta = ev.fit(blocks, hot, [s1, s2])

    expected = _python_reference_fit(blocks, hot, [s1, s2])
    assert table.shape == (ev._COARSE * ev._BINS,)
    assert table.dtype == np.int64
    assert np.array_equal(table, expected)
    assert meta["groups"] == 2
    assert meta["calls"] == len(s1) + len(s2)


def test_horizon_and_isolation():
    a = np.zeros((12, 1, 8), dtype=bool)
    a[9, 0, 0] = True
    labels = ev.labels(a)
    assert np.array_equal(np.flatnonzero(labels[:, 0, 0]), np.arange(1, 9))
    hot = a[0]
    blocks = hot.astype(np.uint32)
    _, separate = ev.fit(blocks, hot, (a[:9], a[9:]))
    assert separate["positives"] == 0
    for invalid in ([], [a[..., :-1]], [a.astype(int)], [~np.zeros_like(a)]):
        with pytest.raises(ValueError):
            ev.fit(blocks, hot, invalid)
    with pytest.raises(ValueError):
        ev.History(blocks, hot).observe(a)


def test_every_feasible_price_and_margin():
    ids = frozenset(range(4))
    last = {0: 2, 2: 0}
    for size in range(4):
        for t in combinations(ids, size):
            target = frozenset(t)
            for m in range(1, len(ids-target)+1):
                sets = [frozenset(s) for s in combinations(ids, m)]
                for values in product(range(3), repeat=len(ids)):
                    order = sorted(ids-target, key=lambda i: (values[i], last.get(i, -1), i))
                    fallback = set(order[:m])
                    for premium in (0, 1, 2):
                        def cost(v):
                            r = len(v & target)
                            return (sum(values[i] for i in v)+r*premium, r,
                                    sum(last.get(i, -1) for i in v), sum(v))
                        for room in range(m+1):
                            actual = _priced(ids, target, set(), values, last, m, room, premium)
                            assert actual in sets and len(actual & target) <= room
                            assert cost(actual) == min(cost(v) for v in sets if len(v & target) <= room)
                            assert actual-target <= fallback
                            for i, j in product(actual & target, fallback-actual):
                                assert values[i]+premium < values[j]


def test_equal_gain_abstains_and_bad_scores_cannot_advance_state():
    for premium in (3, 4):
        guard = IntervalGuard([{0, 1, 2, 3}], [4], limit=1)
        for bad in (dict(values=[1, 1]), dict(values=[1, 2, -1, 3]), dict(premium=True),
                    dict(values=[1, 2, 3, 0.5]), dict(premium=1)):
            with pytest.raises(ValueError):
                guard.visit(0, {4}, {0}, **bad)
            assert guard.caches(0)[0] == guard.caches(0)[1] == frozenset(range(4))
        v = guard.visit(0, {4}, {0}, values=[5, 1, 2, 3], premium=premium)
        assert v.victims == ({1} if premium == 3 else {0})
        assert v.new_displacements == v.displaced == int(premium == 3)
        # A reference hit on the hole realizes the entire risk immediately.
        v = guard.visit(0, {1}, set(), values=[5, 1, 2, 3, 4], premium=premium)
        assert v.excess == int(premium == 3)
        assert v.displaced == v.new_displacements == 0


def test_all_fixed_forecast_comparisons_on_tiny_physical_trace():
    from luckyroute.pin_runtime import Event
    from scripts import replay_eviction_forecast as replay

    hot = np.array([[True, True, False, False]])
    blocks = np.array([[9, 2, 0, 1]])
    table = np.zeros(ev._BINS * ev._COARSE, dtype=int)
    calls = [(1, 1, [Event((d,), (1, miss), init, victims)]) for d, miss, init, victims in (
        (3, 1, (0, 2), (0,)), (0, 1, (), (2,)), (0, 0, (), ()), (3, 0, (), ()))]
    cases = replay.replay(calls, dict(caps=[2], hot=hot), blocks, table)
    assert cases["reference"]["misses"] == cases["forecast"]["misses"] == 2
    assert cases["roster"]["misses"] == 1
    report = replay.aggregate({"a": dict(cases, minimum=1)}, [["a"]])
    assert report["totals"]["roster"]["change"] == -1
    with pytest.raises(ValueError, match="overlapping"):
        replay.aggregate({"a": dict(cases, minimum=1)}, [["a"], ["a"]])



def test_independent_controls_use_free_slots_then_match_full_cache_replay():
    from luckyroute import block_cache

    rng = np.random.default_rng(114)
    demand = np.zeros((63, 2, 10), dtype=bool)
    for layer in range(2):
        for row in demand:
            row[layer, rng.choice(10, size=int(rng.integers(1, 6)), replace=False)] = True
    initial = np.zeros_like(demand[0])
    initial[:, :5] = True
    initial[1, 7] = True
    risk = np.zeros_like(demand, dtype=np.int64)
    controls = ev.independent(demand, initial, [5, 6], risk)
    common = block_cache.replay(demand, initial)
    for rule, baseline in (("lru", "lru"), ("decay", "lfu"), ("standalone", "lru")):
        assert np.array_equal(controls[rule], common[baseline])
    empty = ev.independent(demand, np.zeros_like(initial), [10, 10], risk)
    for row in empty.values():
        assert np.array_equal(row.sum(axis=0), demand.any(axis=0).sum(axis=1))
    with pytest.raises(ValueError):
        ev.independent(demand, initial, [1, 5], risk)


def test_swap_audit_scores_predictions_after_visits():
    from luckyroute.pin_runtime import Event
    from scripts import replay_eviction_forecast as replay

    hot = np.array([[True, False, False]])
    blocks = np.array([[8, 0, 0]])
    table = np.zeros(ev._BINS * ev._COARSE, dtype=int)
    table[ev._BINS * 35:] = ev.SCALE
    first = (1, 1, [Event((2,), (1, 1), (0, 1), (0,))])
    second = (1, 1, [Event((0,), (1, 1), (), (1,))])
    kw = dict(config=dict(caps=[2], hot=hot), blocks=blocks, table=table)
    short = replay.replay([first], **kw)
    full = replay.replay([first, second], **kw)
    assert short["forecast"]["new_holes"] == full["forecast"]["new_holes"] == 1
    assert short["diagnostics"]["saved"] == dict(count=1, predicted_units=ev.SCALE, reused=0)
    assert full["diagnostics"]["saved"] == dict(count=1, predicted_units=ev.SCALE, reused=1)
    assert full["diagnostics"]["lost"] == dict(count=1, predicted_units=0, reused=0)
    assert full["forecast"]["misses"] == 1

