from __future__ import annotations

import itertools

import pytest

from luckyroute.eviction_intervals import maximum_saves, return_intervals


def _bruteforce_max_saves(intervals: list[tuple[int, int]], limit: int) -> int:
    best = 0
    for r in range(len(intervals) + 1):
        for subset in itertools.combinations(intervals, r):
            if not subset:
                continue
            pts = sorted({s for s, _ in subset} | {e for _, e in subset})
            ok = True
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                depth = sum(1 for s, e in subset if s <= a and e >= b)
                if depth > limit:
                    ok = False
                    break
            if ok and len(subset) > best:
                best = len(subset)
    return best


def test_return_intervals_basic_ordering_duplicates_and_layers() -> None:
    visits = [
        (0, [4, 5], [1, 2]), (1, [4], [1]), (1, [1], []),
        (0, [1, 2], [4, 5]), (0, [1], []), (0, [5], [1]),
        (0, [1], [5]),
    ]
    stream = ((layer, iter(demand), iter(victims)) for layer, demand, victims in visits)
    assert return_intervals(stream) == ((1, 2), (0, 3), (0, 3), (3, 5), (5, 6))


def test_return_intervals_unmatched_and_empty() -> None:
    assert return_intervals([]) == ()
    assert return_intervals([(0, [1], [99])]) == ()



@pytest.mark.parametrize(
    "visits",
    [
        [(0, [1], [2]), (0, [3], [2])],
        [(-1, [1], [])],
        [(True, [1], [])],
        [(0, [], [])],
        [(0, [1, 1], [])],
        [(0, [-1], [])],
        [(0, [True], [])],
        [(0, [1], [1])],
        [(0, [1], [2, 2])],
        [(0, [1], [-1])],
        [(0, [1], [True])],
    ],
)
def test_return_intervals_invalid_inputs(visits: list) -> None:
    with pytest.raises(ValueError):
        return_intervals(visits)


def test_maximum_saves_exhaustive_up_to_5_on_4_endpoints() -> None:
    base = [(s, e) for s in range(4) for e in range(s + 1, 4)]
    for k in range(6):
        for multiset in itertools.combinations_with_replacement(base, k):
            for limit in range(6):
                expected = _bruteforce_max_saves(list(multiset), limit)
                got = maximum_saves((iv for iv in multiset), limit)
                assert got == expected


def test_maximum_saves_touching_and_invalid_inputs() -> None:
    assert maximum_saves([(0, 1), (1, 2), (2, 3)], 1) == 3
    for bad_iv in [(-1, 1), (2, 2), (3, 1), (True, 2), (0, False), (0,)]:
        with pytest.raises(ValueError):
            maximum_saves([bad_iv], 1)  # type: ignore[list-item]
    for bad_limit in [-1, True, False, 1.5]:
        with pytest.raises(ValueError):
            maximum_saves([(0, 1)], bad_limit)  # type: ignore[arg-type]


def _lazy_trajectories(demands, cache=frozenset({0, 1})):
    if not demands:
        yield (), (), 0
        return
    d, *rest = demands
    count = len(d - cache)
    for v in itertools.combinations(cache - d, count):
        new = (cache - set(v)) | d
        for calls, states, misses in _lazy_trajectories(rest, new):
            yield ((0, d, v),) + calls, (new,) + states, misses + count


def test_net_savings_on_all_four_visit_bundle_streams():
    # Compare every pair of lazy schedules for 3 IDs, 2 slots. No restriction
    # on their choice of victims beyond that required by simultaneous demand.
    subsets = [frozenset(s) for k in (1, 2) for s in itertools.combinations(range(3), k)]
    tight = slack = False
    for ds in itertools.product(subsets, repeat=4):
        schedules = list(_lazy_trajectories(ds))
        for trace, ref, base in schedules:
            intervals = return_intervals(trace)
            for _, actual, cost in schedules:
                peak = max(len(b - a) for a, b in zip(actual, ref))
                bound = maximum_saves(intervals, peak)
                assert base - cost <= bound
                tight |= bound == base - cost > 0
                slack |= bound > base - cost > 0
    assert tight and slack


def test_switch_uses_only_prior_calls_and_announced_victims(monkeypatch):
    import numpy as np
    from luckyroute.pin_runtime import Event
    from scripts import audit_eviction_intervals as audit

    # Initial {0,1}. Both reference misses evict the ID needed next.
    # At the first miss, 0 has high risk, but it has not been used yet.
    hot = np.array([[True, False, True]])
    blocks = np.array([[4, 1, 3]])
    calls = [(1, 1, [Event((2,), (1, 1), (0, 1), (0,))]),
             (1, 1, [Event((0,), (1, 1), (), (2,))]),
             (1, 1, [Event((2,), (1, 1), (), (0,))])]
    table = np.zeros(560, dtype=np.int64)
    table[audit.fc.static_features(blocks, hot)[0, 0]] = 100
    cfg = dict(caps=[2], hot=hot)

    def run():
        return audit.certify(audit.decisions(calls, cfg, blocks, table, limits=(1,)), 1)

    normal = run()
    assert normal["high"] == 100
    row = normal["by_limit"]["1"]
    assert row["ceiling"] == row["hindsight"]["saved"] == row["fixed"]["saved"] == 2
    assert row["repeat"]["saved"] == row["switch"]["saved"] == 0
    assert row["switch"]["high_price_evictions"] == 3

    monkeypatch.setattr(audit.fc, "labels", lambda d: np.zeros_like(d))
    blinded = run()["by_limit"]["1"]
    assert blinded["hindsight"]["saved"] == 0
    for k in ("fixed", "repeat", "switch"):
        assert blinded[k] == row[k]
    assert audit.price(1, 0, 2, 100) == audit.price(2, 1, 2, 100) == 100
    assert audit.price(3, 1, 2, 100) == 64
    with pytest.raises(ValueError, match="overlapping"):
        audit.pooled({"a": normal}, [["a"], ["a"]])
    pooled = audit.pooled({"a": normal, "b": normal}, [["a"], ["b"]])
    assert pooled["by_limit"]["1"]["switch"]["omit_one_group"] == [-2, -2]
    row["fixed"]["saved"] += 1
    with pytest.raises(ValueError, match="certified range"):
        audit.certify(normal, 1)



def test_disjoint_returns_cannot_always_share_a_single_hole():
    # Once x is saved, y remains absent even after x's interval closes.
    x, z = 0, 2
    trace = [(layer, (req,), (victim,)) for layer in (0, 1) for req, victim in ((z, x), (x, z))]
    assert maximum_saves(return_intervals(trace), 1) == 2
    schedules = list(_lazy_trajectories(({z}, {x})))
    feasible = []
    for choices in itertools.product(schedules, repeat=2):
        holes = [0, 0]
        peak = 0
        for layer, (_, states, _) in enumerate(choices):
            for state, ref in zip(states, ({1, 2}, {0, 1})):
                holes[layer] = len(ref - state)
                peak = max(peak, sum(holes))
        feasible.append((peak, sum(cost for _, _, cost in choices)))
    assert min(cost for _, cost in feasible) == 2
    assert min(cost for h, cost in feasible if h <= 1) == 3

