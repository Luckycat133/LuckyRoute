"""Independent set-valued pagination checks, including the offline minimum."""
from itertools import combinations

import numpy as np
import pytest

from luckyroute import block_cache
from luckyroute.deterministic_cache import DeterministicCacheConfig, DeterministicLogicalSlotCache


def exhaustive(trace, initial):
    cap = int(initial.sum())
    states = {frozenset(np.flatnonzero(initial)): 0}
    for row in trace:
        need = frozenset(np.flatnonzero(row))
        result = {}
        for have, previous in states.items():
            price = previous + len(need - have)
            for keep in combinations(have - need, cap - len(need)):
                after = need.union(keep)
                result[after] = min(price, result.get(after, price))
        states = result
    return min(states.values())


@pytest.mark.parametrize("seed", range(10))
def test_offline_is_minimum_and_online_counts_match_simulation(seed):
    rng = np.random.default_rng(seed)
    for e, caps in ((4, [1, 2, 3]), (7, [2, 4, 7])):
        initial = np.stack([rng.permutation(e) < c for c in caps])
        sets = np.stack([[rng.permutation(e) < rng.integers(c+1) for c in caps] for _ in range(16)])
        before = sets.copy(), initial.copy()
        result = block_cache.replay(sets, initial)
        for layer, row in enumerate(initial):
            assert result["offline"][:, layer].sum() == exhaustive(sets[:, layer], row)
        for policy in ("lru", "lfu"):
            cache = DeterministicLogicalSlotCache(
                DeterministicCacheConfig(3, e, tuple(caps), eviction_policy=policy),
                initial_hot=[np.flatnonzero(row) for row in initial])
            for t, step in enumerate(sets):
                for layer, demand in enumerate(step):
                    expected, _ = cache.execute_layer_access(layer, np.flatnonzero(demand))
                    assert expected == result[policy][t, layer]
        np.testing.assert_array_equal(before[0], sets)
        np.testing.assert_array_equal(before[1], initial)


def test_malformed_and_unserviceable():
    d = np.ones((2, 1, 4), dtype=bool)
    hot = d[0].copy()
    for bad, layout in ((d[0], hot), (d, hot[0]), (d, ~hot), (d.astype(float), hot), (d[:0], hot)):
        with pytest.raises(ValueError):
            block_cache.replay(bad, layout)
    hot[0, 1] = False
    with pytest.raises(ValueError):
        block_cache.replay(d, hot)


def test_all_four_block_streams_two_of_four():
    """All 11^4 demand streams for two slots and four IDs, including empty blocks."""
    from itertools import product

    sets = [np.isin(np.arange(4), row) for n in (0, 1, 2) for row in combinations(range(4), n)]
    cases = np.array(list(product(sets, repeat=4)), dtype=bool)
    initial = np.broadcast_to(np.array([True, True, False, False]), (len(cases), 4))
    minimum = block_cache.replay(cases.transpose(1, 0, 2), initial)["offline"].sum(axis=0)
    # Forward DP over every possible cache state. Transitions can add
    # demanded experts only, and must cover the entire pinned demand.
    states = np.stack(sets[-6:])
    cost = np.where(np.all(states[None] == initial[:, None], axis=2), 0, 99)
    for demands in cases.transpose(1, 0, 2):
        need = demands[:, None, :]
        loads = (need & ~states).sum(axis=2)
        feasible = np.all(~need | states, axis=2)
        allowed = ~np.any(states[None, None] & ~(need | states)[:, :, None], axis=3)
        next_cost = np.where(allowed, (cost + loads)[:, :, None], 99).min(axis=1)
        cost = np.where(feasible, next_cost, 99)
    np.testing.assert_array_equal(minimum, cost.min(axis=1))
