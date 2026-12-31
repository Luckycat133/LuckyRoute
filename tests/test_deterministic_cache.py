"""Pure-CPU tests verifying bit-deterministic routing across arbitrary SSD latencies."""

from __future__ import annotations

import numpy as np
import pytest

from luckyroute.deterministic_cache import (
    DeterministicCacheConfig,
    DeterministicLogicalSlotCache,
)
from luckyroute.elastic_topk import (
    ElasticTopKConfig,
    route_three_action_batch_union_numpy,
)


def _run_trace_on_device(ssd_fetch_ms: float, jitter_seed: int):
    rng_trace = np.random.default_rng(2026)
    rng_jit = np.random.default_rng(jitter_seed)
    n_layers, n_experts, topk, nb = 8, 64, 6, 4
    caps = (40, 38, 36, 32, 28, 24, 20, 18)

    cache = DeterministicLogicalSlotCache(
        DeterministicCacheConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            capacities=caps,
            max_logical_prefetch_admit=3,
        )
    )
    ecfg = ElasticTopKConfig(
        n_layers=n_layers,
        topk=topk,
        shallow_protected_layers=2,
        k_min_deep=4,
        lam_ssd=0.08,
        lam_ram=0.012,
    )

    routed_history = []
    now_ms = 0.0
    for _step in range(15):
        for lid in range(n_layers):
            scores = np.exp(rng_trace.normal(-1.2, 1.3, size=(nb, n_experts))).astype(np.float32)
            bias = np.zeros(n_experts, dtype=np.float32)
            logical_mask = cache.get_logical_mask(lid)
            res = route_three_action_batch_union_numpy(
                lid=lid,
                scores=scores,
                bias=bias,
                resident_mask=logical_mask,
                layer_sensitivity=0.5 ** (lid / 2.0),
                cfg=ecfg,
            )
            routed_history.append((res.indices.copy(), res.weights.copy()))

            # Physical latency varies wildly per device & random jitter
            phys_ms = max(0.05, ssd_fetch_ms * float(rng_jit.uniform(0.2, 3.0)))
            cache.execute_layer_access(lid, res.indices.ravel().tolist(), now_ms=now_ms, ssd_fetch_ms=phys_ms)

            # Deterministic lookahead prefetch into layer lid + 1
            if lid + 1 < n_layers:
                pred_scores = [(float(scores[:, e].max()), e) for e in range(n_experts)]
                pf_phys_ms = max(0.05, ssd_fetch_ms * float(rng_jit.uniform(0.2, 3.0)))
                cache.commit_deterministic_prefetch(
                    lid + 1, pred_scores, now_ms=now_ms, ssd_fetch_ms=pf_phys_ms
                )
            now_ms += 1.5
    return routed_history, cache.state_digest(), cache.stats


def test_bit_identical_routing_across_heterogeneous_ssd_speeds() -> None:
    """Gen5 NVMe (0.5ms), M2 Ultra NVMe (3.5ms), and USB4 SSD (15ms) produce 100% identical routes."""
    hist_gen5, dig_gen5, st_gen5 = _run_trace_on_device(ssd_fetch_ms=0.5, jitter_seed=1)
    hist_m2u, dig_m2u, st_m2u = _run_trace_on_device(ssd_fetch_ms=3.5, jitter_seed=42)
    hist_usb4, dig_usb4, st_usb4 = _run_trace_on_device(ssd_fetch_ms=15.0, jitter_seed=999)

    assert dig_gen5 == dig_m2u == dig_usb4
    assert st_gen5.logical_hits == st_m2u.logical_hits == st_usb4.logical_hits
    assert st_gen5.logical_misses == st_m2u.logical_misses == st_usb4.logical_misses
    assert st_gen5.prefetch_admitted == st_m2u.prefetch_admitted == st_usb4.prefetch_admitted
    # Physical stall time DOES differ across hardware speeds, while logical routing is 100% invariant
    assert st_gen5.total_stall_ms < st_m2u.total_stall_ms < st_usb4.total_stall_ms

    for (i1, w1), (i2, w2), (i3, w3) in zip(hist_gen5, hist_m2u, hist_usb4):
        assert np.array_equal(i1, i2) and np.array_equal(i2, i3)
        assert np.array_equal(w1, w2) and np.array_equal(w2, w3)


def test_config_validation_and_numpy_int_support() -> None:
    cfg = DeterministicCacheConfig(
        n_layers=np.int64(2),
        n_experts=np.int64(8),
        capacities=(np.int64(4), np.int64(3)),
        max_logical_prefetch_admit=np.int64(1),
        decay=np.float32(0.9),
        eviction_policy="lru",
    )
    cache = DeterministicLogicalSlotCache(cfg)
    assert cache.n_layers == 2 and cache.n_experts == 8

    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=0, n_experts=4, capacities=())
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=2, n_experts=4, capacities=(5, 2))
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=1, n_experts=4, capacities=(0,))
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=1, n_experts=4, capacities=(2,), decay=0.0)
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=1, n_experts=4, capacities=(2,), decay=1.5)
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=1, n_experts=4, capacities=(2,), eviction_policy="fifo")
    with pytest.raises(ValueError):
        DeterministicCacheConfig(n_layers=1, n_experts=4, capacities=(True,))


def test_initial_hot_validation_and_partial_fill() -> None:
    cfg = DeterministicCacheConfig(n_layers=1, n_experts=8, capacities=(4,))
    cache = DeterministicLogicalSlotCache(cfg, initial_hot=[[np.int64(6), np.int32(2)]])
    assert cache.logical_resident[0][6]
    assert cache.logical_resident[0][2]
    assert cache.state_digest() == ((0, 1, 2, 6),)

    with pytest.raises(ValueError):
        DeterministicLogicalSlotCache(cfg, initial_hot=[[1, 1]])
    with pytest.raises(ValueError):
        DeterministicLogicalSlotCache(cfg, initial_hot=[[-1]])
    with pytest.raises(ValueError):
        DeterministicLogicalSlotCache(cfg, initial_hot=[[8]])
    with pytest.raises(ValueError):
        DeterministicLogicalSlotCache(cfg, initial_hot=[[0, 1, 2, 3, 4]])


def test_atomic_rejection_and_stall_completion_semantics() -> None:
    cfg = DeterministicCacheConfig(
        n_layers=1,
        n_experts=8,
        capacities=(3,),
        max_logical_prefetch_admit=2,
    )
    cache = DeterministicLogicalSlotCache(cfg, initial_hot=[[0, 1, 2]])
    before_digest = cache.state_digest()
    before_step = cache.step

    # Oversized unique demand (> capacity) must fail atomically without state mutation
    with pytest.raises(ValueError):
        cache.execute_layer_access(0, [0, 1, 2, 3], now_ms=10.0, ssd_fetch_ms=5.0)
    assert cache.state_digest() == before_digest
    assert cache.step == before_step

    # Invalid candidate score (NaN) must raise without mutating state
    with pytest.raises(ValueError):
        cache.commit_deterministic_prefetch(0, [(float("nan"), 4)], now_ms=10.0, ssd_fetch_ms=5.0)

    # Prefetch sets future completion timestamp; serial miss sum governs stall
    admitted = cache.commit_deterministic_prefetch(
        0, [(1.0, 5), (0.9, 4)], now_ms=0.0, ssd_fetch_ms=2.0
    )
    assert admitted == [5, 4]
    misses, stall = cache.execute_layer_access(0, [4, 5, 6], now_ms=0.0, ssd_fetch_ms=3.0)
    assert misses == 1
    assert stall == 3.0
    assert cache.physical_ready_at_ms[0][6] == 3.0


@pytest.mark.parametrize("inflight", [0, 7])
def test_overlapping_prefetch_independent_of_id_and_serial_demand_times(inflight):
    cfg = DeterministicCacheConfig(1, 8, (4,))
    cache = DeterministicLogicalSlotCache(cfg, initial_hot=[[1, 2, 3, 4]])
    cache.commit_deterministic_prefetch(0, [(0.9, inflight)], now_ms=0., ssd_fetch_ms=9.)
    assert cache.execute_layer_access(0, [inflight, 5, 6, 5], now_ms=1., ssd_fetch_ms=3.) == (2, 8.)
    assert cache.physical_ready_at_ms[0][5] == 4.
    assert cache.physical_ready_at_ms[0][6] == 7.


@pytest.mark.parametrize("invalid", [-1, True, 8, 1.25])
def test_bad_expert_in_batch_cannot_mutate_simulation(invalid):
    cache = DeterministicLogicalSlotCache(DeterministicCacheConfig(1, 8, (4,)))
    for call, args in ((cache.commit_deterministic_prefetch, [(1., 7), (0., invalid)]),
                       (cache.execute_layer_access, [5, invalid])):
        with pytest.raises(ValueError):
            call(0, args)
        assert cache.state_digest() == ((0, 1, 2, 3),)
        assert cache.step == cache.stats.logical_misses == cache.stats.prefetch_admitted == 0
