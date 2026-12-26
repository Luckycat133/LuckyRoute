"""Pure-CPU tests verifying bit-deterministic routing across arbitrary SSD latencies."""

from __future__ import annotations

import numpy as np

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
