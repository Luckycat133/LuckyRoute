"""Fixed-roster Cache-Prior control and two eligibility schedules.

Boost the native winner and all logically resident experts by a fitted
layer range times a shared multiplier. Always reduce the mixture in
original key order. The recovery variants share only the first-pass IDs
and use no rejected history. Proposal order itself is irrelevant.
"""
from __future__ import annotations

from functools import lru_cache

from . import mass_metal

_SOURCE = r"""
    constexpr int PER = (NE+31)/32;
    const uint lane = thread_index_in_simdgroup;
    const uint t = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint past = HISTORY ? uint(prior_shape[0]) : 0u;
    const auto sc = scores + t*NE;
    threadgroup uint proposals[16*TOPK];
    for (uint i=tid; i<past*TOPK; i+=threads_per_threadgroup.x)
        proposals[i] = uint(prior[i]);

    float values[PER];
    for (int i=0; i<PER; ++i) {
        const int e = int(lane)+32*i;
        values[i] = e<NE ? sc[e]+bias[e] : -INFINITY;
    }
    int native_ids[TOPK];
    for (int j=0; j<TOPK; ++j) {
""" + mass_metal._PICK + r"""
        native_ids[j] = bi;
    }

    // Recompute the boosted keys instead of moving a penalty across
    // the comparison. A tie after float32 addition must favor lower ID.
    for (int i=0; i<PER; ++i) {
        const int e = int(lane)+32*i;
        values[i] = e<NE ? (sc[e]+bias[e])+((slots[e]>=0 || e==native_ids[0]) ? params[1] : 0.f)
                         : -INFINITY;
    }
    int bought[TOPK];
    for (int j=0; j<TOPK; ++j) {
""" + mass_metal._PICK + r"""
        bought[j] = bi;
        if (lane==0u) {
            proposals[(past+t)*TOPK+j] = uint(bi);
            log_ids[t*TOPK+j] = uint(bi);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i=0; i<PER; ++i) values[i] = -INFINITY;
    for (int j=0; j<TOPK; ++j) {
        const int e = bought[j];
        if (uint(e)%32u==lane) values[e/32] = sc[e]+bias[e];
    }
    if (RECOVER) {
        // Each of the first k lanes checks one original ID. A committed
        // group always spans a subset of rows 0..7 or 8..15.
        bool seen = false;
        const uint end = past+t;
        if (lane < TOPK) {
            const int e = native_ids[lane];
            for (uint i=(end/8u)*8u*TOPK; i<end*TOPK; ++i)
                seen = seen || proposals[i]==uint(e);
        }
        for (int j=0; j<TOPK; ++j) {
            const int e = native_ids[j];
            const uint allow = simd_shuffle(uint(seen), ushort(j));
            if (allow && uint(e)%32u==lane) values[e/32] = sc[e]+bias[e];
        }
    }

    int chosen[TOPK];
    for (int j=0; j<TOPK; ++j) {
""" + mass_metal._PICK + r"""
        chosen[j] = bi;
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx

    start = "    if (lane == 0) {\n        float wsum = 0.0f;"
    if mass_metal._SOURCE.count(start) != 1:
        raise RuntimeError("review the serving normalization code")
    return mx.fast.metal_kernel(
        name="luckyroute_range_prior",
        input_names=["scores", "bias", "slots", "params", "prior"],
        output_names=["out_idx", "out_w", "log_ids"],
        source=_SOURCE + mass_metal._SOURCE[mass_metal._SOURCE.index(start):])


def route(scores, bias, slots, params, k, prior, *, recover):
    """Return sorted selections, weights and first-pass IDs for commit."""
    import mlx.core as mx

    if (scores.ndim != 2 or not 1 <= scores.shape[0] <= 8
            or type(k) is not int or not 1 <= k <= min(scores.shape[1], 16) or scores.shape[1] > 1024
            or bias.shape != (scores.shape[1],) or slots.shape != bias.shape
            or params.shape != (2,) or type(recover) is not bool):
        raise ValueError("unsupported gate geometry or recovery mode")
    if (slots.dtype != mx.int32 or any(t.dtype != mx.float32 for t in (scores, bias, params))):
        raise TypeError("expected int32 slots and float32 scores, bias and parameters")
    if prior is not None and (not recover or prior.ndim != 2 or prior.shape[1] != k
                              or not 1 <= prior.shape[0] < 8 or prior.dtype != mx.uint32):
        raise ValueError("expected a short committed prefix of uint32 first-pass IDs")
    width, experts = scores.shape
    return _kernel()(
        inputs=[scores, bias, slots, params, slots if prior is None else prior],
        template=[("NE", experts), ("TOPK", k), ("HISTORY", int(prior is not None)),
                  ("RECOVER", int(recover))],
        grid=(width*32, 1, 1), threadgroup=(width*32, 1, 1),
        output_shapes=[(width, k)]*3, output_dtypes=[mx.uint32, mx.float32, mx.uint32])

