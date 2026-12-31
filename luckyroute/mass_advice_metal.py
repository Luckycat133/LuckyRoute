"""Fused deterministic purchase proposals for at most eight gate positions.

The learned table is fixed. Prior occurrences, independent of any purchases,
suffice to forecast future cost. A second prefix test handles paid IDs. The
serial implementation is an equivalent barrier-per-row hardware control.
No sampler or randomized guarantee is part of this kernel.
"""
from __future__ import annotations

from functools import lru_cache

from .mass_metal import _PICK


_SOURCE = r"""
    constexpr int PER = (NE+31)/32;
    const uint lane = thread_index_in_simdgroup;
    const uint t = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint width = threads_per_threadgroup.x/32;
    const auto sc = scores + t*NE;
    // Low byte: native occurrence bitmap. Second byte: purchase proposals.
    threadgroup atomic_uint record[NE];
    for (uint e=tid; e<uint(NE); e+=threads_per_threadgroup.x)
        atomic_store_explicit(&record[e], 0u, memory_order_relaxed);
    float values[PER];
    #pragma clang loop unroll(full)
    for (int i=0; i<PER; ++i) {
        int e = int(lane)+32*i;
        values[i] = e<NE ? sc[e]+bias[e] : -INFINITY;
    }
    int orig[TOPK];
    float total = 0.f;
    for (int j=0; j<TOPK; ++j) {
""" + _PICK + r"""
        orig[j] = bi;
        total += sc[bi];
    }
    // Only the owners of native cold ranks write to a record.
    const int id = orig[min(int(lane), TOPK-1)];
    const bool cold = lane < uint(TOPK) && slots[id] < 0;
    const uint bit = 1u << t;
    if (!SERIAL) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cold)
            atomic_fetch_or_explicit(&record[id], bit, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float w = total>0.f ? sc[id]/total : 0.f;
    const float cost = SQUARED ? w*w : w;
    int band = int(cost >= .25f*params[1]) + int(cost >= .5f*params[1])
             + int(cost >= params[1]);
    for (uint phase=0; phase<(SERIAL ? width : 1u); ++phase) {
        if (cold && (!SERIAL || phase == t)) {
            // Ignore higher lanes, all proposals, and this row itself.
            const uint seen = atomic_load_explicit(&record[id], memory_order_relaxed);
            const uint count = min(popcount(seen & (bit-1u)), 2u);
            const uint cell = ((t*3u+count)*uint(TOPK)+lane)*4u+uint(band);
            const bool ask = cost>0.f && cost >= params[2]*(1.f-credit[cell]);
            const uint flags = (SERIAL ? bit : 0u) | (ask ? (bit<<8u) : 0u);
            if (flags) atomic_fetch_or_explicit(&record[id], flags, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Every lane must see the same number of spares before entering _PICK.
    int chosen[TOPK];
    int n = 0;
    for (int j=0; j<TOPK; ++j) {
        int e = orig[j];
        const uint flags = atomic_load_explicit(&record[e], memory_order_relaxed);
        if (slots[e] >= 0 || ((flags>>8u) & ((bit<<1u)-1u)) || total <= 0.f)
            chosen[n++] = e;
    }
    if (n < TOPK) {
        // The first scan removed all native IDs. All remaining residents
        // follow every retained native ID in the original total order.
        #pragma clang loop unroll(full)
        for (int i=0; i<PER; ++i) {
            int e = int(lane)+32*i;
            if (e >= NE || slots[e] < 0) values[i] = -INFINITY;
        }
        for (int j=n; j<TOPK; ++j) {
""" + _PICK + r"""
            if (best == -INFINITY) {
                // A physical cache may have fewer than k hot weights during
                // warmup. Return the complete original row in that case.
                for (int r=0; r<TOPK; ++r) chosen[r] = orig[r];
                break;
            }
            chosen[j] = bi;
        }
    }
    if (lane == 0) {
        float wsum = 0.f;
        for (int j=0; j<TOPK; ++j) wsum += sc[chosen[j]];
        const float inv = params[0] / (wsum + 1e-20f);
        for (int j=0; j<TOPK; ++j) {
            out_idx[t*TOPK+j] = uint(chosen[j]);
            out_w[t*TOPK+j] = sc[chosen[j]] * inv;
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(
        name="luckyroute_mass_advice", input_names=["scores", "bias", "slots", "params", "credit"],
        output_names=["out_idx", "out_w"], source=_SOURCE,
    )


def route_advice_metal(scores, bias, slots, params, credit, k, *, power=1, serial=False):
    """Route one ordered stream. Treat negative slot IDs as absent.

    Callers must supply finite nonnegative scores, finite additive bias, a table
    of credits in [0,1] with eight positions, and three positive scalars
    (normalization scale, training fee, decision fee). No synchronous host
    reads on the fast path. The scoring reference for this kernel is float32.
    """
    import mlx.core as mx
    if (scores.ndim != 2 or type(k) is not int or not 1 <= scores.shape[0] <= 8
            or not 1 <= k <= min(scores.shape[1], 16) or scores.shape[1] > 1024
            or slots.shape != (scores.shape[1],) or bias.shape != slots.shape
            or params.shape != (3,) or credit.shape != (8*3*k*4,)
            or type(power) is not int or power not in (1, 2) or type(serial) is not bool):
        raise ValueError("expected a single block of 1..8 positions and a matching credit table")
    if slots.dtype != mx.int32 or any(v.dtype != mx.float32 for v in (scores, bias, params, credit)):
        raise TypeError("expected int32 slots and float32 gate data")
    width, experts = scores.shape
    return _kernel()(
        inputs=[scores, bias, slots, params, credit],
        template=[("NE", experts), ("TOPK", k), ("SERIAL", int(serial)), ("SQUARED", int(power == 2))],
        grid=(width*32, 1, 1), threadgroup=(width*32, 1, 1),
        output_shapes=[(width, k), (width, k)], output_dtypes=[mx.uint32, mx.float32],
    )
