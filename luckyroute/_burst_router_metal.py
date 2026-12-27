"""Metal kernels and dispatchers for burst_spec tree batch-union routing."""

from __future__ import annotations

from functools import cache
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ._burst_router_numpy import (
    TreeBatchUnionRouter,
    _select_topk_with_tiebreak,
    make_branch_confidence_scale,
    make_tree_depth_scale,
    route_softmax_tree_batch_union_numpy,
    route_tree_batch_union_numpy,
)

HOTROUTE_TREE_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    // Shared threadgroup bitmap of Stage-1 committed experts + cold-miss flag
    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0u) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * uint(NE);
    const uint d_raw = node_depth[b];
    const uint d_idx = (d_raw < uint(MAX_DEPTH)) ? d_raw : uint(MAX_DEPTH - 1);
    const float node_scale = depth_scale[d_idx] * branch_weight[b];

    float base_v[PER];
    float pen1[PER];
    bool taken[PER];

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            base_v[i] = sc[e] + bias[e];
            const float cp = cold_pen[e];
            pen1[i] = (slot_table[e] >= 0 || cp <= 0.0f) ? 0.0f : (cp * node_scale);
        } else {
            base_v[i] = -INFINITY;
            pen1[i] = 0.0f;
        }
        taken[i] = false;
    }

    int chosen[TOPK];
    // Stage 1: Tree-depth-, branch-confidence-, & rank-weighted selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = base_v[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        chosen[k] = bi;
        if (lane == 0u && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast exit: if NO node in the tree/burst batch committed a cold expert
        // (90%+ of layers under LuckyRoute), Stage 2 is identical -> skip!
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }

            // Stage 2: Tree-wide Batch-Union Free-Ride (strictly zero extra SSD reads)
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = base_v[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                    }
                }
                chosen[k] = bi;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            wsum += sc[chosen[j]];
        }
        const float inv = route_scale[0] / (wsum + 1e-20f);
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = sc[chosen[j]] * inv;
        }
    }
"""


HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0u) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * uint(NE);
    const uint d_raw = node_depth[b];
    const uint d_idx = (d_raw < uint(MAX_DEPTH)) ? d_raw : uint(MAX_DEPTH - 1);
    const float node_scale = depth_scale[d_idx] * branch_weight[b];

    float lval[PER];
    float pen1[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float v = lg[e];
            lval[i] = v;
            if (v > local_max) local_max = v;
            const float cp = cold_pen[e];
            pen1[i] = (slot_table[e] >= 0 || cp <= 0.0f) ? 0.0f : (cp * node_scale);
        } else {
            lval[i] = -INFINITY;
            pen1[i] = 0.0f;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float pval[PER];
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float d0 = lval[i] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            pval[i] = ex;
            local_sum += ex;
        } else {
            pval[i] = 0.0f;
        }
    }
    const float inv_sum = 1.0f / (simd_sum(local_sum) + 1e-20f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        pval[i] *= inv_sum;
    }

    int chosen[TOPK];
    float chosen_p[TOPK];
    // Stage 1: Tree-depth-, branch-confidence-, & rank-weighted logit selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bp = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = lval[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                    bp = pval[i];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float op = simd_shuffle_xor(bp, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bp = op;
            }
        }
        chosen[k] = bi;
        chosen_p[k] = bp;
        if (lane == 0u && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                float bp = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = lval[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                            bp = pval[i];
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    const float op = simd_shuffle_xor(bp, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                        bp = op;
                    }
                }
                chosen[k] = bi;
                chosen_p[k] = bp;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        if (NORM_TOPK != 0) {
            for (int j = 0; j < TOPK; ++j) {
                wsum += chosen_p[j];
            }
        }
        const float inv = (NORM_TOPK != 0) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = chosen_p[j] * inv;
        }
    }
"""


def build_tree_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    max_depth: int = 16,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap tree batch-union kernel body into a standalone .metal file for offline `xcrun metal`."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int MAX_DEPTH = {int(max_depth)};
constant int BATCH_UNION = {int(batch_union)};

kernel void hotroute_tree_batch_union(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* cold_pen [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device uint* node_depth [[buffer(4)]],
    const device float* depth_scale [[buffer(5)]],
    const device float* branch_weight [[buffer(6)]],
    const device float* rank_scale [[buffer(7)]],
    const device float* route_scale [[buffer(8)]],
    device uint* out_idx [[buffer(9)]],
    device float* out_w [[buffer(10)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_TREE_BATCH_UNION_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int MAX_DEPTH = {int(max_depth)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void hotroute_softmax_tree_batch_union(
    const device float* logits [[buffer(0)]],
    const device float* cold_pen [[buffer(1)]],
    const device int* slot_table [[buffer(2)]],
    const device uint* node_depth [[buffer(3)]],
    const device float* depth_scale [[buffer(4)]],
    const device float* branch_weight [[buffer(5)]],
    const device float* rank_scale [[buffer(6)]],
    device uint* out_idx [[buffer(7)]],
    device float* out_w [[buffer(8)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind: {kind!r} (expected 'score' or 'softmax')")


@cache
def _tree_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_tree_batch_union",
        input_names=[
            "scores",
            "bias",
            "cold_pen",
            "slot_table",
            "node_depth",
            "depth_scale",
            "branch_weight",
            "rank_scale",
            "route_scale",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_TREE_BATCH_UNION_SRC,
    )


def route_tree_batch_union_metal(
    scores_flat: Any,
    bias: Any,
    cold_pen: Any,
    slot_table: Any,
    node_depth: Any,
    depth_scale: Any,
    branch_weight: Any,
    rank_scale: Any,
    route_scale_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    max_depth: int = 16,
    batch_union: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_tree_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_tree_batch_union requires nb <= 16, got {nb}")
    k = _tree_batch_union_metal_kernel()
    return k(
        inputs=[
            scores_flat,
            bias,
            cold_pen,
            slot_table,
            node_depth,
            depth_scale,
            branch_weight,
            rank_scale,
            route_scale_arr,
        ],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )


@cache
def _softmax_tree_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_softmax_tree_batch_union",
        input_names=[
            "logits",
            "cold_pen",
            "slot_table",
            "node_depth",
            "depth_scale",
            "branch_weight",
            "rank_scale",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC,
    )


def route_softmax_tree_batch_union_metal(
    logits_flat: Any,
    cold_pen: Any,
    slot_table: Any,
    node_depth: Any,
    depth_scale: Any,
    branch_weight: Any,
    rank_scale: Any,
    nb: int,
    ne: int,
    topk: int,
    max_depth: int = 16,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_softmax_tree_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_softmax_tree_batch_union requires nb <= 16, got {nb}")
    k = _softmax_tree_batch_union_metal_kernel()
    return k(
        inputs=[logits_flat, cold_pen, slot_table, node_depth, depth_scale, branch_weight, rank_scale],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )
