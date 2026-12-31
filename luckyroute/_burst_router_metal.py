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

from ._tree_path import path_depths, path_visibility


def _req_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    val = int(value)
    if val <= 0:
        raise ValueError(f"{name} must be positive, got {val}")
    return val


def _req_arr(arr: Any, name: str, min_size: int, dtype: Any = None) -> None:
    size = getattr(arr, "size", None)
    if not isinstance(size, (int, np.integer)) or int(size) < min_size:
        raise ValueError(f"{name} size must be >= {min_size}, got {size}")
    if dtype is not None and getattr(arr, "dtype", None) != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {getattr(arr, 'dtype', None)}")


# Host topology can supply depths directly. Checking explicit device depths synchronizes.
def _tree_inputs(
    mx: Any, nb: Any, ne: Any, topk: Any, max_depth: Any, node_depth: Any, parent_indices: Any,
    feature: Any, cold_pen: Any, slot_table: Any, depth_scale: Any, branch_weight: Any,
    rank_scale: Any, bias: Any = None, route_scale: Any = None,
) -> tuple[Any, Any]:
    nb_i, ne_i, topk_i, depth_i = _req_int(nb, "nb"), _req_int(ne, "ne"), _req_int(topk, "topk"), _req_int(max_depth, "max_depth")
    if not (1 <= nb_i <= 16) or not (1 <= topk_i <= ne_i):
        raise ValueError("invalid nb or topk bounds")
    for a, n, s in ((feature, "feature", nb_i * ne_i), (cold_pen, "cold_pen", ne_i), (depth_scale, "depth_scale", depth_i), (branch_weight, "branch_weight", nb_i), (rank_scale, "rank_scale", topk_i)):
        _req_arr(a, n, s, mx.float32)
    _req_arr(slot_table, "slot_table", ne_i, mx.int32)
    if bias is not None:
        _req_arr(bias, "bias", ne_i, mx.float32)
    if route_scale is not None and (getattr(route_scale, "size", None) != 1 or getattr(route_scale, "dtype", None) != mx.float32):
        raise ValueError("route_scale must be a float32 scalar")
    if parent_indices is None:
        _req_arr(node_depth, "node_depth", nb_i, mx.uint32)
        return node_depth, mx.full((nb_i,), (1 << nb_i) - 1, dtype=mx.uint32)
    depths_in = np.asarray(node_depth) if node_depth is not None else None
    depths = path_depths(parent_indices, nb_i, depths_in)
    return mx.array(depths, dtype=mx.uint32), mx.array(path_visibility(parent_indices, nb_i), dtype=mx.uint32)


HOTROUTE_TREE_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    // One bit per proposing node, plus a shared cold-miss flag
    threadgroup atomic_uint picked[NE];
    threadgroup atomic_uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        atomic_store_explicit(&picked[e], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&has_cold, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sc = scores + b * uint(NE);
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
            atomic_fetch_or_explicit(&picked[bi], 1u << b, memory_order_relaxed);
            if (slot_table[bi] < 0) atomic_store_explicit(&has_cold, 1u, memory_order_relaxed);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast exit: if NO node in the tree/burst batch committed a cold expert
        // all picks are already ordered by unpenalized keys.
        if (atomic_load_explicit(&has_cold, memory_order_relaxed) != 0u) {
            bool eligible[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    eligible[i] = (slot_table[e] >= 0 || (atomic_load_explicit(&picked[e], memory_order_relaxed) & visible_mask[b]) != 0u);
                } else {
                    eligible[i] = false;
                }
                taken[i] = false;
            }

            // Stage 2: hard eligibility over the visible first-pass union and residents
            for (int k = 0; k < TOPK; ++k) {
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i] && eligible[i]) {
                        const float val = base_v[i];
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

    threadgroup atomic_uint picked[NE];
    threadgroup atomic_uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        atomic_store_explicit(&picked[e], 0u, memory_order_relaxed);
    }
    if (tid == 0u) atomic_store_explicit(&has_cold, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto lg = logits + b * uint(NE);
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
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float d0 = lval[i] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            local_sum += ex;
        }
    }
    const float inv_sum = 1.0f / (simd_sum(local_sum) + 1e-20f);

    int chosen[TOPK];
    // Stage 1: Tree-depth-, branch-confidence-, & rank-weighted logit selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = lval[i] - rs * pen1[i];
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
            atomic_fetch_or_explicit(&picked[bi], 1u << b, memory_order_relaxed);
            if (slot_table[bi] < 0) atomic_store_explicit(&has_cold, 1u, memory_order_relaxed);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&has_cold, memory_order_relaxed) != 0u) {
            bool eligible[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    eligible[i] = (slot_table[e] >= 0 || (atomic_load_explicit(&picked[e], memory_order_relaxed) & visible_mask[b]) != 0u);
                } else {
                    eligible[i] = false;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i] && eligible[i]) {
                        const float val = lval[i];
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
        float chosen_p[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            const float d0 = lg[chosen[j]] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            chosen_p[j] = ex * inv_sum;
        }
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
    const device uint* visible_mask [[buffer(9)]],
    device uint* out_idx [[buffer(10)]],
    device float* out_w [[buffer(11)]],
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
    const device uint* visible_mask [[buffer(7)]],
    device uint* out_idx [[buffer(8)]],
    device float* out_w [[buffer(9)]],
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
            "visible_mask",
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
    parent_indices: Optional[Sequence[int]] = None,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_tree_batch_union` (NB <= 16).
    Optional `parent_indices` restricts eligibility; host passes node_depth=None to avoid sync.
    """
    import mlx.core as mx

    node_depth, visible_mask = _tree_inputs(
        mx, nb, ne, topk, max_depth, node_depth, parent_indices,
        scores_flat, cold_pen, slot_table, depth_scale,
        branch_weight, rank_scale, bias, route_scale_arr,
    )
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
            visible_mask,
        ],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and (nb > 1 or parent_indices is not None)) else 0),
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
            "visible_mask",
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
    parent_indices: Optional[Sequence[int]] = None,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_softmax_tree_batch_union` (NB <= 16).
    Optional `parent_indices` restricts eligibility; host passes node_depth=None to avoid sync.
    """
    import mlx.core as mx

    node_depth, visible_mask = _tree_inputs(
        mx, nb, ne, topk, max_depth, node_depth, parent_indices,
        logits_flat, cold_pen, slot_table, depth_scale,
        branch_weight, rank_scale,
    )
    k = _softmax_tree_batch_union_metal_kernel()
    return k(
        inputs=[logits_flat, cold_pen, slot_table, node_depth, depth_scale, branch_weight, rank_scale, visible_mask],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and (nb > 1 or parent_indices is not None)) else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )
