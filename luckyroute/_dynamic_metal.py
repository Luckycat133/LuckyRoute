from __future__ import annotations

from functools import cache
from typing import Any, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore
except ImportError:
    mx = None  # type: ignore

HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC = r"""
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
    if (tid == 0) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * NE;
    const float ps = pos_scale[b];
    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float base_v[PER];
    float sc_v[PER];
    float pen1[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float s_val = sc[e];
            const float bv = s_val + bias[e];
            sc_v[i] = s_val;
            base_v[i] = bv;
            if (bv > local_max) local_max = bv;
        } else {
            sc_v[i] = 0.0f;
            base_v[i] = -INFINITY;
        }
        taken[i] = false;
    }

    // Register-only SIMD pass: normalized router entropy H(p_tau)/log(E) & softmax-weighted s_ref
    // Uses H = log(Z) - S / Z (one metal::log per token, zero per-expert logs, NaN-free on -10000 bias)
    const float max_v = simd_max(local_max);
    float local_Z = 0.0f;
    float local_S = 0.0f;
    float local_sc_num = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float a = (base_v[i] - max_v) * inv_temp;
            if (a > -80.0f) {
                const float w = metal::exp(a);
                local_Z += w;
                local_S += w * a;
                local_sc_num += w * sc_v[i];
            }
        }
    }

    const float Z = simd_sum(local_Z) + 1e-20f;
    const float S = simd_sum(local_S);
    const float sc_ref = simd_sum(local_sc_num) / Z;

    const float inv_log_ne = (NE > 1) ? (1.0f / metal::log(float(NE))) : 0.0f;
    const float h_norm = metal::clamp((metal::log(Z) - (S / Z)) * inv_log_ne, 0.0f, 1.0f);
    const float g_ent = (eta == 0.0f)
        ? 1.0f
        : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float cp = cold_pen[e];
            if (slot_table[e] >= 0 || cp <= 0.0f) {
                pen1[i] = 0.0f;
            } else {
                float g_conc = 1.0f;
                if (beta != 0.0f) {
                    const float ratio = metal::clamp(sc_ref / metal::max(sc_v[i], 1e-6f), c_min, c_max);
                    g_conc = metal::pow(ratio, beta);
                }
                pen1[i] = cp * ps * g_ent * g_conc;
            }
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    // Stage 1: Entropy/concentration-, position- & rank-weighted selection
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
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        chosen[k] = bi;
        if (lane == 0 && bi < NE) {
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

        // Fast exit: if NO token in the verify batch picked a cold expert, Stage 2 is identical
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
                for (uint off = 16; off > 0; off >>= 1) {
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

    if (lane == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            wsum += sc[chosen[j]];
        }
        const float inv = route_scale[0] / (wsum + 1e-20f);
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * TOPK + j] = uint(chosen[j]);
            out_w[b * TOPK + j] = sc[chosen[j]] * inv;
        }
    }
"""


HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC = r"""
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
    if (tid == 0) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * NE;
    const float ps = pos_scale[b];
    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float lval[PER];
    float pval[PER];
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
        } else {
            lval[i] = -INFINITY;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float local_sum = 0.0f;
    float local_Z = 0.0f;
    float local_S = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float d0 = lval[i] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            pval[i] = ex;
            local_sum += ex;
            const float a = d0 * inv_temp;
            if (a > -80.0f) {
                const float wt = (inv_temp == 1.0f) ? ex : metal::exp(a);
                local_Z += wt;
                local_S += wt * a;
            }
        } else {
            pval[i] = 0.0f;
        }
    }

    const float inv_sum = 1.0f / (simd_sum(local_sum) + 1e-20f);
    const float Z = simd_sum(local_Z) + 1e-20f;
    const float S = simd_sum(local_S);
    float local_p_ref = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        pval[i] *= inv_sum;
        if (e < uint(NE)) {
            const float a = (lval[i] - max_l) * inv_temp;
            if (a > -80.0f) {
                const float wt = (inv_temp == 1.0f) ? (pval[i] / inv_sum) : metal::exp(a);
                local_p_ref += wt * pval[i];
            }
        }
    }

    const float p_ref = simd_sum(local_p_ref) / Z;
    const float inv_log_ne = (NE > 1) ? (1.0f / metal::log(float(NE))) : 0.0f;
    const float h_norm = metal::clamp((metal::log(Z) - (S / Z)) * inv_log_ne, 0.0f, 1.0f);
    const float g_ent = (eta == 0.0f)
        ? 1.0f
        : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float cp = cold_pen[e];
            if (slot_table[e] >= 0 || cp <= 0.0f) {
                pen1[i] = 0.0f;
            } else {
                float g_conc = 1.0f;
                if (beta != 0.0f) {
                    const float ratio = metal::clamp(p_ref / metal::max(pval[i], 1e-6f), c_min, c_max);
                    g_conc = metal::pow(ratio, beta);
                }
                pen1[i] = cp * ps * g_ent * g_conc;
            }
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    float chosen_p[TOPK];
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
        for (uint off = 16; off > 0; off >>= 1) {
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
        if (lane == 0 && bi < NE) {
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
                for (uint off = 16; off > 0; off >>= 1) {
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

    if (lane == 0) {
        float wsum = 0.0f;
        if (NORM_TOPK != 0) {
            for (int j = 0; j < TOPK; ++j) {
                wsum += chosen_p[j];
            }
        }
        const float inv = (NORM_TOPK != 0) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * TOPK + j] = uint(chosen[j]);
            out_w[b * TOPK + j] = chosen_p[j] * inv;
        }
    }
"""


def build_standalone_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap MLX Metal kernel body into a standalone .metal translation unit for offline `xcrun metal` checks."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int BATCH_UNION = {int(batch_union)};

kernel void hotroute_entropy_gated_batch_union(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* cold_pen [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device float* pos_scale [[buffer(4)]],
    const device float* rank_scale [[buffer(5)]],
    const device float* route_scale [[buffer(6)]],
    const device float* gate_params [[buffer(7)]],
    device uint* out_idx [[buffer(8)]],
    device float* out_w [[buffer(9)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void hotroute_softmax_entropy_gated_batch_union(
    const device float* logits [[buffer(0)]],
    const device float* cold_pen [[buffer(1)]],
    const device int* slot_table [[buffer(2)]],
    const device float* pos_scale [[buffer(3)]],
    const device float* rank_scale [[buffer(4)]],
    const device float* gate_params [[buffer(5)]],
    device uint* out_idx [[buffer(6)]],
    device float* out_w [[buffer(7)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind: {kind!r} (expected 'score' or 'softmax')")


@cache
def _entropy_gated_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_entropy_gated_batch_union",
        input_names=[
            "scores",
            "bias",
            "cold_pen",
            "slot_table",
            "pos_scale",
            "rank_scale",
            "route_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC,
    )


def route_entropy_gated_batch_union_metal(
    scores_flat: Any,
    bias: Any,
    cold_pen: Any,
    slot_table: Any,
    pos_scale: Any,
    rank_scale: Any,
    route_scale_arr: Any,
    gate_params_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    batch_union: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_entropy_gated_batch_union` (NB <= 16, <10 us/layer)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_entropy_gated_batch_union requires nb <= 16, got {nb}")
    k = _entropy_gated_batch_union_metal_kernel()
    return k(
        inputs=[
            scores_flat,
            bias,
            cold_pen,
            slot_table,
            pos_scale,
            rank_scale,
            route_scale_arr,
            gate_params_arr,
        ],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )


@cache
def _softmax_entropy_gated_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_softmax_entropy_gated_batch_union",
        input_names=[
            "logits",
            "cold_pen",
            "slot_table",
            "pos_scale",
            "rank_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC,
    )


def route_softmax_entropy_gated_batch_union_metal(
    logits_flat: Any,
    cold_pen: Any,
    slot_table: Any,
    pos_scale: Any,
    rank_scale: Any,
    gate_params_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_softmax_entropy_gated_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_softmax_entropy_gated_batch_union requires nb <= 16, got {nb}")
    k = _softmax_entropy_gated_batch_union_metal_kernel()
    return k(
        inputs=[logits_flat, cold_pen, slot_table, pos_scale, rank_scale, gate_params_arr],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )
