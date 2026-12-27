from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    mx = None

# ---------------------------------------------------------------------------

TIERED_SCORE_METAL_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked_ssd[NE];
    threadgroup uint has_ssd;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked_ssd[e] = 0u;
    }
    if (tid == 0u) has_ssd = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * uint(NE);
    const float ps = pos_scale[b];

    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float base_v[PER];
    float sc_v[PER];
    float base_pen[PER];
    uchar t_v[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float sv = sc[e];
            const float bv = sv + bias[e];
            sc_v[i] = sv;
            base_v[i] = bv;
            if (bv > local_max) local_max = bv;
            const uchar tier = tier_map[e];
            t_v[i] = tier;
            if (tier == 0u) {
                base_pen[i] = 0.0f;
            } else if (tier == 1u) {
                const float d2 = delta_2bit[e];
                base_pen[i] = (d2 > 0.0f) ? d2 : 0.0f;
            } else {
                const float ds = delta_ssd[e];
                base_pen[i] = (ds > 0.0f) ? ds : 0.0f;
            }
        } else {
            sc_v[i] = 0.0f;
            base_v[i] = -INFINITY;
            base_pen[i] = 0.0f;
            t_v[i] = 0u;
        }
        taken[i] = false;
    }

    float g_ent = 1.0f;
    float sc_ref = 1.0f;
    if (USE_ENTROPY_GATE != 0) {
        const float max_z = simd_max(local_max);
        float w_sum = 0.0f;
        float s_sum = 0.0f;
        float sc_wsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const uint e = lane + 32u * uint(i);
            if (e < uint(NE)) {
                const float scaled = (base_v[i] - max_z) * inv_temp;
                if (scaled > -80.0f) {
                    const float w = metal::exp(scaled);
                    w_sum += w;
                    s_sum += w * scaled;
                    sc_wsum += w * sc_v[i];
                }
            }
        }
        const float z_tot = simd_sum(w_sum) + 1e-20f;
        const float s_tot = simd_sum(s_sum);
        const float sc_tot = simd_sum(sc_wsum);
        const float ent = metal::log(z_tot) - (s_tot / z_tot);
        const float h_norm = metal::clamp(ent / metal::log(float(NE)), 0.0f, 1.0f);
        g_ent = (eta == 0.0f) ? 1.0f : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));
        sc_ref = sc_tot / z_tot;
    }

    float pen1[PER];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        if (base_pen[i] > 0.0f) {
            float g_conc = 1.0f;
            if (USE_ENTROPY_GATE != 0 && beta != 0.0f) {
                const float ratio = metal::clamp(sc_ref / metal::max(sc_v[i], 1e-6f), c_min, c_max);
                g_conc = metal::pow(ratio, beta);
            }
            pen1[i] = base_pen[i] * ps * g_ent * g_conc;
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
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
            if (tier_map[bi] >= 2u) {
                picked_ssd[bi] = 1u;
                has_ssd = 1u;
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_ssd != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (t_v[i] >= 2u && picked_ssd[e] != 0u) ? 0.0f : pen1[i];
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

TIERED_SOFTMAX_METAL_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked_ssd[NE];
    threadgroup uint has_ssd;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked_ssd[e] = 0u;
    }
    if (tid == 0u) has_ssd = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * uint(NE);
    const float ps = pos_scale[b];

    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float lval[PER];
    float base_pen[PER];
    uchar t_v[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float v = lg[e];
            lval[i] = v;
            if (v > local_max) local_max = v;
            const uchar tier = tier_map[e];
            t_v[i] = tier;
            if (tier == 0u) {
                base_pen[i] = 0.0f;
            } else if (tier == 1u) {
                const float d2 = delta_2bit[e];
                base_pen[i] = (d2 > 0.0f) ? d2 : 0.0f;
            } else {
                const float ds = delta_ssd[e];
                base_pen[i] = (ds > 0.0f) ? ds : 0.0f;
            }
        } else {
            lval[i] = -INFINITY;
            base_pen[i] = 0.0f;
            t_v[i] = 0u;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float pval[PER];
    float p_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float ex = metal::exp(metal::max(lval[i] - max_l, -80.0f));
            pval[i] = ex;
            p_sum += ex;
        } else {
            pval[i] = 0.0f;
        }
    }
    const float inv_psum = 1.0f / (simd_sum(p_sum) + 1e-20f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        pval[i] *= inv_psum;
    }

    float g_ent = 1.0f;
    float p_ref = 1.0f;
    if (USE_ENTROPY_GATE != 0) {
        float w_sum = 0.0f;
        float s_sum = 0.0f;
        float pr_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const uint e = lane + 32u * uint(i);
            if (e < uint(NE)) {
                const float scaled = (lval[i] - max_l) * inv_temp;
                if (scaled > -80.0f) {
                    const float w = metal::exp(scaled);
                    w_sum += w;
                    s_sum += w * scaled;
                    pr_sum += w * pval[i];
                }
            }
        }
        const float z_tot = simd_sum(w_sum) + 1e-20f;
        const float s_tot = simd_sum(s_sum);
        const float pr_tot = simd_sum(pr_sum);
        const float ent = metal::log(z_tot) - (s_tot / z_tot);
        const float h_norm = metal::clamp(ent / metal::log(float(NE)), 0.0f, 1.0f);
        g_ent = (eta == 0.0f) ? 1.0f : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));
        p_ref = pr_tot / z_tot;
    }

    float pen1[PER];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        if (base_pen[i] > 0.0f) {
            float g_conc = 1.0f;
            if (USE_ENTROPY_GATE != 0 && beta != 0.0f) {
                const float ratio = metal::clamp(p_ref / metal::max(pval[i], 1e-6f), c_min, c_max);
                g_conc = metal::pow(ratio, beta);
            }
            pen1[i] = base_pen[i] * ps * g_ent * g_conc;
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
            if (tier_map[bi] >= 2u) {
                picked_ssd[bi] = 1u;
                has_ssd = 1u;
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_ssd != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (t_v[i] >= 2u && picked_ssd[e] != 0u) ? 0.0f : pen1[i];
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


def build_standalone_tiered_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    use_entropy_gate: int = 1,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap the 3-tier Metal kernel body in a complete translation unit for offline verification."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int USE_ENTROPY_GATE = {int(use_entropy_gate)};
constant int BATCH_UNION = {int(batch_union)};

kernel void luckyroute_three_tier_score_router(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device uchar* tier_map [[buffer(2)]],
    const device float* delta_2bit [[buffer(3)]],
    const device float* delta_ssd [[buffer(4)]],
    const device float* pos_scale [[buffer(5)]],
    const device float* rank_scale [[buffer(6)]],
    const device float* route_scale [[buffer(7)]],
    const device float* gate_params [[buffer(8)]],
    device uint* out_idx [[buffer(9)]],
    device float* out_w [[buffer(10)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{TIERED_SCORE_METAL_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int USE_ENTROPY_GATE = {int(use_entropy_gate)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void luckyroute_three_tier_softmax_router(
    const device float* logits [[buffer(0)]],
    const device uchar* tier_map [[buffer(1)]],
    const device float* delta_2bit [[buffer(2)]],
    const device float* delta_ssd [[buffer(3)]],
    const device float* pos_scale [[buffer(4)]],
    const device float* rank_scale [[buffer(5)]],
    const device float* gate_params [[buffer(6)]],
    device uint* out_idx [[buffer(7)]],
    device float* out_w [[buffer(8)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{TIERED_SOFTMAX_METAL_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind={kind!r} (expected 'score' or 'softmax')")


@cache
def _three_tier_score_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="luckyroute_three_tier_score_router",
        input_names=[
            "scores",
            "bias",
            "tier_map",
            "delta_2bit",
            "delta_ssd",
            "pos_scale",
            "rank_scale",
            "route_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=TIERED_SCORE_METAL_SRC,
    )


@cache
def _three_tier_softmax_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="luckyroute_three_tier_softmax_router",
        input_names=[
            "logits",
            "tier_map",
            "delta_2bit",
            "delta_ssd",
            "pos_scale",
            "rank_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=TIERED_SOFTMAX_METAL_SRC,
    )


def route_three_tier_metal(
    scores_or_logits: Any,
    tier_map: Any,
    delta_2bit: Any,
    delta_ssd: Any,
    pos_scale: Any,
    rank_scale: Any,
    gate_params: Any,
    nb: int,
    ne: int,
    topk: int,
    kind: str = "score",
    bias: Any = None,
    route_scale_arr: Any = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Optional lazy-MLX launcher for fused 1-TG 3-tier routing Metal kernels (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"3-tier Metal routing kernel requires nb <= 16, got {nb}")
    if kind == "score":
        kernel = _three_tier_score_metal_kernel()
        return kernel(
            inputs=[
                scores_or_logits,
                bias,
                tier_map,
                delta_2bit,
                delta_ssd,
                pos_scale,
                rank_scale,
                route_scale_arr,
                gate_params,
            ],
            template=[
                ("NE", ne),
                ("TOPK", topk),
                ("USE_ENTROPY_GATE", 1 if use_entropy_gate else 0),
                ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ],
            grid=(nb * 32, 1, 1),
            threadgroup=(nb * 32, 1, 1),
            output_shapes=[(nb, topk), (nb, topk)],
            output_dtypes=[mx.uint32, mx.float32],
        )
    if kind == "softmax":
        kernel = _three_tier_softmax_metal_kernel()
        return kernel(
            inputs=[scores_or_logits, tier_map, delta_2bit, delta_ssd, pos_scale, rank_scale, gate_params],
            template=[
                ("NE", ne),
                ("TOPK", topk),
                ("USE_ENTROPY_GATE", 1 if use_entropy_gate else 0),
                ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
                ("NORM_TOPK", 1 if norm_topk_prob else 0),
            ],
            grid=(nb * 32, 1, 1),
            threadgroup=(nb * 32, 1, 1),
            output_shapes=[(nb, topk), (nb, topk)],
            output_dtypes=[mx.uint32, mx.float32],
        )
    raise ValueError(f"Unknown kind={kind!r}")

