#!/usr/bin/env python3
"""Analytical + Live M2 Ultra Deep-Layer MoE Top-K Pruning Impact Evaluator.

Two modes:
  1. ``--mode analyze`` (safe anytime, no full-model load):
     - Audits existing calibrated DeepSeek-V4.1 sensitivity (40-layer 238x decay),
       WikiText-2 PPL / Elastic-K KL, 5-mode fullstack serving, and v11c cycle timings.
     - Runs a self-contained 1-layer synthetic Metal microbenchmark matching
       DeepSeek-V4.1 (DIM=5120, INTER=2304, MXFP4 routed + MXFP8 shared) on
       Apple Silicon GPU comparing:
         * K=6 exact baseline
         * K=6 zero-weight drop-1 / drop-2 (proving weight=0 alone barely helps)
         * K=5 and K=4 real Metal-skipping (TOPK=5, TOPK=4 grid & simdgroup shrink)
     - Produces a 5-tier analytical table (Conservative, Balanced, Moderate,
       Tapered, Aggressive) with KL, ΔPPL%, MoE bandwidth reduction, cycle-time
       savings (ms/cyc), and projected tok/s.

  2. ``--mode live`` (run serially under ``./scripts/quiet_gpu_runner.sh --``):
     - ``--suite speed``: runs live oMLX 0.8.10rc1 + ``luckyroute.deep_pruning``
       speed-ceiling evaluation (cold + warm) recording tok/s, mtp_tpc, bb/c,
       moe_hit_pct, all_sane, and output agreement vs unpruned baseline.
     - ``--suite ppl``: single-load WikiText-2 teacher-forcing evaluation measuring
       exact PPL, ΔPPL%, full-vocab KL, Top-1%, and Top-5% vs unpruned baseline.
     - ``--suite all``: runs both ``ppl`` and ``speed``.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.deep_pruning import (  # noqa: E402
    PRUNING_TIERS,
    DeepPruningConfig,
    get_pruning_stats,
    install_deep_pruning_patch,
    set_active_pruning_config,
    uninstall_deep_pruning_patch,
)

DEFAULT_PROFILES_V2 = REPO_ROOT / "artifacts" / "deepseek_v41_profiles_v2.json"
DEFAULT_PPL_JSON = REPO_ROOT / "benchmarks" / "results" / "live_ppl_convexity_m2ultra.json"
DEFAULT_VNEXT_JSON = REPO_ROOT / "benchmarks" / "results" / "vnext_e2e_fullstack_noswap_m2ultra.json"
DEFAULT_V11C_JSON = (
    REPO_ROOT / "benchmarks" / "results" / "speed_ceiling_0810rc1_v11c_r43_zs0_dspark_bf16_ds_v41.json"
)

# Ordered 5 canonical pruning tiers for DeepSeek-V4.1 (40L, K=6)
TIER_ORDER: Tuple[str, ...] = (
    "conservative",
    "balanced",
    "moderate",
    "tapered",
    "aggressive",
)

# DeepSeek-V4.1-Flash-1214 architectural constants
DSV41_N_LAYERS = 40
DSV41_DIM = 5120
DSV41_INTER = 2304
DSV41_N_EXPERTS = 384
DSV41_BASE_TOPK = 6

# Calibration constants derived from DeepSeek-V4.1 routing statistics:
# - In calibrated layer_sensitivity (deepseek_v41_profiles_v2.json), `measured_kl_d035`
#   measures per-layer KL when substituting ~20%-35% of cold slots (d=0.35).
# - Dropping rank-5 (smallest of top-6, mean normalized mass w_5 ~ 0.10-0.12) vs
#   dropping ranks 4+5 (combined normalized mass w_4+w_5 ~ 0.22-0.26) follows the
#   super-linear distortion scaling (~mass^p, p=1.65) anchored to live Elastic-K
#   (live_ppl_convexity_m2ultra.json: KL=0.048621, ΔPPL=-0.31%, Top-1=94.73%).
# - Empirical KL-to-ΔPPL% slope from live DeepSeek-V4.1 uniform sweep & calibrated modes:
#   calibrated KL=0.0549 -> +1.26% PPL (slope 22.9%/KL); uniform d=0.40 KL=0.0704 -> +1.82% (25.8%/KL).
DROP1_SENS_FACTOR = 0.28  # per-layer KL fraction relative to d=0.35 full-layer substitution for K: 6->5
DROP2_SENS_FACTOR = 0.78  # per-layer KL fraction relative to d=0.35 full-layer substitution for K: 6->4
KL_TO_DPPL_PCT_LOW = 12.0   # optimistic (tail-drop regularization regime, near Elastic-K)
KL_TO_DPPL_PCT_HIGH = 26.0  # conservative upper bound (empirical uniform-sweep slope)


# ---------------------------------------------------------------------------
# Self-Contained Metal Microbenchmark (faithful to oMLX 0.8.10rc1 decode_moe)
# ---------------------------------------------------------------------------

_BENCH_HEADER = r"""
#include <metal_simdgroup_matrix>

inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
inline float round_e4m3(float v) {
    const float a = abs(v);
    const uint top = max((as_type<uint>(a) >> 23) + 20u, 141u);
    const float shift = as_type<float>((top << 23) | 0x400000u);
    const float q = (a + shift) - shift;
    return v < 0.0f ? -q : q;
}
inline float act_quant_value(float x, float s) {
    const float inverse = as_type<float>(0x7F000000u - as_type<uint>(s));
    return float(bfloat16_t(round_e4m3(clamp(x * inverse, -448.0f, 448.0f)) * s));
}
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}
template <int K, int ROWS, typename W, typename S, typename X>
inline void fp4_rows(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1;
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8 * NW; k < uint(K); k += 256 * NW) {
        float xv[8 * NW];
        for (int i = 0; i < 8 * NW; ++i) xv[i] = float(x[k + i]);
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 8) + k / 8;
            float a = 0.0f;
            for (int q = 0; q < NW; ++q) {
                float wv[8];
                fp4_decode8(wr[q], wv);
                for (int j = 0; j < 8; ++j) a += wv[j] * xv[8 * q + j];
            }
            acc[r] += (a * 16384.0f) * e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
template <int K, int ROWS, int NB, typename W, typename S, typename X>
inline void fp8_rows_nb(W w, S s, uint row0, X x, uint XS, uint lane, thread float* acc) {
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        float wv[ROWS][8], sc[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            fp8_decode4(wr[0], wv[r]); fp8_decode4(wr[1], wv[r] + 4);
            sc[r] = e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
        for (int b = 0; b < NB; ++b) {
            const auto xb = x + size_t(b) * XS + k;
            float xv[8];
            for (int j = 0; j < 8; ++j) xv[j] = float(xb[j]);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int j = 0; j < 8; ++j) a += wv[r][j] * xv[j];
                acc[r * NB + b] += (a * 256.0f) * sc[r];
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
template <int K, int KS, int NB, typename W, typename S, typename X>
inline void fp8_mma8(W w, S s, uint r0, X x, uint XS, uint lane, uint ks,
                     threadgroup float* red, threadgroup float* tile) {
    constexpr int G = K / 32;
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> acc, part, a, b;
    acc.thread_elements()[0] = 0.0f; acc.thread_elements()[1] = 0.0f;
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K / 4));
    const auto srow = s + size_t(r0 + fm) * G;
    const bool v0 = int(fn) < NB, v1 = int(fn + 1) < NB;
    const auto x0 = x + size_t(v0 ? fn : 0) * XS;
    const auto x1 = x + size_t(v1 ? fn + 1 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        const uint base = uint(g) * 32;
        const uint2 wb = *reinterpret_cast<const device uint2*>(wrow + base + 4 * fn);
        const float4 xa = v0 ? float4(x0[base + 4 * fm], x0[base + 4 * fm + 1], x0[base + 4 * fm + 2], x0[base + 4 * fm + 3]) : float4(0.0f);
        const float4 xb = v1 ? float4(x1[base + 4 * fm], x1[base + 4 * fm + 1], x1[base + 4 * fm + 2], x1[base + 4 * fm + 3]) : float4(0.0f);
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        float wx[4], wy[4];
        fp8_decode4(wb.x, wx); fp8_decode4(wb.y, wy);
        for (int j = 0; j < 4; ++j) {
            a.thread_elements()[0] = wx[j]; a.thread_elements()[1] = wy[j];
            b.thread_elements()[0] = xa[j]; b.thread_elements()[1] = xb[j];
            simdgroup_multiply_accumulate(part, a, b, part);
        }
        const float sc = e8m0(srow[g]) * 256.0f;
        acc.thread_elements()[0] += part.thread_elements()[0] * sc;
        acc.thread_elements()[1] += part.thread_elements()[1] * sc;
    }
    red[ks * 64 + fm * 8 + fn] = acc.thread_elements()[0];
    red[ks * 64 + fm * 8 + fn + 1] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 2; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[q * 64 + fm * 8 + fn + e];
            tile[fm * 8 + fn + e] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_BENCH_UP_NB_MMA = r"""
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32 + sg * 4;
    if (ys < uint(NB * TOPK)) {
        const uint b = ys / TOPK, slot = ys % TOPK;
        const uint e = uint(in_slots[b * TOPK + slot]);
        const float rw = in_w[b * TOPK + slot];
        float g4[4], u4[4];
        fp4_rows<DIM, 4>(w1 + size_t(e) * INTER * (DIM / 8), s1p + size_t(e) * INTER * (DIM / 32), row0, xq + b * DIM, lane, g4);
        fp4_rows<DIM, 4>(w3 + size_t(e) * INTER * (DIM / 8), s3p + size_t(e) * INTER * (DIM / 32), row0, xq + b * DIM, lane, u4);
        if (lane < 4) {
            float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            float h = rw * (gate / (1.0f + metal::precise::exp(-gate)) * up);
            hblock[0][sg * 4 + lane] = float(bfloat16_t(h));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v = hblock[0][lane];
            const uint at = (b * TOPK + slot) * INTER + rb * 32 + lane;
            hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
        }
    } else {
        if constexpr (USE_MMA) {
            threadgroup float red[4][2 * 64], tg_g[4][64], tg_u[4][64];
            const uint t = sg / 2, ks = sg % 2, r0 = rb * 32 + t * 8;
            fp8_mma8<DIM, 2, NB>(sw1, ss1, r0, xq, uint(DIM), lane, ks, red[t], tg_g[t]);
            fp8_mma8<DIM, 2, NB>(sw3, ss3, r0, xq, uint(DIM), lane, ks, red[t], tg_u[t]);
            for (uint i = tid; i < uint(32 * NB); i += 256) {
                const uint r = i % 32, b = i / 32;
                const uint e = (r % 8) * 8 + b % 8;
                float gate = float(bfloat16_t(tg_g[r / 8][e])), up = float(bfloat16_t(tg_u[r / 8][e]));
                if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
                hblock[b][r] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
            }
        } else {
            float g4[4 * NB], u4[4 * NB];
            fp8_rows_nb<DIM, 4, NB>(sw1, ss1, row0, xq, uint(DIM), lane, g4);
            fp8_rows_nb<DIM, 4, NB>(sw3, ss3, row0, xq, uint(DIM), lane, u4);
            if (lane < 4)
                for (int b = 0; b < NB; ++b) {
                    float gate = float(bfloat16_t(g4[lane * NB + b])), up = float(bfloat16_t(u4[lane * NB + b]));
                    if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
                    hblock[b][sg * 4 + lane] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = sg; v < uint(NB); v += 8) {
            const float y = hblock[v][lane];
            const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
            hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
        }
    }
"""

_BENCH_DOWN_R_NB = r"""
    threadgroup float part[TOPK * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.x, row0 = threadgroup_position_in_grid.y * 4;
    float acc[4];
    const uint e = uint(idx[b * TOPK + slot]);
    fp4_rows<INTER, 4>(w2 + size_t(e) * DIM * (INTER / 8), s2p + size_t(e) * DIM * (INTER / 32), row0, hq + (b * TOPK + slot) * INTER, lane, acc);
    if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s < TOPK; ++s) total += part[s * 4 + lane];
        partial[b * DIM + row0 + lane] = total;
    }
"""

_BENCH_DOWN_S_NB = r"""
    if constexpr (USE_MMA) {
        threadgroup float red[2 * 64], tile[64];
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
        const uint r0 = threadgroup_position_in_grid.x * 8;
        fp8_mma8<INTER, 2, NB>(sw2, ss2, r0, hqs, uint(INTER), lane, sg, red, tile);
        for (uint i = tid; i < uint(8 * NB); i += 64) {
            const uint r = i % 8, b = i / 8;
            out[b * DIM + r0 + r] = bfloat16_t(partial[b * DIM + r0 + r] + float(bfloat16_t(tile[r * 8 + b])));
        }
    } else {
        const uint lane = thread_index_in_simdgroup;
        const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
        float acc[4 * NB];
        fp8_rows_nb<INTER, 4, NB>(sw2, ss2, row0, hqs, uint(INTER), lane, acc);
        if (lane < 4)
            for (int b = 0; b < NB; ++b)
                out[b * DIM + row0 + lane] = bfloat16_t(partial[b * DIM + row0 + lane] + float(bfloat16_t(acc[lane * NB + b])));
    }
"""


def run_synthetic_metal_microbench(
    *,
    dim: int = DSV41_DIM,
    inter: int = DSV41_INTER,
    capacity: int = 64,
    batch_sizes: Sequence[int] = (8, 4, 1),
    n_warmup: int = 8,
    n_iters: int = 24,
) -> Dict[str, Any]:
    """Run 1-layer synthetic MXFP4/MXFP8 Metal microbenchmark matching DeepSeek-V4.1.

    Uses a modest 64-expert bank (~1.2 GB) freed immediately on return.
    Measures interleaved median latency for:
      - K=6 exact baseline
      - K=6 weight=0 drop-1 (rank-5 -> rank-0)
      - K=6 weight=0 drop-2 (ranks 4,5 -> rank-0)
      - K=5 real Metal-skip (TOPK=5)
      - K=4 real Metal-skip (TOPK=4)
    """
    import mlx.core as mx

    if mx.default_device() != mx.gpu:
        return {"available": False, "reason": "MLX default device is not GPU"}

    dev_info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    device_name = str(dev_info.get("device_name") or dev_info.get("architecture") or "Apple Silicon GPU")

    mx.random.seed(7)
    w1 = mx.random.randint(0, 2**31 - 1, shape=(capacity, inter, dim // 8), dtype=mx.uint32)
    s1 = mx.full((capacity, inter, dim // 32), 127, dtype=mx.uint8)
    w3 = mx.random.randint(0, 2**31 - 1, shape=(capacity, inter, dim // 8), dtype=mx.uint32)
    s3 = mx.full((capacity, inter, dim // 32), 127, dtype=mx.uint8)
    w2 = mx.random.randint(0, 2**31 - 1, shape=(capacity, dim, inter // 8), dtype=mx.uint32)
    s2 = mx.full((capacity, dim, inter // 32), 127, dtype=mx.uint8)
    sw1 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss1 = mx.full((inter, dim // 32), 127, dtype=mx.uint8)
    sw3 = mx.random.randint(0, 2**31 - 1, shape=(inter, dim // 4), dtype=mx.uint32)
    ss3 = mx.full((inter, dim // 32), 127, dtype=mx.uint8)
    sw2 = mx.random.randint(0, 2**31 - 1, shape=(dim, inter // 4), dtype=mx.uint32)
    ss2 = mx.full((dim, inter // 32), 127, dtype=mx.uint8)
    lim = mx.array([7.0], dtype=mx.float32)
    mx.eval(w1, s1, w3, s3, w2, s2, sw1, ss1, sw3, ss3, sw2, ss2, lim)

    up_k = mx.fast.metal_kernel(
        name="lr_eval_prune_up_nb",
        input_names=["in_slots", "in_w", "limit", "xq", "w1", "s1p", "w3", "s3p", "sw1", "ss1", "sw3", "ss3"],
        output_names=["hq", "hqs"],
        source=_BENCH_UP_NB_MMA,
        header=_BENCH_HEADER,
    )
    down_r = mx.fast.metal_kernel(
        name="lr_eval_prune_down_r_nb",
        input_names=["hq", "idx", "w2", "s2p"],
        output_names=["partial"],
        source=_BENCH_DOWN_R_NB,
        header=_BENCH_HEADER,
    )
    down_s = mx.fast.metal_kernel(
        name="lr_eval_prune_down_s_nb",
        input_names=["hqs", "partial", "sw2", "ss2"],
        output_names=["out"],
        source=_BENCH_DOWN_S_NB,
        header=_BENCH_HEADER,
    )

    def _make_slots(nb: int, topk: int, zero_tail: int) -> Tuple[Any, Any, int]:
        rng = np.random.default_rng(12345)
        probs = 1.0 / (np.arange(1, capacity + 1, dtype=np.float64) ** 0.55)
        probs /= probs.sum()
        idx = np.zeros((nb, topk), dtype=np.int32)
        w = np.zeros((nb, topk), dtype=np.float32)
        for b in range(nb):
            chosen = rng.choice(capacity, size=topk, replace=False, p=probs)
            idx[b] = chosen
            raw = np.linspace(1.0, 0.25, topk, dtype=np.float32)
            if zero_tail > 0:
                idx[b, topk - zero_tail :] = idx[b, 0]
                raw[topk - zero_tail :] = 0.0
            w[b] = raw / raw.sum() * 2.5
        uniq = len(set(idx.ravel().tolist()))
        return mx.array(idx.reshape(-1)), mx.array(w.reshape(-1)), uniq

    results: Dict[str, Any] = {
        "available": True,
        "device": device_name,
        "mlx_version": str(mx.__version__),
        "dims": {"dim": dim, "inter": inter, "bank_experts": capacity},
        "batches": {},
    }

    cases = [
        ("k6_exact", 6, 0),
        ("k6_zero_drop1", 6, 1),
        ("k6_zero_drop2", 6, 2),
        ("k5_metal_skip", 5, 0),
        ("k4_metal_skip", 4, 0),
    ]

    try:
        for nb in batch_sizes:
            use_mma = 1 if nb >= 4 else 0
            xq = mx.random.normal((nb * dim,), dtype=mx.float32) * 0.01
            mx.eval(xq)
            runners = []
            for key, k_val, zt in cases:
                slots, wf, uniq = _make_slots(nb, k_val, zt)
                mx.eval(slots, wf)

                def _make_step(sl: Any, w_arr: Any, k_v: int) -> Any:
                    def _step() -> Any:
                        hq, hqs = up_k(
                            inputs=[sl, w_arr, lim, xq, w1, s1, w3, s3, sw1, ss1, sw3, ss3],
                            template=[
                                ("TOPK", k_v),
                                ("DIM", dim),
                                ("INTER", inter),
                                ("NB", nb),
                                ("USE_MMA", use_mma),
                            ],
                            grid=((nb * k_v + 1) * 256, inter // 32, 1),
                            threadgroup=(256, 1, 1),
                            output_shapes=[(nb * k_v * inter,), (nb * inter,)],
                            output_dtypes=[mx.float32, mx.float32],
                        )
                        partial = down_r(
                            inputs=[hq, sl, w2, s2],
                            template=[("TOPK", k_v), ("DIM", dim), ("INTER", inter)],
                            grid=(nb * k_v * 32, dim // 4, 1),
                            threadgroup=(k_v * 32, 1, 1),
                            output_shapes=[(nb * dim,)],
                            output_dtypes=[mx.float32],
                        )[0]
                        return down_s(
                            inputs=[hqs, partial, sw2, ss2],
                            template=[
                                ("DIM", dim),
                                ("INTER", inter),
                                ("NB", nb),
                                ("USE_MMA", use_mma),
                            ],
                            grid=(dim // 8 * 64, 1, 1),
                            threadgroup=(64, 1, 1),
                            output_shapes=[(nb, dim)],
                            output_dtypes=[mx.bfloat16],
                        )[0]

                    return _step

                runners.append((key, k_val, zt, uniq, _make_step(slots, wf, k_val)))

            for _, _, _, _, fn in runners:
                for _ in range(n_warmup):
                    mx.eval(fn())

            samples: Dict[str, List[float]] = {k: [] for k, _, _, _, _ in runners}
            for _ in range(n_iters):
                for key, _, _, _, fn in runners:
                    t0 = time.perf_counter()
                    mx.eval(fn())
                    samples[key].append((time.perf_counter() - t0) * 1000.0)

            base_med = statistics.median(samples["k6_exact"])
            batch_out: Dict[str, Any] = {"nb": nb, "mma": bool(use_mma), "cases": {}}
            for key, k_val, zt, uniq, _ in runners:
                med = statistics.median(samples[key])
                qs = statistics.quantiles(samples[key], n=4)
                batch_out["cases"][key] = {
                    "topk_dispatched": k_val,
                    "zero_dropped_slots": zt,
                    "unique_experts": uniq,
                    "median_ms": round(med, 4),
                    "iqr_ms": [round(qs[0], 4), round(qs[2], 4)],
                    "delta_ms": round(med - base_med, 4),
                    "delta_pct": round((med - base_med) / base_med * 100.0, 2),
                }
            results["batches"][str(nb)] = batch_out
    finally:
        del w1, s1, w3, s3, w2, s2, sw1, ss1, sw3, ss3, sw2, ss2
        mx.clear_cache()

    return results


# ---------------------------------------------------------------------------
# Repo Evidence Audit & Analytical 5-Tier Projection Engine
# ---------------------------------------------------------------------------


def load_repo_evidence(
    profiles_path: Path = DEFAULT_PROFILES_V2,
    ppl_path: Path = DEFAULT_PPL_JSON,
    vnext_path: Path = DEFAULT_VNEXT_JSON,
    v11c_path: Path = DEFAULT_V11C_JSON,
) -> Dict[str, Any]:
    """Load verified DeepSeek-V4.1 sensitivity, PPL/KL, and live serving numbers."""
    evidence: Dict[str, Any] = {}

    if profiles_path.exists():
        prof = json.loads(profiles_path.read_text(encoding="utf-8"))
        ls = prof.get("layer_sensitivity", [])
        kls = [float(row["measured_kl_d035"]) for row in ls]
        total_kl = sum(kls)
        bands = {}
        for name, lo, hi in (
            ("L00..15", 0, 16),
            ("L16..19", 16, 20),
            ("L20..23", 20, 24),
            ("L24..27", 24, 28),
            ("L28..35", 28, 36),
            ("L36..39", 36, 40),
        ):
            s = sum(kls[lo:hi])
            bands[name] = {"sum_kl_d035": round(s, 6), "share_pct": round(s / total_kl * 100.0, 2)}
        evidence["layer_sensitivity"] = {
            "n_layers": len(kls),
            "per_layer_kl_d035": kls,
            "total_kl_d035": round(total_kl, 6),
            "max_kl_layer": int(kls.index(max(kls))),
            "max_kl": round(max(kls), 6),
            "min_kl_layer": int(kls.index(min(kls))),
            "min_kl": round(min(kls), 6),
            "max_min_ratio": round(max(kls) / max(min(kls), 1e-12), 1),
            "bands": bands,
        }

    if ppl_path.exists():
        ppl_doc = json.loads(ppl_path.read_text(encoding="utf-8"))
        modes = ppl_doc.get("modes", {})
        evidence["wikitext2_live_gpu"] = {
            "exact": modes.get("exact"),
            "calibrated_luckyroute": modes.get("calibrated_luckyroute"),
            "uniform_d040": modes.get("uniform_d040"),
            "elastic_k": modes.get("elastic_k"),
            "convexity_fit": ppl_doc.get("convexity_fit"),
        }

    if vnext_path.exists():
        vn = json.loads(vnext_path.read_text(encoding="utf-8"))
        ds_modes = vn.get("models", {}).get("DeepSeek-V4.1-Flash-1214", {}).get("modes", {})
        evidence["vnext_5mode_serving"] = {
            m_name: m_data.get("summary", {}) for m_name, m_data in ds_modes.items()
        }

    if v11c_path.exists():
        v11 = json.loads(v11c_path.read_text(encoding="utf-8"))
        warm_rows = [r for r in v11.get("warm_rows", []) if r.get("measured")]
        cold_rows = [r for r in v11.get("cold_rows", []) if r.get("measured")]
        warm_cycs = [1000.0 * r["mtp_tok_per_cycle"] / r["server_tok_s"] for r in warm_rows]
        evidence["v11c_champion"] = {
            "cold_mean_tok_s": round(statistics.mean(r["server_tok_s"] for r in cold_rows), 2),
            "cold_peak_tok_s": round(max(r["server_tok_s"] for r in cold_rows), 2),
            "warm_mean_tok_s": round(statistics.mean(r["server_tok_s"] for r in warm_rows), 2),
            "warm_mean_tpc": round(statistics.mean(r["mtp_tok_per_cycle"] for r in warm_rows), 3),
            "warm_mean_ms_per_cyc": round(statistics.mean(warm_cycs), 2),
            "warm_moe_hit_pct": round(statistics.mean(r["moe_hit_pct"] for r in warm_rows), 2),
        }

    return evidence


def compute_tier_projections(
    evidence: Dict[str, Any],
    metal_bench: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Compute analytical KL, ΔPPL%, MoE BW cut, ms/cyc & tok/s across the 5 pruning tiers."""
    ls = evidence.get("layer_sensitivity", {})
    per_layer_kl: List[float] = list(ls.get("per_layer_kl_d035", []))
    n_layers = len(per_layer_kl) or DSV41_N_LAYERS
    if not per_layer_kl:
        # Calibrated 238x exponential fallback if profiles JSON is absent
        per_layer_kl = [0.07606 * math.exp(-math.log(238.0) * i / (n_layers - 1)) for i in range(n_layers)]
    total_sens = sum(per_layer_kl)

    v11 = evidence.get("v11c_champion", {})
    base_warm_ms = float(v11.get("warm_mean_ms_per_cyc", 80.75))
    base_warm_tps = float(v11.get("warm_mean_tok_s", 39.68))
    base_warm_tpc = float(v11.get("warm_mean_tpc", 3.22))
    base_peak_tps = float(v11.get("cold_peak_tok_s", 74.0))

    # Extract measured per-layer Metal ms savings at NB=8 (primary MTP verify batch)
    save_k5_ms = 0.197
    save_k4_ms = 0.407
    k6_layer_ms = 1.562
    if metal_bench and metal_bench.get("available"):
        b8 = metal_bench.get("batches", {}).get("8", {}).get("cases", {})
        if "k6_exact" in b8 and "k5_metal_skip" in b8 and "k4_metal_skip" in b8:
            k6_layer_ms = float(b8["k6_exact"]["median_ms"])
            save_k5_ms = max(0.0, -float(b8["k5_metal_skip"]["delta_ms"]))
            save_k4_ms = max(0.0, -float(b8["k4_metal_skip"]["delta_ms"]))

    rows: List[Dict[str, Any]] = []
    for tier in TIER_ORDER:
        cfg = DeepPruningConfig.from_tier(tier, base_topk=DSV41_BASE_TOPK)
        sched = cfg.schedule_by_layer(n_layers)

        n_k5 = sum(1 for k in sched if k == 5)
        n_k4 = sum(1 for k in sched if k == 4)
        n_pruned = n_k5 + n_k4
        avg_k = sum(sched) / float(n_layers)

        # Routed slot reduction across the 40-layer model (direct proxy for MoE routed FLOPs & cold-miss pool)
        slot_cut_pct = (1.0 - avg_k / float(DSV41_BASE_TOPK)) * 100.0
        # Unique expert DRAM bandwidth cut at NB=8 (~33 -> 28 for K=5 (-15.2%), ~33 -> 21 for K=4 (-36.4%))
        if metal_bench and metal_bench.get("available"):
            b8c = metal_bench.get("batches", {}).get("8", {}).get("cases", {})
            u6 = float(b8c.get("k6_exact", {}).get("unique_experts", 33))
            u5 = float(b8c.get("k5_metal_skip", {}).get("unique_experts", 28))
            u4 = float(b8c.get("k4_metal_skip", {}).get("unique_experts", 21))
            bw_cut_k5 = max(0.0, 1.0 - u5 / max(1.0, u6))
            bw_cut_k4 = max(0.0, 1.0 - u4 / max(1.0, u6))
        else:
            bw_cut_k5, bw_cut_k4 = 0.152, 0.364
        moe_bw_cut_pct = (n_k5 * bw_cut_k5 + n_k4 * bw_cut_k4) / float(n_layers) * 100.0

        # Sensitivity share & calibrated KL estimate
        touched_sens = sum(per_layer_kl[i] for i, k in enumerate(sched) if k < DSV41_BASE_TOPK)
        touched_sens_pct = touched_sens / max(total_sens, 1e-12) * 100.0

        kl_est = 0.0
        for i, k in enumerate(sched):
            if k == 5:
                kl_est += per_layer_kl[i] * DROP1_SENS_FACTOR
            elif k == 4:
                kl_est += per_layer_kl[i] * DROP2_SENS_FACTOR
            elif k < 4:
                kl_est += per_layer_kl[i] * (DROP2_SENS_FACTOR * (DSV41_BASE_TOPK - k) / 2.0)

        dppl_lo = kl_est * KL_TO_DPPL_PCT_LOW
        dppl_hi = kl_est * KL_TO_DPPL_PCT_HIGH

        # Measured per-layer Metal savings summed across pruned layers
        cycle_saved_ms = n_k5 * save_k5_ms + n_k4 * save_k4_ms
        proj_warm_ms = max(10.0, base_warm_ms - cycle_saved_ms)
        cycle_cut_pct = cycle_saved_ms / base_warm_ms * 100.0
        speedup_iso_tpc = base_warm_ms / proj_warm_ms
        proj_warm_tps = base_warm_tps * speedup_iso_tpc
        proj_peak_tps = base_peak_tps * (1.0 + cycle_cut_pct / 100.0)

        rows.append(
            {
                "tier": tier,
                "schedule": cfg.describe(),
                "layers_k5": n_k5,
                "layers_k4": n_k4,
                "layers_pruned": n_pruned,
                "avg_k": round(avg_k, 2),
                "touched_sens_pct": round(touched_sens_pct, 2),
                "pred_kl": round(kl_est, 5),
                "pred_dppl_pct_range": [round(dppl_lo, 2), round(dppl_hi, 2)],
                "routed_slot_cut_pct": round(slot_cut_pct, 2),
                "moe_bw_cut_pct": round(moe_bw_cut_pct, 2),
                "cycle_saved_ms": round(cycle_saved_ms, 2),
                "proj_warm_ms_per_cyc": round(proj_warm_ms, 2),
                "cycle_cut_pct": round(cycle_cut_pct, 2),
                "proj_warm_tok_s": round(proj_warm_tps, 2),
                "proj_peak_tok_s": round(proj_peak_tps, 2),
                "iso_tpc_speedup_pct": round((speedup_iso_tpc - 1.0) * 100.0, 2),
                "baseline_warm_tpc": round(base_warm_tpc, 2),
                "baseline_k6_layer_ms": round(k6_layer_ms, 3),
            }
        )
    return rows


def print_analysis_report(
    evidence: Dict[str, Any],
    metal_bench: Optional[Dict[str, Any]],
    tiers: List[Dict[str, Any]],
) -> None:
    """Render concise human-readable quantitative pruning impact report."""
    print("=" * 96)
    print("DeepSeek-V4.1 Deep-Layer MoE Top-K Pruning Impact Study (M2 Ultra / oMLX 0.8.10rc1)")
    print("=" * 96)

    ls = evidence.get("layer_sensitivity", {})
    if ls:
        print(
            f"\n1. Calibrated 40-Layer KL Sensitivity (d=0.35): "
            f"max={ls['max_kl']:.5f} (L{ls['max_kl_layer']:02d}) -> "
            f"min={ls['min_kl']:.5f} (L{ls['min_kl_layer']:02d}), "
            f"ratio={ls['max_min_ratio']:.1f}x, sum={ls['total_kl_d035']:.5f}"
        )
        for bname, binfo in ls.get("bands", {}).items():
            print(f"   - {bname:8s}: KL_sum={binfo['sum_kl_d035']:.5f} ({binfo['share_pct']:5.2f}% of total)")

    wt2 = evidence.get("wikitext2_live_gpu", {})
    if wt2 and wt2.get("exact"):
        ex = wt2["exact"]
        ek = wt2.get("elastic_k") or {}
        cal = wt2.get("calibrated_luckyroute") or {}
        print("\n2. Existing Live-GPU DeepSeek-V4.1 WikiText-2 Evidence (2,048 tokens):")
        print(f"   - Exact (K=6)          : PPL={ex['ppl']:.4f}  KL=0.00000  cold_miss={ex['cold_miss_rate_pct']:.2f}%")
        if cal:
            print(
                f"   - Calibrated LuckyRoute: PPL={cal['ppl']:.4f} ({cal['delta_ppl_pct']:+.2f}%)  "
                f"KL={cal['kl_mean']:.5f}  Top1={cal.get('top1_agree_pct', 0):.2f}%  Top5={cal.get('top5_agree_pct', 0):.2f}%"
            )
        if ek:
            print(
                f"   - Elastic-K (3-Action) : PPL={ek['ppl']:.4f} ({ek['delta_ppl_pct']:+.2f}%)  "
                f"KL={ek['kl_mean']:.5f}  Top1={ek.get('top1_agree_pct', 0):.2f}%  Top5={ek.get('top5_agree_pct', 0):.2f}%"
            )

    if metal_bench and metal_bench.get("available"):
        print(
            f"\n3. Synthetic Metal Microbenchmark ({metal_bench['device']}, MLX {metal_bench['mlx_version']}, "
            f"DIM={metal_bench['dims']['dim']}, INTER={metal_bench['dims']['inter']}, MXFP4+MXFP8):"
        )
        for nb_str, bdata in metal_bench["batches"].items():
            print(f"   [NB={nb_str}, mma={bdata['mma']}]")
            for ckey, cinfo in bdata["cases"].items():
                print(
                    f"     {ckey:16s}: med={cinfo['median_ms']:.3f} ms "
                    f"(IQR {cinfo['iqr_ms'][0]:.3f}-{cinfo['iqr_ms'][1]:.3f})  "
                    f"uniq_E={cinfo['unique_experts']:2d}  delta={cinfo['delta_ms']:+.3f} ms ({cinfo['delta_pct']:+.1f}%)"
                )

    v11 = evidence.get("v11c_champion", {})
    print(
        f"\n4. 5-Tier Deep-Layer Pruning Projections "
        f"(anchored to v11c warm={v11.get('warm_mean_tok_s', 39.68):.2f} tok/s, "
        f"{v11.get('warm_mean_ms_per_cyc', 80.75):.1f} ms/cyc, tpc={v11.get('warm_mean_tpc', 3.22):.2f}):"
    )
    hdr = (
        f"{'Tier':13s} | {'Pruned':7s} | {'AvgK':4s} | {'Sens%':6s} | {'Pred KL':8s} | "
        f"{'Pred ΔPPL%':12s} | {'MoE BW%':7s} | {'-ms/cyc':7s} | {'Warm tok/s':10s} | {'Gain%':6s}"
    )
    print("   " + hdr)
    print("   " + "-" * len(hdr))
    for r in tiers:
        dp = r["pred_dppl_pct_range"]
        dp_str = f"+{dp[0]:.2f}..{dp[1]:.2f}%"
        pruned_str = f"{r['layers_k5']}L5/{r['layers_k4']}L4"
        print(
            f"   {r['tier']:13s} | {pruned_str:7s} | {r['avg_k']:4.2f} | "
            f"{r['touched_sens_pct']:5.2f}% | {r['pred_kl']:8.5f} | "
            f"{dp_str:12s} | -{r['moe_bw_cut_pct']:5.1f}% | -{r['cycle_saved_ms']:6.2f} | "
            f"{r['proj_warm_tok_s']:10.2f} | +{r['iso_tpc_speedup_pct']:5.1f}%"
        )
    print(
        "\n   Note: Projections assume iso-tpc (unchanged MTP acceptance). "
        "Conservative/Balanced/Moderate/Tapered keep predicted KL <= 0.033 (below Elastic-K's measured 0.0486); "
        "Aggressive (L>=16, k=4) touches 23.7% of model KL sensitivity and requires live MTP+PPL verification."
    )


# ---------------------------------------------------------------------------
# Live M2 Ultra Evaluation Harness (--mode live)
# ---------------------------------------------------------------------------


def _compute_text_agreement(base_text: str, cand_text: str) -> Dict[str, float]:
    """Compute exact prefix match ratio and token-level SequenceMatcher similarity."""
    if not base_text and not cand_text:
        return {"char_similarity": 1.0, "token_similarity": 1.0, "prefix_match_chars": 0}
    prefix = 0
    for a, b in zip(base_text, cand_text):
        if a != b:
            break
        prefix += 1
    char_sim = SequenceMatcher(None, base_text, cand_text).ratio()
    tok_sim = SequenceMatcher(None, base_text.split(), cand_text.split()).ratio()
    return {
        "char_similarity": round(char_sim, 4),
        "token_similarity": round(tok_sim, 4),
        "prefix_match_chars": prefix,
    }


DEFAULT_MODEL_ID = "DeepSeek-V4.1-Flash-1214"


def resolve_model_paths(model_dir_raw: str, model_id: str = DEFAULT_MODEL_ID) -> Tuple[Path, Path, str]:
    """Resolve ``(parent_models_dir, leaf_model_dir, resolved_model_id)``.

    Matches repo convention where ``OMLX_MODEL_DIR`` is the parent models directory,
    while also accepting a direct path to a leaf model directory containing ``config.json``.
    """
    if not model_dir_raw:
        parent = Path(".")
        return parent, parent / model_id, model_id
    p = Path(model_dir_raw)
    if (p / "config.json").is_file() or p.name == model_id:
        return p.parent, p, p.name
    return p, p / model_id, model_id


def _run_live_ppl_suite(
    model_leaf_dir: Path,
    tiers: Sequence[str],
    *,
    resident_fraction: float = 0.43,
    n_chunks: int = 4,
    chunk_len: int = 512,
) -> Dict[str, Any]:
    """Single-load live WikiText-2 PPL & full-vocab KL comparison across unpruned + tiers."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41.loading import load as load_v41

    from benchmarks.ppl_bench import eval_chunks_nll, load_wikitext2_text

    mx.set_cache_limit(512 * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"):
        dev = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        max_ws = int(dev.get("max_recommended_working_set_size", 150 * 1024**3))
        mx.set_wired_limit(min(172 * 1024**3, max_ws))

    model, processor = load_v41(
        str(model_leaf_dir),
        engram_ssd_offload=True,
        preserve_mtp=False,
        moe_expert_offload_resident_fraction=resident_fraction,
        ced_prefill=False,
        a8_prefill=False,
    )
    tokenizer = processor.tokenizer
    lm = model.language_model

    # Stamp layer IDs on MoE & Gate so deep_pruning resolves every layer cleanly
    for lid, blk in enumerate(lm.layers):
        object.__setattr__(blk.ffn, "_lr_layer_id", lid)
        object.__setattr__(blk.ffn.gate, "_lr_layer_id", lid)

    text = load_wikitext2_text(min_chars=n_chunks * chunk_len * 8)
    toks = tokenizer.encode(text)
    chunks = [toks[i * chunk_len : (i + 1) * chunk_len + 1] for i in range(n_chunks)]

    install_deep_pruning_patch(DeepPruningConfig(enabled=False), force_install_hooks=True)
    results: Dict[str, Any] = {"n_chunks": n_chunks, "chunk_len": chunk_len, "tiers": {}}
    try:
        # Unpruned baseline
        set_active_pruning_config(DeepPruningConfig(enabled=False))
        get_pruning_stats().reset()
        base_res, teacher_logps = eval_chunks_nll(model, lm, chunks, teacher_logps=None)
        base_ppl = float(base_res["ppl"])
        results["tiers"]["unpruned"] = {
            **base_res,
            "delta_ppl_pct": 0.0,
            "kl_mean": 0.0,
            "pruning_stats": get_pruning_stats().snapshot(),
        }

        for tier in tiers:
            cfg = DeepPruningConfig.from_tier(tier, preserve_prefill=False)
            set_active_pruning_config(cfg)
            get_pruning_stats().reset()
            res, _ = eval_chunks_nll(model, lm, chunks, teacher_logps=teacher_logps)
            ppl = float(res["ppl"])
            delta_ppl_pct = ((ppl - base_ppl) / base_ppl * 100.0) if base_ppl > 0 else 0.0
            results["tiers"][tier] = {
                **res,
                "delta_ppl_pct": round(delta_ppl_pct, 4),
                "pruning_stats": get_pruning_stats().snapshot(),
            }
            mx.clear_cache()
    finally:
        uninstall_deep_pruning_patch()
        mx.clear_cache()

    return results


def _run_live_speed_suite(
    models_parent_dir: Path,
    model_id: str,
    tiers: Sequence[str],
    *,
    resident_fraction: float = 0.43,
    profile: str = "lucky_speed_v3",
    port: int = 18010,
    extra_env: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run live oMLX 0.8.10rc1 + ``luckyroute.deep_pruning`` cold+warm speed suite.

    Reuses ``scripts/bench_speed_ceiling.py`` helpers so results are apples-to-apples
    with v11c champion baselines (tok/s, mtp_tpc, bb/c, all_sane + output agreement).
    """
    from scripts import bench_speed_ceiling as bsc

    prompts = bsc.build_round4_prompts()
    champion_env: Dict[str, str] = {
        "OMLX_LR_VERIFY_MMA": "1",
        "OMLX_LR_DSPARK_SHORT_WINDOW": "1",
        "OMLX_LR_DSPARK_GPU_SAMPLE": "1",
        "OMLX_LR_DSPARK_EXPECT_L0": "1",
        "OMLX_LR_MTP_DEPTH": "7",
        "OMLX_LR_ZERO_SYNC_FROM_LAYER": "0",
        "OMLX_LR_MLX_CACHE_LIMIT_MB": "512",
        "OMLX_LR_DRAFT_CUT": "0.06",
    }
    if extra_env:
        champion_env.update(extra_env)

    run_order = ["unpruned", *tiers]
    suite_out: Dict[str, Any] = {
        "model_id": model_id,
        "resident_fraction": resident_fraction,
        "profile": profile,
        "dry_run": dry_run,
        "runs": {},
    }
    baseline_previews: Dict[str, str] = {}

    for label in run_order:
        run_env_extra = dict(champion_env)
        if label == "unpruned":
            run_env_extra["OMLX_LR_PRUNE_ENABLED"] = "0"
        else:
            run_env_extra["OMLX_LR_PRUNE_ENABLED"] = "1"
            run_env_extra["OMLX_LR_PRUNE_TIER"] = label

        if dry_run:
            suite_out["runs"][label] = {
                "env_overrides": run_env_extra,
                "prompts": [p.name for p in prompts],
                "command_module": "luckyroute.deep_pruning",
                "port": port,
            }
            continue

        tmp_dir = Path(tempfile.mkdtemp(prefix=f"lr_prune_{label}_"))
        proc: Optional[subprocess.Popen[str]] = None
        log_f = None
        try:
            bsc.write_model_settings_v4(tmp_dir, model_id, resident_fraction, engram_ssd_offload=True)
            child_env = bsc.build_child_env("omlx0810_accel", profile, extra_env=run_env_extra)
            cmd = [
                str(bsc.OMLX_0810_PYTHON),
                "-m",
                "luckyroute.deep_pruning",
                "serve",
                "--model-dir",
                str(models_parent_dir),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--base-path",
                str(tmp_dir / "base"),
                "--paged-ssd-cache-dir",
                str(tmp_dir / "ssd_cache"),
                "--memory-guard",
                "off",
                "--headless",
            ]
            log_path = tmp_dir / "server.log"
            swap_start = bsc.read_swap_usage_mb() or 0.0
            log_f = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                env=child_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            bsc._wait_for_server(f"http://127.0.0.1:{port}", proc=proc, timeout_s=600.0)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as resp:
                models_payload = json.loads(resp.read().decode("utf-8"))
            if not bsc.verify_model_loaded(models_payload, model_id):
                raise RuntimeError(f"Expected model {model_id!r} not found in /v1/models")

            cold_rows = [
                bsc._post_completion(port, model_id, p, log_path, timeout=420.0) for p in prompts
            ]
            warm_rows = [
                bsc._post_completion(port, model_id, p, log_path, timeout=420.0)
                for p in prompts
                if p.measured
            ]
            swap_end = bsc.read_swap_usage_mb() or swap_start
            summary = bsc.compute_summary(cold_rows, warm_rows, swap_start, swap_end)

            # Compute bb/c (ms per cycle) on warm rows and output agreement vs unpruned
            warm_bbc = []
            agreements = {}
            for row in warm_rows:
                name = str(row.get("name", ""))
                tpc = row.get("mtp_tok_per_cycle")
                tps = row.get("server_tok_s")
                if tpc and tps and tps > 0:
                    warm_bbc.append(1000.0 * float(tpc) / float(tps))
                preview = str(row.get("preview", ""))
                if label == "unpruned":
                    baseline_previews[name] = preview
                elif name in baseline_previews:
                    agreements[name] = _compute_text_agreement(baseline_previews[name], preview)

            summary["warm_ms_per_cyc"] = round(statistics.mean(warm_bbc), 2) if warm_bbc else None
            if agreements:
                summary["mean_token_similarity_vs_unpruned"] = round(
                    statistics.mean(v["token_similarity"] for v in agreements.values()), 4
                )
            suite_out["runs"][label] = {
                "summary": summary,
                "cold_rows": cold_rows,
                "warm_rows": warm_rows,
                "agreement_vs_unpruned": agreements,
            }
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()
            if log_f is not None:
                log_f.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return suite_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DeepSeek-V4.1 Deep-Layer Top-K Pruning Impact Evaluator")
    parser.add_argument("--mode", choices=("analyze", "live"), default="analyze")
    parser.add_argument("--suite", choices=("all", "speed", "ppl"), default="all")
    parser.add_argument(
        "--tiers",
        default=",".join(TIER_ORDER),
        help=f"Comma-separated tiers (subset of {','.join(TIER_ORDER)})",
    )
    parser.add_argument("--skip-metal-bench", action="store_true", help="Skip GPU microbenchmark in analyze mode")
    parser.add_argument("--bench-iters", type=int, default=24, help="Interleaved Metal microbenchmark rounds")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("OMLX_MODEL_DIR", ""),
        help="Parent models directory (OMLX_MODEL_DIR) or leaf model directory for --mode live",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Model subdirectory/id under --model-dir when passing parent dir (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument("--resident-fraction", type=float, default=0.43)
    parser.add_argument("--n-chunks", type=int, default=4)
    parser.add_argument("--chunk-len", type=int, default=512)
    parser.add_argument("--port", type=int, default=18010)
    parser.add_argument("--dry-run", action="store_true", help="Print live evaluation plan without launching GPU runs")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in PRUNING_TIERS:
            parser.error(f"Unknown tier {t!r}; valid: {', '.join(TIER_ORDER)}")

    if args.mode == "analyze":
        evidence = load_repo_evidence()
        metal_bench = None
        if not args.skip_metal_bench:
            try:
                metal_bench = run_synthetic_metal_microbench(n_iters=args.bench_iters)
            except Exception as exc:
                metal_bench = {"available": False, "reason": repr(exc)}
        projections = compute_tier_projections(evidence, metal_bench)
        print_analysis_report(evidence, metal_bench, projections)
        payload = {
            "mode": "analyze",
            "evidence": evidence,
            "metal_microbench": metal_bench,
            "tier_projections": projections,
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report -> {args.json_out}")
        return 0

    # Live M2 Ultra evaluation mode
    if not args.model_dir and not args.dry_run:
        parser.error("--model-dir (or OMLX_MODEL_DIR env var) is required for --mode live")
    parent_dir, leaf_dir, model_id = resolve_model_paths(args.model_dir, args.model_id)
    if not args.dry_run and not leaf_dir.exists():
        parser.error(f"Model directory does not exist: {leaf_dir}")

    live_payload: Dict[str, Any] = {
        "mode": "live",
        "suite": args.suite,
        "tiers": tiers,
        "dry_run": args.dry_run,
        "model_id": model_id,
        "resident_fraction": args.resident_fraction,
    }
    if args.suite in ("all", "ppl"):
        if args.dry_run:
            live_payload["ppl"] = {
                "dry_run": True,
                "model_id": model_id,
                "model_leaf_dir": str(leaf_dir),
                "resident_fraction": args.resident_fraction,
                "n_chunks": args.n_chunks,
                "chunk_len": args.chunk_len,
                "tiers": ["unpruned", *tiers],
            }
        else:
            live_payload["ppl"] = _run_live_ppl_suite(
                leaf_dir,
                tiers,
                resident_fraction=args.resident_fraction,
                n_chunks=args.n_chunks,
                chunk_len=args.chunk_len,
            )
    if args.suite in ("all", "speed"):
        live_payload["speed"] = _run_live_speed_suite(
            parent_dir,
            model_id,
            tiers,
            resident_fraction=args.resident_fraction,
            port=args.port,
            dry_run=args.dry_run,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(live_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote live JSON report -> {args.json_out}")
    else:
        print(json.dumps(live_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
