"""Verification harness for upstream lossless PR pack (PR-A, PR-B, PR-C)."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from luckyroute import omlx_accel_0810 as acc
from luckyroute import omlx_accel_0810_v41 as v41

CORE_BENCHMARK_EXPECTATIONS: Dict[str, Tuple[float, float, float]] = {
    "speed_ceiling_0810rc1_stock_glm53_r48.json": (8.35, 7.775, 9.4),
    "speed_ceiling_0810rc1_v9_zerosync4_mtp5_online_glm53_r48.json": (34.4, 34.7, 38.6),
    "speed_ceiling_0810rc1_v10f_dfusion_kda512_zs4_mtp5_glm53_r48.json": (35.675, 33.0, 44.9),
    "speed_ceiling_0810rc1_v10g_dfusion_kda512_zs4_tight_glm53_r48.json": (35.425, 34.8, 38.6),
    "speed_ceiling_0810rc1_stock_ds_v41_r48.json": (9.175, 9.1, 10.4),
    "speed_ceiling_0810rc1_accel_lossless_ds_v41_r48.json": (8.6, 10.65, 11.6),
    "speed_ceiling_0810rc1_v10d_fused_zs0_cap512m_d7_dc06_ds_v41_r48.json": (38.35, 39.075, 64.9),
    "speed_ceiling_0810rc1_v11c_r43_zs0_dspark_bf16_ds_v41.json": (42.1, 39.675, 74.0),
    "speed_ceiling_0810rc1_v11g_r48_172g_zs0_dspark_bf16_ds_v41.json": (40.3, 37.7, 70.9),
    "speed_ceiling_0810rc1_stock_nano95_r48.json": (63.775, 70.225, 76.6),
    "speed_ceiling_0810rc1_accel_lossless_nano95_r48.json": (65.925, 72.1, 79.7),
    "speed_ceiling_0810rc1_stock_nano95_fullram.json": (102.0, 115.0, 123.9),
}

_SYNTHETIC_QMV_HEADER = """
template <typename U> inline U glm_sigmoid(U x) { auto y = 1 / (1 + metal::precise::exp(metal::abs(x))); return (x < 0) ? y : 1 - y; }
inline float quad_sum(float v) { v += simd_shuffle_xor(v, short(1)); v += simd_shuffle_xor(v, short(2)); return v; }
"""

_SYNTHETIC_KDA_SOURCE = """
  const int h = int(threadgroup_position_in_grid.x), b = int(threadgroup_position_in_grid.y), H = QKV / DK, NP = 3 * QKV;
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const device T* proj = proj_rows + size_t(b) * TOK * PROJ_W;
  device T* y = y_rows + size_t(b) * TOK * QKV;
  device T* conv_state_out = conv_state_out_rows + size_t(b) * 3 * NP;
#if HAS_CONV_STATE
  const device T* conv_state = conv_state_rows + size_t(b) * 3 * NP;
#endif
#if HAS_STATE
  const device float* state_in = state_in_rows + size_t(b) * H * DK * DK;
#endif
  device float* state_out = state_out_rows + size_t(b) * H * DK * DK;
  const float q_scale = consts[0], l2_eps = consts[1], norm_eps = consts[2], lower = consts[3], inv_n = consts[4];
  threadgroup T qs[TOK][DK], ks[TOK][DK], vs[TOK][DK], as_[TOK][DK], gates[TOK][DK], ys[TOK][DK];
  threadgroup float gs[TOK][DK], betas[TOK];
  if (tid < uint(3 * DK)) {
    const int part = int(tid) / DK, i = int(tid) % DK, gc = part * QKV + h * DK + i;
    T win[3 + TOK];
    for (int r = 0; r < 3; ++r) {
#if HAS_CONV_STATE
      win[r] = conv_state[r * NP + gc];
#else
      win[r] = T(0);
#endif
    }
    for (int t = 0; t < TOK; ++t) win[3 + t] = proj[t * PROJ_W + gc];
    for (int t = 0; t < TOK; ++t) {
      float acc = float(win[t]) * float(conv_w[gc * 4 + 0]) + float(win[t + 1]) * float(conv_w[gc * 4 + 1]) + float(win[t + 2]) * float(conv_w[gc * 4 + 2]) + float(win[t + 3]) * float(conv_w[gc * 4 + 3]);
      T co = T(acc);
      T sv = co * glm_sigmoid<T>(co);
      if (part == 0) qs[t][i] = sv;
      else if (part == 1) ks[t][i] = sv;
      else vs[t][i] = sv;
    }
    for (int r = 0; r < 3; ++r) conv_state_out[r * NP + gc] = win[TOK + r];
  }
#if PRE_AG
  for (int e = int(tid); e < TOK * DK; e += 1024) {
    const int t = e / DK, i = e % DK;
    as_[t][i] = a_pre_rows[size_t(b) * TOK * QKV + t * QKV + h * DK + i];
    gates[t][i] = gate_pre_rows[size_t(b) * TOK * QKV + t * QKV + h * DK + i];
  }
#elif GATE5
  for (int rr = 0; rr < (2 * DK) / 32; rr++) {
    const int q = int(sg) * ((2 * DK) / 32) + rr;
    if (lane == 0 && (sg * 32) >= 0) { as_[0][q % DK] = T(0); }
  }
#else
  {
    const int quad = int(tid) / 4;
    const int ql = int(tid) % 4;
    const int which = quad / DK;
    const int i = quad % DK;
    const int row = h * DK + i;
    const int n_groups = 128 / GS;
    const int wpr = (128 * BITS) / 32;
    const uint32_t mask = (1u << BITS) - 1u;
    const device uint32_t* wrow = (which == 0 ? fb_w : gb_w) + size_t(row) * wpr;
    const device T* srow = (which == 0 ? fb_s : gb_s) + size_t(row) * n_groups;
    const device T* brow = (which == 0 ? fb_b : gb_b) + size_t(row) * n_groups;
    for (int t = 0; t < TOK; ++t) {
      const device T* xin = proj + t * PROJ_W + (which == 0 ? OFF_FA : OFF_GA);
      float acc = 0.0f;
      for (int k = ql * 32; k < (ql + 1) * 32; ++k) {
        const int g = k / GS;
        const uint32_t word = wrow[(k * BITS) / 32];
        const float qv = float((word >> ((k * BITS) % 32)) & mask);
        acc += (qv * float(srow[g]) + float(brow[g])) * float(xin[k]);
      }
      acc = quad_sum(acc);
      if (ql == 0) {
        if (which == 0) as_[t][i] = T(acc);
        else gates[t][i] = T(acc);
      }
    }
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < uint(2 * TOK)) {
    const int t = int(sg) / 2;
    const bool is_q = (sg % 2) == 0;
    threadgroup T* row = is_q ? qs[t] : ks[t];
    float x[4], tot = 0.0f;
    for (int e = 0; e < 4; ++e) { x[e] = float(row[4 * int(lane) + e]); tot += x[e] * x[e]; }
    tot = simd_sum(tot);
    float r = metal::precise::rsqrt(tot + l2_eps);
    float sc = is_q ? q_scale : 1.0f;
    for (int e = 0; e < 4; ++e) row[4 * int(lane) + e] = T(x[e] * r * sc);
  }
  if (tid < uint(TOK * DK)) {
    const int t = int(tid) / DK;
    const int i = int(tid) % DK;
    float ea = metal::precise::exp(a_log[h]);
    gs[t][i] = metal::precise::exp(lower * glm_sigmoid<float>(ea * (float(as_[t][i]) + dt_bias[h * DK + i])));
  }
  if (tid < uint(TOK)) { betas[tid] = glm_sigmoid<T>(proj[tid * PROJ_W + OFF_B + h]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = 0; j < DK / 32; j++) {
    const int dv_idx = int(sg) + 32 * j;
    constexpr int n_per_t = DK / 32;
    const int dk_idx = int(lane);
    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      int s_idx = n_per_t * dk_idx + i;
#if HAS_STATE
      state[i] = state_in[(size_t(h) * DK + dv_idx) * DK + s_idx];
#else
      state[i] = 0.0f;
#endif
    }
    for (int t = 0; t < TOK; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * gs[t][s_idx];
        kv_mem += state[i] * float(ks[t][s_idx]);
      }
      kv_mem = simd_sum(kv_mem);
      float delta = (float(vs[t][dv_idx]) - kv_mem) * betas[t];
      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + float(ks[t][s_idx]) * delta;
        out += state[i] * float(qs[t][s_idx]);
      }
      out = simd_sum(out);
      if (lane == 0u) ys[t][dv_idx] = T(out);
    }
    for (int i = 0; i < n_per_t; ++i) {
      int s_idx = n_per_t * dk_idx + i;
      state_out[(size_t(h) * DK + dv_idx) * DK + s_idx] = state[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < uint(TOK)) {
    const int t = int(sg);
    float x[4], tot = 0.0f;
    for (int e = 0; e < 4; ++e) { x[e] = float(ys[t][4 * int(lane) + e]); tot += x[e] * x[e]; }
    tot = simd_sum(tot);
    float r = metal::precise::rsqrt(tot * inv_n + norm_eps);
    for (int e = 0; e < 4; ++e) {
      int c = 4 * int(lane) + e;
      float gp = glm_sigmoid<float>(float(gates[t][c]));
      y[t * QKV + h * DK + c] = T(float(norm_w[c]) * (x[e] * r) * gp);
    }
  }
"""


def _forbidden_prefixes() -> Tuple[str, ...]:
    return ("/" + "Users/", "/" + "Volumes/")


def _repo_file_hygiene(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [f"{path.name}:{i}: contains {p}" for i, line in enumerate(text.splitlines(), 1) for p in _forbidden_prefixes() if p in line]


def _ref_kda_step(
    proj: mx.array, conv_state: mx.array, conv_w: mx.array, a_log: mx.array, dt_bias: mx.array,
    state: mx.array, norm_w: mx.array, *, heads: int, head_dim: int, off_fa: int, off_ga: int,
    off_b: int, q_scale: float, l2_eps: float, lower_bound: float, norm_eps: float = 1e-6,
    a_pre: Optional[mx.array] = None, gate_pre: Optional[mx.array] = None,
    f_b: Any = None, g_b: Any = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    B, T, _ = proj.shape
    qkv, c_dim, dtype = heads * head_dim, 3 * heads * head_dim, proj.dtype
    full = mx.concatenate([conv_state, proj[:, :, :c_dim]], axis=1)
    conv_out = full[:, -3:, :].astype(dtype)
    cw = conv_w.reshape(c_dim, 4).astype(mx.float32)
    c_y = mx.stack([
        sum(full[:, t + j, :].astype(mx.float32) * cw[:, j] for j in range(4))
        for t in range(T)
    ], axis=1).astype(dtype)
    act = (c_y * mx.sigmoid(c_y)).astype(dtype)
    q_h = act[:, :, :qkv].reshape(B, T, heads, head_dim).astype(mx.float32)
    k_h = act[:, :, qkv : 2 * qkv].reshape(B, T, heads, head_dim).astype(mx.float32)
    v_h = act[:, :, 2 * qkv : 3 * qkv].reshape(B, T, heads, head_dim).astype(mx.float32)
    q_n = (q_h * mx.rsqrt(mx.sum(q_h * q_h, axis=-1, keepdims=True) + l2_eps) * q_scale).astype(dtype).astype(mx.float32)
    k_n = (k_h * mx.rsqrt(mx.sum(k_h * k_h, axis=-1, keepdims=True) + l2_eps)).astype(dtype).astype(mx.float32)
    if a_pre is not None and gate_pre is not None:
        a_h = a_pre.reshape(B, T, heads, head_dim).astype(mx.float32)
        g_h = gate_pre.reshape(B, T, heads, head_dim).astype(mx.float32)
    elif f_b is not None and g_b is not None:
        xf = proj[:, :, off_fa : off_fa + head_dim]
        xg = proj[:, :, off_ga : off_ga + head_dim]
        a_h = mx.quantized_matmul(xf, f_b.weight, f_b.scales, f_b.biases, transpose=True, group_size=f_b.group_size, bits=f_b.bits).reshape(B, T, heads, head_dim).astype(mx.float32)
        g_h = mx.quantized_matmul(xg, g_b.weight, g_b.scales, g_b.biases, transpose=True, group_size=g_b.group_size, bits=g_b.bits).reshape(B, T, heads, head_dim).astype(mx.float32)
    else:
        a_h = mx.zeros((B, T, heads, head_dim), dtype=mx.float32)
        g_h = mx.zeros((B, T, heads, head_dim), dtype=mx.float32)
    decay = mx.exp(lower_bound * mx.sigmoid(mx.exp(a_log).reshape(1, 1, heads, 1) * (a_h + dt_bias.reshape(1, 1, heads, head_dim))))
    beta = mx.sigmoid(proj[:, :, off_b : off_b + heads]).astype(dtype).astype(mx.float32)
    ys, st = [], state.astype(mx.float32)
    nw = norm_w.astype(mx.float32)
    for t in range(T):
        gt = decay[:, t, :, None, :]
        kt = k_n[:, t, :, :]
        qt = q_n[:, t, :, :]
        vt = v_h[:, t, :, :]
        bt = beta[:, t, :, None]
        st = st * gt
        p = mx.sum(st * kt[:, :, None, :], axis=-1)
        st = st + ((vt - p) * bt)[..., None] * kt[:, :, None, :]
        yt = mx.sum(st * qt[:, :, None, :], axis=-1).astype(dtype).astype(mx.float32)
        inv = mx.rsqrt(mx.mean(yt * yt, axis=-1, keepdims=True) + norm_eps)
        y_tok = (yt * inv * nw * mx.sigmoid(g_h[:, t].astype(mx.float32))).astype(dtype)
        ys.append(y_tok.reshape(B, qkv))
    return mx.stack(ys, axis=1), conv_out, st


def _extract_upstream_kda(omlx_root: Path) -> Optional[Tuple[str, str]]:
    target = omlx_root / "omlx" / "patches" / "mlx_vlm_glm5_next_compat" / "decode_kernels.py"
    if not target.is_file():
        return None
    tree = ast.parse(target.read_text(encoding="utf-8"))
    found: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("_KDA_SOURCE", "_QMV_HEADER"):
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, str):
                            found[tgt.id] = val
                    except Exception:
                        pass
    return (found["_KDA_SOURCE"], found.get("_QMV_HEADER", "")) if "_KDA_SOURCE" in found else None


def _run_kda_suite(step_fn: Any, rng: np.random.Generator) -> Dict[str, Dict[str, float]]:
    B, H, DK = 1, 2, 128
    qkv, c_dim = H * DK, 3 * H * DK
    off_fa, off_ga, off_b = c_dim, c_dim + DK, c_dim + 2 * DK
    width = off_b + H
    conv_w = mx.array(rng.normal(0.0, 0.05, (c_dim, 4, 1)).astype(np.float32)).astype(mx.bfloat16)
    a_log = mx.array(-rng.uniform(0.5, 2.0, (H,)).astype(np.float32))
    dt_bias = mx.array(rng.normal(0.0, 0.1, (qkv,)).astype(np.float32))
    norm_w = mx.array(rng.uniform(0.5, 1.5, (DK,)).astype(np.float32)).astype(mx.bfloat16)
    cases: Dict[str, Dict[str, float]] = {}
    for T in (1, 4):
        proj = mx.array(rng.normal(0.0, 0.1, (B, T, width)).astype(np.float32)).astype(mx.bfloat16)
        conv_state = mx.array(rng.normal(0.0, 0.1, (B, 3, c_dim)).astype(np.float32)).astype(mx.bfloat16)
        state = mx.array(rng.normal(0.0, 0.05, (B, H, DK, DK)).astype(np.float32))
        a_pre = mx.array(rng.normal(0.0, 0.2, (B, T, qkv)).astype(np.float32)).astype(mx.bfloat16)
        gate_pre = mx.array(rng.normal(0.0, 0.2, (B, T, qkv)).astype(np.float32)).astype(mx.bfloat16)
        y_gpu, conv_gpu, st_gpu = step_fn(proj, conv_state, conv_w, a_log, dt_bias, state, norm_w, heads=H, head_dim=DK, off_fa=off_fa, off_ga=off_ga, off_b=off_b, q_scale=0.25, l2_eps=1e-6, norm_eps=1e-6, lower_bound=-1.0, a_pre=a_pre, gate_pre=gate_pre)
        y_ref, conv_ref, st_ref = _ref_kda_step(proj, conv_state, conv_w, a_log, dt_bias, state, norm_w, heads=H, head_dim=DK, off_fa=off_fa, off_ga=off_ga, off_b=off_b, q_scale=0.25, l2_eps=1e-6, norm_eps=1e-6, lower_bound=-1.0, a_pre=a_pre, gate_pre=gate_pre)
        mx.eval(y_gpu, conv_gpu, st_gpu, y_ref, conv_ref, st_ref)
        conv_diff = float(np.max(np.abs(np.array(conv_gpu.astype(mx.float32)) - np.array(conv_ref.astype(mx.float32)))))
        y_diff = float(np.max(np.abs(np.array(y_gpu.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))))
        st_diff = float(np.max(np.abs(np.array(st_gpu) - np.array(st_ref))))
        assert conv_diff == 0.0 and y_diff <= 4.88e-4 and st_diff <= 1e-6
        cases[f"pre_ag_T{T}"] = {"conv_diff": conv_diff, "y_diff": y_diff, "state_diff": st_diff}
    for bits in (8, 4):
        T = 4
        proj = mx.array(rng.normal(0.0, 0.1, (B, T, width)).astype(np.float32)).astype(mx.bfloat16)
        conv_state = mx.array(rng.normal(0.0, 0.1, (B, 3, c_dim)).astype(np.float32)).astype(mx.bfloat16)
        state = mx.array(rng.normal(0.0, 0.05, (B, H, DK, DK)).astype(np.float32))
        mx.random.seed(42 + bits)
        q_f = nn.QuantizedLinear(DK, qkv, bias=False, group_size=64, bits=bits)
        q_g = nn.QuantizedLinear(DK, qkv, bias=False, group_size=64, bits=bits)
        for qm in (q_f, q_g):
            qm.scales = qm.scales.astype(mx.bfloat16)
            qm.biases = qm.biases.astype(mx.bfloat16)
        mx.eval(q_f.weight, q_f.scales, q_f.biases, q_g.weight, q_g.scales, q_g.biases)
        y_gpu, conv_gpu, st_gpu = step_fn(proj, conv_state, conv_w, a_log, dt_bias, state, norm_w, heads=H, head_dim=DK, off_fa=off_fa, off_ga=off_ga, off_b=off_b, q_scale=0.25, l2_eps=1e-6, norm_eps=1e-6, lower_bound=-1.0, f_b=q_f, g_b=q_g)
        y_ref, conv_ref, st_ref = _ref_kda_step(proj, conv_state, conv_w, a_log, dt_bias, state, norm_w, heads=H, head_dim=DK, off_fa=off_fa, off_ga=off_ga, off_b=off_b, q_scale=0.25, l2_eps=1e-6, norm_eps=1e-6, lower_bound=-1.0, f_b=q_f, g_b=q_g)
        mx.eval(y_gpu, conv_gpu, st_gpu, y_ref, conv_ref, st_ref)
        conv_diff = float(np.max(np.abs(np.array(conv_gpu.astype(mx.float32)) - np.array(conv_ref.astype(mx.float32)))))
        y_diff = float(np.max(np.abs(np.array(y_gpu.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))))
        st_diff = float(np.max(np.abs(np.array(st_gpu) - np.array(st_ref))))
        if bits == 8:
            assert conv_diff == 0.0 and y_diff <= 1e-4 and st_diff <= 1e-6
            cases[f"q{bits}_T{T}"] = {"conv_diff": conv_diff, "y_diff": y_diff, "state_diff": st_diff}
        else:
            assert conv_diff == 0.0 and y_diff <= 1.0e-2 and st_diff <= 1e-5
            cases[f"q{bits}_T{T}"] = {"conv_diff": conv_diff, "y_diff": y_diff, "state_diff": st_diff}
    return cases


def verify_kda_512_parity(omlx_root: Optional[Path] = None) -> Dict[str, Any]:
    transformed = acc._transform_kda_source_512(_SYNTHETIC_KDA_SOURCE)
    if transformed is None:
        raise AssertionError("_transform_kda_source_512 returned None on synthetic source")
    for tok in ("e += 512", "(2 * DK) / 16", "for (int which = 0; which < 2; ++which)", "for (int e = int(tid); e < TOK * DK; e += 512)", "for (int j = 0; j < DK / 16; j++)"):
        if tok not in transformed:
            raise AssertionError(f"Missing transformed KDA pattern: {tok}")
    source_fn = lambda s, **kw: "".join(f"#define {k} {v}\n" for k, v in kw.items()) + s
    affine_fn = lambda m: None if m is None else (m.weight, m.scales, m.biases, m.bits, m.group_size)
    extracted = _extract_upstream_kda(Path(omlx_root)) if omlx_root is not None else None
    if extracted is not None:
        up_src, up_hdr = extracted
        dk_up = types.SimpleNamespace(_KDA_SOURCE=up_src, _QMV_HEADER=up_hdr or _SYNTHETIC_QMV_HEADER, _source=source_fn, _affine_parts=affine_fn, STATS={})
        up_step = acc._build_kda_512_step(dk_up)
        if not callable(up_step):
            raise AssertionError("_build_kda_512_step returned None for upstream source")
        cases = _run_kda_suite(up_step, np.random.default_rng(99))
        return {"passed": True, "source": "upstream", "cases": cases, "upstream_kda_checked": True}
    dk_syn = types.SimpleNamespace(_KDA_SOURCE=_SYNTHETIC_KDA_SOURCE, _QMV_HEADER=_SYNTHETIC_QMV_HEADER, _source=source_fn, _affine_parts=affine_fn, STATS={})
    syn_step = acc._build_kda_512_step(dk_syn)
    if not callable(syn_step):
        raise AssertionError("_build_kda_512_step returned None")
    cases = _run_kda_suite(syn_step, np.random.default_rng(42))
    return {"passed": True, "source": "synthetic", "cases": cases, "upstream_kda_checked": False}


def verify_v41_non_nax_patches() -> Dict[str, Any]:
    env_keys = ("OMLX_LR_VERIFY_MMA", "OMLX_LR_DSPARK_SHORT_WINDOW", "OMLX_LR_DSPARK_SHORT_QUEUE", "OMLX_LR_DSPARK_COPIES_FOLLOW", "OMLX_LR_DSPARK_GPU_SAMPLE", "OMLX_LR_DSPARK_EXPECT_L0", "OMLX_LR_MTP_DEPTH", "OMLX_LR_DSPARK_HEAD_QBITS", "OMLX_HOTROUTE_PROFILE")
    mod_keys = ("omlx", "omlx.patches", "omlx.patches.deepseek_v41", "omlx.patches.deepseek_v41.dspark", "omlx.patches.deepseek_v41.mtp", "omlx.patches.deepseek_v41.decode_fused", "omlx.patches.deepseek_v41.draft_sampling", "omlx.patches.deepseek_v41.head")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    saved_mods = {k: sys.modules.get(k) for k in mod_keys}
    saved_state = dict(v41._V41_PATCH_STATE)
    try:
        for k, v in (("OMLX_LR_VERIFY_MMA", "1"), ("OMLX_LR_DSPARK_SHORT_WINDOW", "1"), ("OMLX_LR_DSPARK_GPU_SAMPLE", "1"), ("OMLX_LR_DSPARK_EXPECT_L0", "1"), ("OMLX_LR_MTP_DEPTH", "7")):
            os.environ[k] = v
        for k in ("OMLX_LR_DSPARK_HEAD_QBITS", "OMLX_LR_DSPARK_SHORT_QUEUE", "OMLX_LR_DSPARK_COPIES_FOLLOW"):
            os.environ.pop(k, None)
        for k, val in list(v41._V41_PATCH_STATE.items()):
            if isinstance(val, bool):
                v41._V41_PATCH_STATE[k] = False
            elif k in ("warm_depth", "dspark_head_qbits"):
                v41._V41_PATCH_STATE[k] = None
        captured_mma, pack_calls, draft_nb_calls = [], [], []
        class _Block:
            def __call__(self, h, pre, cache): return "stock"
            def queue_block(self, *a, **kw): return "q"
        class _Mixin:
            def configure_mtp(self, enabled, depth, verify_only=False): return depth
            def dspark_sample_block(self, *a, **kw): return None
            def dspark_settle_block(self, *a, **kw): return None
            def _start_first_layer(self, *a, **kw): return None
            def _stages_decode_fused(self): return True
            def _first_layer_rows(self, ids, item, sz): return (1, sz)
        def _q_kv(b, x, xq, h_in, cos, sin, cfg, mma, exact=False):
            flag = bool(getattr(v41._VERIFY_MMA_ACTIVE, "on", False))
            captured_mma.append(flag)
            return (h_in, flag)
        def _verify_nb(blk, h, pre, caches, shareds, starts, c):
            if getattr(blk, "raise_err", False): raise RuntimeError("boom")
            return _q_kv(h.shape[0], None, None, h, None, None, c, False, True)
        sys.modules["omlx.patches.deepseek_v41.dspark"] = types.SimpleNamespace(DSparkBlock=_Block, pack_activation=lambda x: (pack_calls.append(1) or x), head_logits=lambda *a, **kw: None)
        sys.modules["omlx.patches.deepseek_v41.mtp"] = types.SimpleNamespace(DSparkMixin=_Mixin, head_logits=lambda *a, **kw: None)
        df_mod = types.SimpleNamespace(MAX_BATCH=8, DM=types.SimpleNamespace(MMA_MIN_BATCH=4), _q_kv_mixes=_q_kv, _attn_out=lambda *a, **kw: None, _ffn_half=lambda *a, **kw: None, decode_block=lambda blk, *a, **kw: kw.get("_omlx_verify_exact", False), decode_block_verify_nb=_verify_nb, draft_block_nb=lambda blk, h, pre, rings, *a: (draft_nb_calls.append(len(rings)) or (len(rings), int(a[-2].window_size))), draft_trig=lambda c, off, rn: (off, rn), supported=lambda blk, c: True)
        sys.modules["omlx.patches.deepseek_v41.decode_fused"] = df_mod
        sys.modules["omlx.patches.deepseek_v41.draft_sampling"] = types.SimpleNamespace(sample_block=lambda *a, **kw: ("gpu_sample", a[-1]), settle_block=lambda *a, **kw: ("gpu_settle", len(a)))
        sys.modules["omlx.patches.deepseek_v41.head"] = types.SimpleNamespace(head_logits=lambda *a, **kw: None, PackedHead=object)
        res1 = v41.install_v41_v2_patches()
        refs1 = (df_mod.decode_block_verify_nb, _Block.__call__, _Block.queue_block, _Mixin.dspark_sample_block, _Mixin.dspark_settle_block, _Mixin._start_first_layer)
        res2 = v41.install_v41_v2_patches()
        refs2 = (df_mod.decode_block_verify_nb, _Block.__call__, _Block.queue_block, _Mixin.dspark_sample_block, _Mixin.dspark_settle_block, _Mixin._start_first_layer)
        assert res1 == res2 and res1["warm_depth"] == 7 and res1["dspark_head_qbits"] is None
        assert all(v41._V41_PATCH_STATE[k] == v for k, v in res1.items()) and all(a is b for a, b in zip(refs1, refs2))
        blk = _Block()
        blk._config = types.SimpleNamespace(window_size=2048, compress_ratios=[False])
        v41._VERIFY_MMA_ACTIVE.on = False
        df_mod.decode_block_verify_nb(blk, mx.zeros((1, 2, 16)), None, [], [], [], blk._config)
        assert captured_mma[-1] is False and getattr(v41._VERIFY_MMA_ACTIVE, "on", False) is False
        df_mod.decode_block_verify_nb(blk, mx.zeros((1, 4, 16)), None, [], [], [], blk._config)
        assert captured_mma[-1] is True and getattr(v41._VERIFY_MMA_ACTIVE, "on", False) is False
        blk.raise_err = True
        try: df_mod.decode_block_verify_nb(blk, mx.zeros((1, 4, 16)), None, [], [], [], blk._config)
        except RuntimeError: pass
        assert getattr(v41._VERIFY_MMA_ACTIVE, "on", False) is False
        item = types.SimpleNamespace(keys=mx.zeros((1, 1, 64, 16)), offset=10, size=lambda: 64)
        blk(mx.zeros((1, 1, 16)), None, item); blk(mx.zeros((1, 1, 16)), None, item)
        assert len(pack_calls) == 1
        item.offset = 11
        blk(mx.zeros((1, 1, 16)), None, item)
        assert len(pack_calls) == 2
        mixin = _Mixin()
        mixin._dspark_confidence = (mx.zeros((1,)),)
        mixin.mtp = [types.SimpleNamespace(markov_head=object())]
        assert mixin.dspark_sample_block(mx.zeros((2, 8)), 0, 0.0, 1.0, 3)[0] == "gpu_sample"
        assert mixin.dspark_settle_block(mx.zeros((2, 8)), mx.zeros((2,)), mx.zeros((2,)), 0.0, 1.0)[0] == "gpu_settle"
        mixin._config = types.SimpleNamespace(compress_ratios=[False])
        class _Item:
            def __getitem__(self, idx): return (None, mx.zeros((1,)))[idx]
            def size(self): return 64
        mixin._start_first_layer(_Item(), 1, mx.zeros((2,), dtype=mx.int32))
        assert hasattr(mixin, "_first_layer")
        received_rfs: List[float] = []
        class _Slots:
            def __init__(self, capacity=165): self.capacity, self.slot_of, self.misses = capacity, {}, 0
        class _Plan:
            def __init__(self, capacity=165, count=384): self.capacity, self.count, self.floor, self.path, self.layers, self._fds = capacity, count, 0, Path("."), {0: object(), 1: object()}, {}
            def bind(self, expert, prefix, capacity=None): return expert, _Slots(capacity or self.capacity)
        orig_helpers, orig_routing = acc._load_plugin_helpers, acc.is_routing_enabled
        try:
            acc._load_plugin_helpers = lambda: (lambda *a, **kw: None, lambda p, arch, nl, ne, rf, fl: (received_rfs.append(rf) or [100] * nl))
            acc.is_routing_enabled = lambda profile=None: True
            acc._install_v41_moe_offload(types.SimpleNamespace(ExpertOffloadPlan=_Plan, _ExpertSlots=_Slots))
            plan = _Plan(165, 384); plan._lr_0810_resolved = False
            plan.bind(object(), "language_model.layers.0.ffn.experts")
            assert received_rfs and math.isclose(received_rfs[-1], 165.0 / 384.0, rel_tol=1e-6)
        finally:
            acc._load_plugin_helpers, acc.is_routing_enabled = orig_helpers, orig_routing
        return {"passed": True, "patch_state": dict(v41._V41_PATCH_STATE), "pack_calls": len(pack_calls), "draft_nb_calls": len(draft_nb_calls), "dynamic_rf": received_rfs[-1] if received_rfs else None}
    finally:
        v41._V41_PATCH_STATE.clear(); v41._V41_PATCH_STATE.update(saved_state)
        for k, v in saved_env.items(): (os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v))
        for k, m in saved_mods.items(): (sys.modules.pop(k, None) if m is None else sys.modules.__setitem__(k, m))


def verify_benchmark_jsons(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    results_dir = root / "benchmarks" / "results"
    checked: Dict[str, Any] = {}
    for fname, (exp_cold, exp_warm, exp_peak) in CORE_BENCHMARK_EXPECTATIONS.items():
        path = results_dir / fname
        if not path.is_file(): raise AssertionError(f"Missing benchmark JSON: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        assert summary.get("all_sane") is True, f"{fname}: all_sane is not True"
        cold_vals = [float(r["server_tok_s"]) for r in (data.get("cold_rows") or []) if r.get("measured") and r.get("server_tok_s") is not None]
        warm_vals = [float(r["server_tok_s"]) for r in (data.get("warm_rows") or []) if r.get("measured") and r.get("server_tok_s") is not None]
        assert cold_vals and warm_vals, f"{fname}: missing measured rows"
        re_cold, re_warm = sum(cold_vals) / len(cold_vals), sum(warm_vals) / len(warm_vals)
        cold, warm = float(summary["cold_measured_mean_tok_s"]), float(summary["warm_measured_mean_tok_s"])
        peak = max(cold_vals + warm_vals)
        assert abs(re_cold - cold) <= 1e-2 and abs(re_warm - warm) <= 1e-2
        assert abs(cold - exp_cold) <= 1e-2 and abs(warm - exp_warm) <= 1e-2 and abs(peak - exp_peak) <= 1e-2
        checked[fname] = {"cold": cold, "warm": warm, "peak": peak, "all_sane": True}
    return {"passed": True, "count": len(checked), "artifacts": checked}


def verify_pr_pack_hygiene(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    targets = [root / "docs" / "UPSTREAM_PR_PACK.md", root / "scripts" / "verify_upstream_lossless.py", root / "tests" / "test_upstream_lossless.py"]
    hits: List[str] = []
    for p in targets:
        if not p.is_file(): raise AssertionError(f"Missing required file: {p}")
        hits.extend(_repo_file_hygiene(p))
    if hits: raise AssertionError(f"Forbidden path hits: {hits}")
    pack_text = targets[0].read_text(encoding="utf-8")
    referenced = sorted(set(re.findall(r"speed_ceiling_0810rc1_[A-Za-z0-9_]+\.json", pack_text)))
    missing = [n for n in referenced if not (root / "benchmarks" / "results" / n).is_file()]
    if missing: raise AssertionError(f"Referenced benchmark JSONs missing: {missing}")
    return {"passed": True, "files_checked": [p.name for p in targets], "referenced_jsons": len(referenced), "missing_jsons": missing}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify upstream lossless PR pack.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--omlx-root", default=os.environ.get("OMLX_0810_APP_RESOURCES", ""), help="Optional oMLX Resources root.")
    args = parser.parse_args(argv)
    omlx_root = Path(args.omlx_root) if args.omlx_root else None
    report = {"kda_512": verify_kda_512_parity(omlx_root=omlx_root), "v41_patches": verify_v41_non_nax_patches(), "benchmark_jsons": verify_benchmark_jsons(_REPO_ROOT), "hygiene": verify_pr_pack_hygiene(_REPO_ROOT)}
    report["all_passed"] = all(report[k].get("passed") is True for k in ("kda_512", "v41_patches", "benchmark_jsons", "hygiene"))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for k in ("kda_512", "v41_patches", "benchmark_jsons", "hygiene"):
            print(f"[PASS] {k}: {report[k]}")
        print(f"ALL_PASSED={report['all_passed']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
