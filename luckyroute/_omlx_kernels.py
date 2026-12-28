"""Runtime adapter hooking HotRoute (Head 1 + Head 2) into oMLX DeepSeek-V4.1 decode_moe.

Design goals:
- Zero modification to the 475 GB base model weights.
- Zero overhead when disabled (OMLX_HOTROUTE_MODE=off).
- Dynamic LFU slot-table awareness: reads live `slots_obj._slot_table_mx` on GPU
  so Head 1 automatically tracks whichever experts are currently resident in RAM.
- SOTA extensions incorporated from late-2026 literature:
    * Sensitivity-allocated per-layer deltas (delta_L^*)
    * Dynamic expert functional redundancy modulation (max_{r in R_L} <u_c, u_r>)
    * CECAR-inspired LFU/reuse-aware soft scaling (protects recently warmed experts)
    * MoE-Spec-inspired 2-stage Batch-Union Speculative Budgeting for nb>1 MTP verify:
        - Tail draft tokens pay mildly higher cold-miss thresholds than anchor token 0.
        - Once ANY token in the verify batch commits to fetching cold expert `e`,
          `e` becomes FREE (0 extra SSD I/O) for every other token in the same batch!
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dynamic_router import (
    EntropyGateConfig,
    route_entropy_gated_batch_union_numpy,
    route_softmax_entropy_gated_batch_union_numpy,
)
from .online_luckyroute import (
    CoActivationCliqueConfig,
    OnlineCoActivationTracker,
    OnlineLuckyRouteConfig,
    OnlineSelfCalibratingLuckyRoute,
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
    hamilton_round_capacities,
    project_box_simplex_kl,
)

_DLR_PAIR_W1_RE = re.compile(r"^dlr_L(\d+)_to_L(\d+)_w1$")

# Opt-in LuckyRoute vNext environment flags (all default "0" for 100% backwards compatibility)
ENV_ENTROPY_GATE = "OMLX_HOTROUTE_ENTROPY_GATE"
ENV_ZERO_SHOT_ONLINE = "OMLX_HOTROUTE_ZERO_SHOT_ONLINE"
ENV_CLIQUE_PREFETCH = "OMLX_HOTROUTE_CLIQUE_PREFETCH"
ENV_ELASTIC_K = "OMLX_HOTROUTE_ELASTIC_K"

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})
_OFF_PROFILES = frozenset({"", "off", "none", "0", "exact"})

PREFILL_BATCH_THRESHOLD = 16

_MLX_CACHE: Dict[str, Any] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in _TRUTHY_ENV:
        return True
    if val in _FALSY_ENV:
        return False
    return default


def _is_mx_array(obj: Any) -> bool:
    return obj is not None and type(obj).__module__.startswith("mlx")


def _get_mx() -> Any:
    mod = _MLX_CACHE.get("mx")
    if mod is None:
        import mlx.core as mx

        _MLX_CACHE["mx"] = mx
        mod = mx
    return mod


def _get_nn() -> Any:
    mod = _MLX_CACHE.get("nn")
    if mod is None:
        import mlx.nn as nn

        _MLX_CACHE["nn"] = nn
        mod = nn
    return mod


def _get_metal_kernels() -> Tuple[Any, Any, Any, Any]:
    fns = _MLX_CACHE.get("metal_kernels")
    if fns is None:
        from importlib import import_module

        _pkg = __package__ or (__spec__.parent if __spec__ is not None else "luckyroute")
        _dyn = import_module(f"{_pkg}.dynamic_router")
        _mk = import_module(f"{_pkg}.metal_kernels")
        route_entropy_gated_batch_union_metal = _dyn.route_entropy_gated_batch_union_metal
        route_softmax_entropy_gated_batch_union_metal = _dyn.route_softmax_entropy_gated_batch_union_metal
        route_batch_union_metal = _mk.route_batch_union_metal
        route_elastic_batch_union_metal = _mk.route_elastic_batch_union_metal
        route_softmax_batch_union_metal = _mk.route_softmax_batch_union_metal

        fns = (
            route_batch_union_metal,
            route_softmax_batch_union_metal,
            route_entropy_gated_batch_union_metal,
            route_softmax_entropy_gated_batch_union_metal,
            route_elastic_batch_union_metal,
        )
        _MLX_CACHE["metal_kernels"] = fns
    return fns



class OmlxKernelsMixin:
    """MLX/NumPy routing kernel helpers extracted from HotRouteRuntime."""
    def _get_ones_pos_1(self) -> Any:
        if self._ones_pos_1 is None:
            mx = _get_mx()
            self._ones_pos_1 = mx.ones((1,), dtype=mx.float32)
            mx.eval(self._ones_pos_1)
        return self._ones_pos_1

    def _get_gate_params_mx(self, is_softmax: bool) -> Any:
        key = (threading.get_ident(), bool(is_softmax))
        arr = self._gate_params_mx_cache.get(key)
        if arr is None:
            mx = _get_mx()
            gcfg = self._softmax_gate_cfg if is_softmax else self._score_gate_cfg
            arr = mx.array(gcfg.as_array(), dtype=mx.float32)
            mx.eval(arr)
            self._gate_params_mx_cache[key] = arr
        return arr

    def _rank0_scale(self, lid: int) -> float:
        if self.cfg.rank0_scales and lid < len(self.cfg.rank0_scales):
            return float(self.cfg.rank0_scales[lid])
        if self.cfg.rank_scales and len(self.cfg.rank_scales) >= 1:
            return float(self.cfg.rank_scales[0])
        return 1.0

    def _rank_scale_np(self, lid: int, topk: int) -> np.ndarray:
        if self.cfg.rank0_scales and lid < len(self.cfg.rank0_scales):
            return np.array([float(self.cfg.rank0_scales[lid])] + [1.0] * (topk - 1), dtype=np.float32)
        if self.cfg.rank_scales and len(self.cfg.rank_scales) == topk:
            return np.array(self.cfg.rank_scales, dtype=np.float32)
        if self.cfg.rank_scales and len(self.cfg.rank_scales) >= 1:
            return np.array([float(self.cfg.rank_scales[0])] + [1.0] * (topk - 1), dtype=np.float32)
        return np.ones((topk,), dtype=np.float32)

    def _pos_scale_np(self, lid: int, nb: int) -> np.ndarray:
        if nb <= 1:
            return np.ones((1,), dtype=np.float32)
        if not self.cfg.layer_aware_spec_slope:
            return (self.cfg.spec_anchor_scale + self.cfg.spec_pos_slope * np.arange(nb, dtype=np.float32)).astype(
                np.float32
            )
        if lid < self._shallow_cutoff:
            return np.ones((nb,), dtype=np.float32)
        raw = self.cfg.spec_anchor_scale + 0.08 * np.arange(nb, dtype=np.float32)
        return np.minimum(np.float32(1.35), raw).astype(np.float32)

    @staticmethod
    def _select_topk_with_rank0(
        logits_2d: Any,
        pen_2d: Any,
        topk: int,
        r0_scale: float,
    ) -> Any:
        """Select top-k expert indices in logit space with optional rank-0 penalty scaling."""
        mx = _get_mx()
        ne = int(logits_2d.shape[-1])
        if topk >= ne:
            nb = int(logits_2d.shape[0])
            return mx.broadcast_to(mx.arange(ne, dtype=mx.uint32)[None, :], (nb, ne))
        if r0_scale >= 0.9999 or topk <= 1:
            eff = logits_2d - (r0_scale * pen_2d if topk == 1 else pen_2d)
            return mx.argpartition(eff, kth=-topk, axis=-1)[:, -topk:]
        sel0 = logits_2d - r0_scale * pen_2d
        r0 = mx.argmax(sel0, axis=-1, keepdims=True)
        sel_rest = logits_2d - pen_2d
        mask_r0 = mx.arange(ne, dtype=mx.int32)[None, :] == r0.astype(mx.int32)
        sel_rest = mx.where(mask_r0, mx.array(-mx.inf, dtype=mx.float32), sel_rest)
        rest = mx.argpartition(sel_rest, kth=-(topk - 1), axis=-1)[:, -(topk - 1) :]
        return mx.concatenate([r0, rest], axis=-1)

    @staticmethod
    def _select_topk_with_rank0_np(
        logits_2d: np.ndarray,
        pen_2d: np.ndarray,
        topk: int,
        r0_scale: float,
    ) -> np.ndarray:
        """Pure-CPU NumPy rank-0-protected top-k selection matching `_select_topk_with_rank0`."""
        nb, ne = logits_2d.shape
        if topk >= ne:
            return np.broadcast_to(np.arange(ne, dtype=np.uint32)[None, :], (nb, ne)).copy()
        if r0_scale >= 0.9999 or topk <= 1:
            eff = logits_2d - (r0_scale * pen_2d if topk == 1 else pen_2d)
            return np.argpartition(eff, kth=-topk, axis=-1)[:, -topk:].astype(np.uint32)
        sel0 = logits_2d - np.float32(r0_scale) * pen_2d
        r0 = np.argmax(sel0, axis=-1, keepdims=True)
        sel_rest = (logits_2d - pen_2d).copy()
        sel_rest[np.arange(nb)[:, None], r0] = np.float32(-np.inf)
        rest = np.argpartition(sel_rest, kth=-(topk - 1), axis=-1)[:, -(topk - 1) :]
        return np.concatenate([r0, rest], axis=-1).astype(np.uint32)

    def _shift_scale(self, lid: int) -> float:
        """Return online shift-aware penalty multiplier (strictly 1.0 on shallow layers)."""
        if not self.cfg.adaptive_shift_boost or lid < self._shallow_cutoff:
            return 1.0
        ewma = self._miss_ewma.get(lid, 0.0)
        if ewma <= 0.025:
            return 1.0
        return min(1.30, 1.0 + 6.0 * (ewma - 0.025))

    def _pos_scale_vec(self, lid: int, nb: int) -> Any:
        """Return [nb] fp32 per-draft-position penalty multipliers (MLX array)."""
        mx = _get_mx()
        tid = threading.get_ident()
        if not self.cfg.layer_aware_spec_slope:
            key = (tid, -1, nb)
            ps = self._pos_scale_cache.get(key)
            if ps is None:
                ps = self.cfg.spec_anchor_scale + self.cfg.spec_pos_slope * mx.arange(nb, dtype=mx.float32)
                self._pos_scale_cache[key] = ps
            return ps
        bucket = 0 if lid < self._shallow_cutoff else 1
        key = (tid, bucket, nb)
        ps = self._pos_scale_cache.get(key)
        if ps is None:
            if bucket == 0:
                ps = mx.ones((nb,), dtype=mx.float32)
            else:
                raw = self.cfg.spec_anchor_scale + 0.08 * mx.arange(nb, dtype=mx.float32)
                ps = mx.minimum(mx.array(1.35, dtype=mx.float32), raw)
            self._pos_scale_cache[key] = ps
        return ps

    def _rank_scale_vec(self, lid: int, topk: int) -> Any:
        mx = _get_mx()
        rs_key = (threading.get_ident(), lid if self.cfg.rank0_scales else -1, topk)
        rs = self._rank_scale_cache.get(rs_key)
        if rs is None:
            if self.cfg.rank0_scales and lid < len(self.cfg.rank0_scales):
                vals = [float(self.cfg.rank0_scales[lid])] + [1.0] * (topk - 1)
                rs = mx.array(vals, dtype=mx.float32)
            elif self.cfg.rank_scales and len(self.cfg.rank_scales) == topk:
                rs = mx.array(self.cfg.rank_scales, dtype=mx.float32)
            elif self.cfg.rank_scales and len(self.cfg.rank_scales) >= 1:
                vals = [float(self.cfg.rank_scales[0])] + [1.0] * (topk - 1)
                rs = mx.array(vals, dtype=mx.float32)
            else:
                rs = mx.ones((topk,), dtype=mx.float32)
            self._rank_scale_cache[rs_key] = rs
        return rs

    @staticmethod
    def _mlx_entropy_gate(
        values_2d: Any,
        weight_src_2d: Any,
        gcfg: EntropyGateConfig,
    ) -> Any:
        """Pure-MLX vectorized entropy + concentration gate fallback (zero host sync)."""
        mx = _get_mx()
        ne = int(values_2d.shape[-1])
        max_z = mx.max(values_2d, axis=-1, keepdims=True)
        scaled = (values_2d - max_z) * float(gcfg.inv_temp)
        active = scaled > -80.0
        a_safe = mx.where(active, scaled, -80.0)
        w = mx.where(active, mx.exp(a_safe), 0.0)
        z_sum = mx.sum(w, axis=-1, keepdims=True) + 1e-20
        s_sum = mx.sum(w * a_safe, axis=-1, keepdims=True)
        inv_log_ne = (1.0 / math.log(float(ne))) if ne > 1 else 0.0
        h_norm = mx.clip((mx.log(z_sum) - (s_sum / z_sum)) * inv_log_ne, 0.0, 1.0)
        if gcfg.eta == 0.0:
            g_ent = mx.ones_like(h_norm)
        else:
            g_ent = float(gcfg.g_min) + float(1.0 - gcfg.g_min) * mx.power(mx.maximum(h_norm, 1e-12), float(gcfg.eta))
        if gcfg.beta == 0.0:
            return mx.broadcast_to(g_ent, values_2d.shape)
        probs = w / z_sum
        sc_ref = mx.sum(probs * weight_src_2d, axis=-1, keepdims=True)
        ratio = mx.clip(sc_ref / mx.maximum(weight_src_2d, 1e-6), float(gcfg.c_min), float(gcfg.c_max))
        g_conc = mx.power(ratio, float(gcfg.beta))
        return g_ent * g_conc

    def _route_softmax_numpy(
        self,
        lid: int,
        logits: np.ndarray,
        cache_obj: Any,
        topk: int,
        norm_topk_prob: bool = True,
        cache_ver: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pure-CPU NumPy path for `route_softmax` (zero MLX/GPU touches)."""
        orig_prefix = logits.shape[:-1]
        ne = int(logits.shape[-1])
        logits_2d = np.asarray(logits, dtype=np.float32).reshape(-1, ne)
        nb = int(logits_2d.shape[0])

        self._observe_cache_counters_cpu(lid, cache_obj, nb, topk)

        bypass_thr = int(getattr(self.cfg, "prefill_bypass_threshold", 16))
        if bypass_thr > 0 and nb > bypass_thr:
            shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
            ex = np.exp(np.maximum(shifted, np.float32(-80.0))).astype(np.float32)
            probs_2d = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
            inds = np.argsort(-logits_2d, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
            w_raw = np.take_along_axis(probs_2d, inds.astype(np.int64), axis=-1)
            if norm_topk_prob:
                w = w_raw / (np.sum(w_raw, axis=-1, keepdims=True) + np.float32(1e-20))
            else:
                w = w_raw.astype(np.float32)
            return inds.reshape(*orig_prefix, topk).astype(np.uint32), w.reshape(*orig_prefix, topk).astype(np.float32)

        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        st_ref = self._get_slot_table(cache_obj)
        if (
            self.cfg.mode in ("off", "prefetch")
            or delta <= 0.0
            or st_ref is None
            or self._is_cache_filling(cache_obj, lid)
        ):
            shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
            ex = np.exp(np.maximum(shifted, np.float32(-80.0))).astype(np.float32)
            probs_2d = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
            inds = np.argsort(-logits_2d, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
            w_raw = np.take_along_axis(probs_2d, inds.astype(np.int64), axis=-1)
            if norm_topk_prob:
                w = np.empty_like(w_raw, dtype=np.float32)
                eps = np.float32(1e-20)
                for b in range(nb):
                    wsum = np.float32(0.0)
                    for j in range(topk):
                        wsum = np.float32(wsum + w_raw[b, j])
                    inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
                    for j in range(topk):
                        w[b, j] = np.float32(w_raw[b, j] * inv)
            else:
                w = w_raw.astype(np.float32)
            return inds.reshape(*orig_prefix, topk).astype(np.uint32), w.reshape(*orig_prefix, topk).astype(np.float32)

        pen = self.cold_penalty_vec(lid, cache_obj, cache_ver=cache_ver, apply_shift=True)
        if pen is None:
            shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
            ex = np.exp(np.maximum(shifted, np.float32(-80.0))).astype(np.float32)
            probs_2d = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
            inds = np.argsort(-logits_2d, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
            w_raw = np.take_along_axis(probs_2d, inds.astype(np.int64), axis=-1)
            if norm_topk_prob:
                w = np.empty_like(w_raw, dtype=np.float32)
                eps = np.float32(1e-20)
                for b in range(nb):
                    wsum = np.float32(0.0)
                    for j in range(topk):
                        wsum = np.float32(wsum + w_raw[b, j])
                    inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
                    for j in range(topk):
                        w[b, j] = np.float32(w_raw[b, j] * inv)
            else:
                w = w_raw.astype(np.float32)
            return inds.reshape(*orig_prefix, topk).astype(np.uint32), w.reshape(*orig_prefix, topk).astype(np.float32)

        pen_np = np.asarray(pen, dtype=np.float32)
        st_np = np.asarray(st_ref)
        ps_np = self._pos_scale_np(lid, nb)
        rs_np = self._rank_scale_np(lid, topk)

        if self.entropy_gate_enabled:
            inds, w = route_softmax_entropy_gated_batch_union_numpy(
                logits=logits_2d,
                cold_pen=pen_np,
                slot_table=st_np,
                topk=topk,
                pos_scale=ps_np,
                rank_scale=rs_np,
                gate_cfg=self._softmax_gate_cfg,
                batch_union=bool(self.cfg.batch_union),
                norm_topk_prob=bool(norm_topk_prob),
            )
            return inds.reshape(*orig_prefix, topk).astype(np.uint32), w.reshape(*orig_prefix, topk).astype(np.float32)

        shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
        ex = np.exp(np.maximum(shifted, np.float32(-80.0))).astype(np.float32)
        probs_2d = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        in_ram = st_np if st_np.dtype == np.bool_ else (st_np >= 0)
        r0_scale = self._rank0_scale(lid)
        pen1_2d = ps_np[:, None] * pen_np[None, :]
        inds = self._select_topk_with_rank0_np(logits_2d, pen1_2d, topk, r0_scale)
        if self.cfg.batch_union and nb > 1:
            if getattr(self.cfg, "causal_batch_union", False):
                inds2 = np.empty_like(inds)
                seen = np.zeros((ne,), dtype=bool)
                for b in range(nb):
                    seen[inds[b]] = True
                    pen2_b = np.where(in_ram | seen, np.float32(0.0), pen_np)
                    inds2[b] = self._select_topk_with_rank0_np(logits_2d[b : b + 1], ps_np[b : b + 1, None] * pen2_b[None, :], topk, r0_scale)[0]
                inds = inds2
            else:
                picked = np.zeros((ne,), dtype=bool)
                picked[inds.reshape(-1)] = True
                pen2 = np.where(in_ram | picked, np.float32(0.0), pen_np)
                inds = self._select_topk_with_rank0_np(logits_2d, ps_np[:, None] * pen2[None, :], topk, r0_scale)
        w = np.take_along_axis(probs_2d, inds.astype(np.int64), axis=-1)
        if norm_topk_prob:
            w = w / (np.sum(w, axis=-1, keepdims=True) + np.float32(1e-20))
        return inds.reshape(*orig_prefix, topk).astype(np.uint32), w.reshape(*orig_prefix, topk).astype(np.float32)

    def route_softmax(
        self,
        lid: int,
        logits: Any,
        cache_obj: Any,
        topk: int,
        norm_topk_prob: bool = True,
        cache_ver: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        """Softmax logit-space residency-aware routing (e.g. `qwen4_moe`).

        Uses the fused single-threadgroup Metal kernel (`route_softmax_batch_union_metal`
        or `route_softmax_entropy_gated_batch_union_metal`, <10 us/layer) on Apple Silicon
        GPU when `nb <= 16` and an int32 slot table is present; falls back cleanly to pure
        MLX on CPU/`nb > 16` or pure NumPy when passed `np.ndarray`. Output routing weights
        always use exact unperturbed softmax probabilities.
        """
        if not _is_mx_array(logits):
            return self._route_softmax_numpy(
                lid=lid,
                logits=np.asarray(logits, dtype=np.float32),
                cache_obj=cache_obj,
                topk=topk,
                norm_topk_prob=norm_topk_prob,
                cache_ver=cache_ver,
            )

        mx = _get_mx()
        orig_prefix = logits.shape[:-1]
        ne = int(logits.shape[-1])
        logits_2d = logits.astype(mx.float32).reshape(-1, ne)
        nb = int(logits_2d.shape[0])

        self._observe_cache_counters_cpu(lid, cache_obj, nb, topk)

        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        st_mx = self._get_slot_table(cache_obj)
        if (
            self.cfg.mode in ("off", "prefetch")
            or delta <= 0.0
            or st_mx is None
            or self._is_cache_filling(cache_obj, lid)
        ):
            probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
            w = mx.take_along_axis(probs_2d, inds, axis=-1)
            if norm_topk_prob:
                w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
            return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

        bypass_thr = int(getattr(self.cfg, "prefill_bypass_threshold", 16))
        if bypass_thr > 0 and nb > bypass_thr:
            probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
            w = mx.take_along_axis(probs_2d, inds, axis=-1)
            if norm_topk_prob:
                w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
            return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

        pen = self.cold_penalty_vec(lid, cache_obj, cache_ver=cache_ver, apply_shift=True)
        bypass_gpu = bypass_thr > 0 and nb > bypass_thr
        if (
            not bypass_gpu
            and pen is not None
            and nb <= 16
            and mx.default_device() == mx.gpu
            and st_mx.dtype == mx.int32
        ):
            _, route_sm_bu, _, route_sm_ent, _ = _get_metal_kernels()
            ps = self._pos_scale_vec(lid, nb) if nb > 1 else self._get_ones_pos_1()
            rs = self._rank_scale_vec(lid, topk)
            if self.entropy_gate_enabled:
                gp = self._get_gate_params_mx(is_softmax=True)
                inds_2d, w_2d = route_sm_ent(
                    logits_2d.reshape(-1),
                    pen,
                    st_mx,
                    ps,
                    rs,
                    gp,
                    nb=nb,
                    ne=ne,
                    topk=topk,
                    batch_union=bool(self.cfg.batch_union),
                    norm_topk_prob=bool(norm_topk_prob),
                )
            else:
                inds_2d, w_2d = route_sm_bu(
                    logits_2d.reshape(-1),
                    pen,
                    st_mx,
                    ps,
                    rs,
                    nb=nb,
                    ne=ne,
                    topk=topk,
                    batch_union=bool(self.cfg.batch_union),
                    norm_topk_prob=bool(norm_topk_prob),
                    causal_batch_union=bool(getattr(self.cfg, "causal_batch_union", False)),
                )
            return inds_2d.reshape(*orig_prefix, topk), w_2d.reshape(*orig_prefix, topk)

        probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
        if pen is None:
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
        else:
            in_ram = st_mx if st_mx.dtype == mx.bool_ else (st_mx >= 0)
            pos_scale = self._pos_scale_vec(lid, nb) if nb > 1 else self._get_ones_pos_1()
            r0_scale = self._rank0_scale(lid)
            if self.entropy_gate_enabled:
                gate = self._mlx_entropy_gate(logits_2d, probs_2d, self._softmax_gate_cfg)
                pen1_2d = pos_scale[:, None] * pen[None, :] * gate
            else:
                gate = None
                pen1_2d = pos_scale[:, None] * pen[None, :]
            inds = self._select_topk_with_rank0(logits_2d, pen1_2d, topk, r0_scale)
            if self.cfg.batch_union and nb > 1:
                if getattr(self.cfg, "causal_batch_union", False):
                    rows2 = []
                    seen_np = np.zeros((ne,), dtype=bool)
                    inds_np = np.asarray(inds)
                    for b in range(nb):
                        seen_np[inds_np[b]] = True
                        free_b = in_ram | mx.array(seen_np)
                        pen2_b = mx.where(free_b, 0.0, pen)
                        pen2_row = pos_scale[b : b + 1, None] * pen2_b[None, :] * (gate[b : b + 1] if gate is not None else 1.0)
                        rows2.append(self._select_topk_with_rank0(logits_2d[b : b + 1], pen2_row, topk, r0_scale))
                    inds = mx.concatenate(rows2, axis=0)
                else:
                    flat1 = inds.reshape(-1)
                    picked = mx.zeros((ne,), dtype=mx.bool_).at[flat1].add(True)
                    free_mask = in_ram | picked
                    pen2 = mx.where(free_mask, 0.0, pen)
                    pen2_2d = pos_scale[:, None] * pen2[None, :] * (gate if gate is not None else 1.0)
                    inds = self._select_topk_with_rank0(logits_2d, pen2_2d, topk, r0_scale)

        w = mx.take_along_axis(probs_2d, inds, axis=-1)
        if norm_topk_prob:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

    def _route_speculative_batch_union_numpy(
        self,
        lid: int,
        scores: np.ndarray,
        base_bias: np.ndarray,
        in_ram: Optional[np.ndarray],
        topk: int,
        route_scale: float,
        cache_ver: int = -1,
        slot_table: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pure-CPU NumPy path for `route_speculative_batch_union` (zero MLX/GPU touches)."""
        bias_np = np.asarray(base_bias, dtype=np.float32)
        ne = int(bias_np.shape[0])
        scores_2d = np.asarray(scores, dtype=np.float32).reshape(-1, ne)
        nb = int(scores_2d.shape[0])
        cache_arg = slot_table if slot_table is not None else in_ram
        self._observe_cache_counters_cpu(lid, cache_arg, nb, topk)
        pen = self.cold_penalty_vec(lid, cache_arg, cache_ver=cache_ver, apply_shift=True)

        if pen is None:
            eff = (scores_2d + bias_np[None, :]).astype(np.float32)
            idx = np.argsort(-eff, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
            w_raw = np.take_along_axis(scores_2d, idx.astype(np.int64), axis=-1)
            w = np.empty_like(w_raw, dtype=np.float32)
            rscale = np.float32(route_scale)
            eps = np.float32(1e-20)
            for b in range(nb):
                wsum = np.float32(0.0)
                for j in range(topk):
                    wsum = np.float32(wsum + w_raw[b, j])
                inv = np.float32(rscale / np.float32(wsum + eps))
                for j in range(topk):
                    w[b, j] = np.float32(w_raw[b, j] * inv)
            return idx, w

        st_ref = self._get_slot_table(cache_arg)
        st_np = np.asarray(st_ref) if st_ref is not None else np.asarray(in_ram)
        pen_np = np.asarray(pen, dtype=np.float32)
        ps_np = self._pos_scale_np(lid, nb)
        rs_np = self._rank_scale_np(lid, topk)

        if self.entropy_gate_enabled:
            return route_entropy_gated_batch_union_numpy(
                scores=scores_2d,
                bias=bias_np,
                cold_pen=pen_np,
                slot_table=st_np,
                topk=topk,
                pos_scale=ps_np,
                rank_scale=rs_np,
                route_scale=route_scale,
                gate_cfg=self._score_gate_cfg,
                batch_union=True,
            )

        ram_mask = st_np if st_np.dtype == np.bool_ else (st_np >= 0)
        eff1 = scores_2d + bias_np[None, :] - ps_np[:, None] * pen_np[None, :]
        idx1 = np.argsort(-eff1, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
        picked = np.zeros((ne,), dtype=bool)
        picked[idx1.reshape(-1)] = True
        pen2 = np.where(ram_mask | picked, np.float32(0.0), pen_np)
        eff2 = scores_2d + bias_np[None, :] - ps_np[:, None] * pen2[None, :]
        idx = np.argsort(-eff2, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
        w = np.take_along_axis(scores_2d, idx.astype(np.int64), axis=-1)
        w = (w / (np.sum(w, axis=-1, keepdims=True) + np.float32(1e-20)) * np.float32(route_scale)).astype(np.float32)
        return idx, w

    def route_speculative_batch_union(
        self,
        lid: int,
        scores: Any,
        base_bias: Any,
        in_ram: Optional[Any],
        topk: int,
        route_scale: float,
        cache_ver: int = -1,
        slot_table: Optional[Any] = None,
    ) -> Tuple[Any, Any]:
        """2-Stage MoE-Spec Batch-Union + Rank-Protected Routing for nb > 1 verify.

        Uses the fused single-threadgroup Metal kernel (`route_batch_union_metal` or
        `route_entropy_gated_batch_union_metal`, <10 us/layer) on GPU when `nb <= 16`
        and `slot_table` is provided; falls back cleanly to pure MLX or pure NumPy.
        """
        if not _is_mx_array(scores):
            return self._route_speculative_batch_union_numpy(
                lid=lid,
                scores=np.asarray(scores, dtype=np.float32),
                base_bias=np.asarray(base_bias, dtype=np.float32),
                in_ram=None if in_ram is None else np.asarray(in_ram),
                topk=topk,
                route_scale=route_scale,
                cache_ver=cache_ver,
                slot_table=slot_table,
            )

        mx = _get_mx()
        ne = int(base_bias.shape[0])
        scores_2d = scores.reshape(-1, ne)
        nb = int(scores_2d.shape[0])
        bypass_thr = int(getattr(self.cfg, "prefill_bypass_threshold", 16))
        if bypass_thr > 0 and nb > bypass_thr:
            eff = scores_2d + base_bias[None, :]
            idx = mx.argpartition(-eff, topk, axis=-1)[:, :topk]
            w = mx.take_along_axis(scores_2d, idx, axis=-1)
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
            return idx.astype(mx.uint32), w.astype(mx.float32)
        cache_arg = slot_table if slot_table is not None else in_ram
        self._observe_cache_counters_cpu(lid, cache_arg, nb, topk)
        pen = self.cold_penalty_vec(lid, cache_arg, cache_ver=cache_ver, apply_shift=True)

        # Fast fused Metal kernel path on Apple Silicon GPU (<10 us, zero global scratch)
        if (
            pen is not None
            and nb <= 16
            and mx.default_device() == mx.gpu
            and slot_table is not None
        ):
            route_bu, _, route_ent_bu, _, route_elastic_bu = _get_metal_kernels()
            st_gpu = self._get_slot_table(slot_table)
            ps = self._pos_scale_vec(lid, nb)
            rs = self._rank_scale_vec(lid, topk)
            rsc_key = (threading.get_ident(), route_scale)
            rsc = self._rscale_cache.get(rsc_key)
            if rsc is None:
                rsc = mx.array([route_scale], dtype=mx.float32)
                self._rscale_cache[rsc_key] = rsc
            if self.elastic_k_enabled:
                from .elastic_topk import compute_layer_k_min

                tid = threading.get_ident()
                k_min_val = compute_layer_k_min(
                    lid,
                    self.n_layers,
                    topk,
                    self.cfg.elastic_shallow_protected_layers,
                    self.cfg.elastic_k_min_deep,
                )
                kmin_key = (tid, lid, nb)
                kmin_arr = self._elastic_kmin_cache.get(kmin_key)
                if kmin_arr is None:
                    kmin_arr = mx.full((nb,), k_min_val, dtype=mx.int32)
                    self._elastic_kmin_cache[kmin_key] = kmin_arr
                ep_key = (tid, lid, self.n_layers)
                ep = self._elastic_ep_cache.get(ep_key)
                if ep is None:
                    # Exponential sensitivity decay proxy (shallow=1.0 -> deep=1/238)
                    sens_l = math.exp(-math.log(238.0) * (float(lid) / max(1.0, float(self.n_layers - 1))))
                    ep = mx.array(
                        [
                            float(self.cfg.elastic_lam_ssd),
                            float(self.cfg.elastic_lam_ram),
                            1.0,
                            float(self.cfg.elastic_max_drop_weight),
                            float(sens_l),
                            1.65,
                            1.0,
                        ],
                        dtype=mx.float32,
                    )
                    self._elastic_ep_cache[ep_key] = ep
                idx_e, w_e, _ = route_elastic_bu(
                    scores.reshape(-1),
                    base_bias,
                    pen,
                    st_gpu,
                    ps,
                    rs,
                    rsc,
                    kmin_arr,
                    ep,
                    nb=nb,
                    ne=ne,
                    topk=topk,
                    batch_union=nb > 1,
                )
                return idx_e, w_e
            if self.entropy_gate_enabled:
                gp = self._get_gate_params_mx(is_softmax=False)
                return route_ent_bu(
                    scores.reshape(-1),
                    base_bias,
                    pen,
                    st_gpu,
                    ps,
                    rs,
                    rsc,
                    gp,
                    nb=nb,
                    ne=ne,
                    topk=topk,
                    batch_union=nb > 1,
                )
            return route_bu(
                scores.reshape(-1),
                base_bias,
                pen,
                st_gpu,
                ps,
                rs,
                rsc,
                nb=nb,
                ne=ne,
                topk=topk,
                causal_batch_union=bool(getattr(self.cfg, "causal_batch_union", False)),
            )

        # Reference pure-MLX fallback (CPU unit tests or nb > 16)
        if pen is None:
            eff = scores_2d + base_bias[None, :]
            idx = mx.argpartition(-eff, topk, axis=-1)[:, :topk]
        else:
            st_resolved = self._get_slot_table(slot_table) if slot_table is not None else None
            ram_mask = in_ram if in_ram is not None else (st_resolved >= 0)
            pos_scale = self._pos_scale_vec(lid, nb)
            if self.entropy_gate_enabled:
                gate = self._mlx_entropy_gate(scores_2d + base_bias[None, :], scores_2d, self._score_gate_cfg)
                pen1_2d = pos_scale[:, None] * pen[None, :] * gate
            else:
                gate = None
                pen1_2d = pos_scale[:, None] * pen[None, :]
            eff1 = scores_2d + base_bias[None, :] - pen1_2d
            idx1 = mx.argpartition(-eff1, topk, axis=-1)[:, :topk]
            flat1 = idx1.reshape(-1)
            picked = mx.zeros((ne,), dtype=mx.bool_).at[flat1].add(True)
            free_mask = ram_mask | picked
            pen2 = mx.where(free_mask, 0.0, pen)
            pen2_2d = pos_scale[:, None] * pen2[None, :] * (gate if gate is not None else 1.0)
            eff2 = scores_2d + base_bias[None, :] - pen2_2d
            idx = mx.argpartition(-eff2, topk, axis=-1)[:, :topk]

        w = mx.take_along_axis(scores_2d, idx, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return idx.astype(mx.uint32), w.astype(mx.float32)
