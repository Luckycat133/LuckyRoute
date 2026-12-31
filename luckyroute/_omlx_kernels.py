"""Routing adapters for oMLX, shared by score+bias and softmax models."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Optional, Tuple

import numpy as np

from ._dynamic_gates import (
    EntropyGateConfig,
    _batch_topk_numpy,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from ._omlx_config import _get_metal_kernels, _get_mx, _is_mx_array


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

    def _rank_scale_np(self, lid: int, topk: int) -> np.ndarray:
        if self.cfg.rank0_scales and lid < len(self.cfg.rank0_scales):
            return np.array([float(self.cfg.rank0_scales[lid])] + [1.0] * (topk - 1), dtype=np.float32)
        if self.cfg.rank_scales and len(self.cfg.rank_scales) == topk:
            return np.array(self.cfg.rank_scales, dtype=np.float32)
        if self.cfg.rank_scales and len(self.cfg.rank_scales) >= 1:
            return np.array([float(self.cfg.rank_scales[0])] + [1.0] * (topk - 1), dtype=np.float32)
        return np.ones((topk,), dtype=np.float32)

    def _pos_scale_np(self, lid: int, nb: int) -> np.ndarray:
        if nb <= 1 and not (self.cfg.batch_union and self.cfg.causal_batch_union):
            return np.ones((1,), dtype=np.float32)
        if not self.cfg.layer_aware_spec_slope:
            return (self.cfg.spec_anchor_scale + self.cfg.spec_pos_slope * np.arange(nb, dtype=np.float32)).astype(
                np.float32
            )
        if lid < self._shallow_cutoff:
            return np.ones((nb,), dtype=np.float32)
        raw = self.cfg.spec_anchor_scale + 0.08 * np.arange(nb, dtype=np.float32)
        return np.minimum(np.float32(1.35), raw).astype(np.float32)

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
        if nb <= 1 and not (self.cfg.batch_union and self.cfg.causal_batch_union):
            return self._get_ones_pos_1()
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
            rs = mx.array(self._rank_scale_np(lid, topk), dtype=mx.float32)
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

    def _routing_penalty(
        self, lid: int, cache: Any, nb: int, ne: int, topk: int, cache_ver: Optional[int]
    ) -> Tuple[Any, Any]:
        """Apply the prefill guard before telemetry, slot reads, or penalty work."""
        if not 1 <= topk <= ne:
            raise ValueError(f"expected 1 <= topk <= {ne}, got {topk}")
        threshold = self.cfg.prefill_bypass_threshold
        if nb == 0 or (threshold > 0 and nb > threshold):
            return None, None
        self._observe_cache_counters_cpu(lid, cache, nb, topk)
        penalty = self.cold_penalty_vec(lid, cache, cache_ver=cache_ver, apply_shift=True)
        if penalty is None:
            return None, None
        slots = self._get_slot_table(cache)
        if slots.shape != (ne,):
            raise ValueError(f"expected {ne} slot entries, got {slots.shape}")
        return penalty, slots

    def _elastic_constants(self, lid: int, topk: int) -> Tuple[int, float]:
        from .elastic_topk import compute_layer_k_min

        k_min = compute_layer_k_min(
            lid, self.n_layers, topk, self.cfg.elastic_shallow_protected_layers,
            self.cfg.elastic_k_min_deep,
        )
        sens = math.exp(-math.log(238.0) * (lid / max(1, self.n_layers - 1)))
        return max(1, k_min), sens

    def _elastic_prune(self, xp: Any, lid: int, idx: Any, weights: Any, slots: Any) -> Tuple[Any, Any]:
        """Mirror the fused score kernel's post-selection pruning on CPU and MLX."""
        topk = idx.shape[-1]
        k_min, sensitivity = self._elastic_constants(lid, topk)
        if k_min >= topk:
            return idx, weights
        resident = slots if slots.dtype == xp.bool_ else slots >= 0
        norm = weights / (xp.sum(weights, axis=-1, keepdims=True) + 1e-20)
        keep_cost = self.cfg.elastic_lam_ram + xp.where(resident[idx], 0.0, self.cfg.elastic_lam_ssd)
        drop_cost = sensitivity * xp.power(xp.maximum(norm, 1e-9), 1.65)
        drop = (xp.arange(topk) >= k_min) & (norm <= self.cfg.elastic_max_drop_weight) & (drop_cost < keep_cost)
        return xp.where(drop, idx[:, :1], idx), xp.where(drop, 0.0, weights)

    def _route_numpy(
        self,
        lid: int,
        values: np.ndarray,
        cache_obj: Any,
        topk: int,
        cache_ver: Optional[int],
        bias: Optional[np.ndarray] = None,
        route_scale: float = 1.0,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reference path. A score router selects with bias but mixes unbiased scores."""
        softmax = bias is None
        ne = values.shape[-1] if softmax else bias.shape[0]
        rows = np.asarray(values, dtype=np.float32).reshape(-1, ne)
        nb = rows.shape[0]
        penalty, slots = self._routing_penalty(lid, cache_obj, nb, ne, topk, cache_ver)
        if softmax:
            base = rows
            shifted = rows - np.max(rows, axis=-1, keepdims=True)
            ex = np.exp(np.maximum(shifted, np.float32(-80.0)))
            weight_src = ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))
        else:
            base = rows + bias[None, :]
            weight_src = rows

        elastic = self.elastic_k_enabled and not softmax and penalty is not None
        if penalty is None:
            idx = np.argsort(-base, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
        else:
            slots = np.asarray(slots)
            resident = slots if slots.dtype == np.bool_ else slots >= 0
            rank = self._rank_scale_np(lid, topk)
            pen = self._pos_scale_np(lid, nb)[:, None] * np.asarray(penalty)[None, :]
            if elastic:
                rank[0] = 0.0
            elif self.entropy_gate_enabled:
                if softmax:
                    gate, _, weight_src, _ = compute_softmax_entropy_gate(rows, cfg=self._softmax_gate_cfg)
                else:
                    gate, _, _ = compute_entropy_concentration_gate(rows, bias, cfg=self._score_gate_cfg)
                pen = pen * gate
            idx = _batch_topk_numpy(
                base, pen, resident, rank, topk, self.cfg.batch_union, self.cfg.causal_batch_union
            )
        weights = np.take_along_axis(weight_src, idx, axis=-1)
        if elastic:
            idx, weights = self._elastic_prune(np, lid, idx, weights, slots)
        if normalize:
            # Match the rank-ordered float32 sum used by the exact reference.
            total = np.add.accumulate(weights, axis=-1, dtype=np.float32)[:, -1:]
            weights = weights * (np.float32(route_scale) / (total + np.float32(1e-20)))
        shape = (*values.shape[:-1], topk) if softmax else (nb, topk)
        return idx.reshape(shape), weights.reshape(shape).astype(np.float32, copy=False)

    def _batch_topk_mlx(
        self, lid: int, base: Any, weight_src: Any, penalty: Any, slots: Any, topk: int, softmax: bool
    ) -> Any:
        """All prefix operations stay on device, including boolean-mask and wide batches."""
        mx = _get_mx()
        nb, ne = base.shape
        pos = self._pos_scale_vec(lid, nb)
        rank = self._rank_scale_vec(lid, topk)
        pen = pos[:, None] * penalty[None, :]
        elastic = self.elastic_k_enabled and not softmax
        if self.entropy_gate_enabled and not elastic:
            cfg = self._softmax_gate_cfg if softmax else self._score_gate_cfg
            pen = pen * self._mlx_entropy_gate(base, weight_src, cfg)
        taken = mx.zeros((nb, ne), dtype=mx.bool_)
        choices = []
        for j in range(topk):
            scale = 0.0 if elastic and j == 0 else rank[j]
            values = mx.where(taken, -mx.inf, base - scale * pen)
            choice = mx.argmax(values, axis=-1, keepdims=True)
            choices.append(choice)
            taken = mx.put_along_axis(taken, choice, mx.array(True), axis=-1)
        if not self.cfg.batch_union or (nb == 1 and not self.cfg.causal_batch_union):
            return mx.concatenate(choices, axis=-1)
        resident = slots if slots.dtype == mx.bool_ else slots >= 0
        picked = mx.cummax(taken, axis=0) if self.cfg.causal_batch_union else mx.any(taken, axis=0)
        return mx.argsort(mx.where(resident | picked, -base, mx.inf), axis=-1)[:, :topk]

    def _separate_prefixes(self, values: Any) -> bool:
        """Each [..., positions, experts] sequence owns its own Stage-1 prefix."""
        if not (self.cfg.causal_batch_union and self.cfg.batch_union):
            return False
        shape = values.shape
        if len(shape) < 3 or math.prod(shape[:-2]) <= 1 or self.cfg.mode in ("off", "prefetch"):
            return False
        threshold = self.cfg.prefill_bypass_threshold
        # A long sequence bypasses routing entirely. Short sequences use their
        # own verify width even when the aggregate batch exceeds the threshold.
        return threshold <= 0 or shape[-2] <= threshold

    @staticmethod
    def _route_sequences(
        values: Any, route: Callable[[Any], Tuple[Any, Any]], output_shape: Tuple[int, ...],
    ) -> Tuple[Any, Any]:
        xp = _get_mx() if _is_mx_array(values) else np
        streams = values.reshape(math.prod(values.shape[:-2]), *values.shape[-2:])
        ids, weights = zip(*(route(streams[i]) for i in range(streams.shape[0])))
        return (xp.concatenate(ids, axis=0).reshape(output_shape),
                xp.concatenate(weights, axis=0).reshape(output_shape))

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
        if not hasattr(logits, "shape"):
            logits = np.asarray(logits)
        if self._separate_prefixes(logits):
            return self._route_sequences(
                logits,
                lambda seq: self.route_softmax(lid, seq, cache_obj, topk, norm_topk_prob, cache_ver),
                (*logits.shape[:-1], topk),
            )
        if not _is_mx_array(logits):
            return self._route_numpy(
                lid, np.asarray(logits), cache_obj, topk, cache_ver, normalize=norm_topk_prob
            )

        mx = _get_mx()
        orig_prefix = logits.shape[:-1]
        ne = int(logits.shape[-1])
        logits_2d = logits.astype(mx.float32).reshape(-1, ne)
        nb = int(logits_2d.shape[0])
        pen, st_mx = self._routing_penalty(lid, cache_obj, nb, ne, topk, cache_ver)
        if pen is not None and not _is_mx_array(st_mx):
            st_mx, pen = mx.array(st_mx), mx.array(pen)
        if pen is not None and nb <= 16 and mx.default_device() == mx.gpu and st_mx.dtype == mx.int32:
            _, route_sm_bu, _, route_sm_ent, _ = _get_metal_kernels()
            ps = self._pos_scale_vec(lid, nb)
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
                    causal_batch_union=self.cfg.causal_batch_union,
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
                    causal_batch_union=self.cfg.causal_batch_union,
                )
            return inds_2d.reshape(*orig_prefix, topk), w_2d.reshape(*orig_prefix, topk)

        probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
        if pen is None:
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
        else:
            inds = self._batch_topk_mlx(lid, logits_2d, probs_2d, pen, st_mx, topk, softmax=True)

        w = mx.take_along_axis(probs_2d, inds, axis=-1)
        if norm_topk_prob:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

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
        if not hasattr(scores, "shape"):
            scores = np.asarray(scores)
        if self._separate_prefixes(scores):
            return self._route_sequences(
                scores,
                lambda seq: self.route_speculative_batch_union(
                    lid, seq, base_bias, in_ram, topk, route_scale, cache_ver, slot_table,
                ),
                (-1, topk),
            )
        cache_arg = slot_table if slot_table is not None else in_ram
        if not _is_mx_array(scores):
            return self._route_numpy(
                lid, np.asarray(scores), cache_arg, topk, cache_ver,
                bias=np.asarray(base_bias, dtype=np.float32), route_scale=route_scale,
            )

        mx = _get_mx()
        ne = int(base_bias.shape[0])
        scores_2d = scores.astype(mx.float32).reshape(-1, ne)
        base_bias = base_bias.astype(mx.float32) if _is_mx_array(base_bias) else mx.array(base_bias, dtype=mx.float32)
        nb = int(scores_2d.shape[0])
        pen, st_gpu = self._routing_penalty(lid, cache_arg, nb, ne, topk, cache_ver)
        if pen is not None and not _is_mx_array(st_gpu):
            st_gpu, pen = mx.array(st_gpu), mx.array(pen)
        if pen is not None and nb <= 16 and mx.default_device() == mx.gpu and st_gpu.dtype == mx.int32:
            route_bu, _, route_ent_bu, _, route_elastic_bu = _get_metal_kernels()
            ps = self._pos_scale_vec(lid, nb)
            rs = self._rank_scale_vec(lid, topk)
            rsc_key = (threading.get_ident(), route_scale)
            rsc = self._rscale_cache.get(rsc_key)
            if rsc is None:
                rsc = mx.array([route_scale], dtype=mx.float32)
                self._rscale_cache[rsc_key] = rsc
            if self.elastic_k_enabled:
                tid = threading.get_ident()
                kmin_key = (tid, lid, nb, topk)
                kmin_arr = self._elastic_kmin_cache.get(kmin_key)
                ep_key = (tid, lid, self.n_layers)
                ep = self._elastic_ep_cache.get(ep_key)
                if kmin_arr is None or ep is None:
                    k_min_val, sens_l = self._elastic_constants(lid, topk)
                if kmin_arr is None:
                    kmin_arr = mx.full((nb,), k_min_val, dtype=mx.int32)
                    self._elastic_kmin_cache[kmin_key] = kmin_arr
                if ep is None:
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
                    scores_2d.reshape(-1),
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
                    batch_union=self.cfg.batch_union,
                    causal_batch_union=self.cfg.causal_batch_union,
                )
                return idx_e, w_e
            if self.entropy_gate_enabled:
                gp = self._get_gate_params_mx(is_softmax=False)
                return route_ent_bu(
                    scores_2d.reshape(-1),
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
                    batch_union=self.cfg.batch_union,
                    causal_batch_union=self.cfg.causal_batch_union,
                )
            return route_bu(
                scores_2d.reshape(-1),
                base_bias,
                pen,
                st_gpu,
                ps,
                rs,
                rsc,
                nb=nb,
                ne=ne,
                topk=topk,
                batch_union=self.cfg.batch_union,
                causal_batch_union=self.cfg.causal_batch_union,
            )

        base = scores_2d + base_bias[None, :]
        if pen is None:
            idx = mx.argpartition(-base, kth=min(topk, ne - 1), axis=-1)[:, :topk]
        else:
            idx = self._batch_topk_mlx(lid, base, scores_2d, pen, st_gpu, topk, softmax=False)
        w = mx.take_along_axis(scores_2d, idx, axis=-1)
        if pen is not None and self.elastic_k_enabled:
            idx, w = self._elastic_prune(mx, lid, idx, w, st_gpu)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return idx.astype(mx.uint32), w.astype(mx.float32)
