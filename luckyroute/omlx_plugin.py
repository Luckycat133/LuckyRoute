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
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


from .metal_kernels import route_batch_union_metal, route_softmax_batch_union_metal

_DLR_PAIR_W1_RE = re.compile(r"^dlr_L(\d+)_to_L(\d+)_w1$")


@dataclass
class HotRouteConfig:
    mode: str = "off"  # off | prefetch | uniform | calibrated
    deltas: Optional[List[float]] = None  # len == n_layers
    redundancy_alpha: float = 0.0  # 0.0 = pure delta_L; >0 modulates by expert similarity to live R_L
    use_head2: bool = True
    head2_weights_path: Optional[Path] = None
    head2_manifest_path: Optional[Path] = None
    # MoE-Spec-inspired speculative verify-batch co-design
    batch_union: bool = False  # 2-stage batch-union free-ride routing when nb > 1
    spec_anchor_scale: float = 0.85  # lighter penalty on guaranteed anchor token b=0
    spec_pos_slope: float = 0.15  # incremental penalty slope per speculative draft position b>=1
    # Rank-aware protection (e.g. [0.6, 1.0, 1.0, 1.0, 1.0, 1.0] protects dominant rank-0 expert)
    rank_scales: Optional[List[float]] = None
    # Optional per-layer rank-0 scale (e.g. protect rank-0 strongly on L00-L15, relax on L24-L39)
    rank0_scales: Optional[List[float]] = None
    # Optional Head 2 source-layer cap (None = all layers; e.g. 20 focuses DLR on shallow/boundary layers)
    head2_max_src_layer: Optional[int] = None
    # Optional sensitivity-co-designed per-layer slot capacities @ 0.50 (sum=7680, Head 0) [legacy alias]
    caps_050: Optional[List[int]] = None
    # Model-agnostic Head 0 per-layer capacities & model metadata
    caps: Optional[List[int]] = None
    caps_resident_fraction: Optional[float] = None
    model_type: str = "deepseek_v41"
    model_name: str = ""
    n_experts: int = 0
    topk: int = 0
    score_func: str = "sqrtsoftplus"
    penalty_space: str = "score"
    # Opt-in layer-aware speculative position scaling (flat 1.0 on shallow layers, gentle capped slope on deep)
    layer_aware_spec_slope: bool = False
    # Opt-in online shift-aware deep-layer penalty boost (strictly deep layers only; never perturbs shallow)
    adaptive_shift_boost: bool = False


class HotRouteRuntime:
    """Holds compact (<20 MB) Head 1 + Head 2 GPU tensors for live oMLX inference."""

    def __init__(
        self,
        cfg: HotRouteConfig,
        n_layers: int = 40,
        shared_head2: Optional[Tuple[Dict[int, Tuple[mx.array, mx.array]], Dict[int, Tuple[mx.array, mx.array]], Optional[mx.array]]] = None,
    ):
        self.cfg = cfg
        self.n_layers = n_layers
        self._shallow_cutoff = int(round(0.4 * self.n_layers))
        self.model_type = cfg.model_type
        self.model_name = cfg.model_name
        self.n_experts = int(cfg.n_experts)
        self.topk = int(cfg.topk)
        self.score_func = cfg.score_func
        self.penalty_space = cfg.penalty_space
        self.caps: Optional[List[int]] = cfg.caps if cfg.caps is not None else cfg.caps_050
        self.caps_resident_fraction: Optional[float] = cfg.caps_resident_fraction
        self.deltas: List[float] = list(cfg.deltas) if cfg.deltas else [0.0] * n_layers
        self.redundancy_alpha = float(cfg.redundancy_alpha)
        self.head2_m1: Dict[int, Tuple[mx.array, mx.array]] = {}
        self.head2_m2: Dict[int, Tuple[mx.array, mx.array]] = {}
        self.head2_dlr_m1: Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array]] = {}
        self.head2_dlr_m2: Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array]] = {}
        self.expert_embs: Optional[mx.array] = None  # [L, E, 32] float32
        self.expert_sims: Optional[mx.array] = None  # [L, E, E] float16 precomputed u @ u.T
        self._red_cache: Dict[int, Tuple[int, int, int, mx.array, Any]] = {}
        self._eff_bias_cache: Dict[
            int, Tuple[Tuple[int, int, float, int, Tuple[int, ...], int], mx.array, mx.array, mx.array]
        ] = {}
        self._pos_scale_cache: Dict[Tuple[int, int, int], mx.array] = {}
        self._rank_scale_cache: Dict[Tuple[int, int, int], mx.array] = {}
        self._rscale_cache: Dict[Tuple[int, float], mx.array] = {}
        self._ones_pos_1 = mx.ones((1,), dtype=mx.float32)
        mx.eval(self._ones_pos_1)
        self._miss_ewma: Dict[int, float] = {i: 0.0 for i in range(n_layers)}

        if shared_head2 is not None:
            self.head2_m1, self.head2_m2, self.expert_embs = shared_head2[:3]
            if len(shared_head2) >= 5:
                self.head2_dlr_m1, self.head2_dlr_m2 = shared_head2[3], shared_head2[4]
        elif cfg.head2_weights_path is not None and Path(cfg.head2_weights_path).exists():
            raw = mx.load(str(cfg.head2_weights_path))
            if "expert_embeddings" in raw:
                self.expert_embs = raw["expert_embeddings"].astype(mx.float32)
            for k, v in raw.items():
                if k.startswith("head2.m1.L") and k.endswith(".a"):
                    lid = int(k.split(".")[2][1:])
                    b_key = k[:-2] + ".b"
                    if b_key in raw:
                        self.head2_m1[lid] = (v.astype(mx.bfloat16), raw[b_key].astype(mx.bfloat16))
                elif k.startswith("head2.m2.L") and k.endswith(".a"):
                    lid = int(k.split(".")[2][1:])
                    b_key = k[:-2] + ".b"
                    if b_key in raw:
                        self.head2_m2[lid] = (v.astype(mx.bfloat16), raw[b_key].astype(mx.bfloat16))
                elif k.startswith("head2_dlr.m1.L") and k.endswith(".w1"):
                    lid = int(k.split(".")[2][1:])
                    pref = k[:-3]
                    self.head2_dlr_m1[lid] = (
                        v.astype(mx.bfloat16),
                        raw[pref + ".b1"].astype(mx.bfloat16),
                        raw[pref + ".w2"].astype(mx.bfloat16),
                        raw[pref + ".b2"].astype(mx.bfloat16),
                    )
                elif k.startswith("head2_dlr.m2.L") and k.endswith(".w1"):
                    lid = int(k.split(".")[2][1:])
                    pref = k[:-3]
                    self.head2_dlr_m2[lid] = (
                        v.astype(mx.bfloat16),
                        raw[pref + ".b1"].astype(mx.bfloat16),
                        raw[pref + ".w2"].astype(mx.bfloat16),
                        raw[pref + ".b2"].astype(mx.bfloat16),
                    )
                else:
                    m_pair = _DLR_PAIR_W1_RE.fullmatch(k)
                    if m_pair is not None:
                        src_l, dst_l = int(m_pair.group(1)), int(m_pair.group(2))
                        pref = k[:-3]
                        w1 = v.astype(mx.bfloat16)
                        w2 = raw[pref + "_w2"].astype(mx.bfloat16)
                        b1 = (
                            raw[pref + "_b1"].astype(mx.bfloat16)
                            if (pref + "_b1") in raw
                            else mx.zeros((w1.shape[0],), dtype=mx.bfloat16)
                        )
                        b2 = (
                            raw[pref + "_b2"].astype(mx.bfloat16)
                            if (pref + "_b2") in raw
                            else mx.zeros((w2.shape[0],), dtype=mx.bfloat16)
                        )
                        horizon = dst_l - src_l
                        if horizon == 1:
                            self.head2_dlr_m1[src_l] = (w1, b1, w2, b2)
                        elif horizon == 2:
                            self.head2_dlr_m2[src_l] = (w1, b1, w2, b2)
            for d in (self.head2_m1, self.head2_m2, self.head2_dlr_m1, self.head2_dlr_m2):
                if d:
                    mx.eval(*[t for tup in d.values() for t in tup])
            if self.expert_embs is not None:
                mx.eval(self.expert_embs)
        if self.expert_embs is not None and self.redundancy_alpha > 0.0:
            # Precompute [L, E, E] fp16 cosine similarity once (11.8 MB) -> 0 matmuls at runtime!
            self.expert_sims = (self.expert_embs @ mx.transpose(self.expert_embs, (0, 2, 1))).astype(mx.float16)
            mx.eval(self.expert_sims)

    @staticmethod
    def _get_slot_table(slots_obj: Any) -> Optional[mx.array]:
        """Extract live [E] slot table from DeepSeek-V4.1 `_slot_table_mx`, universal `cache.map`, or mx.array."""
        if slots_obj is None:
            return None
        if isinstance(slots_obj, mx.array):
            return slots_obj
        st_mx = getattr(slots_obj, "_slot_table_mx", None)
        if st_mx is None:
            st_mx = getattr(slots_obj, "map", None)
        return st_mx

    def _rank0_scale(self, lid: int) -> float:
        if self.cfg.rank0_scales and lid < len(self.cfg.rank0_scales):
            return float(self.cfg.rank0_scales[lid])
        if self.cfg.rank_scales and len(self.cfg.rank_scales) >= 1:
            return float(self.cfg.rank_scales[0])
        return 1.0

    @staticmethod
    def _select_topk_with_rank0(
        logits_2d: mx.array,
        pen_2d: mx.array,
        topk: int,
        r0_scale: float,
    ) -> mx.array:
        """Select top-k expert indices in logit space with optional rank-0 penalty scaling."""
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

    def cold_penalty_vec(
        self,
        lid: int,
        cache_obj: Any,
        cache_ver: Optional[int] = None,
        apply_shift: bool = True,
    ) -> Optional[mx.array]:
        """Return [E] fp32 cold-expert penalty vector (0 for resident experts), or None if disabled.

        Accepts either a live cache/slots object exposing `_slot_table_mx` or `map` (with optional
        `misses` counter), or a direct `mx.array` boolean mask / int32 slot table.
        """
        if self.cfg.mode in ("off", "prefetch"):
            return None
        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        if delta <= 0.0:
            return None

        if isinstance(cache_obj, mx.array):
            st_ref = cache_obj
            ver = int(cache_ver) if cache_ver is not None else -1
        else:
            st_ref = self._get_slot_table(cache_obj)
            if st_ref is None:
                return None
            if cache_ver is None:
                raw_ver = getattr(cache_obj, "misses", None)
                ver = int(raw_ver) if raw_ver is not None else -1
            else:
                ver = int(cache_ver)

        # Fast-path cache hit BEFORE launching any GPU `st_ref >= 0` or redundancy ops!
        tid = threading.get_ident()
        base_pen = None
        if ver >= 0:
            cached = self._red_cache.get(lid)
            if cached is not None and cached[0] == tid and cached[1] == ver and cached[2] == id(st_ref):
                base_pen = cached[3]

        if base_pen is None:
            in_ram = st_ref if st_ref.dtype == mx.bool_ else (st_ref >= 0)
            if (
                self.redundancy_alpha > 0.0
                and self.expert_embs is not None
                and lid < int(self.expert_embs.shape[0])
            ):
                if self.expert_sims is not None:
                    sims = self.expert_sims[lid].astype(mx.float32)
                else:
                    u = self.expert_embs[lid]
                    sims = u @ u.T
                sims_ram = mx.where(in_ram[None, :], sims, -1.0)
                red = mx.clip(mx.max(sims_ram, axis=-1), 0.0, 1.0)
                scale = (1.0 - self.redundancy_alpha) + self.redundancy_alpha * red
                base_pen = mx.where(in_ram, 0.0, delta * scale)
            else:
                base_pen = mx.where(in_ram, 0.0, delta)
            if ver >= 0:
                self._red_cache[lid] = (tid, ver, id(st_ref), base_pen, st_ref)

        if apply_shift:
            shift_scale = self._shift_scale(lid)
            if shift_scale != 1.0:
                return base_pen * shift_scale
        return base_pen

    def record_layer_miss(self, lid: int, n_miss: int, n_routes: int) -> None:
        """Update per-layer EWMA miss rate (alpha=0.15) for online topic-shift detection."""
        if n_routes <= 0:
            return
        rate = max(0.0, min(1.0, float(n_miss) / float(n_routes)))
        prev = self._miss_ewma.get(lid, 0.0)
        self._miss_ewma[lid] = 0.85 * prev + 0.15 * rate

    def _shift_scale(self, lid: int) -> float:
        """Return online shift-aware penalty multiplier (strictly 1.0 on shallow layers)."""
        if not self.cfg.adaptive_shift_boost or lid < self._shallow_cutoff:
            return 1.0
        ewma = self._miss_ewma.get(lid, 0.0)
        if ewma <= 0.025:
            return 1.0
        return min(1.30, 1.0 + 6.0 * (ewma - 0.025))

    def _pos_scale_vec(self, lid: int, nb: int) -> mx.array:
        """Return [nb] fp32 per-draft-position penalty multipliers."""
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

    def effective_bias(self, lid: int, base_bias: mx.array, slots_obj: Any) -> mx.array:
        """Compute 1D [E] residency-calibrated routing bias on GPU using live slot table / cache.map."""
        if self.cfg.mode in ("off", "prefetch"):
            return base_bias
        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        if delta <= 0.0:
            return base_bias
        st_mx = self._get_slot_table(slots_obj)
        if st_mx is None:
            return base_bias
        raw_ver = getattr(slots_obj, "misses", None)
        cache_ver = int(raw_ver) if raw_ver is not None else None
        shift_scale = self._shift_scale(lid)
        cache_key = None
        if cache_ver is not None and cache_ver >= 0:
            cache_key = (threading.get_ident(), cache_ver, round(shift_scale, 3), id(base_bias), base_bias.shape, id(st_mx))
            cached = self._eff_bias_cache.get(lid)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
        pen = self.cold_penalty_vec(
            lid,
            st_mx,
            cache_ver=cache_ver if cache_ver is not None else -1,
            apply_shift=False,
        )
        if pen is None:
            return base_bias
        if shift_scale != 1.0:
            pen = pen * shift_scale
        eff = base_bias - pen
        if cache_key is not None:
            self._eff_bias_cache[lid] = (cache_key, eff, base_bias, st_mx)
        return eff

    def _rank_scale_vec(self, lid: int, topk: int) -> mx.array:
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

    def route_softmax(
        self,
        lid: int,
        logits: mx.array,
        cache_obj: Any,
        topk: int,
        norm_topk_prob: bool = True,
        cache_ver: Optional[int] = None,
    ) -> Tuple[mx.array, mx.array]:
        """Softmax logit-space residency-aware routing (e.g. `qwen4_moe`).

        Uses the fused single-threadgroup Metal kernel (`route_softmax_batch_union_metal`,
        <8 us/layer) on Apple Silicon GPU when `nb <= 16` and an int32 slot table is present;
        falls back to pure MLX on CPU or `nb > 16`. Output routing weights always use exact
        unperturbed softmax probabilities.
        """
        orig_prefix = logits.shape[:-1]
        ne = int(logits.shape[-1])
        logits_2d = logits.astype(mx.float32).reshape(-1, ne)
        nb = int(logits_2d.shape[0])

        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        st_mx = self._get_slot_table(cache_obj)
        if self.cfg.mode in ("off", "prefetch") or delta <= 0.0 or st_mx is None:
            probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
            w = mx.take_along_axis(probs_2d, inds, axis=-1)
            if norm_topk_prob:
                w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
            return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

        pen = self.cold_penalty_vec(lid, cache_obj, cache_ver=cache_ver, apply_shift=True)
        if (
            pen is not None
            and nb <= 16
            and mx.default_device() == mx.gpu
            and st_mx.dtype == mx.int32
        ):
            ps = self._pos_scale_vec(lid, nb) if nb > 1 else self._ones_pos_1
            rs = self._rank_scale_vec(lid, topk)
            inds_2d, w_2d = route_softmax_batch_union_metal(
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
            )
            return inds_2d.reshape(*orig_prefix, topk), w_2d.reshape(*orig_prefix, topk)

        probs_2d = mx.softmax(logits_2d, axis=-1, precise=True)
        if pen is None:
            inds = mx.argpartition(logits_2d, kth=-topk, axis=-1)[:, -topk:]
        else:
            in_ram = st_mx if st_mx.dtype == mx.bool_ else (st_mx >= 0)
            pos_scale = self._pos_scale_vec(lid, nb) if nb > 1 else self._ones_pos_1
            r0_scale = self._rank0_scale(lid)
            pen1_2d = pos_scale[:, None] * pen[None, :]
            inds = self._select_topk_with_rank0(logits_2d, pen1_2d, topk, r0_scale)
            if self.cfg.batch_union and nb > 1:
                flat1 = inds.reshape(-1)
                picked = mx.zeros((ne,), dtype=mx.bool_).at[flat1].add(True)
                free_mask = in_ram | picked
                pen2 = mx.where(free_mask, 0.0, pen)
                pen2_2d = pos_scale[:, None] * pen2[None, :]
                inds = self._select_topk_with_rank0(logits_2d, pen2_2d, topk, r0_scale)

        w = mx.take_along_axis(probs_2d, inds, axis=-1)
        if norm_topk_prob:
            w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20)
        return inds.reshape(*orig_prefix, topk).astype(mx.uint32), w.reshape(*orig_prefix, topk).astype(mx.float32)

    def route_speculative_batch_union(
        self,
        lid: int,
        scores: mx.array,
        base_bias: mx.array,
        in_ram: Optional[mx.array],
        topk: int,
        route_scale: float,
        cache_ver: int = -1,
        slot_table: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """2-Stage MoE-Spec Batch-Union + Rank-Protected Routing for nb > 1 verify.

        Uses the fused single-threadgroup Metal kernel (<10 us/layer) on GPU when
        nb <= 16 and slot_table is provided; falls back to pure MLX on CPU or nb > 16.
        """
        ne = int(base_bias.shape[0])
        scores_2d = scores.reshape(-1, ne)
        nb = int(scores_2d.shape[0])
        cache_arg = slot_table if slot_table is not None else in_ram
        pen = self.cold_penalty_vec(lid, cache_arg, cache_ver=cache_ver, apply_shift=True)

        # Fast fused Metal kernel path on Apple Silicon GPU (<10 us, zero global scratch)
        if (
            pen is not None
            and nb <= 16
            and mx.default_device() == mx.gpu
            and slot_table is not None
        ):
            ps = self._pos_scale_vec(lid, nb)
            rs = self._rank_scale_vec(lid, topk)
            rsc_key = (threading.get_ident(), route_scale)
            rsc = self._rscale_cache.get(rsc_key)
            if rsc is None:
                rsc = mx.array([route_scale], dtype=mx.float32)
                self._rscale_cache[rsc_key] = rsc
            return route_batch_union_metal(
                scores.reshape(-1),
                base_bias,
                pen,
                slot_table,
                ps,
                rs,
                rsc,
                nb=nb,
                ne=ne,
                topk=topk,
            )

        # Reference pure-MLX fallback (CPU unit tests or nb > 16)
        if pen is None:
            eff = scores_2d + base_bias[None, :]
            idx = mx.argpartition(-eff, topk, axis=-1)[:, :topk]
        else:
            ram_mask = in_ram if in_ram is not None else (slot_table >= 0)
            pos_scale = self._pos_scale_vec(lid, nb)
            eff1 = scores_2d + base_bias[None, :] - pos_scale[:, None] * pen[None, :]
            idx1 = mx.argpartition(-eff1, topk, axis=-1)[:, :topk]
            flat1 = idx1.reshape(-1)
            picked = mx.zeros((ne,), dtype=mx.bool_).at[flat1].add(True)
            free_mask = ram_mask | picked
            pen2 = mx.where(free_mask, 0.0, pen)
            eff2 = scores_2d + base_bias[None, :] - pos_scale[:, None] * pen2[None, :]
            idx = mx.argpartition(-eff2, topk, axis=-1)[:, :topk]

        w = mx.take_along_axis(scores_2d, idx, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return idx.astype(mx.uint32), w.astype(mx.float32)

    def predict_next_x(self, lid: int, x: mx.array, horizon: int = 1) -> mx.array:
        """Apply v1 hidden-space residual lookahead if present, else zero-shot x."""
        if not self.cfg.use_head2 or self.cfg.mode == "off":
            return x
        table = self.head2_m1 if horizon == 1 else self.head2_m2
        pair = table.get(lid)
        if pair is None:
            return x
        wa, wb = pair
        h = nn.silu(x @ wa.T)
        return x + (h @ wb.T)

    def adjust_next_scores(self, lid: int, x: mx.array, zs_scores: mx.array, horizon: int = 1) -> mx.array:
        """Apply v2 DirectLogitResidual delta directly onto zero-shot lookahead scores (<0.04 ms)."""
        if not self.cfg.use_head2 or self.cfg.mode == "off":
            return zs_scores
        if self.cfg.head2_max_src_layer is not None and lid > self.cfg.head2_max_src_layer:
            return zs_scores
        table = self.head2_dlr_m1 if horizon == 1 else self.head2_dlr_m2
        quad = table.get(lid)
        if quad is None:
            return zs_scores
        w1, b1, w2, b2 = quad
        h = nn.silu(x.astype(w1.dtype) @ w1.T + b1)
        delta = (h @ w2.T + b2).astype(mx.float32)
        return zs_scores + delta.reshape(zs_scores.shape)


def load_profile_runtime(
    profile_path: Path,
    profile_name: str,
    head2_weights_path: Optional[Path] = None,
) -> HotRouteRuntime:
    profile_path = Path(profile_path)
    data = json.loads(profile_path.read_text())
    prof = data["profiles"][profile_name]

    resolved_h2 = head2_weights_path
    if resolved_h2 is None and data.get("head2_weights"):
        raw_h2 = Path(str(data["head2_weights"]))
        resolved_h2 = raw_h2 if raw_h2.is_absolute() else (profile_path.parent / raw_h2)

    caps_generic = prof.get("caps")
    caps_legacy = prof.get("caps_050")
    caps = caps_generic if caps_generic is not None else caps_legacy
    caps_rf = prof.get(
        "caps_resident_fraction",
        data.get("resident_fraction", 0.50 if caps_legacy is not None else None),
    )

    n_layers = int(
        data.get("n_layers")
        or (len(prof["deltas"]) if prof.get("deltas") else (len(caps) if caps else 40))
    )
    model_type = str(data.get("model_type") or "deepseek_v41")
    model_name = str(data.get("model_name") or data.get("model") or "")
    n_experts = int(data.get("n_experts", 384 if model_type == "deepseek_v41" else 0))
    topk = int(data.get("topk", 6 if model_type == "deepseek_v41" else 0))
    score_func = str(data.get("score_func", "sqrtsoftplus"))
    penalty_space = str(data.get("penalty_space", "score"))

    deltas = prof.get("deltas")
    mode = prof.get("mode")
    if mode is None:
        mode = "off" if (not deltas or all(float(d) <= 0.0 for d in deltas)) else "calibrated"
    use_head2 = bool(prof.get("head2_enabled", prof.get("use_head2", True)))

    cfg = HotRouteConfig(
        mode=str(mode),
        deltas=deltas,
        redundancy_alpha=float(prof.get("redundancy_alpha", 0.0)),
        use_head2=use_head2,
        head2_weights_path=resolved_h2,
        batch_union=bool(prof.get("batch_union", False)),
        spec_anchor_scale=float(prof.get("spec_anchor_scale", 0.85)),
        spec_pos_slope=float(prof.get("spec_pos_slope", 0.15)),
        rank_scales=prof.get("rank_scales"),
        rank0_scales=prof.get("rank0_scales"),
        head2_max_src_layer=prof.get("head2_max_src_layer"),
        caps_050=caps_legacy if caps_legacy is not None else caps_generic,
        caps=caps,
        caps_resident_fraction=float(caps_rf) if caps_rf is not None else None,
        model_type=model_type,
        model_name=model_name,
        n_experts=n_experts,
        topk=topk,
        score_func=score_func,
        penalty_space=penalty_space,
        layer_aware_spec_slope=bool(prof.get("layer_aware_spec_slope", False)),
        adaptive_shift_boost=bool(prof.get("adaptive_shift_boost", False)),
    )
    return HotRouteRuntime(cfg, n_layers=n_layers)
