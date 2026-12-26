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
    # Opt-in LuckyRoute vNext modes (None -> reads corresponding env flag, which defaults to "0"/False)
    entropy_gate: Optional[bool] = None
    entropy_gate_cfg: Optional[EntropyGateConfig] = None
    zero_shot_online: Optional[bool] = None
    online_target_miss_rate: Optional[float] = None
    online_lam_miss_init: float = 0.15
    online_rebalance_interval: int = 4
    online_empty_slot_exact_warmup: bool = True
    clique_prefetch: Optional[bool] = None
    clique_prefetch_k: int = 2
    clique_prefetch_threshold: float = 0.50
    clique_markov_weight: float = 0.45
    clique_track_horizon2: bool = True
    clique_evict_weight: float = 0.85
    clique_switch_boost_mult: float = 2.0
    # Opt-in 3-Action Elastic-K (Fetch / Substitute / Drop) routing (default False / "0")
    elastic_k: Optional[bool] = None
    elastic_k_min_deep: int = 4
    elastic_shallow_protected_layers: int = 10
    elastic_lam_ssd: float = 0.08
    elastic_lam_ram: float = 0.015
    elastic_max_drop_weight: float = 0.14


class HotRouteRuntime:
    """Holds compact (<20 MB) Head 1 + Head 2 GPU tensors and optional vNext controllers for live oMLX inference."""

    def __init__(
        self,
        cfg: HotRouteConfig,
        n_layers: int = 40,
        shared_head2: Optional[Tuple[Dict[int, Tuple[Any, Any]], Dict[int, Tuple[Any, Any]], Optional[Any]]] = None,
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
        self.head2_m1: Dict[int, Tuple[Any, Any]] = {}
        self.head2_m2: Dict[int, Tuple[Any, Any]] = {}
        self.head2_dlr_m1: Dict[int, Tuple[Any, Any, Any, Any]] = {}
        self.head2_dlr_m2: Dict[int, Tuple[Any, Any, Any, Any]] = {}
        self.expert_embs: Optional[Any] = None  # [L, E, 32] float32
        self.expert_sims: Optional[Any] = None  # [L, E, E] float16 precomputed u @ u.T
        self._red_cache: Dict[int, Tuple[int, int, int, int, Any, Any]] = {}
        self._eff_bias_cache: Dict[
            int, Tuple[Tuple[int, int, float, int, Tuple[int, ...], int, int], Any, Any, Any]
        ] = {}
        self._pos_scale_cache: Dict[Tuple[int, int, int], Any] = {}
        self._rank_scale_cache: Dict[Tuple[int, int, int], Any] = {}
        self._rscale_cache: Dict[Tuple[int, float], Any] = {}
        self._gate_params_mx_cache: Dict[Tuple[int, bool], Any] = {}
        self._elastic_kmin_cache: Dict[Tuple[int, int, int], Any] = {}
        self._elastic_ep_cache: Dict[Tuple[int, int, int], Any] = {}
        self._ones_pos_1: Optional[Any] = None
        self._miss_ewma: Dict[int, float] = {i: 0.0 for i in range(n_layers)}

        # Resolve opt-in LuckyRoute vNext modes (strictly inactive when cfg.mode == "off")
        routing_active = cfg.mode not in ("off", "prefetch")
        self.entropy_gate_enabled: bool = routing_active and (
            bool(cfg.entropy_gate) if cfg.entropy_gate is not None else _env_flag(ENV_ENTROPY_GATE, False)
        )
        self.zero_shot_online_enabled: bool = routing_active and (
            bool(cfg.zero_shot_online) if cfg.zero_shot_online is not None else _env_flag(ENV_ZERO_SHOT_ONLINE, False)
        )
        self.clique_prefetch_enabled: bool = (cfg.mode != "off") and (
            bool(cfg.clique_prefetch) if cfg.clique_prefetch is not None else _env_flag(ENV_CLIQUE_PREFETCH, False)
        )
        self.elastic_k_enabled: bool = routing_active and (
            bool(cfg.elastic_k) if cfg.elastic_k is not None else _env_flag(ENV_ELASTIC_K, False)
        )

        # Entropy-gate configs (zero extra parameters; separate canonical defaults for score vs softmax)
        self._score_gate_cfg: EntropyGateConfig = cfg.entropy_gate_cfg or EntropyGateConfig()
        self._softmax_gate_cfg: EntropyGateConfig = cfg.entropy_gate_cfg or EntropyGateConfig.for_softmax_router()

        # Zero-Shot Online Self-Calibration state (O(1) per layer, zero GPU sync)
        self.sensitivity_proxy: Optional[ZeroShotSensitivityProxy] = None
        self.online_controller: Optional[OnlineSelfCalibratingLuckyRoute] = None
        self._online_delta_version: int = 0
        self._online_pass_count: int = 0
        self._online_lam_miss: float = float(cfg.online_lam_miss_init)
        self._online_miss_ema: np.ndarray = np.zeros(self.n_layers, dtype=np.float64)
        self._online_seen_layer: np.ndarray = np.zeros(self.n_layers, dtype=bool)
        if self.zero_shot_online_enabled:
            self.sensitivity_proxy = ZeroShotSensitivityProxy(
                n_layers=self.n_layers,
                cfg=ZeroShotSensitivityConfig(),
            )
            # Cold-start exact routing (0.0-ULP until online self-calibration warms up)
            self.deltas = [0.0] * self.n_layers
            if self.n_experts > 0:
                self._init_online_controller(
                    n_experts=self.n_experts,
                    topk=self.topk if self.topk > 0 else 6,
                    resident_fraction=self.caps_resident_fraction if self.caps_resident_fraction is not None else 0.50,
                )

        # Online Cross-Layer Co-Activation Clique Prefetch + Eviction Protection state (O(k*B) CPU)
        self.clique_tracker: Optional[OnlineCoActivationTracker] = None
        self._clique_step: int = 0
        self._clique_last_lid: int = -1
        self._clique_last_experts: Dict[int, np.ndarray] = {}
        self._clique_act_fast: Optional[np.ndarray] = None
        self._clique_miss_short: np.ndarray = np.full(self.n_layers, 0.15, dtype=np.float64)
        self._clique_miss_long: np.ndarray = np.full(self.n_layers, 0.15, dtype=np.float64)
        self._clique_in_switch: np.ndarray = np.zeros(self.n_layers, dtype=bool)
        self._clique_pf_pin_step: Dict[int, Dict[int, int]] = {i: {} for i in range(self.n_layers)}
        self._clique_pf_pending: Dict[int, Dict[int, int]] = {i: {} for i in range(self.n_layers)}
        self.clique_stats: Dict[str, int] = {
            "prefetches_issued": 0,
            "prefetch_immediate_hits": 0,
            "prefetch_window_hits": 0,
            "switch_events": 0,
            "observations": 0,
        }
        if self.clique_prefetch_enabled and self.n_experts > 0:
            self._init_clique_tracker(
                n_experts=self.n_experts,
                topk=self.topk if self.topk > 0 else 6,
            )

        if shared_head2 is not None:
            self.head2_m1, self.head2_m2, self.expert_embs = shared_head2[:3]
            if len(shared_head2) >= 5:
                self.head2_dlr_m1, self.head2_dlr_m2 = shared_head2[3], shared_head2[4]
        elif cfg.head2_weights_path is not None and Path(cfg.head2_weights_path).exists():
            mx = _get_mx()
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
            if _is_mx_array(self.expert_embs):
                mx = _get_mx()
                # Precompute [L, E, E] fp16 cosine similarity once (11.8 MB) -> 0 matmuls at runtime!
                self.expert_sims = (self.expert_embs @ mx.transpose(self.expert_embs, (0, 2, 1))).astype(mx.float16)
                mx.eval(self.expert_sims)
            else:
                embs_np = np.asarray(self.expert_embs, dtype=np.float32)
                self.expert_sims = np.matmul(embs_np, np.transpose(embs_np, (0, 2, 1))).astype(np.float16)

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

    def _init_online_controller(
        self,
        n_experts: int,
        topk: int,
        resident_fraction: float = 0.50,
    ) -> None:
        """Initialize Zero-Shot Sensitivity Proxy + OnlineSelfCalibratingLuckyRoute with zero offline calibration."""
        ne = max(2, int(n_experts))
        tk = max(1, min(int(topk), ne - 1))
        rf = float(np.clip(resident_fraction, 0.10, 0.99))
        base_cap = min(ne, max(tk * 2, int(round(ne * rf))))
        total_slots = base_cap * self.n_layers
        cap_lo = max(tk * 2, int(round(ne * max(0.15, rf * 0.55))))
        cap_hi = min(ne, max(cap_lo + 1, int(round(ne * min(1.0, rf * 1.65)))))
        if cap_lo > base_cap:
            cap_lo = base_cap
        if cap_hi < base_cap:
            cap_hi = base_cap
        total_slots = int(np.clip(total_slots, self.n_layers * cap_lo, self.n_layers * cap_hi))
        router_space = "softmax" if self.penalty_space == "logit" or self.score_func == "softmax" else "score"

        online_cfg = OnlineLuckyRouteConfig(
            n_layers=self.n_layers,
            n_experts=ne,
            topk=tk,
            total_slots=total_slots,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
            router_space=router_space,
            lam_miss_init=float(self.cfg.online_lam_miss_init),
            target_miss_rate=self.cfg.online_target_miss_rate,
            rebalance_interval=max(1, int(self.cfg.online_rebalance_interval)),
            batch_union=bool(self.cfg.batch_union or True),
            gate_cfg=self._softmax_gate_cfg if router_space == "softmax" else self._score_gate_cfg,
        )
        ctrl = OnlineSelfCalibratingLuckyRoute(online_cfg)
        # Initialize Head 0 capacities from ZeroShotSensitivityProxy analytic prior (t = 0)
        # while strictly conserving sum(caps) == total_slots and cap_lo <= C_L <= cap_hi!
        a_hat = ctrl.sensitivity_proxy.estimate_sensitivity(normalize=True)
        c_prior = project_box_simplex_kl(
            np.power(np.maximum(a_hat, 1e-6), 0.30),
            total_slots=total_slots,
            cap_lo=cap_lo,
            cap_hi=cap_hi,
        )
        caps_init = hamilton_round_capacities(c_prior, total_slots, cap_lo, cap_hi)
        ctrl.c_cont = c_prior
        ctrl.caps = caps_init
        ctrl.deltas[:] = 0.0

        self.n_experts = ne
        self.topk = tk
        self.online_controller = ctrl
        self.sensitivity_proxy = ctrl.sensitivity_proxy
        self.caps = [int(c) for c in caps_init]
        self.caps_resident_fraction = rf
        self.deltas = [0.0] * self.n_layers
        self._online_lam_miss = float(ctrl.lam_miss)

    def _ensure_online_controller(self, n_experts: int, topk: int = 6) -> Optional[OnlineSelfCalibratingLuckyRoute]:
        if not self.zero_shot_online_enabled:
            return None
        if self.online_controller is None and n_experts > 0:
            rf = self.caps_resident_fraction if self.caps_resident_fraction is not None else 0.50
            self._init_online_controller(n_experts=n_experts, topk=topk, resident_fraction=rf)
        return self.online_controller

    def _init_clique_tracker(self, n_experts: int, topk: int = 6) -> None:
        ne = max(2, int(n_experts))
        tk = max(1, min(int(topk), ne))
        ccfg = CoActivationCliqueConfig(
            n_layers=self.n_layers,
            n_experts=ne,
            topk=tk,
            track_horizon2=bool(self.cfg.clique_track_horizon2),
            prefetch_k=max(0, int(self.cfg.clique_prefetch_k)),
            prefetch_threshold=float(self.cfg.clique_prefetch_threshold),
            clique_evict_weight=float(self.cfg.clique_evict_weight),
            switch_boost_mult=float(self.cfg.clique_switch_boost_mult),
        )
        self.n_experts = ne
        if self.topk <= 0:
            self.topk = tk
        self.clique_tracker = OnlineCoActivationTracker(ccfg)
        self._clique_act_fast = np.zeros((self.n_layers, ne), dtype=np.float32)

    def _ensure_clique_tracker(self, n_experts: int, topk: int = 6) -> Optional[OnlineCoActivationTracker]:
        if not self.clique_prefetch_enabled:
            return None
        if self.clique_tracker is None and n_experts > 0:
            self._init_clique_tracker(n_experts=n_experts, topk=topk)
        return self.clique_tracker

    def get_layer_capacities(self) -> Optional[List[int]]:
        """Return active per-layer Head 0 slot capacities (calibrated or zero-shot online)."""
        if self.online_controller is not None:
            return [int(c) for c in self.online_controller.caps]
        return list(self.caps) if self.caps is not None else None

    def vnext_status(self) -> Dict[str, Any]:
        """Return a lightweight JSON-serializable summary of active vNext modes and counters."""
        caps_cur = self.get_layer_capacities()
        return {
            "mode": self.cfg.mode,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "topk": self.topk,
            "entropy_gate_enabled": self.entropy_gate_enabled,
            "zero_shot_online_enabled": self.zero_shot_online_enabled,
            "clique_prefetch_enabled": self.clique_prefetch_enabled,
            "online_pass_count": self._online_pass_count,
            "online_lam_miss": round(float(self._online_lam_miss), 6),
            "total_slots": int(sum(caps_cur)) if caps_cur else 0,
            "shallow_mean_delta": float(np.mean(self.deltas[: max(1, self.n_layers // 3)])),
            "deep_mean_delta": float(np.mean(self.deltas[-max(1, self.n_layers // 3) :])),
            "clique_stats": dict(self.clique_stats),
            "clique_memory_bytes": int(self.clique_tracker.memory_bytes) if self.clique_tracker is not None else 0,
        }

    @staticmethod
    def _get_slot_table(slots_obj: Any) -> Optional[Any]:
        """Extract live [E] slot table from DeepSeek-V4.1 `_slot_table_mx`, universal `cache.map`, mx.array, or np.ndarray."""
        if slots_obj is None:
            return None
        if _is_mx_array(slots_obj) or isinstance(slots_obj, np.ndarray):
            return slots_obj
        st_mx = getattr(slots_obj, "_slot_table_mx", None)
        if st_mx is None:
            st_mx = getattr(slots_obj, "map", None)
        return st_mx

    def _is_cache_filling(self, cache_obj: Any, lid: int) -> bool:
        """O(1) zero-GPU-sync Empty-Slot Exact Warmup Guard for live SlotCache / OffloadedExpert."""
        if cache_obj is None:
            return False
        # Generic oMLX OffloadedExpert exposes a CPU list `free` of unoccupied slots
        free = getattr(cache_obj, "free", None)
        if free is not None and bool(free):
            return True
        if not (self.zero_shot_online_enabled and self.cfg.online_empty_slot_exact_warmup):
            return False
        alloc = getattr(cache_obj, "allocated", None)
        cap = getattr(cache_obj, "capacity", None)
        if isinstance(alloc, int) and isinstance(cap, int) and cap > 0 and alloc < cap:
            return True
        # Pure-CPU NumPy array check (zero GPU interaction!)
        if isinstance(cache_obj, np.ndarray) and self.caps is not None and lid < len(self.caps):
            n_res = int(np.sum(cache_obj)) if cache_obj.dtype == np.bool_ else int(np.sum(cache_obj >= 0))
            if n_res < int(self.caps[lid]):
                return True
        return False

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

    def cold_penalty_vec(
        self,
        lid: int,
        cache_obj: Any,
        cache_ver: Optional[int] = None,
        apply_shift: bool = True,
    ) -> Optional[Any]:
        """Return [E] fp32 cold-expert penalty vector (0 for resident experts), or None if disabled.

        Accepts either a live cache/slots object exposing `_slot_table_mx` or `map` (with optional
        `misses` counter), or a direct `mx.array` / `np.ndarray` boolean mask or int32 slot table.
        """
        if self.cfg.mode in ("off", "prefetch"):
            return None
        if self._is_cache_filling(cache_obj, lid):
            return None
        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        if delta <= 0.0:
            return None

        if _is_mx_array(cache_obj) or isinstance(cache_obj, np.ndarray):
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
        dver = self._online_delta_version
        base_pen = None
        if ver >= 0:
            cached = self._red_cache.get(lid)
            if (
                cached is not None
                and cached[0] == tid
                and cached[1] == ver
                and cached[2] == id(st_ref)
                and cached[3] == dver
            ):
                base_pen = cached[4]

        if base_pen is None:
            if _is_mx_array(st_ref):
                mx = _get_mx()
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
            else:
                st_np = np.asarray(st_ref)
                in_ram_np = st_np if st_np.dtype == np.bool_ else (st_np >= 0)
                if (
                    self.redundancy_alpha > 0.0
                    and self.expert_embs is not None
                    and lid < int(self.expert_embs.shape[0])
                ):
                    if self.expert_sims is not None:
                        sims_np = np.asarray(self.expert_sims[lid], dtype=np.float32)
                    else:
                        u_np = np.asarray(self.expert_embs[lid], dtype=np.float32)
                        sims_np = u_np @ u_np.T
                    sims_ram_np = np.where(in_ram_np[None, :], sims_np, np.float32(-1.0))
                    red_np = np.clip(np.max(sims_ram_np, axis=-1), np.float32(0.0), np.float32(1.0))
                    scale_np = (1.0 - self.redundancy_alpha) + self.redundancy_alpha * red_np
                    base_pen = np.where(in_ram_np, np.float32(0.0), np.float32(delta) * scale_np).astype(np.float32)
                else:
                    base_pen = np.where(in_ram_np, np.float32(0.0), np.float32(delta)).astype(np.float32)
            if ver >= 0:
                self._red_cache[lid] = (tid, ver, id(st_ref), dver, base_pen, st_ref)

        if apply_shift:
            shift_scale = self._shift_scale(lid)
            if shift_scale != 1.0:
                return base_pen * (np.float32(shift_scale) if isinstance(base_pen, np.ndarray) else shift_scale)
        return base_pen

    def _invalidate_penalty_caches(self) -> None:
        self._online_delta_version += 1
        self._red_cache.clear()
        self._eff_bias_cache.clear()

    def _online_step_from_telemetry(self) -> None:
        """O(n_layers) zero-GPU-sync online Primal-Dual KKT update for zero-shot self-calibration."""
        if not self.zero_shot_online_enabled or self.sensitivity_proxy is None:
            return
        step = self._online_pass_count
        # After the first 2 fast-start passes, run Primal-Dual updates on the rebalance cadence
        # instead of every single token pass so GPU penalty caches stay hot.
        cadence = max(1, int(self.cfg.online_rebalance_interval))
        if step >= 2 and (step % cadence) != 0:
            self._online_pass_count += 1
            return

        p_conv = 1.65
        s_scale = 0.05
        sens_scale = 0.015
        min_sub = 0.001
        max_sub = 0.35
        max_mult = 6.0

        if self.online_controller is not None:
            ocfg = self.online_controller.cfg
            p_conv = float(ocfg.kl_power)
            s_scale = float(ocfg.sub_scale)
            sens_scale = float(ocfg.sensitivity_scale)
            min_sub = float(ocfg.min_sub_target)
            max_sub = max(float(ocfg.max_sub_target), 0.35)
            max_mult = max(float(ocfg.max_delta_margin_mult), 6.0)

        a_hat = self.sensitivity_proxy.estimate_sensitivity(normalize=True)
        a_eff = sens_scale * a_hat
        obs_miss = self._online_miss_ema

        # Dual Ascent on lam_miss using observed post-penalty miss rate vs target budget
        # (default 1.5% miss budget when not explicitly configured, so zero-shot mode
        # self-calibrates automatically to any model's logit/score scale without collapsing).
        target_mr = (
            float(self.cfg.online_target_miss_rate)
            if self.cfg.online_target_miss_rate is not None
            else 0.015
        )
        lam = float(self._online_lam_miss)
        mean_obs = float(np.mean(obs_miss))
        update_idx = max(1, step // cadence + 1)
        eta_l = 0.45 / math.sqrt(float(update_idx))
        err = mean_obs - target_mr
        lam = float(
            np.clip(
                lam * math.exp(float(np.clip(eta_l * err * 24.0, -0.35, 0.55))),
                0.02,
                8.0,
            )
        )
        self._online_lam_miss = lam
        if self.online_controller is not None:
            self.online_controller.lam_miss = lam

        # KKT optimality: p * a_eff_L * s^(p-1) / s_scale^p == lam_miss
        # Drive target_deltas directly from KKT s_target (NOT multiplied by post-penalty
        # obs_miss, which previously caused negative-feedback collapse once penalties worked!).
        s_target = s_scale * np.power(
            (lam * s_scale) / np.maximum(p_conv * a_eff, 1e-10),
            1.0 / (p_conv - 1.0),
        )
        s_target = np.clip(s_target, 0.0, max_sub)
        s_target = np.where(s_target < min_sub, 0.0, s_target)

        # Scale-invariant margin units (score-space default ~0.45, logit/softmax-space ~1.0)
        default_margin = 1.0 if (self.penalty_space == "logit" or self.score_func == "softmax") else 0.45
        if bool(np.any(self.sensitivity_proxy._has_router_obs)):
            margin_scale = np.where(
                self.sensitivity_proxy._has_router_obs,
                np.maximum(self.sensitivity_proxy.ema_margin, 1e-4),
                default_margin,
            )
        else:
            margin_scale = np.full(self.n_layers, default_margin, dtype=np.float64)

        target_deltas = np.where(
            s_target <= 0.0,
            0.0,
            np.clip(
                margin_scale * (s_target / max(s_scale, 1e-4)),
                0.0,
                max_mult * margin_scale,
            ),
        )
        cur_deltas = np.asarray(self.deltas, dtype=np.float64)
        alpha_d = min(0.55, max(0.20, 0.50 / math.sqrt(float(update_idx))))
        new_deltas = np.where(
            s_target <= 0.0,
            0.0,
            (1.0 - alpha_d) * cur_deltas + alpha_d * target_deltas,
        )

        # Online Primal Entropic Mirror Descent on Head 0 capacities (exact sum == total_slots)
        if self.online_controller is not None:
            ctrl = self.online_controller
            grad_c = -(obs_miss * lam + a_eff * np.power(np.maximum(s_target, 1e-4), p_conv - 1.0))
            g_std = float(np.std(grad_c))
            if g_std > 1e-12:
                g_norm = (grad_c - float(np.mean(grad_c))) / g_std
                eta_c = float(ctrl.cfg.eta_cap) / math.sqrt(float(update_idx))
                ctrl.c_cont = project_box_simplex_kl(
                    ctrl.c_cont * np.exp(-eta_c * g_norm),
                    total_slots=ctrl.cfg.total_slots,
                    cap_lo=ctrl.cfg.cap_lo,
                    cap_hi=ctrl.cfg.cap_hi,
                )
                ctrl.caps = hamilton_round_capacities(
                    ctrl.c_cont,
                    ctrl.cfg.total_slots,
                    ctrl.cfg.cap_lo,
                    ctrl.cfg.cap_hi,
                )
                self.caps = [int(c) for c in ctrl.caps]
            ctrl.deltas = new_deltas.copy()

        self._online_pass_count += 1
        # Only invalidate GPU penalty caches on meaningful delta changes (>0.01)
        if float(np.max(np.abs(new_deltas - cur_deltas))) > 0.01:
            self.deltas = [float(d) for d in new_deltas]
            self._invalidate_penalty_caches()

    def online_step_update(
        self,
        layer_scores_or_logits: Sequence[np.ndarray],
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        layer_resident_masks: Optional[Sequence[np.ndarray]] = None,
        layer_h_norms: Optional[Sequence[Optional[float]]] = None,
        use_entropy_gate: Optional[bool] = None,
    ) -> Optional[Any]:
        """Full Primal-Dual Mirror Descent step using CPU router tensors (zero GPU sync)."""
        if not self.zero_shot_online_enabled or len(layer_scores_or_logits) == 0:
            return None
        first = np.asarray(layer_scores_or_logits[0])
        ne = int(first.shape[-1])
        ctrl = self._ensure_online_controller(ne, topk=self.topk if self.topk > 0 else 6)
        if ctrl is None:
            return None
        tel = ctrl.step_update(
            layer_scores_or_logits=layer_scores_or_logits,
            layer_biases=layer_biases,
            layer_resident_masks=layer_resident_masks,
            layer_h_norms=layer_h_norms,
            use_entropy_gate=self.entropy_gate_enabled if use_entropy_gate is None else bool(use_entropy_gate),
        )
        self.deltas = [float(d) for d in ctrl.deltas]
        self.caps = [int(c) for c in ctrl.caps]
        self._online_lam_miss = float(ctrl.lam_miss)
        self._online_pass_count = int(ctrl.step_count)
        self._invalidate_penalty_caches()
        return tel

    def apply_online_capacities(self, slot_caches: Optional[Sequence[Any]] = None) -> Tuple[List[int], int]:
        """Return current budget-conserving capacities and optionally resize compatible SlotCache objects."""
        caps = self.get_layer_capacities()
        if caps is None:
            return [], 0
        resized = 0
        if slot_caches is not None and len(slot_caches) == len(caps):
            for cache_obj, new_cap in zip(slot_caches, caps):
                if cache_obj is None:
                    continue
                fn = getattr(cache_obj, "resize_capacity", None) or getattr(cache_obj, "set_capacity", None)
                if callable(fn):
                    fn(int(new_cap))
                    resized += 1
        return caps, resized

    def _route_count_exceeds_prefill(self, arr: Any, n_routes: Optional[int] = None) -> bool:
        """Return True if batch/route count exceeds PREFILL_BATCH_THRESHOLD without GPU sync."""
        topk_mult = max(1, self.topk if self.topk > 0 else 1)
        if n_routes is not None and int(n_routes) > PREFILL_BATCH_THRESHOLD * topk_mult:
            return True
        shape = getattr(arr, "shape", None)
        if shape is not None and len(shape) > 0:
            # If 1D flat expert ids, total > threshold * topk; if 2D/3D (nb, ne) or (b, nb, ne), check leading dims
            if len(shape) == 1:
                if int(shape[0]) > PREFILL_BATCH_THRESHOLD * topk_mult:
                    return True
            elif len(shape) == 2:
                if int(shape[0]) > PREFILL_BATCH_THRESHOLD:
                    return True
            elif len(shape) >= 3:
                if int(shape[0]) * int(shape[1]) > PREFILL_BATCH_THRESHOLD:
                    return True
        return False

    def _score_batch_exceeds_prefill(self, scores: Any, hidden: Any = None) -> bool:
        """Return True if score/hidden batch exceeds PREFILL_BATCH_THRESHOLD without GPU sync."""
        hidden_shape = getattr(hidden, "shape", None)
        if hidden_shape is not None and len(hidden_shape) >= 2:
            n_tok = int(hidden_shape[0]) if len(hidden_shape) == 2 else int(hidden_shape[0]) * int(hidden_shape[1])
            return n_tok > PREFILL_BATCH_THRESHOLD
        shape = getattr(scores, "shape", None)
        if shape is None or len(shape) == 0:
            return False
        if len(shape) == 2:
            return int(shape[0]) > PREFILL_BATCH_THRESHOLD
        if len(shape) >= 3:
            return (int(shape[0]) * int(shape[1])) > PREFILL_BATCH_THRESHOLD
        if len(shape) == 1:
            tracker = getattr(self, "clique_tracker", None)
            n_experts = int(getattr(self, "n_experts", 0) or getattr(tracker, "n_experts", 0) or 0)
            if n_experts <= 1:
                return False
            return (int(shape[0]) // n_experts) > PREFILL_BATCH_THRESHOLD
        return False

    def record_layer_experts(
        self,
        lid: int,
        selected_experts: Sequence[int] | np.ndarray,
        n_miss: Optional[int] = None,
        n_routes: Optional[int] = None,
    ) -> None:
        """O(k*B) causal CPU observation hook for OnlineCoActivationTracker + clique hit tracking."""
        if not self.clique_prefetch_enabled or lid < 0 or lid >= self.n_layers:
            return
        if self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        if _is_mx_array(selected_experts) and self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        raw = np.asarray(selected_experts, dtype=np.int64).ravel()
        if raw.size == 0 or raw.size > PREFILL_BATCH_THRESHOLD * max(1, self.topk if self.topk > 0 else 1):
            return
        uniq = np.unique(raw)
        max_id = int(np.max(uniq))
        tracker = self._ensure_clique_tracker(
            n_experts=max(self.n_experts, max_id + 1),
            topk=self.topk if self.topk > 0 else max(1, int(uniq.size)),
        )
        if tracker is None:
            return

        # Advance step counter whenever a new forward pass wraps around to an earlier layer
        if self._clique_last_lid >= 0 and lid <= self._clique_last_lid:
            self._clique_step += 1
            if self._clique_act_fast is not None:
                self._clique_act_fast *= np.float32(tracker.cfg.clique_fast_gamma)
        t = self._clique_step
        self._clique_last_lid = lid
        self.clique_stats["observations"] += 1

        # Score prefetch immediate & window hits before recording new activity
        pin_map = self._clique_pf_pin_step[lid]
        pend_map = self._clique_pf_pending[lid]
        for e_raw in uniq:
            e = int(e_raw)
            if pin_map.get(e) == t:
                self.clique_stats["prefetch_immediate_hits"] += 1
            p_ts = pend_map.get(e)
            if p_ts is not None:
                if (t - p_ts) <= 16:
                    self.clique_stats["prefetch_window_hits"] += 1
                pend_map.pop(e, None)
            if self._clique_act_fast is not None and e < self._clique_act_fast.shape[1]:
                self._clique_act_fast[lid, e] += np.float32(1.0)

        # Causal co-activation update (L-1 -> L and L-2 -> L)
        prev1 = self._clique_last_experts.get(lid - 1)
        if prev1 is not None and lid >= 1:
            tracker.update(lid - 1, prev1, uniq, step=t, horizon=1)
        prev2 = self._clique_last_experts.get(lid - 2)
        if prev2 is not None and lid >= 2 and tracker.track_h2:
            tracker.update(lid - 2, prev2, uniq, step=t, horizon=2)
        self._clique_last_experts[lid] = uniq

        # Per-layer topic-switch detector (short vs long miss EMA)
        if n_miss is not None and n_routes is not None and n_routes > 0:
            l_mr = max(0.0, min(1.0, float(n_miss) / float(n_routes)))
            prev_short = self._clique_miss_short[lid]
            self._clique_miss_short[lid] = 0.80 * prev_short + 0.20 * l_mr
            self._clique_miss_long[lid] = 0.985 * self._clique_miss_long[lid] + 0.015 * l_mr
            thresh = tracker.cfg.switch_miss_ratio * max(self._clique_miss_long[lid], 0.02)
            was_sw = prev_short > thresh
            now_sw = self._clique_miss_short[lid] > thresh
            self._clique_in_switch[lid] = now_sw
            if (not was_sw) and now_sw:
                self.clique_stats["switch_events"] += 1

    def _is_expert_resident_cpu(self, next_cache: Any, expert_id: int) -> bool:
        """O(1) CPU-only residency check (never calls mx.eval or triggers GPU-CPU sync!)."""
        if next_cache is None:
            return False
        if isinstance(next_cache, np.ndarray):
            if expert_id < 0 or expert_id >= next_cache.shape[0]:
                return False
            return bool(next_cache[expert_id]) if next_cache.dtype == np.bool_ else bool(next_cache[expert_id] >= 0)
        slot_of = getattr(next_cache, "slot_of", None)
        if isinstance(slot_of, dict):
            return expert_id in slot_of
        slot_of_priv = getattr(next_cache, "_slot_of", None)
        if isinstance(slot_of_priv, dict):
            return expert_id in slot_of_priv
        res_set = getattr(next_cache, "resident_set", None)
        if isinstance(res_set, (set, frozenset)):
            return expert_id in res_set
        st_np = getattr(next_cache, "_slot_table_np", None)
        if isinstance(st_np, np.ndarray) and 0 <= expert_id < st_np.shape[0]:
            return bool(st_np[expert_id] >= 0)
        return False

    def predict_clique_prefetch(
        self,
        src_lid: int,
        src_experts: Optional[Sequence[int] | np.ndarray] = None,
        next_cache: Any = None,
        horizon: int = 1,
        max_prefetch: Optional[int] = None,
        zeroshot_scores: Optional[np.ndarray] = None,
    ) -> List[int]:
        """Predict cold downstream experts at `src_lid + horizon` via O(k*B) Empirical-Bayes Noisy-OR."""
        if not self.clique_prefetch_enabled or self.clique_tracker is None:
            return []
        dst_lid = int(src_lid) + int(horizon)
        if dst_lid <= 0 or dst_lid >= self.n_layers:
            return []
        pf_k = int(self.cfg.clique_prefetch_k if max_prefetch is None else max_prefetch)
        if pf_k <= 0:
            return []

        prev1 = (
            np.asarray(src_experts, dtype=np.int64).ravel()
            if src_experts is not None
            else self._clique_last_experts.get(src_lid)
        )
        if prev1 is None or prev1.size == 0:
            return []
        prev2 = self._clique_last_experts.get(src_lid - 1) if horizon == 1 else None
        t = self._clique_step

        if zeroshot_scores is not None:
            scores_vec = self.clique_tracker.hybrid_prefetch_scores(
                dst_layer=dst_lid,
                prev1_experts=prev1,
                step=t,
                zeroshot_gate_scores=np.asarray(zeroshot_scores, dtype=np.float32),
                markov_weight=float(self.cfg.clique_markov_weight),
                prev2_experts=prev2,
            )
            cands = [
                (float(scores_vec[e]), e)
                for e in range(scores_vec.size)
                if float(scores_vec[e]) >= self.cfg.clique_prefetch_threshold
                and not self._is_expert_resident_cpu(next_cache, e)
            ]
        else:
            if horizon == 1:
                probs = self.clique_tracker.predict_downstream_probs(
                    dst_layer=dst_lid,
                    prev1_experts=prev1,
                    step=t,
                    prev2_experts=prev2,
                )
            elif horizon == 2 and self.clique_tracker.track_h2:
                probs = self.clique_tracker._noisy_or_from_table(
                    self.clique_tracker.h2_ids,
                    self.clique_tracker.h2_w,
                    self.clique_tracker.h2_row_w,
                    self.clique_tracker.h2_row_ts,
                    src_lid,
                    prev1,
                    t,
                )
            else:
                return []
            cands = [
                (p, e)
                for e, p in probs.items()
                if p >= self.cfg.clique_prefetch_threshold
                and not self._is_expert_resident_cpu(next_cache, e)
            ]

        if not cands:
            return []
        cands.sort(reverse=True)
        chosen = [int(e) for _, e in cands[:pf_k]]
        pin_map = self._clique_pf_pin_step[dst_lid]
        pend_map = self._clique_pf_pending[dst_lid]
        for e in chosen:
            pin_map[e] = t
            pend_map[e] = t
        self.clique_stats["prefetches_issued"] += len(chosen)
        return chosen

    def issue_clique_prefetch(
        self,
        src_lid: int,
        next_cache: Any,
        src_experts: Optional[Sequence[int] | np.ndarray] = None,
        horizon: int = 1,
        max_prefetch: Optional[int] = None,
        zeroshot_scores: Optional[np.ndarray] = None,
    ) -> int:
        """Predict and issue async `next_cache.read_ahead(cold_ids)` with zero GPU sync."""
        if next_cache is None or not hasattr(next_cache, "read_ahead"):
            return 0
        if getattr(next_cache, "warm", False):
            return 0
        cold_ids = self.predict_clique_prefetch(
            src_lid=src_lid,
            src_experts=src_experts,
            next_cache=next_cache,
            horizon=horizon,
            max_prefetch=max_prefetch,
            zeroshot_scores=zeroshot_scores,
        )
        if not cold_ids:
            return 0
        return int(next_cache.read_ahead(cold_ids))

    def clique_eviction_scores(
        self,
        lid: int,
        resident_ids: Sequence[int] | np.ndarray,
        base_scores: Optional[Sequence[float] | np.ndarray] = None,
    ) -> np.ndarray:
        """Compute clique-protected retention scores for resident experts (lower -> evict first)."""
        res = np.asarray(resident_ids, dtype=np.int64).ravel()
        if res.size == 0:
            return np.empty(0, dtype=np.float32)
        base = (
            np.ones(res.size, dtype=np.float32)
            if base_scores is None
            else np.asarray(base_scores, dtype=np.float32).ravel()
        )
        if not self.clique_prefetch_enabled or self.clique_tracker is None or lid < 0 or lid >= self.n_layers:
            return base.copy()

        in_switch = bool(self._clique_in_switch[lid])
        lam_c = float(self.cfg.clique_evict_weight) * (float(self.cfg.clique_switch_boost_mult) if in_switch else 1.0)
        c_sup = np.zeros(res.size, dtype=np.float32)
        if lid > 0 and lam_c > 0.0 and self._clique_act_fast is not None:
            sup_full = self.clique_tracker.upstream_clique_support_vector(
                lid, self._clique_act_fast[lid - 1], self._clique_step
            )
            valid = (res >= 0) & (res < sup_full.size)
            c_sup[valid] = sup_full[res[valid]]

        b_scale = float(np.median(base)) + 0.5
        t = self._clique_step
        pin_map = self._clique_pf_pin_step[lid]
        pin_bonus = np.array([1e5 if pin_map.get(int(e)) == t else 0.0 for e in res], dtype=np.float32)
        return (base + np.float32(lam_c * b_scale) * c_sup + pin_bonus).astype(np.float32)

    def select_clique_eviction_victim(
        self,
        lid: int,
        resident_ids: Sequence[int] | np.ndarray,
        base_scores: Optional[Sequence[float] | np.ndarray] = None,
    ) -> int:
        """Return resident expert ID with lowest clique-protected retention score."""
        res = np.asarray(resident_ids, dtype=np.int64).ravel()
        if res.size == 0:
            return -1
        scores = self.clique_eviction_scores(lid, res, base_scores=base_scores)
        return int(res[int(np.argmin(scores))])

    def record_layer_miss(
        self,
        lid: int,
        n_miss: int,
        n_routes: int,
        *,
        selected_experts: Optional[Sequence[int] | np.ndarray] = None,
        router_entropy: Optional[float] = None,
        router_margin: Optional[float] = None,
        h_norm: Optional[float] = None,
    ) -> None:
        """Update per-layer EWMA miss rate (alpha=0.15) and optional vNext online/clique trackers (O(1) CPU)."""
        if n_routes <= 0 or n_routes > PREFILL_BATCH_THRESHOLD * max(1, self.topk if self.topk > 0 else 1):
            return
        if selected_experts is not None and self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        rate = max(0.0, min(1.0, float(n_miss) / float(n_routes)))
        prev = self._miss_ewma.get(lid, 0.0)
        self._miss_ewma[lid] = 0.85 * prev + 0.15 * rate
        if self.zero_shot_online_enabled and 0 <= lid < self.n_layers:
            ema_a = 0.25 if self._online_seen_layer[lid] else 1.0
            self._online_miss_ema[lid] = (1.0 - ema_a) * self._online_miss_ema[lid] + ema_a * rate
            self._online_seen_layer[lid] = True
            if (
                self.sensitivity_proxy is not None
                and router_entropy is not None
                and router_margin is not None
            ):
                self.sensitivity_proxy.observe_router(
                    lid, router_entropy, router_margin, mean_h_norm=h_norm
                )
            if lid == self.n_layers - 1:
                self._online_step_from_telemetry()
        if self.clique_prefetch_enabled and selected_experts is not None:
            self.record_layer_experts(lid, selected_experts, n_miss=n_miss, n_routes=n_routes)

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

    def effective_bias(self, lid: int, base_bias: Any, slots_obj: Any) -> Any:
        """Compute 1D [E] residency-calibrated routing bias using live slot table / cache.map."""
        if self.cfg.mode in ("off", "prefetch"):
            return base_bias
        if self._is_cache_filling(slots_obj, lid):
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
            cache_key = (
                threading.get_ident(),
                cache_ver,
                round(shift_scale, 3),
                id(base_bias),
                base_bias.shape,
                id(st_mx),
                self._online_delta_version,
            )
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
            pen = pen * (np.float32(shift_scale) if isinstance(pen, np.ndarray) else shift_scale)
        eff = base_bias - pen
        if cache_key is not None:
            self._eff_bias_cache[lid] = (cache_key, eff, base_bias, st_mx)
        return eff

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

        pen = self.cold_penalty_vec(lid, cache_obj, cache_ver=cache_ver, apply_shift=True)
        if (
            pen is not None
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
        cache_arg = slot_table if slot_table is not None else in_ram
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

    def predict_next_x(self, lid: int, x: Any, horizon: int = 1) -> Any:
        """Apply v1 hidden-space residual lookahead if present, else zero-shot x."""
        if not self.cfg.use_head2 or self.cfg.mode == "off":
            return x
        table = self.head2_m1 if horizon == 1 else self.head2_m2
        pair = table.get(lid)
        if pair is None:
            return x
        nn = _get_nn()
        wa, wb = pair
        h = nn.silu(x @ wa.T)
        return x + (h @ wb.T)

    def adjust_next_scores(self, lid: int, x: Any, zs_scores: Any, horizon: int = 1) -> Any:
        """Apply v2 DirectLogitResidual delta and/or zero-param Markov clique lookahead (<0.04 ms)."""
        if self.cfg.mode == "off":
            return zs_scores
        if self._score_batch_exceeds_prefill(zs_scores, hidden=x):
            return zs_scores
        out = zs_scores

        # 1. Optional Head 2 DirectLogitResidual MLP
        if self.cfg.use_head2 and (self.cfg.head2_max_src_layer is None or lid <= self.cfg.head2_max_src_layer):
            table = self.head2_dlr_m1 if horizon == 1 else self.head2_dlr_m2
            quad = table.get(lid)
            if quad is not None:
                mx = _get_mx()
                nn = _get_nn()
                w1, b1, w2, b2 = quad
                h = nn.silu(x.astype(w1.dtype) @ w1.T + b1)
                delta = (h @ w2.T + b2).astype(mx.float32)
                out = out + delta.reshape(out.shape)

        # 2. Optional OnlineCoActivationTracker zero-parameter Markov clique bonus (O(k*B) CPU, zero GPU sync!)
        if self.clique_prefetch_enabled and self.clique_tracker is not None:
            dst_lid = lid + horizon
            prev1 = self._clique_last_experts.get(lid)
            if prev1 is not None and prev1.size > 0 and 0 < dst_lid < self.n_layers:
                if horizon == 1:
                    probs = self.clique_tracker.predict_downstream_probs(
                        dst_layer=dst_lid,
                        prev1_experts=prev1,
                        step=self._clique_step,
                        prev2_experts=self._clique_last_experts.get(lid - 1),
                    )
                elif horizon == 2 and self.clique_tracker.track_h2:
                    probs = self.clique_tracker._noisy_or_from_table(
                        self.clique_tracker.h2_ids,
                        self.clique_tracker.h2_w,
                        self.clique_tracker.h2_row_w,
                        self.clique_tracker.h2_row_ts,
                        lid,
                        prev1,
                        self._clique_step,
                    )
                else:
                    probs = {}
                if not probs:
                    return out
                ne = self.clique_tracker.n_experts
                bonus = np.zeros((ne,), dtype=np.float32)
                mw = float(self.cfg.clique_markov_weight)
                for e_id, p_val in probs.items():
                    if 0 <= e_id < ne:
                        bonus[e_id] = np.float32(mw * p_val)
                if _is_mx_array(out):
                    mx = _get_mx()
                    b_mx = mx.array(bonus, dtype=mx.float32)
                    if out.ndim == 1 and int(out.shape[0]) != ne and int(out.shape[0]) % ne == 0:
                        nb_flat = int(out.shape[0]) // ne
                        out = out + mx.broadcast_to(b_mx[None, :], (nb_flat, ne)).reshape(-1)
                    else:
                        out = out + b_mx
                else:
                    out_np = np.asarray(out, dtype=np.float32)
                    if out_np.ndim == 1 and out_np.shape[0] != ne and out_np.shape[0] % ne == 0:
                        nb_flat = out_np.shape[0] // ne
                        out = out_np + np.broadcast_to(bonus[None, :], (nb_flat, ne)).reshape(-1)
                    else:
                        out = out_np + bonus
        return out


def build_zero_shot_online_runtime(
    n_layers: int,
    n_experts: int,
    topk: int,
    resident_fraction: float = 0.50,
    model_type: str = "generic_moe",
    model_name: str = "",
    score_func: str = "sqrtsoftplus",
    penalty_space: str = "score",
    entropy_gate: bool = True,
    clique_prefetch: bool = False,
    target_miss_rate: Optional[float] = None,
    lam_miss_init: float = 0.15,
    rebalance_interval: int = 4,
    batch_union: bool = True,
) -> HotRouteRuntime:
    """Create a Zero-Calibration Online Self-Calibrating HotRouteRuntime with ZERO offline artifacts."""
    cfg = HotRouteConfig(
        mode="zero_shot_online",
        deltas=[0.0] * int(n_layers),
        use_head2=False,
        batch_union=bool(batch_union),
        caps_resident_fraction=float(resident_fraction),
        model_type=str(model_type),
        model_name=str(model_name),
        n_experts=int(n_experts),
        topk=int(topk),
        score_func=str(score_func),
        penalty_space=str(penalty_space),
        layer_aware_spec_slope=True,
        adaptive_shift_boost=False,
        entropy_gate=bool(entropy_gate),
        zero_shot_online=True,
        online_target_miss_rate=target_miss_rate,
        online_lam_miss_init=float(lam_miss_init),
        online_rebalance_interval=int(rebalance_interval),
        clique_prefetch=bool(clique_prefetch),
    )
    return HotRouteRuntime(cfg, n_layers=int(n_layers))


def load_profile_runtime(
    profile_path: Optional[Path],
    profile_name: str,
    head2_weights_path: Optional[Path] = None,
    *,
    n_layers: Optional[int] = None,
    n_experts: Optional[int] = None,
    topk: Optional[int] = None,
    resident_fraction: Optional[float] = None,
    model_type: Optional[str] = None,
    penalty_space: Optional[str] = None,
    score_func: Optional[str] = None,
) -> HotRouteRuntime:
    """Load a calibrated profile runtime or zero-shot online runtime (respecting opt-in vNext env flags)."""
    env_online = _env_flag(ENV_ZERO_SHOT_ONLINE, False)
    prof_norm = str(profile_name or "").strip().lower()
    want_zero_shot = (prof_norm not in _OFF_PROFILES) and (
        env_online or prof_norm == "zero_shot_online"
    )

    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = Path(profile_path) if profile_path is not None else None
    if resolved_path is not None and resolved_path.exists():
        data = json.loads(resolved_path.read_text())
    elif not want_zero_shot:
        if resolved_path is None:
            raise FileNotFoundError("profile_path is required unless zero-shot online mode is enabled")
        data = json.loads(resolved_path.read_text())

    profiles_map = data.get("profiles") or {}
    if profile_name in profiles_map:
        prof = profiles_map[profile_name]
    elif want_zero_shot:
        prof = {"mode": "zero_shot_online", "head2_enabled": False, "batch_union": True}
    else:
        prof = data["profiles"][profile_name]

    resolved_h2 = head2_weights_path
    if resolved_h2 is None and data.get("head2_weights") and resolved_path is not None:
        raw_h2 = Path(str(data["head2_weights"]))
        resolved_h2 = raw_h2 if raw_h2.is_absolute() else (resolved_path.parent / raw_h2)

    caps_generic = prof.get("caps")
    caps_legacy = prof.get("caps_050")
    caps = caps_generic if caps_generic is not None else caps_legacy
    caps_rf = (
        resident_fraction
        if resident_fraction is not None
        else prof.get(
            "caps_resident_fraction",
            data.get("resident_fraction", 0.50 if (caps_legacy is not None or want_zero_shot) else None),
        )
    )

    eff_n_layers = int(
        n_layers
        or data.get("n_layers")
        or (len(prof["deltas"]) if prof.get("deltas") else (len(caps) if caps else 40))
    )
    eff_model_type = str(model_type or data.get("model_type") or "deepseek_v41")
    eff_model_name = str(data.get("model_name") or data.get("model") or "")
    eff_n_experts = int(
        n_experts if n_experts is not None else data.get("n_experts", 384 if eff_model_type == "deepseek_v41" else 0)
    )
    eff_topk = int(
        topk if topk is not None else data.get("topk", 6 if eff_model_type == "deepseek_v41" else 0)
    )
    eff_score_func = str(score_func or data.get("score_func", "sqrtsoftplus"))
    eff_penalty_space = str(penalty_space or data.get("penalty_space", "score"))

    deltas = prof.get("deltas")
    mode = prof.get("mode")
    if prof_norm in _OFF_PROFILES:
        mode = "off"
    elif want_zero_shot:
        mode = "zero_shot_online"
    elif mode is None:
        mode = "off" if (not deltas or all(float(d) <= 0.0 for d in deltas)) else "calibrated"
    use_head2 = bool(prof.get("head2_enabled", prof.get("use_head2", not want_zero_shot)))

    # Opt-in vNext modes: profile fields take effect if set, otherwise resolved from env vars (default "0")
    cfg_entropy_gate = prof.get("entropy_gate")
    cfg_zero_shot = True if want_zero_shot else prof.get("zero_shot_online")
    cfg_clique = prof.get("clique_prefetch")

    cfg = HotRouteConfig(
        mode=str(mode),
        deltas=None if want_zero_shot else deltas,
        redundancy_alpha=0.0 if want_zero_shot else float(prof.get("redundancy_alpha", 0.0)),
        use_head2=use_head2,
        head2_weights_path=None if want_zero_shot else resolved_h2,
        batch_union=bool(prof.get("batch_union", want_zero_shot)),
        spec_anchor_scale=float(prof.get("spec_anchor_scale", 0.85)),
        spec_pos_slope=float(prof.get("spec_pos_slope", 0.15)),
        rank_scales=prof.get("rank_scales"),
        rank0_scales=prof.get("rank0_scales"),
        head2_max_src_layer=prof.get("head2_max_src_layer"),
        caps_050=None if want_zero_shot else (caps_legacy if caps_legacy is not None else caps_generic),
        caps=None if want_zero_shot else caps,
        caps_resident_fraction=float(caps_rf) if caps_rf is not None else None,
        model_type=eff_model_type,
        model_name=eff_model_name,
        n_experts=eff_n_experts,
        topk=eff_topk,
        score_func=eff_score_func,
        penalty_space=eff_penalty_space,
        layer_aware_spec_slope=bool(prof.get("layer_aware_spec_slope", want_zero_shot)),
        adaptive_shift_boost=bool(prof.get("adaptive_shift_boost", False)),
        entropy_gate=cfg_entropy_gate,
        zero_shot_online=cfg_zero_shot,
        clique_prefetch=cfg_clique,
    )
    return HotRouteRuntime(cfg, n_layers=eff_n_layers)
