from __future__ import annotations

import math
import threading
from pathlib import Path
from .online_luckyroute import OnlineCoActivationTracker, OnlineLuckyRouteConfig, OnlineSelfCalibratingLuckyRoute, ZeroShotSensitivityConfig, ZeroShotSensitivityProxy, hamilton_round_capacities, project_box_simplex_kl
from luckyroute._omlx_config import _DLR_PAIR_W1_RE
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from luckyroute._omlx_clique import OmlxCliqueMixin
from luckyroute._omlx_kernels import OmlxKernelsMixin
from luckyroute._omlx_config import (
    ENV_CLIQUE_PREFETCH,
    ENV_ELASTIC_K,
    ENV_ENTROPY_GATE,
    ENV_ZERO_SHOT_ONLINE,
    EntropyGateConfig,
    HotRouteConfig,
    _get_mx,
    _get_nn,
    _is_mx_array,
    _env_flag,
)


class HotRouteRuntime(OmlxCliqueMixin, OmlxKernelsMixin):
    """Runtime controller for oMLX MoE routing, clique prefetch, and online adaptation."""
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
        self._elastic_kmin_cache: Dict[Tuple[int, int, int, int], Any] = {}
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
        self._online_cache_counters: Dict[int, Tuple[int, int]] = {}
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
            batch_union=bool(self.cfg.batch_union),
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
            "batch_union": self.cfg.batch_union,
            "causal_batch_union": self.cfg.batch_union and self.cfg.causal_batch_union,
            "prefill_bypass_threshold": self.cfg.prefill_bypass_threshold,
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
