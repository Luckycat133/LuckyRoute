from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute.burst_spec import (
    AdaptiveBurstController,
    BurstControllerConfig,
    CacheGuidedTreePruner,
    SAMDraftMatch,
    SuffixAutomatonDrafter,
    MoEHardwareProfile,
    TreeBatchUnionRouter,
)
from luckyroute.dynamic_router import EntropyGateConfig, EntropyGatedLuckyRoute
from luckyroute.online_luckyroute import hamilton_round_capacities, project_box_simplex_kl
from luckyroute.online_luckyroute import (
    CoActivationCliqueCache,
    CoActivationCliqueConfig,
    OnlineLuckyRouteConfig,
    OnlineSelfCalibratingLuckyRoute,
    ZeroShotSensitivityProxy,
)

class _UnifiedEngineInitMixin:
    def __init__(
        self,
        cfg: UnifiedEngineConfig,
        gate_weights: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.topk = int(cfg.topk)
        self.enabled = bool(cfg.enabled)

        # Hardware profile (synthesized cleanly if caller supplies custom dimensions)
        self.hw_profile: MoEHardwareProfile = cfg.hw_profile or MoEHardwareProfile(
            name=cfg.model_name,
            family="custom_moe",
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            topk=self.topk,
            resident_fraction=float(cfg.total_slots) / float(self.n_layers * self.n_experts),
            mb_per_expert=10.0,
            ssd_bandwidth_gb_s=5.30,
            gpu_base_ms=45.0,
            gpu_slope_ms_per_tok=1.50,
            draft_ms_per_tok=0.55,
            penalty_space="logit" if cfg.router_space == "softmax" else "score",
            native_mtp_depth=4,
        )

        # Resolve per-layer gate config
        self.gate_cfg: EntropyGateConfig = cfg.gate_cfg or (
            EntropyGateConfig.for_softmax_router()
            if cfg.router_space == "softmax"
            else EntropyGateConfig()
        )

        # Determine active sub-modules by declarative mode
        self._online_active: bool = (
            cfg.mode == "zero_shot_online"
            or (cfg.mode == "burst_co_design" and cfg.use_online_calibration)
        )
        self._clique_active: bool = (
            cfg.mode in ("zero_shot_online", "burst_co_design") and cfg.use_clique_cache
        )
        self._burst_active: bool = cfg.mode == "burst_co_design" and cfg.use_adaptive_burst

        # 1. Sensitivity Proxy + Online Self-Calibrating Controller (or Calibrated State)
        self.online_controller: Optional[OnlineSelfCalibratingLuckyRoute] = None
        if self._online_active:
            online_cfg = cfg.online_cfg or OnlineLuckyRouteConfig(
                n_layers=self.n_layers,
                n_experts=self.n_experts,
                topk=self.topk,
                total_slots=cfg.total_slots,
                cap_lo=cfg.cap_lo,
                cap_hi=cfg.cap_hi,
                router_space=cfg.router_space,
                rebalance_interval=cfg.rebalance_interval,
                batch_union=cfg.batch_union,
                rank0_shallow_scale=cfg.rank0_shallow_scale,
                rank0_mid_scale=cfg.rank0_mid_scale,
                rank0_deep_scale=cfg.rank0_deep_scale,
                gate_cfg=self.gate_cfg,
                sensitivity_cfg=cfg.sensitivity_cfg,
            )
            self.online_controller = OnlineSelfCalibratingLuckyRoute(
                cfg=online_cfg,
                decoder_block_indices=cfg.decoder_block_indices,
                n_decoder_blocks=cfg.n_decoder_blocks,
                gate_weights=gate_weights,
            )
            self.sensitivity_proxy = self.online_controller.sensitivity_proxy
            self._capacities = self.online_controller.caps.copy()
            self._deltas = self.online_controller.deltas.copy()
        else:
            self.sensitivity_proxy = ZeroShotSensitivityProxy(
                n_layers=self.n_layers,
                decoder_block_indices=cfg.decoder_block_indices,
                n_decoder_blocks=cfg.n_decoder_blocks,
                gate_weights=gate_weights,
                cfg=cfg.sensitivity_cfg,
            )
            if cfg.calibrated_capacities is not None:
                raw_caps = np.asarray(cfg.calibrated_capacities, dtype=np.float64)
                if raw_caps.shape != (self.n_layers,):
                    raise ValueError(
                        f"calibrated_capacities length {raw_caps.size} != n_layers {self.n_layers}"
                    )
                c_proj = project_box_simplex_kl(raw_caps, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
                self._capacities = hamilton_round_capacities(c_proj, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
            else:
                init_c = np.full(self.n_layers, float(cfg.total_slots) / float(self.n_layers), dtype=np.float64)
                self._capacities = hamilton_round_capacities(init_c, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)

            if cfg.calibrated_deltas is not None:
                d_arr = np.asarray(cfg.calibrated_deltas, dtype=np.float64)
                if d_arr.shape != (self.n_layers,):
                    raise ValueError(
                        f"calibrated_deltas length {d_arr.size} != n_layers {self.n_layers}"
                    )
                self._deltas = np.maximum(d_arr, 0.0)
            else:
                self._deltas = np.zeros(self.n_layers, dtype=np.float64)

        # 2. Per-layer Entropy-Gated Routers & Rank-0 Depth Protection
        self._entropy_routers: List[EntropyGatedLuckyRoute] = []
        self._rank_scales: List[np.ndarray] = []
        for l in range(self.n_layers):  # noqa: E741
            u_l = float(self.sensitivity_proxy.depth_frac[l])
            if u_l < 0.40:
                r0 = cfg.rank0_shallow_scale
            elif u_l < 0.65:
                r0 = cfg.rank0_mid_scale
            else:
                r0 = cfg.rank0_deep_scale
            rs = np.array([r0] + [1.0] * (self.topk - 1), dtype=np.float32)
            self._rank_scales.append(rs)
            self._entropy_routers.append(
                EntropyGatedLuckyRoute(
                    gate_cfg=self.gate_cfg,
                    batch_union=cfg.batch_union,
                    rank_scales=(r0,),
                )
            )

        # 3. Cross-Layer Co-Activation Clique Cache
        clique_cfg = cfg.clique_cfg or CoActivationCliqueConfig(
            n_layers=self.n_layers,
            n_experts=self.n_experts,
            topk=self.topk,
            prefetch_k=2 if self._clique_active else 0,
        )
        self.clique_cache = CoActivationCliqueCache(
            cfg=clique_cfg,
            capacities=self._capacities.tolist(),
        )

        # 4. Burst & Tree Speculative Co-Design Primitives
        self.sam_drafter = SuffixAutomatonDrafter(min_match_len=cfg.sam_min_match_len)
        burst_cfg = cfg.burst_cfg or BurstControllerConfig(
            d_min=1,
            d_max=min(15, cfg.tree_max_nodes - 1) if cfg.tree_max_nodes > 1 else 1,
        )
        self.burst_controller = AdaptiveBurstController(
            hw=self.hw_profile,
            cfg=burst_cfg,
            initial_hit_rate=0.96,
            initial_alpha=0.76,
        )
        if cfg.tree_lambda_io is not None:
            self.tree_pruner = CacheGuidedTreePruner(
                lambda_io=cfg.tree_lambda_io,
                mb_per_expert=self.hw_profile.mb_per_expert,
                max_nodes=cfg.tree_max_nodes,
            )
        else:
            self.tree_pruner = CacheGuidedTreePruner.calibrated_for_hardware(
                hw=self.hw_profile,
                max_nodes=cfg.tree_max_nodes,
            )
        self.tree_router = TreeBatchUnionRouter(
            anchor_scale=cfg.tree_anchor_scale,
            depth_slope=cfg.tree_depth_slope,
            max_depth_scale=cfg.tree_max_depth_scale,
            confidence_beta=cfg.tree_confidence_beta,
            batch_union=cfg.batch_union,
        )

        # Runtime state & counters
        self.step_count: int = 0
        self._sam_triggers: int = 0
        self._total_slots_moved: int = 0
        self._cum_hits: int = 0
        self._cum_refs: int = 0
        self._last_hit_rate: float = 1.0
        self._last_proposal: Optional[DraftProposal] = None
        self._last_scores_or_logits: Optional[List[np.ndarray]] = None
        self._last_biases: Optional[List[Optional[np.ndarray]]] = None
        self._last_slot_tables: Optional[List[np.ndarray]] = None

    # -----------------------------------------------------------------------
    # Properties & Controls
    # -----------------------------------------------------------------------

    @property
    def capacities(self) -> np.ndarray:
        """Current integer per-layer resident capacities (exact sum == total_slots)."""
        return self._capacities.copy()

    @property
    def deltas(self) -> np.ndarray:
        """Current per-layer base cold penalties."""
        if not self.enabled:
            return np.zeros(self.n_layers, dtype=np.float64)
        return self._deltas.copy()

    def set_enabled(self, enabled: bool) -> None:
        """Toggle LuckyRoute ON/OFF dynamically (OFF guarantees 0.0-ULP identity)."""
        self.enabled = bool(enabled)

    def get_cold_penalty_vector(self, layer_idx: int, slot_table: Optional[np.ndarray] = None) -> np.ndarray:
        """Return per-expert base cold penalty vector ``[E] float32`` for ``layer_idx``."""
        if not self.enabled:
            return np.zeros(self.n_experts, dtype=np.float32)
        l = int(layer_idx)  # noqa: E741
        # Empty-Slot Exact Warmup Guard: while cache has unoccupied slots, enforce 0.0 penalty
        if self.cfg.empty_slot_exact_warmup:
            if slot_table is not None:
                st = np.asarray(slot_table)
                n_res = int(np.sum(st)) if st.dtype == np.bool_ else int(np.sum(st >= 0))
            else:
                n_res = int(self.clique_cache.res_count[l])
            if n_res < int(self._capacities[l]):
                return np.zeros(self.n_experts, dtype=np.float32)
        d = float(self._deltas[l])
        return np.full(self.n_experts, np.float32(max(d, 0.0)), dtype=np.float32)

    def warm_cache_from_counts(self, expert_counts: Sequence[np.ndarray]) -> None:
        """Pre-populate resident cache slots from initial expert counts (optional warmup)."""
        if len(expert_counts) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(expert_counts)}")
        for l in range(self.n_layers):  # noqa: E741
            cnt = np.asarray(expert_counts[l], dtype=np.float64).ravel()
            cap = int(self._capacities[l])
            self.clique_cache.resident[l, :] = False
            self.clique_cache.res_count[l] = 0
            if cap > 0:
                order = np.argsort(-cnt, kind="mergesort")[:cap]
                self.clique_cache.resident[l, order] = True
                self.clique_cache.res_count[l] = int(order.size)
                self.clique_cache.crf[l, order] = np.maximum(cnt[order].astype(np.float32), np.float32(1.0))
                self.clique_cache.last_used[l, order] = 0
            if self.online_controller is not None:
                self.online_controller.online_counts[l] = cnt.copy()

    def ingest_context(self, tokens: Sequence[int]) -> None:
        """Index prompt or repository tokens into the Suffix Automaton drafter."""
        if tokens:
            self.sam_drafter.ingest(tokens)
