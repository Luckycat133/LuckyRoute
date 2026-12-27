from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore
except ImportError:
    mx = None  # type: ignore

from luckyroute._unified_engine import (
    CommitSpineResult,
    UnifiedTelemetrySnapshot,
    VerifyBatchRoutingResult,
    route_exact_identity_scores_numpy,
    route_exact_identity_softmax_numpy,
    route_unified_tree_entropy_batch_union_numpy,
)
from luckyroute.burst_spec import CacheGuidedTreePruner, DraftTreeNode, PrunedTreePlan, TreeBatchUnionRouter, make_branch_confidence_scale, make_tree_depth_scale, predict_node_cold_experts_from_head2
from luckyroute.dynamic_router import compute_entropy_concentration_gate, compute_softmax_entropy_gate
from luckyroute.online_luckyroute import hamilton_round_capacities, project_box_simplex_kl

class _UnifiedEngineRoutingMixin:
    def route_single_layer(
        self,
        layer_idx: int,
        scores_or_logits: np.ndarray,
        slot_table: Optional[np.ndarray] = None,
        bias: Optional[np.ndarray] = None,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        route_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route one layer's token/tree verify batch with strict invariants."""
        l = int(layer_idx)  # noqa: E741
        r_scale = self.cfg.route_scale if route_scale is None else float(route_scale)
        st = self.clique_cache.get_slot_table(l) if slot_table is None else np.asarray(slot_table)

        if not self.enabled:
            if self.cfg.router_space == "softmax":
                return route_exact_identity_softmax_numpy(
                    scores_or_logits, topk=self.topk, norm_topk_prob=self.cfg.norm_topk_prob
                )
            b_vec = (
                np.zeros(self.n_experts, dtype=np.float32)
                if bias is None
                else np.asarray(bias, dtype=np.float32)
            )
            return route_exact_identity_scores_numpy(
                scores_or_logits, b_vec, topk=self.topk, route_scale=r_scale
            )

        cold_pen = self.get_cold_penalty_vector(l, slot_table=st)
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        nb = 1 if arr.ndim == 1 else int(arr.shape[0])

        # Tree-aware depth & branch confidence scales in burst_co_design mode
        if self.cfg.mode == "burst_co_design":
            nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
            ds = self.tree_router.depth_scale
            bw = (
                np.ones(nb, dtype=np.float32)
                if path_probs is None
                else make_branch_confidence_scale(path_probs, confidence_beta=self.cfg.tree_confidence_beta)
            )
        else:
            nd = np.arange(nb, dtype=np.uint32)
            ds = make_tree_depth_scale(
                max_depth=max(16, nb + 1),
                anchor_scale=0.85 if nb > 1 else 1.0,
                depth_slope=0.15 if nb > 1 else 0.0,
                max_scale=2.25,
            )
            bw = np.ones(nb, dtype=np.float32)

        return route_unified_tree_entropy_batch_union_numpy(
            scores_or_logits=arr,
            cold_pen=cold_pen,
            slot_table=st,
            topk=self.topk,
            router_space=self.cfg.router_space,
            bias=bias,
            node_depth=nd,
            depth_scale=ds,
            branch_weight=bw,
            rank_scale=self._rank_scales[l],
            gate_cfg=self.gate_cfg,
            use_entropy_gating=self.cfg.use_entropy_gating,
            route_scale=r_scale,
            norm_topk_prob=self.cfg.norm_topk_prob,
            batch_union=self.cfg.batch_union,
        )

    def route_verify_batch(
        self,
        layer_scores_or_logits: Sequence[np.ndarray],
        proposal: Optional[DraftProposal] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        slot_tables: Optional[Sequence[np.ndarray]] = None,
        zeroshot_gate_scores: Optional[Sequence[Optional[np.ndarray]]] = None,
        update_cache: bool = True,
    ) -> VerifyBatchRoutingResult:
        """Route a full verify batch across all ``n_layers`` and update cache/prefetch state."""
        if len(layer_scores_or_logits) != self.n_layers:
            raise ValueError(
                f"Expected {self.n_layers} layers of scores/logits, got {len(layer_scores_or_logits)}"
            )

        prop = proposal if proposal is not None else self._last_proposal
        depths = prop.depths if prop is not None else None
        path_probs = prop.path_probs if prop is not None else None

        layer_indices: List[np.ndarray] = []
        layer_weights: List[np.ndarray] = []
        cold_union_per_layer: List[int] = []
        refs_per_layer: List[int] = []
        used_slot_tables: List[np.ndarray] = []
        warmup_exact_layers = 0

        for l in range(self.n_layers):  # noqa: E741
            arr = np.asarray(layer_scores_or_logits[l], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            b_l = None if layer_biases is None else layer_biases[l]
            st_l = (
                self.clique_cache.get_slot_table(l)
                if slot_tables is None
                else np.asarray(slot_tables[l])
            )
            used_slot_tables.append(st_l)
            in_ram = st_l.astype(bool) if st_l.dtype == np.bool_ else (st_l >= 0)
            if self.enabled and self.cfg.empty_slot_exact_warmup and int(np.sum(in_ram)) < int(self._capacities[l]):
                warmup_exact_layers += 1

            idx_l, w_l = self.route_single_layer(
                layer_idx=l,
                scores_or_logits=arr,
                slot_table=st_l,
                bias=b_l,
                depths=depths,
                path_probs=path_probs,
            )
            layer_indices.append(idx_l)
            layer_weights.append(w_l)

            uniq = np.unique(idx_l.reshape(-1))
            n_refs = int(uniq.size)
            n_cold = int(np.sum(~in_ram[uniq]))
            refs_per_layer.append(n_refs)
            cold_union_per_layer.append(n_cold)

        prefetched_by_layer: List[List[int]] = [[] for _ in range(self.n_layers)]
        if update_cache and self.enabled:
            _, _, prefetched_by_layer = self.clique_cache.step_token(
                layer_experts=layer_indices,
                zeroshot_gate_scores=zeroshot_gate_scores,
            )

        total_cold = int(sum(cold_union_per_layer))
        total_refs = int(sum(refs_per_layer))
        hit_rate = 1.0 - (float(total_cold) / float(max(total_refs, 1)))
        self._last_hit_rate = hit_rate
        self._cum_hits += max(0, total_refs - total_cold)
        self._cum_refs += total_refs

        # Cache batch tensors for optional online controller update on commit
        self._last_scores_or_logits = [
            np.asarray(x, dtype=np.float32) for x in layer_scores_or_logits
        ]
        self._last_biases = (
            None
            if layer_biases is None
            else [None if b is None else np.asarray(b, dtype=np.float32) for b in layer_biases]
        )
        self._last_slot_tables = used_slot_tables

        return VerifyBatchRoutingResult(
            layer_indices=layer_indices,
            layer_weights=layer_weights,
            cold_union_per_layer=cold_union_per_layer,
            refs_per_layer=refs_per_layer,
            total_cold_union=total_cold,
            total_refs=total_refs,
            hit_rate=hit_rate,
            prefetched_by_layer=prefetched_by_layer,
            exact_identity=(not self.enabled),
            warmup_exact_layers=warmup_exact_layers,
        )

    # -----------------------------------------------------------------------
    # Lifecycle Step 3 & 4: Commit Accepted Spine & Rebalance Capacities
    # -----------------------------------------------------------------------

    def rebalance_capacities(self, force: bool = False) -> Tuple[np.ndarray, int, int]:
        """Synchronize integer capacities from online Primal-Dual controller to cache.

        Enforces exact slot conservation ``sum(C_L) == total_slots`` and box bounds
        ``cap_lo <= C_L <= cap_hi``. Returns ``(capacities, slots_moved, evictions)``.
        """
        if not self.enabled or self.online_controller is None:
            return self._capacities.copy(), 0, 0

        if force:
            cand = hamilton_round_capacities(
                self.online_controller.c_cont,
                self.cfg.total_slots,
                self.cfg.cap_lo,
                self.cfg.cap_hi,
            )
            self.online_controller.caps = cand
        else:
            cand = self.online_controller.caps.copy()

        diff = np.abs(cand - self._capacities)
        slots_moved = int(np.sum(diff) // 2)
        evictions = 0
        if slots_moved > 0 or force:
            self._capacities = cand
            self._total_slots_moved += slots_moved
            evictions = self.clique_cache.resize_capacities(self._capacities.tolist())

        assert int(np.sum(self._capacities)) == int(self.cfg.total_slots), (
            f"Slot conservation violated: {int(np.sum(self._capacities))} != {self.cfg.total_slots}"
        )
        return self._capacities.copy(), slots_moved, evictions

    def commit_accepted_spine(
        self,
        accepted_tokens: Sequence[int],
        proposed_draft_len: Optional[int] = None,
        layer_scores_or_logits: Optional[Sequence[np.ndarray]] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        layer_h_norms: Optional[Sequence[Optional[float]]] = None,
        auto_rebalance: bool = True,
    ) -> CommitSpineResult:
        """Commit verified accepted tokens, update SAM/Burst/Online controllers, and rebalance."""
        acc_tuple = tuple(int(t) for t in accepted_tokens)
        n_acc = len(acc_tuple)

        # Feed accepted tokens into Suffix Automaton (keeps SAM synced with generation)
        if self.cfg.use_sam_drafter and acc_tuple:
            self.sam_drafter.ingest(acc_tuple)

        d_prop = (
            int(proposed_draft_len)
            if proposed_draft_len is not None
            else (self._last_proposal.draft_len if self._last_proposal is not None else max(n_acc - 1, 1))
        )
        # Accepted draft tokens exclude the guaranteed anchor token
        draft_accepted = max(0, n_acc - 1)
        obs_alpha = float(np.clip(draft_accepted / float(max(d_prop, 1)), 0.05, 0.995))

        if self.enabled:
            self.burst_controller.observe(
                observed_hit_rate=self._last_hit_rate,
                observed_accept_rate=obs_alpha,
            )

        rebalanced = False
        slots_moved = 0
        evictions = 0

        if self.enabled and self.online_controller is not None:
            scores_src = (
                layer_scores_or_logits
                if layer_scores_or_logits is not None
                else self._last_scores_or_logits
            )
            biases_src = layer_biases if layer_biases is not None else self._last_biases
            if scores_src is not None:
                res_masks = [self.clique_cache.get_resident_mask(l) for l in range(self.n_layers)]  # noqa: E741
                self.online_controller.step_update(
                    layer_scores_or_logits=scores_src,
                    layer_biases=biases_src,
                    layer_resident_masks=res_masks,
                    layer_h_norms=layer_h_norms,
                    use_entropy_gate=self.cfg.use_entropy_gating,
                )
                self._deltas = self.online_controller.deltas.copy()
                if auto_rebalance:
                    _, slots_moved, evictions = self.rebalance_capacities(force=False)
                    rebalanced = slots_moved > 0

        self.step_count += 1
        return CommitSpineResult(
            accepted_tokens=acc_tuple,
            accepted_count=n_acc,
            observed_accept_rate=obs_alpha,
            rebalanced=rebalanced,
            slots_moved=slots_moved,
            evictions_on_resize=evictions,
            step_count=self.step_count,
        )

    # -----------------------------------------------------------------------
    # Lifecycle Step 5: Telemetry Snapshot
    # -----------------------------------------------------------------------

    def telemetry_snapshot(self) -> UnifiedTelemetrySnapshot:
        """Return a complete, JSON-serializable runtime telemetry snapshot."""
        mean_hr = float(self._cum_hits) / float(max(self._cum_refs, 1)) if self._cum_refs > 0 else 1.0
        regret = (
            self.online_controller.regret_bound_certificate()
            if self.online_controller is not None
            else None
        )
        return UnifiedTelemetrySnapshot(
            model_name=self.cfg.model_name,
            mode=self.cfg.mode,
            enabled=self.enabled,
            step_count=self.step_count,
            total_slots=int(self.cfg.total_slots),
            allocated_slots=int(np.sum(self._capacities)),
            capacities=tuple(int(c) for c in self._capacities),
            deltas=tuple(round(float(d), 6) for d in self.deltas),
            mean_hit_rate=mean_hr,
            ema_hit_rate=float(self.burst_controller.ema_hit_rate),
            ema_accept_rate=float(self.burst_controller.ema_alpha),
            current_draft_len=int(self.burst_controller.current_d),
            sam_triggers=self._sam_triggers,
            total_slots_moved=self._total_slots_moved,
            total_prefetches_issued=int(self.clique_cache.stats.prefetches_issued),
            prefetch_immediate_precision=float(self.clique_cache.stats.prefetch_immediate_precision),
            prefetch_window_precision=float(self.clique_cache.stats.prefetch_window_precision),
            clique_switch_events=int(self.clique_cache.stats.switch_events),
            clique_memory_bytes=int(self.clique_cache.tracker.memory_bytes),
            regret_certificate=regret,
        )

def _to_numpy_f32(arr: Any) -> Tuple[np.ndarray, bool]:
    """Convert NumPy or duck-typed MLX array to float32 NumPy without importing MLX."""
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float32, copy=False), False
    return np.asarray(arr, dtype=np.float32), True


def _to_numpy_slot_table(slots_obj: Any) -> np.ndarray:
    """Extract live [E] slot table from oMLX `_slot_table_mx`, `cache.map`, or array."""
    if isinstance(slots_obj, np.ndarray):
        return slots_obj
    st = getattr(slots_obj, "_slot_table_mx", None)
    if st is None:
        st = getattr(slots_obj, "map", None)
    if st is None:
        st = slots_obj
    return np.asarray(st)


class OMLXUnifiedAdapter:
    """Drop-in adapter exposing ``UnifiedLuckyRouteEngine`` to an ``omlx`` runtime.

    Mirrors the routing interface of ``luckyroute.omlx_plugin.HotRouteRuntime``
    while adding speculative tree proposal, online Primal-Dual rebalancing, and
    cross-layer clique prefetch hooks. Safe on pure CPU (zero MLX import unless
    an MLX array is explicitly supplied at call time).
    """

    def __init__(
        self,
        engine: UnifiedLuckyRouteEngine,
        target_runtime: Optional[Any] = None,
        attr_name: str = "luckyroute_unified",
    ) -> None:
        self.engine = engine
        self._target_runtime = target_runtime
        self._attr_name = attr_name
        self._had_prev_attr = False
        self._prev_attr_val: Any = None
        if target_runtime is not None:
            self._had_prev_attr = hasattr(target_runtime, attr_name)
            if self._had_prev_attr:
                self._prev_attr_val = getattr(target_runtime, attr_name)
            setattr(target_runtime, attr_name, self)

    @property
    def attached(self) -> bool:
        return (
            self._target_runtime is not None
            and getattr(self._target_runtime, self._attr_name, None) is self
        )

    def detach(self) -> None:
        """Detach cleanly from the target runtime with zero residual side effects."""
        if self._target_runtime is None:
            return
        if self._had_prev_attr:
            setattr(self._target_runtime, self._attr_name, self._prev_attr_val)
        elif hasattr(self._target_runtime, self._attr_name):
            delattr(self._target_runtime, self._attr_name)
        self._target_runtime = None

    def get_layer_capacities(self) -> List[int]:
        """Return live per-layer Head 0 slot capacities for oMLX SlotCache allocation."""
        return [int(c) for c in self.engine.capacities]

    def get_cold_penalty_vec(self, layer_idx: int, slots_obj: Any = None) -> np.ndarray:
        st = None if slots_obj is None else _to_numpy_slot_table(slots_obj)
        return self.engine.get_cold_penalty_vector(layer_idx, slot_table=st)

    def propose_speculative_step(
        self,
        context_tail: Sequence[int],
        mtp_step_alphas: Optional[Sequence[float]] = None,
        mtp_draft_tokens: Optional[Sequence[int]] = None,
        candidate_nodes: Optional[Sequence[DraftTreeNode]] = None,
        head2_pred_scores: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        return self.engine.propose_draft_tree(
            context_tail=context_tail,
            mtp_step_alphas=mtp_step_alphas,
            mtp_draft_tokens=mtp_draft_tokens,
            candidate_nodes=candidate_nodes,
            head2_pred_scores=head2_pred_scores,
        )

    def route_scores(
        self,
        layer_idx: int,
        scores: Any,
        base_bias: Any,
        slots_obj: Any,
        topk: int,
        route_scale: float = 1.0,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
    ) -> Tuple[Any, Any]:
        """Score+bias layer routing compatible with DeepSeek/GLM/Mistral decode_moe."""
        sc_np, was_foreign = _to_numpy_f32(scores)
        bias_np, _ = _to_numpy_f32(base_bias)
        st_np = _to_numpy_slot_table(slots_obj)
        idx, w = self.engine.route_single_layer(
            layer_idx=layer_idx,
            scores_or_logits=sc_np,
            slot_table=st_np,
            bias=bias_np,
            depths=depths,
            path_probs=path_probs,
            route_scale=route_scale,
        )
        if was_foreign and type(scores).__module__.startswith("mlx"):
            import mlx.core as mx

            return mx.array(idx), mx.array(w)
        return idx, w

    def route_softmax(
        self,
        layer_idx: int,
        logits: Any,
        slots_obj: Any,
        topk: int,
        norm_topk_prob: bool = True,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
    ) -> Tuple[Any, Any]:
        """Logit-space softmax layer routing compatible with Qwen4 MoE."""
        lg_np, was_foreign = _to_numpy_f32(logits)
        st_np = _to_numpy_slot_table(slots_obj)
        idx, w = self.engine.route_single_layer(
            layer_idx=layer_idx,
            scores_or_logits=lg_np,
            slot_table=st_np,
            bias=None,
            depths=depths,
            path_probs=path_probs,
        )
        if was_foreign and type(logits).__module__.startswith("mlx"):
            import mlx.core as mx

            return mx.array(idx), mx.array(w)
        return idx, w

    def commit_speculative_step(
        self,
        accepted_tokens: Sequence[int],
        proposed_draft_len: Optional[int] = None,
        layer_scores_or_logits: Optional[Sequence[np.ndarray]] = None,
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> CommitSpineResult:
        return self.engine.commit_accepted_spine(
            accepted_tokens=accepted_tokens,
            proposed_draft_len=proposed_draft_len,
            layer_scores_or_logits=layer_scores_or_logits,
            layer_biases=layer_biases,
        )

    def telemetry_snapshot(self) -> UnifiedTelemetrySnapshot:
        return self.engine.telemetry_snapshot()


def attach_to_omlx_runtime(
    engine: UnifiedLuckyRouteEngine,
    runtime_or_model: Optional[Any] = None,
    attr_name: str = "luckyroute_unified",
) -> OMLXUnifiedAdapter:
    """Attach a ``UnifiedLuckyRouteEngine`` to an ``omlx`` runtime or model handle.

    Safe to call on CPU (no GPU/MLX execution). If ``runtime_or_model`` exposes
    a ``set_layer_capacities`` method, initializes its per-layer slot capacities
    immediately under exact slot conservation.
    """
    adapter = OMLXUnifiedAdapter(
        engine=engine,
        target_runtime=runtime_or_model,
        attr_name=attr_name,
    )
    if runtime_or_model is not None and hasattr(runtime_or_model, "set_layer_capacities"):
        setter = getattr(runtime_or_model, "set_layer_capacities")
        if callable(setter):
            setter(adapter.get_layer_capacities())
    return adapter
