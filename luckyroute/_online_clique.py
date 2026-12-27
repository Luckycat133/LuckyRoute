from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

@dataclass(frozen=True)
class CoActivationCliqueConfig:
    """Configuration for `OnlineCoActivationTracker` and `CoActivationCliqueCache`."""

    n_layers: int
    n_experts: int
    topk: int
    top_b_edges: int = 16  # Sparse heavy-hitter successor slots tracked per expert (O(1) memory/step)
    track_horizon2: bool = True  # Also track 2-hop cliques L -> L+2
    edge_decay: float = 0.96  # Per-activation EMA decay on source expert u (retains dormant topic highways!)
    dirichlet_kappa: float = 3.0  # Empirical-Bayes shrinkage preventing noisy 1/1 prefetches
    lrfu_gamma: float = 0.96  # LRFU recency decay on log-compressed frequency (~17-token half-life)
    switch_gamma: float = 0.86  # Accelerated recency decay during detected topic switches
    clique_fast_gamma: float = 0.90  # Short-horizon active-clique EMA (~6.5-token half-life)
    clique_evict_weight: float = 0.85  # Protection strength for upstream active-clique support
    switch_boost_mult: float = 2.0  # Extra clique protection when a topic switch is detected
    switch_miss_ratio: float = 1.35  # Trigger switch boost when short-window miss > ratio * long-window
    prefetch_k: int = 2  # Max cold experts prefetched per layer per step (0 disables prefetch)
    prefetch_threshold: float = 0.50  # Min Empirical-Bayes Noisy-OR probability to trigger prefetch
    horizon2_weight: float = 0.35  # Blend weight for 2-hop clique support in prefetching


class OnlineCoActivationTracker:
    """O(1)-per-step Sparse Top-B Cross-Layer Markov Co-Activation Graph.

    Stores for each layer pair ``(L -> L+1)`` (and optionally ``L -> L+2``) ONLY
    the ``B`` heaviest co-activated downstream experts per source expert ``u``:
      - ``dst_ids[L, u, 0..B-1]`` (`int16`): downstream expert IDs (`-1` if empty)
      - ``dst_w[L, u, 0..B-1]`` (`float32`): lazily decayed co-activation weights
      - ``row_w[L, u]`` (`float32`): lazily decayed source expert activation count
      - ``row_ts[L, u]`` (`int32`): last update step for O(1) lazy exponential decay!

    Memory footprint for 40 layers x 384 experts x B=16:
        40 * 384 * 16 * (2 + 4) bytes = 1.47 MB total (~37 KB/layer, 20x smaller than Head 2!).
    Time complexity per token per layer: O(k * B) = O(1) independent of E!
    """

    def __init__(self, cfg: CoActivationCliqueConfig) -> None:
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.top_b = max(1, int(cfg.top_b_edges))
        self.edge_decay = float(cfg.edge_decay)
        self.kappa = float(cfg.dirichlet_kappa)

        n_h1 = max(self.n_layers - 1, 0)
        self.h1_ids = np.full((n_h1, self.n_experts, self.top_b), -1, dtype=np.int16)
        self.h1_w = np.zeros((n_h1, self.n_experts, self.top_b), dtype=np.float32)
        self.h1_row_w = np.zeros((n_h1, self.n_experts), dtype=np.float32)
        self.h1_row_ts = np.zeros((n_h1, self.n_experts), dtype=np.int32)

        self.track_h2 = bool(cfg.track_horizon2) and self.n_layers >= 3
        n_h2 = max(self.n_layers - 2, 0) if self.track_h2 else 0
        self.h2_ids = np.full((n_h2, self.n_experts, self.top_b), -1, dtype=np.int16)
        self.h2_w = np.zeros((n_h2, self.n_experts, self.top_b), dtype=np.float32)
        self.h2_row_w = np.zeros((n_h2, self.n_experts), dtype=np.float32)
        self.h2_row_ts = np.zeros((n_h2, self.n_experts), dtype=np.int32)

    @property
    def memory_bytes(self) -> int:
        """Exact byte footprint of all sparse co-activation tables."""
        tot = (
            self.h1_ids.nbytes
            + self.h1_w.nbytes
            + self.h1_row_w.nbytes
            + self.h1_row_ts.nbytes
        )
        if self.track_h2:
            tot += (
                self.h2_ids.nbytes
                + self.h2_w.nbytes
                + self.h2_row_w.nbytes
                + self.h2_row_ts.nbytes
            )
        return int(tot)

    def _update_edge_table(
        self,
        ids: np.ndarray,
        weights: np.ndarray,
        row_w: np.ndarray,
        row_ts: np.ndarray,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        dst_experts: Sequence[int] | np.ndarray,
        step: int,
    ) -> None:
        """O(k * B) per-activation EMA Heavy-Hitter update for one layer pair.

        Decays source expert ``u`` ONLY when ``u`` is activated (NOT on wall-clock idle
        steps), preventing catastrophic forgetting of dormant topic highways across long
        multi-domain switches while staying O(1) and adaptive to drift.
        """
        dst_list = [int(d) for d in dst_experts]
        decay = np.float32(self.edge_decay)
        b_cap = self.top_b
        for u_raw in src_experts:
            u = int(u_raw)
            row_w[src_layer, u] = row_w[src_layer, u] * decay + np.float32(1.0)
            weights[src_layer, u] *= decay
            row_ts[src_layer, u] = step

            row_ids = ids[src_layer, u]
            row_ws = weights[src_layer, u]
            for d in dst_list:
                # Linear scan over tiny B (<=16) fits in 1 cache line!
                hit_slot = -1
                empty_slot = -1
                min_slot = 0
                min_w = float(row_ws[0])
                for s in range(b_cap):
                    cid = int(row_ids[s])
                    if cid == d:
                        hit_slot = s
                        break
                    if cid < 0 and empty_slot < 0:
                        empty_slot = s
                    w_s = float(row_ws[s])
                    if w_s < min_w:
                        min_w = w_s
                        min_slot = s
                if hit_slot >= 0:
                    row_ws[hit_slot] += np.float32(1.0)
                elif empty_slot >= 0:
                    row_ids[empty_slot] = np.int16(d)
                    row_ws[empty_slot] = np.float32(1.0)
                else:
                    if min_w <= 1.0:
                        row_ids[min_slot] = np.int16(d)
                        row_ws[min_slot] = np.float32(1.0)
                    else:
                        row_ws[min_slot] -= np.float32(0.5)

    def update(
        self,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        dst_experts: Sequence[int] | np.ndarray,
        step: int,
        horizon: int = 1,
    ) -> None:
        """Record co-activation from `src_layer` -> `src_layer + horizon` at `step`."""
        if horizon == 1:
            if 0 <= src_layer < self.n_layers - 1:
                self._update_edge_table(
                    self.h1_ids, self.h1_w, self.h1_row_w, self.h1_row_ts,
                    src_layer, src_experts, dst_experts, step,
                )
        elif horizon == 2 and self.track_h2:
            if 0 <= src_layer < self.n_layers - 2:
                self._update_edge_table(
                    self.h2_ids, self.h2_w, self.h2_row_w, self.h2_row_ts,
                    src_layer, src_experts, dst_experts, step,
                )

    def _noisy_or_from_table(
        self,
        ids: np.ndarray,
        weights: np.ndarray,
        row_w: np.ndarray,
        row_ts: np.ndarray,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        step: int,
    ) -> Dict[int, float]:
        """Compute Empirical-Bayes Dirichlet-shrunk Noisy-OR probabilities in O(k * B).

        Returns sparse dict `{dst_expert: P_OR(dst | src_experts)}` for all nonzero candidates.
        """
        log_not_p: Dict[int, float] = {}
        kappa = self.kappa
        b_cap = self.top_b

        for u_raw in src_experts:
            u = int(u_raw)
            rw = float(row_w[src_layer, u])
            if rw <= 1e-9:
                continue
            denom = rw + kappa
            row_ids = ids[src_layer, u]
            row_ws = weights[src_layer, u]
            for s in range(b_cap):
                d = int(row_ids[s])
                if d < 0:
                    continue
                p_u = float(row_ws[s]) / denom
                if p_u <= 1e-6:
                    continue
                p_c = min(p_u, 0.999)
                log_not_p[d] = log_not_p.get(d, 0.0) + math.log(1.0 - p_c)

        return {d: 1.0 - math.exp(lp) for d, lp in log_not_p.items()}

    def predict_downstream_probs(
        self,
        dst_layer: int,
        prev1_experts: Optional[Sequence[int] | np.ndarray],
        step: int,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[int, float]:
        """Predict downstream expert activation probabilities at `dst_layer` via Noisy-OR.

        Blends 1-hop (`dst_layer - 1 -> dst_layer`) and optional 2-hop
        (`dst_layer - 2 -> dst_layer`) clique probabilities in O(k * B).
        """
        probs: Dict[int, float] = {}
        if prev1_experts is not None and 1 <= dst_layer < self.n_layers:
            probs = self._noisy_or_from_table(
                self.h1_ids, self.h1_w, self.h1_row_w, self.h1_row_ts,
                dst_layer - 1, prev1_experts, step,
            )
        if (
            self.track_h2
            and prev2_experts is not None
            and 2 <= dst_layer < self.n_layers
            and self.cfg.horizon2_weight > 0.0
        ):
            p2 = self._noisy_or_from_table(
                self.h2_ids, self.h2_w, self.h2_row_w, self.h2_row_ts,
                dst_layer - 2, prev2_experts, step,
            )
            w2 = float(self.cfg.horizon2_weight)
            for d, pv in p2.items():
                p1 = probs.get(d, 0.0)
                # Noisy-OR fusion of 1-hop and attenuated 2-hop clique support
                probs[d] = 1.0 - (1.0 - p1) * (1.0 - w2 * pv)
        return probs

    def upstream_clique_support_vector(
        self,
        dst_layer: int,
        upstream_activity: np.ndarray,
        step: int,
        active_thresh: float = 0.05,
    ) -> np.ndarray:
        """Compute per-expert clique support at `dst_layer` from active upstream experts in `dst_layer - 1`."""
        sup = np.zeros(self.n_experts, dtype=np.float32)
        if dst_layer <= 0 or dst_layer >= self.n_layers:
            return sup
        src_l = dst_layer - 1
        nz = np.flatnonzero(upstream_activity > active_thresh)
        if nz.size == 0:
            return sup
        w_sum = float(np.sum(upstream_activity[nz]))
        if w_sum <= 1e-8:
            return sup
        decay = self.edge_decay  # noqa: F841
        kappa = self.kappa
        b_cap = self.top_b
        for u_raw in nz:
            u = int(u_raw)
            w_u = float(upstream_activity[u]) / w_sum
            rw = float(self.h1_row_w[src_l, u])
            if rw <= 1e-9:
                continue
            denom = rw + kappa
            row_ids = self.h1_ids[src_l, u]
            row_ws = self.h1_w[src_l, u]
            for s in range(b_cap):
                d = int(row_ids[s])
                if d < 0:
                    continue
                sup[d] += np.float32(w_u * float(row_ws[s]) / denom)
        return sup

    def hybrid_prefetch_scores(
        self,
        dst_layer: int,
        prev1_experts: Sequence[int] | np.ndarray,
        step: int,
        zeroshot_gate_scores: Optional[np.ndarray] = None,
        markov_weight: float = 0.45,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
    ) -> np.ndarray:
        """Blend zero-shot router lookahead (`x_L @ W_{L+1}^T`) with online Markov Noisy-OR.

        Requires ZERO learned parameters while boosting shallow & mid-layer prefetch F1.
        """
        m_probs = self.predict_downstream_probs(
            dst_layer=dst_layer,
            prev1_experts=prev1_experts,
            step=step,
            prev2_experts=prev2_experts,
        )
        m_vec = np.zeros(self.n_experts, dtype=np.float32)
        for d, pv in m_probs.items():
            m_vec[d] = np.float32(pv)
        if zeroshot_gate_scores is None:
            return m_vec
        zs = np.asarray(zeroshot_gate_scores, dtype=np.float32).ravel()
        if zs.size != self.n_experts:
            raise ValueError(f"zeroshot_gate_scores size {zs.size} != n_experts {self.n_experts}")
        # Min-max normalize zero-shot scores into [0, 1] before convex fusion
        z_lo = float(np.min(zs))
        z_hi = float(np.max(zs))
        z_norm = (zs - z_lo) / max(z_hi - z_lo, 1e-6)
        mw = float(np.clip(markov_weight, 0.0, 1.0))
        return ((1.0 - mw) * z_norm + mw * m_vec).astype(np.float32)


@dataclass
class CliqueCacheStats:
    """Cumulative telemetry counters for `CoActivationCliqueCache`."""

    total_refs: int = 0
    demand_misses: int = 0
    prefetches_issued: int = 0
    prefetch_immediate_hits: int = 0
    prefetch_window_hits: int = 0
    evictions: int = 0
    switch_events: int = 0

    @property
    def demand_miss_rate(self) -> float:
        return self.demand_misses / max(self.total_refs, 1)

    @property
    def prefetch_immediate_precision(self) -> float:
        return self.prefetch_immediate_hits / max(self.prefetches_issued, 1)

    @property
    def prefetch_window_precision(self) -> float:
        return self.prefetch_window_hits / max(self.prefetches_issued, 1)


class CoActivationCliqueCache:
    """Cross-Layer Co-Activation Clique Eviction & Zero-Param Prefetch Cache.

    Protects experts belonging to active multi-layer cliques from premature eviction
    and prefetches correlated downstream cold experts at zero learned parameters.
    Supports dynamic per-layer capacity resizing from `OnlineSelfCalibratingLuckyRoute`.
    """

    name: str = "CoActivationCliqueCache"

    def __init__(
        self,
        cfg: CoActivationCliqueConfig,
        capacities: Sequence[int],
        prefetch_window_horizon: int = 16,
    ) -> None:
        if len(capacities) != cfg.n_layers:
            raise ValueError(f"Expected {cfg.n_layers} capacities, got {len(capacities)}")
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.capacities = np.asarray(capacities, dtype=np.int64).copy()
        self.prefetch_window_horizon = max(1, int(prefetch_window_horizon))

        self.tracker = OnlineCoActivationTracker(cfg)
        self.resident = np.zeros((self.n_layers, self.n_experts), dtype=bool)
        self.res_count = np.zeros(self.n_layers, dtype=np.int64)
        self.last_used = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.crf = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.act_fast = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)

        # Prefetch tracking: pin step (protects intra-step) and unused prefetch window stamp
        self.pf_pin_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.pf_pending_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)

        # Online topic-switch detector per layer (short vs long miss EMA)
        self._miss_ema_short = np.full(self.n_layers, 0.15, dtype=np.float64)
        self._miss_ema_long = np.full(self.n_layers, 0.15, dtype=np.float64)
        self.step = 0
        self.stats = CliqueCacheStats()

    def get_resident_mask(self, layer_idx: int) -> np.ndarray:
        """Return boolean resident mask `[E]` for `layer_idx`."""
        return self.resident[int(layer_idx)]

    def get_slot_table(self, layer_idx: int) -> np.ndarray:
        """Return int32 slot table (`>= 0` resident, `-1` cold) compatible with `dynamic_router`."""
        mask = self.resident[int(layer_idx)]
        table = np.full(self.n_experts, -1, dtype=np.int32)
        idx = np.flatnonzero(mask)
        table[idx] = np.arange(idx.size, dtype=np.int32)
        return table

    def _eviction_scores(self, layer_idx: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
        """Compute retention scores for all resident experts at `layer_idx` (lower -> evict first).

        Uses log-compressed recency-frequency ``log1p(crf) * gamma_eff^dt`` (so stale
        high-frequency experts from an abandoned topic cannot starve newly active experts),
        amplified by upstream active-clique support and intra-step prefetch pinning.
        """
        l = int(layer_idx)  # noqa: E741
        res_idx = np.flatnonzero(self.resident[l])
        if res_idx.size == 0:
            return res_idx, np.empty(0, dtype=np.float32)

        in_switch = self._miss_ema_short[l] > self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
        dt = np.maximum(step - self.last_used[l, res_idx], 0).astype(np.float32)
        gamma_eff = np.float32(self.cfg.switch_gamma if in_switch else self.cfg.lrfu_gamma)
        # Log-compressed LRFU: prevents stale-topic frequency domination while preserving hot experts
        base = np.log1p(np.maximum(self.crf[l, res_idx], np.float32(0.0))) * np.power(gamma_eff, dt)

        # Upstream active-clique support (amplified during detected topic switches!)
        lam_c = float(self.cfg.clique_evict_weight) * (float(self.cfg.switch_boost_mult) if in_switch else 1.0)
        if l > 0 and lam_c > 0.0:
            sup_full = self.tracker.upstream_clique_support_vector(l, self.act_fast[l - 1], step)
            c_sup = sup_full[res_idx]
        else:
            c_sup = np.zeros(res_idx.size, dtype=np.float32)

        b_scale = float(np.median(base)) + 0.5
        # Protect experts prefetched for the current step from intra-step thrashing
        pin_bonus = np.where(self.pf_pin_step[l, res_idx] == step, np.float32(1e5), np.float32(0.0))
        rec_tie = np.float32(1e-6) * self.last_used[l, res_idx].astype(np.float32)
        scores = base + np.float32(lam_c * b_scale) * c_sup + pin_bonus + rec_tie
        return res_idx, scores.astype(np.float32)

    def _evict_one(self, layer_idx: int, step: int) -> int:
        """Evict the lowest-retention resident expert at `layer_idx` and return its ID."""
        l = int(layer_idx)  # noqa: E741
        res_idx, scores = self._eviction_scores(l, step)
        if res_idx.size == 0:
            return -1
        vic = int(res_idx[int(np.argmin(scores))])
        self.resident[l, vic] = False
        self.res_count[l] -= 1
        self.pf_pending_step[l, vic] = -1
        self.stats.evictions += 1
        return vic

    def _admit(self, layer_idx: int, expert_id: int, step: int, is_prefetch: bool = False) -> None:
        l = int(layer_idx)  # noqa: E741
        e = int(expert_id)
        if self.resident[l, e]:
            return
        cap = int(self.capacities[l])
        if cap <= 0:
            return
        while self.res_count[l] >= cap:
            vic = self._evict_one(l, step)
            if vic < 0:
                break
        self.resident[l, e] = True
        self.res_count[l] += 1
        if is_prefetch:
            self.pf_pin_step[l, e] = step
            self.pf_pending_step[l, e] = step
            self.stats.prefetches_issued += 1

    def resize_capacities(self, new_capacities: Sequence[int]) -> int:
        """Dynamically resize per-layer capacities (e.g., from OnlineSelfCalibratingLuckyRoute).

        Evicts lowest-retention clique-scored experts immediately on shrunk layers while
        enforcing exact `res_count[L] <= new_capacities[L]`. Returns total evictions performed.
        """
        if len(new_capacities) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} capacities, got {len(new_capacities)}")
        evicted = 0
        for l in range(self.n_layers):  # noqa: E741
            nc = max(0, min(int(new_capacities[l]), self.n_experts))
            self.capacities[l] = nc
            while self.res_count[l] > nc:
                vic = self._evict_one(l, self.step)
                if vic < 0:
                    break
                evicted += 1
        return evicted

    def prefetch_for_layer(
        self,
        dst_layer: int,
        prev1_experts: Sequence[int] | np.ndarray,
        step: int,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
        zeroshot_gate_scores: Optional[np.ndarray] = None,
    ) -> List[int]:
        """Issue zero-parameter clique lookahead prefetch into `dst_layer` before it executes."""
        pf_k = int(self.cfg.prefetch_k)
        if pf_k <= 0 or dst_layer <= 0 or dst_layer >= self.n_layers:
            return []
        if int(self.capacities[dst_layer]) <= 0:
            return []

        if zeroshot_gate_scores is not None:
            sc_vec = self.tracker.hybrid_prefetch_scores(
                dst_layer=dst_layer,
                prev1_experts=prev1_experts,
                step=step,
                zeroshot_gate_scores=zeroshot_gate_scores,
                prev2_experts=prev2_experts,
            )
            cold_mask = ~self.resident[dst_layer]
            cand_scores = np.where(cold_mask, sc_vec, np.float32(-1.0))
            k_eff = min(pf_k, self.n_experts)
            top_idx = np.argpartition(-cand_scores, k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(-cand_scores[top_idx])]
            chosen = [int(e) for e in top_idx if float(cand_scores[e]) >= self.cfg.prefetch_threshold]
        else:
            probs = self.tracker.predict_downstream_probs(
                dst_layer=dst_layer,
                prev1_experts=prev1_experts,
                step=step,
                prev2_experts=prev2_experts,
            )
            # Filter to cold experts above Empirical-Bayes Noisy-OR threshold
            cold_cands = [
                (p, d)
                for d, p in probs.items()
                if (not self.resident[dst_layer, d]) and (p >= self.cfg.prefetch_threshold)
            ]
            if not cold_cands:
                return []
            cold_cands.sort(reverse=True)
            chosen = [d for _, d in cold_cands[:pf_k]]

        prefetched: List[int] = []
        for c_e in chosen:
            self._admit(dst_layer, c_e, step, is_prefetch=True)
            prefetched.append(c_e)
        return prefetched

    def step_token(
        self,
        layer_experts: Sequence[Sequence[int] | np.ndarray],
        zeroshot_gate_scores: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[int, int, List[List[int]]]:
        """Process one forward pass (all `n_layers`) for a token or speculative verify batch.

        Args:
            layer_experts: Sequence of length `n_layers`; each item is a 1D or 2D array of
                selected expert IDs (if 2D `[nb, topk]`, deduplicated union is processed
                per layer matching Batch-Union semantics, while total_refs counts unique
                expert fetches per layer).
            zeroshot_gate_scores: Optional per-layer zero-shot gate lookahead scores.

        Returns:
            (step_demand_misses, step_refs, prefetched_by_layer)
        """
        if len(layer_experts) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(layer_experts)}")

        t = self.step
        self.act_fast *= np.float32(self.cfg.clique_fast_gamma)
        gamma_rec = float(self.cfg.lrfu_gamma)

        step_misses = 0
        step_refs = 0
        prefetched_by_layer: List[List[int]] = [[] for _ in range(self.n_layers)]
        prev1: Optional[np.ndarray] = None
        prev2: Optional[np.ndarray] = None

        for l in range(self.n_layers):  # noqa: E741
            raw = np.asarray(layer_experts[l], dtype=np.int64).ravel()
            # Deduplicate within the layer (a speculative batch shares loaded experts)
            uniq_ex = np.unique(raw)
            l_misses = 0
            l_refs = int(uniq_ex.size)
            step_refs += l_refs
            self.stats.total_refs += l_refs

            for e_raw in uniq_ex:
                e = int(e_raw)
                if not self.resident[l, e]:
                    l_misses += 1
                    step_misses += 1
                    self.stats.demand_misses += 1
                    self._admit(l, e, t, is_prefetch=False)
                else:
                    if self.pf_pin_step[l, e] == t:
                        self.stats.prefetch_immediate_hits += 1
                    p_ts = int(self.pf_pending_step[l, e])
                    if p_ts >= 0 and (t - p_ts) <= self.prefetch_window_horizon:
                        self.stats.prefetch_window_hits += 1
                        self.pf_pending_step[l, e] = -1

                dt_e = max(t - int(self.last_used[l, e]), 0) if self.last_used[l, e] >= 0 else 0
                self.crf[l, e] = np.float32(float(self.crf[l, e]) * (gamma_rec ** dt_e) + 1.0)
                self.last_used[l, e] = t
                self.act_fast[l, e] += np.float32(1.0)

            # Update per-layer topic-switch detector
            l_mr = l_misses / max(l_refs, 1)
            prev_short = self._miss_ema_short[l]
            self._miss_ema_short[l] = 0.80 * self._miss_ema_short[l] + 0.20 * l_mr
            self._miss_ema_long[l] = 0.985 * self._miss_ema_long[l] + 0.015 * l_mr
            if (
                prev_short <= self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
                and self._miss_ema_short[l] > self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
            ):
                self.stats.switch_events += 1

            # Update cross-layer co-activation graph causally AFTER layer l executes
            if prev1 is not None and l >= 1:
                self.tracker.update(l - 1, prev1, uniq_ex, step=t, horizon=1)
            if prev2 is not None and l >= 2:
                self.tracker.update(l - 2, prev2, uniq_ex, step=t, horizon=2)

            # Issue zero-parameter clique lookahead prefetch for layer l + 1
            if l + 1 < self.n_layers:
                zs_next = None if zeroshot_gate_scores is None else zeroshot_gate_scores[l + 1]
                prefetched_by_layer[l + 1] = self.prefetch_for_layer(
                    dst_layer=l + 1,
                    prev1_experts=uniq_ex,
                    step=t,
                    prev2_experts=prev1,
                    zeroshot_gate_scores=zs_next,
                )

            prev2 = prev1
            prev1 = uniq_ex

        self.step += 1
        return step_misses, step_refs, prefetched_by_layer
