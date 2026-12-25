"""Cache-Aware Burst, Tree, and Suffix-Automaton Speculative Decoding for Offloaded MoEs.

Co-designs speculative draft length, draft tree pruning, and 2-stage batch-union
MoE routing specifically for SSD-offloaded Mixture-of-Experts LLMs across
DeepSeek-V4.1, GLM-5.3-Flash, Mistral-5 Nano & Flash, and Qwen4.

Core Components
---------------
1. `SuffixAutomatonDrafter`:
   Online O(1)-amortized Suffix Automaton (inspired by SAM-Decoding) indexing
   prompt/repository context and live generated tokens. Supplies exact longest
   suffix matches and branching multi-occurrence continuations for zero-compute
   burst drafting in coding and agentic repetition regimes.

2. `AdaptiveBurstController`:
   Closed-form expected-throughput optimizer dynamically selecting draft length
   d in [1, d_max] (up to d_max=15, NB=16) via:

       E[tok/s](d) = (1 + sum_{i=1}^d prod_{j=1}^i alpha_j)
                     / (T_gpu(d) + T_ssd(E[cold_union(d)]))

   Automatically expands to burst mode (d=8..15) when cache hit rate is high
   (>98.5%) or SAM matches fire, and contracts to d=1..4 during cold starts or
   topic switches when SSD expert fan-out would breach the GPU compute window.

3. `CacheGuidedTreePruner`:
   Marginal-I/O-aware draft tree constructor for multi-branch tree speculation
   (EAGLE-2/3, Medusa, MTP-branching, multi-occurrence SAM). Scores candidate
   tree nodes using Head 2's predicted cold misses:

       Score(u | T) = log p(path(u)) - lambda_io * Delta_C_ssd(u | T)

   Prunes SSD-expensive low-probability branches while allowing zero-marginal-cost
   free-ride branches whose predicted cold experts overlap the committed union.

4. `TreeBatchUnionRouter` + Fused Apple Silicon Metal Kernels:
   `hotroute_tree_batch_union` (score+bias routers) and
   `hotroute_softmax_tree_batch_union` (logit-space softmax routers). Executes
   2-stage Batch-Union Free-Ride routing for up to NB=16 tree/burst nodes in a
   single threadgroup with depth-weighted anchor protection gamma_{depth(b)},
   per-branch confidence scaling, rank-aware Top-1 protection, 0.0-ULP parity
   when cold_pen == 0, and exact Stage-2 zero-extra-SSD-read monotonicity.

5. Trace-Based Multi-Family Throughput Simulator:
   Hardware-calibrated analytical + Monte-Carlo trace evaluation across
   DeepSeek-V4.1-Flash-1214, GLM-5.3-Flash, Mistral-5-Nano-95B,
   Mistral-5-Flash-422B, and Qwen4-35B-A3B anchored to M2 Ultra telemetry.

All core math and unit verification run purely on CPU (NumPy + stdlib). MLX is
imported lazily only inside optional Metal dispatch wrappers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Online Suffix Automaton Drafter (SAM-Decoding style, O(1) amortized/tok)
# ---------------------------------------------------------------------------


class _SAMState:
    """Internal automaton state for online suffix automaton construction."""

    __slots__ = ("next", "link", "length", "last_pos", "positions")

    def __init__(self, length: int = 0, link: int = -1, last_pos: int = -1) -> None:
        self.next: Dict[int, int] = {}
        self.link: int = link
        self.length: int = length
        self.last_pos: int = last_pos
        self.positions: List[int] = []


@dataclass(frozen=True)
class SAMDraftMatch:
    """Result of querying a SuffixAutomatonDrafter for burst continuations."""

    match_len: int
    tokens: Tuple[int, ...]
    step_alphas: Tuple[float, ...]
    source_endpos: int
    candidate_branches: Tuple[Tuple[int, ...], ...] = ()


class SuffixAutomatonDrafter:
    """Online O(1)-amortized Suffix Automaton over token IDs.

    Maintains a dynamic suffix automaton over both a static context (prompt /
    repository prefix) and the live generated token stream. Supports:
      - O(1) amortized append per token.
      - O(1) amortized state tracking for exact longest suffix matching.
      - Burst linear continuation retrieval up to `max_draft` tokens.
      - Multi-occurrence branching continuation retrieval for tree drafting.
    """

    def __init__(
        self,
        min_match_len: int = 3,
        max_positions_per_state: int = 4,
        base_sam_alpha: float = 0.94,
        alpha_decay: float = 0.985,
    ) -> None:
        if min_match_len < 1:
            raise ValueError(f"min_match_len must be >= 1, got {min_match_len}")
        self.min_match_len = int(min_match_len)
        self.max_positions_per_state = int(max(1, max_positions_per_state))
        self.base_sam_alpha = float(np.clip(base_sam_alpha, 0.0, 1.0))
        self.alpha_decay = float(np.clip(alpha_decay, 0.0, 1.0))
        self._states: List[_SAMState] = [_SAMState(length=0, link=-1, last_pos=-1)]
        self._last_state: int = 0
        self._tokens: List[int] = []
        # Live query cursor state for O(1) streaming match tracking
        self._query_state: int = 0
        self._query_len: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self._tokens)

    @property
    def num_states(self) -> int:
        return len(self._states)

    def _record_pos(self, state_idx: int, pos: int) -> None:
        st = self._states[state_idx]
        st.last_pos = pos
        if len(st.positions) >= self.max_positions_per_state:
            st.positions.pop(0)
        st.positions.append(pos)

    def extend_token(self, token: int) -> None:
        """Append a single token to the suffix automaton in O(1) amortized time."""
        tok = int(token)
        pos = len(self._tokens)
        self._tokens.append(tok)

        cur = len(self._states)
        cur_state = _SAMState(length=self._states[self._last_state].length + 1, link=0, last_pos=pos)
        cur_state.positions.append(pos)
        self._states.append(cur_state)

        p = self._last_state
        while p != -1 and tok not in self._states[p].next:
            self._states[p].next[tok] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].next[tok]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                q_state = self._states[q]
                clone_state = _SAMState(
                    length=self._states[p].length + 1,
                    link=q_state.link,
                    last_pos=q_state.last_pos,
                )
                clone_state.next = dict(q_state.next)
                clone_state.positions = list(q_state.positions)
                self._states.append(clone_state)
                while p != -1 and self._states[p].next.get(tok) == q:
                    self._states[p].next[tok] = clone
                    p = self._states[p].link
                self._states[q].link = clone
                self._states[cur].link = clone

        # Propagate latest occurrence up short suffix-link chain (bounded by 4 hops for O(1) work)
        link_p = self._states[cur].link
        hops = 0
        while link_p > 0 and hops < 4:
            self._record_pos(link_p, pos)
            link_p = self._states[link_p].link
            hops += 1

        self._last_state = cur

    def ingest(self, tokens: Sequence[int]) -> None:
        """Index a sequence of tokens (prompt, repository prefix, or generated chunk)."""
        for tok in tokens:
            self.extend_token(int(tok))

    def step_query(self, token: int) -> Tuple[int, int]:
        """Advance the streaming query cursor by one token in O(1) amortized time.

        Returns `(query_state, match_len)`.
        """
        tok = int(token)
        st = self._query_state
        ml = self._query_len
        while st != -1 and tok not in self._states[st].next:
            st = self._states[st].link
            ml = self._states[st].length if st != -1 else 0
        if st == -1:
            self._query_state = 0
            self._query_len = 0
        else:
            self._query_state = self._states[st].next[tok]
            self._query_len = ml + 1
        return self._query_state, self._query_len

    def match_suffix(
        self,
        context_tail: Sequence[int],
        max_draft: int = 12,
        exclude_tail_len: int = 0,
    ) -> SAMDraftMatch:
        """Find the longest suffix of `context_tail` in the automaton with a valid continuation.

        Args:
            context_tail: Recent token IDs ending at the current decode position.
            max_draft: Maximum continuation tokens to retrieve.
            exclude_tail_len: Exclude occurrences ending within the last
                `exclude_tail_len` indexed positions (prevents matching the
                just-appended current position itself).
        """
        if not context_tail or not self._tokens or max_draft <= 0:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        # Walk the automaton over context_tail (bounded to last 128 tokens for O(1) latency)
        window = context_tail[-128:]
        st = 0
        ml = 0
        for tok in window:
            t = int(tok)
            while st != -1 and t not in self._states[st].next:
                st = self._states[st].link
                ml = self._states[st].length if st != -1 else 0
            if st == -1:
                st = 0
                ml = 0
            else:
                st = self._states[st].next[t]
                ml += 1

        max_valid_endpos = len(self._tokens) - 1 - max(1, exclude_tail_len)
        # Walk suffix links until we find a state with an earlier occurrence having continuation tokens
        best_state = st
        best_len = ml
        valid_positions: List[int] = []
        while best_state > 0 and best_len >= self.min_match_len:
            cand_pos = [p for p in self._states[best_state].positions if 0 <= p <= max_valid_endpos]
            if cand_pos:
                valid_positions = cand_pos
                break
            best_state = self._states[best_state].link
            best_len = self._states[best_state].length if best_state > 0 else 0

        if not valid_positions or best_len < self.min_match_len:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        # Most recent valid occurrence gives highest temporal locality
        endpos = valid_positions[-1]
        avail = min(max_draft, len(self._tokens) - (endpos + 1))
        if avail <= 0:
            return SAMDraftMatch(match_len=0, tokens=(), step_alphas=(), source_endpos=-1)

        draft_toks = tuple(self._tokens[endpos + 1 : endpos + 1 + avail])

        # Calibrate step acceptance probabilities from match length:
        # longer exact matches indicate strong boilerplate / code-edit repetition
        len_boost = min(1.0, (best_len - self.min_match_len + 1) / 6.0)
        alpha0 = self.base_sam_alpha - 0.10 * (1.0 - len_boost)
        alphas = tuple(
            float(np.clip(alpha0 * (self.alpha_decay ** i), 0.30, 0.985))
            for i in range(avail)
        )

        # Collect distinct alternative continuation branches from earlier occurrences
        branches: List[Tuple[int, ...]] = [draft_toks]
        seen = {draft_toks}
        for pos in reversed(valid_positions[:-1]):
            av = min(max_draft, len(self._tokens) - (pos + 1))
            if av > 0:
                seq = tuple(self._tokens[pos + 1 : pos + 1 + av])
                if seq not in seen:
                    seen.add(seq)
                    branches.append(seq)

        return SAMDraftMatch(
            match_len=best_len,
            tokens=draft_toks,
            step_alphas=alphas,
            source_endpos=endpos,
            candidate_branches=tuple(branches),
        )


def fuse_sam_and_mtp_alphas(
    sam_match: SAMDraftMatch,
    mtp_alphas: Sequence[float],
    d_max: int,
) -> np.ndarray:
    """Fuse SAM retrieval acceptance confidence with native MTP/EAGLE confidence head.

    When SAM fires (`sam_match.match_len > 0`), its high-confidence tokens cover
    the matched prefix and seamlessly fall back to MTP/EAGLE head probabilities
    for any residual steps up to `d_max`.
    """
    out = np.zeros(d_max, dtype=np.float64)
    n_sam = min(len(sam_match.step_alphas), d_max)
    n_mtp = len(mtp_alphas)
    for i in range(d_max):
        mtp_a = float(mtp_alphas[i]) if i < n_mtp else (float(mtp_alphas[-1]) * (0.85 ** (i - n_mtp + 1)) if n_mtp > 0 else 0.5)
        if i < n_sam:
            out[i] = max(float(sam_match.step_alphas[i]), mtp_a)
        else:
            out[i] = mtp_a
    return np.clip(out, 0.0, 0.995)


# ---------------------------------------------------------------------------
# 2. Closed-Form MoE Fan-Out & Adaptive Burst Draft-Width Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoEHardwareProfile:
    """Hardware and MoE topology parameters for closed-form throughput modeling."""

    name: str
    family: str
    n_layers: int  # Number of MoE layers
    n_experts: int  # Routed experts per layer (NE)
    topk: int  # Active routed experts per token (TOPK)
    resident_fraction: float  # Fraction of experts resident in unified RAM
    mb_per_expert: float  # On-disk quantized size per routed expert (MB)
    ssd_bandwidth_gb_s: float  # Effective sustained NVMe SSD bandwidth (GB/s)
    gpu_base_ms: float  # Base GPU compute latency for NB=1 verify pass (ms)
    gpu_slope_ms_per_tok: float  # Incremental GPU compute cost per extra verify node (ms)
    draft_ms_per_tok: float  # Per-token neural draft overhead (MTP/EAGLE head, ms; 0 for SAM)
    prefetch_overlap_frac: float = 0.72  # Fraction of GPU window available for Head-2 async SSD overlap
    batch_correlation: float = 0.38  # Intra-batch token-to-token expert locality rho in [0, 1)
    cold_zipf_pool_frac: float = 0.28  # Effective active cold pool fraction of (1-r)*NE
    penalty_space: str = "score"  # 'score' (DeepSeek/GLM/Mistral) or 'logit' (Qwen4)
    native_mtp_depth: int = 4  # Default native MTP draft depth


@dataclass(frozen=True)
class BurstControllerConfig:
    """Configuration for `AdaptiveBurstController`."""

    d_min: int = 1
    d_max: int = 15  # NB = 1 + d <= 16 (fits in 1-TG hotroute_tree_batch_union!)
    ema_beta: float = 0.25  # Exponential moving average smoothing for online telemetry
    burst_hit_threshold: float = 0.985  # Cache hit rate enabling full burst expansion
    cold_hit_threshold: float = 0.955  # Below this hit rate, cap draft width tightly
    cold_max_d: int = 4  # Safety cap when hit rate drops below cold_hit_threshold
    hysteresis_margin: float = 0.015  # Require >=1.5% predicted tok/s gain to switch d
    max_step_up: int = 4  # Smooth ramp-up rate per step (prevents sudden SSD spikes)
    max_step_down: int = 8  # Fast contraction on cold start / topic switch


@dataclass(frozen=True)
class BurstDecision:
    """Action and diagnostic breakdown returned by `AdaptiveBurstController`."""

    draft_len: int
    verify_nodes: int
    expected_accepted: float
    expected_cold_union: float
    expected_gpu_ms: float
    expected_ssd_ms: float
    expected_cycle_ms: float
    expected_tps: float
    mode: str  # 'burst', 'balanced', 'contracted', or 'sam_burst'
    curve_tps: Tuple[float, ...]


def expected_tokens_accepted(alphas: Sequence[float]) -> float:
    """Exact expected accepted tokens per verify cycle: 1 + sum_{i=1}^d prod_{j=1}^i alpha_j."""
    total = 1.0
    prod = 1.0
    for a in alphas:
        prod *= float(np.clip(a, 0.0, 1.0))
        total += prod
    return total


def expected_cold_union_per_layer(
    n_nodes: int,
    miss_rate: float,
    n_experts: int,
    topk: int,
    resident_fraction: float,
    batch_correlation: float = 0.38,
    cold_zipf_pool_frac: float = 0.28,
) -> float:
    """Closed-form expected distinct cold experts per layer for `n_nodes` verify tokens.

    Uses the correlated occupancy law:
        m_1 = topk * miss_rate
        N_eff(N) = 1 + (N - 1) * (1 - rho)
        M_cold = max(topk, (1 - r) * NE * cold_zipf_pool_frac)
        E[cold_union_L(N)] = M_cold * (1 - (1 - m_1 / M_cold) ** N_eff(N))

    Satisfies:
      - Exact identity at N=1: E[cold_union_L(1)] == topk * miss_rate.
      - Strictly increasing, concave (sublinear) in N.
      - Zero when miss_rate == 0.
    """
    if n_nodes <= 0 or miss_rate <= 0.0:
        return 0.0
    m1 = float(topk) * float(np.clip(miss_rate, 0.0, 1.0))
    n_cold_total = max(float(topk), float(n_experts) * max(1.0 - float(resident_fraction), 0.02))
    m_cold = max(float(topk), n_cold_total * float(np.clip(cold_zipf_pool_frac, 0.05, 1.0)), m1 + 1e-6)
    rho = float(np.clip(batch_correlation, 0.0, 0.99))
    n_eff = 1.0 + max(0, int(n_nodes) - 1) * (1.0 - rho)
    p_miss_slot = min(m1 / m_cold, 0.999999)
    return float(m_cold * (1.0 - math.pow(1.0 - p_miss_slot, n_eff)))


def expected_total_cold_union(
    n_nodes: int,
    miss_rate: float,
    hw: MoEHardwareProfile,
    batch_correlation_override: Optional[float] = None,
) -> float:
    """Expected total distinct cold expert fetches across all MoE layers in one verify cycle."""
    rho = hw.batch_correlation if batch_correlation_override is None else float(batch_correlation_override)
    per_layer = expected_cold_union_per_layer(
        n_nodes=n_nodes,
        miss_rate=miss_rate,
        n_experts=hw.n_experts,
        topk=hw.topk,
        resident_fraction=hw.resident_fraction,
        batch_correlation=rho,
        cold_zipf_pool_frac=hw.cold_zipf_pool_frac,
    )
    return float(hw.n_layers) * per_layer


def predict_cycle_metrics(
    draft_len: int,
    alphas: Sequence[float],
    hit_rate: float,
    hw: MoEHardwareProfile,
    sam_prefix_len: int = 0,
    prefetch_hide_frac: Optional[float] = None,
    tree_expected_accepted: Optional[float] = None,
    tree_extra_nodes: int = 0,
    cold_union_override: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """Evaluate closed-form throughput model for draft length `d`.

    Returns `(expected_tps, expected_accepted, cold_union_total, gpu_ms, ssd_ms)`.

    Closed-form objective:
        E[tok/s](d) = E[accepted(d)] / ((T_gpu(d) + T_ssd(E[cold_union(d)])) / 1000)

    where:
      - T_gpu(d) = gpu_base_ms + gpu_slope_ms_per_tok * (n_nodes - 1) + draft_ms_per_tok * n_neural_draft
      - raw_ssd_ms = (cold_union * mb_per_expert / (ssd_bandwidth_gb_s * 1024)) * 1000
      - T_ssd = max(0, raw_ssd_ms - overlap_frac * gpu_verify_ms)
    """
    d = max(0, int(draft_len))
    n_nodes = 1 + d + max(0, int(tree_extra_nodes))
    if tree_expected_accepted is not None:
        exp_acc = float(tree_expected_accepted)
    else:
        exp_acc = expected_tokens_accepted(alphas[:d])

    # SAM-drafted tokens incur zero neural draft latency; only remaining tokens run MTP head
    n_neural_draft = max(0, d - max(0, int(sam_prefix_len)))
    gpu_verify_ms = hw.gpu_base_ms + hw.gpu_slope_ms_per_tok * float(n_nodes - 1)
    gpu_total_ms = gpu_verify_ms + hw.draft_ms_per_tok * float(n_neural_draft)

    miss_rate = float(np.clip(1.0 - float(hit_rate), 0.0, 1.0))
    if cold_union_override is not None:
        cold_union = float(max(0.0, cold_union_override))
    else:
        cold_union = expected_total_cold_union(n_nodes=n_nodes, miss_rate=miss_rate, hw=hw)

    raw_ssd_ms = (cold_union * hw.mb_per_expert / max(hw.ssd_bandwidth_gb_s * 1024.0, 1e-6)) * 1000.0
    overlap = hw.prefetch_overlap_frac if prefetch_hide_frac is None else float(np.clip(prefetch_hide_frac, 0.0, 1.0))
    # Async Head-2 prefetch can hide up to overlap * gpu_verify_ms of SSD transfer time
    ssd_stall_ms = max(0.0, raw_ssd_ms - overlap * gpu_verify_ms)
    cycle_ms = max(gpu_total_ms + ssd_stall_ms, 1e-3)
    tps = exp_acc / (cycle_ms / 1000.0)
    return float(tps), float(exp_acc), float(cold_union), float(gpu_total_ms), float(ssd_stall_ms)


class AdaptiveBurstController:
    """Closed-form Cache-Aware Adaptive Burst Draft-Width Controller.

    Maintains online EWMA estimates of cache hit rate and step acceptance
    probability, evaluates E[tok/s](d) across d in [d_min, d_max], and
    selects the throughput-optimal draft width with anti-chatter hysteresis.
    """

    def __init__(
        self,
        hw: MoEHardwareProfile,
        cfg: Optional[BurstControllerConfig] = None,
        initial_hit_rate: float = 0.98,
        initial_alpha: float = 0.78,
    ) -> None:
        self.hw = hw
        self.cfg = cfg or BurstControllerConfig()
        self.ema_hit_rate: float = float(np.clip(initial_hit_rate, 0.0, 1.0))
        self.ema_alpha: float = float(np.clip(initial_alpha, 0.05, 0.99))
        self.current_d: int = int(np.clip(hw.native_mtp_depth, self.cfg.d_min, self.cfg.d_max))
        self.step_count: int = 0

    def observe(self, observed_hit_rate: float, observed_accept_rate: Optional[float] = None) -> None:
        """Update online EWMA telemetry after a completed verification cycle."""
        b = self.cfg.ema_beta
        hr = float(np.clip(observed_hit_rate, 0.0, 1.0))
        self.ema_hit_rate = (1.0 - b) * self.ema_hit_rate + b * hr
        if observed_accept_rate is not None:
            ar = float(np.clip(observed_accept_rate, 0.05, 0.995))
            self.ema_alpha = (1.0 - b) * self.ema_alpha + b * ar
        self.step_count += 1

    def _default_alpha_curve(self, d_max: int) -> np.ndarray:
        """Construct decaying per-step acceptance curve from current EMA alpha."""
        # Mild geometric decay at deep positions reflects compounding uncertainty
        base = self.ema_alpha
        return np.array(
            [float(np.clip(base * (0.985 ** i), 0.05, 0.99)) for i in range(d_max)],
            dtype=np.float64,
        )

    def select_draft_length(
        self,
        step_alphas: Optional[Sequence[float]] = None,
        hit_rate: Optional[float] = None,
        sam_match: Optional[SAMDraftMatch] = None,
        prefetch_hide_frac: Optional[float] = None,
        apply_hysteresis: bool = True,
    ) -> BurstDecision:
        """Select optimal draft width d in [d_min, d_max] maximizing E[tok/s](d)."""
        cfg = self.cfg
        hr = self.ema_hit_rate if hit_rate is None else float(np.clip(hit_rate, 0.0, 1.0))

        # Construct acceptance curve (fusing SAM match when present)
        if step_alphas is not None and len(step_alphas) > 0:
            base_alphas = list(step_alphas)
        else:
            base_alphas = self._default_alpha_curve(cfg.d_max).tolist()

        sam_prefix_len = 0
        if sam_match is not None and sam_match.match_len > 0 and len(sam_match.tokens) > 0:
            alphas_arr = fuse_sam_and_mtp_alphas(sam_match, base_alphas, cfg.d_max)
            sam_prefix_len = len(sam_match.tokens)
        else:
            alphas_arr = np.zeros(cfg.d_max, dtype=np.float64)
            for i in range(cfg.d_max):
                if i < len(base_alphas):
                    alphas_arr[i] = float(base_alphas[i])
                else:
                    alphas_arr[i] = float(base_alphas[-1]) * (0.92 ** (i - len(base_alphas) + 1))
            alphas_arr = np.clip(alphas_arr, 0.0, 0.995)

        # Hard safety cap under severe cold-start / topic-switch cache pressure
        eff_d_max = cfg.d_max
        if hr < cfg.cold_hit_threshold and sam_prefix_len == 0:
            eff_d_max = min(eff_d_max, cfg.cold_max_d)

        curve_tps: List[float] = []
        best_d = cfg.d_min
        best_metrics = (-1.0, 1.0, 0.0, 0.0, 0.0)
        cur_metrics = None

        for d in range(cfg.d_min, eff_d_max + 1):
            metrics = predict_cycle_metrics(
                draft_len=d,
                alphas=alphas_arr,
                hit_rate=hr,
                hw=self.hw,
                sam_prefix_len=min(sam_prefix_len, d),
                prefetch_hide_frac=prefetch_hide_frac,
            )
            curve_tps.append(metrics[0])
            if d == self.current_d:
                cur_metrics = metrics
            if metrics[0] > best_metrics[0]:
                best_metrics = metrics
                best_d = d

        # Apply anti-chatter hysteresis & asymmetric ramp limits
        chosen_d = best_d
        if apply_hysteresis and cur_metrics is not None and self.cfg.d_min <= self.current_d <= eff_d_max:
            if best_metrics[0] < cur_metrics[0] * (1.0 + cfg.hysteresis_margin):
                chosen_d = self.current_d
            elif chosen_d > self.current_d + cfg.max_step_up and sam_prefix_len < chosen_d:
                chosen_d = self.current_d + cfg.max_step_up
            elif chosen_d < self.current_d - cfg.max_step_down:
                chosen_d = self.current_d - cfg.max_step_down

        chosen_d = int(np.clip(chosen_d, cfg.d_min, eff_d_max))
        tps, exp_acc, cold_u, gpu_ms, ssd_ms = predict_cycle_metrics(
            draft_len=chosen_d,
            alphas=alphas_arr,
            hit_rate=hr,
            hw=self.hw,
            sam_prefix_len=min(sam_prefix_len, chosen_d),
            prefetch_hide_frac=prefetch_hide_frac,
        )
        self.current_d = chosen_d

        if sam_prefix_len >= 4 and chosen_d >= 8:
            mode = "sam_burst"
        elif hr >= cfg.burst_hit_threshold and chosen_d >= 8:
            mode = "burst"
        elif chosen_d <= cfg.cold_max_d and hr < cfg.burst_hit_threshold:
            mode = "contracted"
        else:
            mode = "balanced"

        return BurstDecision(
            draft_len=chosen_d,
            verify_nodes=1 + chosen_d,
            expected_accepted=exp_acc,
            expected_cold_union=cold_u,
            expected_gpu_ms=gpu_ms,
            expected_ssd_ms=ssd_ms,
            expected_cycle_ms=gpu_ms + ssd_ms,
            expected_tps=tps,
            mode=mode,
            curve_tps=tuple(curve_tps),
        )


# ---------------------------------------------------------------------------
# 3. Cache-Guided Draft Tree Pruner (Head-2 Marginal SSD Cost Pruning)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DraftTreeNode:
    """Single candidate node in a speculative draft tree (EAGLE/Medusa/MTP/SAM)."""

    node_id: int
    parent_id: int  # -1 for root anchor node
    depth: int  # 0 for root anchor
    token_id: int
    step_log_prob: float  # log p(token | parent path); 0.0 for root
    cum_log_prob: float  # sum of step_log_probs from root (<= 0.0)
    predicted_cold_experts: Tuple[Tuple[int, int], ...] = ()  # ((layer_id, expert_id), ...)


@dataclass(frozen=True)
class PrunedTreePlan:
    """Executable verify plan produced by `CacheGuidedTreePruner` (NB <= 16)."""

    selected_node_ids: Tuple[int, ...]
    token_ids: np.ndarray  # [NB] int32
    parent_indices: np.ndarray  # [NB] int32 (remapped into 0..NB-1; -1 for root)
    depths: np.ndarray  # [NB] int32 (depths[0] == 0)
    path_probs: np.ndarray  # [NB] float32 (exp(cum_log_prob))
    tree_attention_mask: np.ndarray  # [NB, NB] bool (mask[i, j] == True iff j is ancestor of i or j == i)
    committed_cold_union: int  # Total distinct (layer, expert) cold misses across selected tree
    unpruned_cold_union: int  # Total distinct cold misses if top-NB by probability alone were taken
    free_ride_nodes: int  # Number of selected non-root nodes incurring 0 marginal SSD misses
    expected_accepted_tokens: float  # sum_{u in T} p(path(u)) (exact expectation for independent branches)
    marginal_ssd_mb: float


def predict_node_cold_experts_from_head2(
    pred_scores: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    cold_pen: Optional[np.ndarray] = None,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Convert Head-2 predicted effective scores `[N_cand, L, E]` into per-node cold sets.

    Conditions on Head 1's `cold_pen [L, E]` when provided so Head 2 ignores
    low-margin cold misses that Head 1 will reroute to resident experts.
    """
    sc = np.asarray(pred_scores, dtype=np.float32)
    st = np.asarray(slot_table, dtype=np.int32)
    if sc.ndim != 3:
        raise ValueError(f"pred_scores must be [N_cand, L, E], got shape {sc.shape}")
    n_cand, n_layers, ne = sc.shape
    if st.shape != (n_layers, ne):
        raise ValueError(f"slot_table shape {st.shape} != {(n_layers, ne)}")

    eff = sc.copy()
    is_cold = st < 0  # [L, E]
    if cold_pen is not None:
        cp = np.asarray(cold_pen, dtype=np.float32)
        if cp.shape != (n_layers, ne):
            raise ValueError(f"cold_pen shape {cp.shape} != {(n_layers, ne)}")
        eff -= np.where(is_cold[None, :, :], cp[None, :, :], np.float32(0.0))

    # Top-k per (candidate, layer)
    k = min(int(topk), ne)
    top_idx = np.argpartition(-eff, kth=k - 1, axis=-1)[:, :, :k]  # [N_cand, L, k]

    out: List[Tuple[Tuple[int, int], ...]] = []
    for n in range(n_cand):
        cold_pairs: List[Tuple[int, int]] = []
        for lid in range(n_layers):
            for e in top_idx[n, lid]:
                ei = int(e)
                if is_cold[lid, ei]:
                    cold_pairs.append((lid, ei))
        out.append(tuple(cold_pairs))
    return out


class CacheGuidedTreePruner:
    """Cache-Aware Draft Tree Pruner using Head-2 marginal SSD miss cost.

    Iteratively grows a connected subtree T (rooted at anchor node 0, |T| <= max_nodes)
    by maximizing:

        Score(u | T) = cum_log_prob(u) - lambda_io * Delta_C_ssd(u | T)

    where Delta_C_ssd(u | T) is the incremental SSD I/O cost (in MB, or count *
    mb_per_expert) of cold experts predicted for node u that are NOT already in
    the committed batch-union C_union(T).
    """

    def __init__(
        self,
        lambda_io: float = 0.08,
        mb_per_expert: float = 18.8,
        max_nodes: int = 16,
        max_cold_experts: Optional[int] = None,
        min_path_prob: float = 0.02,
    ) -> None:
        if max_nodes < 1 or max_nodes > 16:
            raise ValueError(f"max_nodes must be in [1, 16] for 1-TG Metal kernel, got {max_nodes}")
        self.lambda_io = float(max(0.0, lambda_io))
        self.mb_per_expert = float(max(0.0, mb_per_expert))
        self.max_nodes = int(max_nodes)
        self.max_cold_experts = None if max_cold_experts is None else int(max(0, max_cold_experts))
        self.min_path_prob = float(np.clip(min_path_prob, 0.0, 1.0))

    @classmethod
    def calibrated_for_hardware(
        cls,
        hw: MoEHardwareProfile,
        max_nodes: int = 16,
        aggressiveness: float = 1.0,
        max_cold_experts: Optional[int] = None,
    ) -> "CacheGuidedTreePruner":
        """Derive lambda_io directly from hardware SSD-to-GPU latency ratio.

        One extra cold expert costs `t_e = mb_per_expert / (ssd_bw * 1024) * 1000` ms.
        Setting lambda_io proportional to `t_e / gpu_base_ms` automatically scales
        pruning pressure across 1.77 MB/E (Qwen4) vs. 18.8 MB/E (DeepSeek-V4.1).
        """
        ms_per_cold_mb = 1000.0 / max(hw.ssd_bandwidth_gb_s * 1024.0, 1e-6)
        # Convert MB to fractional GPU-window penalty (calibrated in log-prob units)
        lambda_io = float(aggressiveness) * (ms_per_cold_mb / max(hw.gpu_base_ms, 1.0)) * 24.0
        return cls(
            lambda_io=lambda_io,
            mb_per_expert=hw.mb_per_expert,
            max_nodes=max_nodes,
            max_cold_experts=max_cold_experts,
        )

    def prune(
        self,
        candidates: Sequence[DraftTreeNode],
        max_nodes: Optional[int] = None,
    ) -> PrunedTreePlan:
        """Select a cache-optimal connected draft tree rooted at anchor node 0."""
        if not candidates:
            raise ValueError("candidates must contain at least the root anchor node")
        budget = self.max_nodes if max_nodes is None else int(np.clip(max_nodes, 1, 16))

        by_id: Dict[int, DraftTreeNode] = {n.node_id: n for n in candidates}
        roots = [n for n in candidates if n.parent_id == -1 or n.depth == 0]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly 1 root anchor node, found {len(roots)}")
        root = roots[0]

        # Build adjacency children map
        children: Dict[int, List[int]] = {n.node_id: [] for n in candidates}
        for n in candidates:
            if n.node_id != root.node_id:
                if n.parent_id not in by_id:
                    raise ValueError(f"Node {n.node_id} references missing parent {n.parent_id}")
                children[n.parent_id].append(n.node_id)

        # Compute unpruned probability-only baseline tree of the same size for exact SSD comparison
        prob_selected: List[int] = [root.node_id]
        prob_frontier: Set[int] = set(children[root.node_id])
        while len(prob_selected) < budget and prob_frontier:
            best_pid = max(prob_frontier, key=lambda nid: (by_id[nid].cum_log_prob, -nid))
            prob_selected.append(best_pid)
            prob_frontier.remove(best_pid)
            prob_frontier.update(children[best_pid])
        unpruned_union: Set[Tuple[int, int]] = set()
        for nid in prob_selected:
            unpruned_union.update(by_id[nid].predicted_cold_experts)

        # Greedy connected marginal-I/O tree growth
        selected: List[int] = [root.node_id]
        committed_cold: Set[Tuple[int, int]] = set(root.predicted_cold_experts)
        frontier: Set[int] = set(children[root.node_id])
        free_ride_nodes = 0
        min_log_p = math.log(max(self.min_path_prob, 1e-12))

        while len(selected) < budget and frontier:
            best_nid: Optional[int] = None
            best_score = -float("inf")
            best_new_cold: Set[Tuple[int, int]] = set()

            for nid in sorted(frontier):
                node = by_id[nid]
                if node.cum_log_prob < min_log_p:
                    continue
                new_cold = set(node.predicted_cold_experts) - committed_cold
                if self.max_cold_experts is not None and (len(committed_cold) + len(new_cold)) > self.max_cold_experts:
                    continue
                marginal_ssd_mb = float(len(new_cold)) * self.mb_per_expert
                score = node.cum_log_prob - self.lambda_io * marginal_ssd_mb
                if score > best_score:
                    best_score = score
                    best_nid = nid
                    best_new_cold = new_cold

            if best_nid is None:
                break

            selected.append(best_nid)
            if len(best_new_cold) == 0:
                free_ride_nodes += 1
            committed_cold.update(best_new_cold)
            frontier.remove(best_nid)
            frontier.update(children[best_nid])

        # Remap indices into contiguous [0..NB-1] topological order (parent always < child)
        nb = len(selected)
        old_to_new = {nid: idx for idx, nid in enumerate(selected)}
        token_ids = np.array([by_id[nid].token_id for nid in selected], dtype=np.int32)
        depths = np.array([by_id[nid].depth for nid in selected], dtype=np.int32)
        parent_indices = np.array(
            [-1 if by_id[nid].parent_id == -1 else old_to_new[by_id[nid].parent_id] for nid in selected],
            dtype=np.int32,
        )
        path_probs = np.array([math.exp(min(0.0, by_id[nid].cum_log_prob)) for nid in selected], dtype=np.float32)

        # Build exact causal tree attention mask: mask[i, j] == True iff j is an ancestor of i (or i == j)
        mask = np.zeros((nb, nb), dtype=bool)
        for i in range(nb):
            cur = i
            while cur != -1:
                mask[i, cur] = True
                cur = int(parent_indices[cur])

        # Expected accepted tokens across a verification tree:
        # Root contributes 1 guaranteed token; each non-root node u contributes p(path(u))
        # (under mutually-exclusive sibling events, sum_u p(path(u)) == E[accepted length]).
        exp_acc = float(np.sum(path_probs))
        return PrunedTreePlan(
            selected_node_ids=tuple(selected),
            token_ids=token_ids,
            parent_indices=parent_indices,
            depths=depths,
            path_probs=path_probs,
            tree_attention_mask=mask,
            committed_cold_union=len(committed_cold),
            unpruned_cold_union=len(unpruned_union),
            free_ride_nodes=free_ride_nodes,
            expected_accepted_tokens=exp_acc,
            marginal_ssd_mb=float(len(committed_cold)) * self.mb_per_expert,
        )


# ---------------------------------------------------------------------------
# 4. Tree-Aware 2-Stage Batch-Union Router (NumPy Reference + Metal Kernels)
# ---------------------------------------------------------------------------


def make_tree_depth_scale(
    max_depth: int = 16,
    anchor_scale: float = 0.85,
    depth_slope: float = 0.12,
    max_scale: float = 2.25,
) -> np.ndarray:
    """Build monotonic depth-weighted anchor protection schedule gamma_{depth(b)}.

    Anchor (depth=0) receives the lowest cold penalty (`anchor_scale < 1.0`) so
    guaranteed-committed tokens preserve exact specialist routing; deeper tree
    nodes face monotonically higher penalties (capped at `max_scale`) unless
    they free-ride in Stage 2 on experts already committed by the anchor/trunk.
    """
    d = np.arange(max(1, int(max_depth)), dtype=np.float32)
    return np.minimum(anchor_scale + depth_slope * d, max_scale).astype(np.float32)


def make_branch_confidence_scale(
    path_probs: np.ndarray,
    confidence_beta: float = 0.35,
) -> np.ndarray:
    """Compute per-node branch penalty multiplier from path probability.

    High-probability trunk nodes (p -> 1.0) get multiplier ~1.0; speculative
    low-probability leaves (p -> 0.0) get multiplier `1 + confidence_beta`,
    discouraging singleton cold SSD fetches on unlikely branches.
    """
    p = np.clip(np.asarray(path_probs, dtype=np.float32), 0.0, 1.0)
    return (np.float32(1.0) + np.float32(max(0.0, confidence_beta)) * (np.float32(1.0) - p)).astype(np.float32)


def _select_topk_with_tiebreak(values: np.ndarray, topk: int) -> np.ndarray:
    """Deterministic exact top-k matching Metal's `(val > best || (val == best && e < bi))`."""
    nb, ne = values.shape
    out = np.empty((nb, topk), dtype=np.uint32)
    for b in range(nb):
        # Stable argsort on (-values, expert_id) matches exact tie-break (smaller index wins)
        row = values[b]
        order = np.argsort(-row, kind="stable")[:topk]
        out[b] = order.astype(np.uint32)
    return out


def route_tree_batch_union_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    node_depth: Optional[np.ndarray] = None,
    depth_scale: Optional[np.ndarray] = None,
    branch_weight: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    batch_union: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU/NumPy reference for `hotroute_tree_batch_union` (score+bias routers).

    Supports NB <= 16 tree or burst verify nodes with:
      - Depth-weighted anchor protection gamma_{depth(b)}
      - Per-node branch confidence multiplier omega_b
      - Rank-aware Top-1 protection rank_scale[k]
      - 2-Stage Batch-Union Free-Ride routing (U_2 \\ R_L subseteq U_1 \\ R_L)
      - Bit-exact 0.0-ULP parity when cold_pen == 0
    """
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    nb, ne = sc.shape
    if nb > 16:
        raise ValueError(f"hotroute_tree_batch_union requires nb <= 16, got {nb}")

    b_vec = np.asarray(bias, dtype=np.float32)
    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)

    if node_depth is None:
        nd = np.arange(nb, dtype=np.uint32)
    else:
        nd = np.asarray(node_depth, dtype=np.uint32)
    if depth_scale is None:
        ds = make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1))
    else:
        ds = np.asarray(depth_scale, dtype=np.float32)
    if branch_weight is None:
        bw = np.ones(nb, dtype=np.float32)
    else:
        bw = np.asarray(branch_weight, dtype=np.float32)
    if rank_scale is None:
        rs = np.ones(topk, dtype=np.float32)
    else:
        rs = np.asarray(rank_scale, dtype=np.float32)

    base_v = (sc + b_vec[None, :]).astype(np.float32)
    clamped_d = np.minimum(nd, np.uint32(len(ds) - 1))
    node_scale = (ds[clamped_d] * bw).astype(np.float32)  # [nb]

    # Exact 0.0-ULP guarantee: resident experts or zero cold_pen always have exact 0.0f penalty
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1 = np.where(cold_mask[None, :], cp[None, :] * node_scale[:, None], np.float32(0.0)).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            bv_row = base_v[b]
            p_row = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), bv_row - rs[k] * p_row)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        has_cold = bool(np.any(picked & (~in_ram)))
        if has_cold:
            free_mask = in_ram | picked
            pen2 = np.where(free_mask[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    # Unperturbed weight normalization matching stock oMLX `_ROUTE` bit-for-bit
    out_w = np.empty((nb, topk), dtype=np.float32)
    rscale = np.float32(route_scale)
    eps = np.float32(1e-20)
    for b in range(nb):
        wsum = np.float32(0.0)
        for j in range(topk):
            wsum = np.float32(wsum + sc[b, int(chosen[b, j])])
        inv = np.float32(rscale / np.float32(wsum + eps))
        for j in range(topk):
            out_w[b, j] = np.float32(sc[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


def route_softmax_tree_batch_union_numpy(
    logits: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    node_depth: Optional[np.ndarray] = None,
    depth_scale: Optional[np.ndarray] = None,
    branch_weight: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU/NumPy reference for `hotroute_softmax_tree_batch_union` (Qwen4 softmax routers)."""
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]
    nb, ne = lg.shape
    if nb > 16:
        raise ValueError(f"hotroute_softmax_tree_batch_union requires nb <= 16, got {nb}")

    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st.astype(bool) if st.dtype == np.bool_ else (st >= 0)

    nd = np.arange(nb, dtype=np.uint32) if node_depth is None else np.asarray(node_depth, dtype=np.uint32)
    ds = (
        make_tree_depth_scale(max_depth=max(16, int(np.max(nd)) + 1))
        if depth_scale is None
        else np.asarray(depth_scale, dtype=np.float32)
    )
    bw = np.ones(nb, dtype=np.float32) if branch_weight is None else np.asarray(branch_weight, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    # Exact unperturbed softmax probabilities for output weighting
    max_l = np.max(lg, axis=-1, keepdims=True)
    ex = np.exp(np.maximum(lg - max_l, np.float32(-80.0))).astype(np.float32)
    probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

    clamped_d = np.minimum(nd, np.uint32(len(ds) - 1))
    node_scale = (ds[clamped_d] * bw).astype(np.float32)
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1 = np.where(cold_mask[None, :], cp[None, :] * node_scale[:, None], np.float32(0.0)).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            l_row = lg[b]
            p_row = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), l_row - rs[k] * p_row)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        has_cold = bool(np.any(picked & (~in_ram)))
        if has_cold:
            free_mask = in_ram | picked
            pen2 = np.where(free_mask[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    for b in range(nb):
        if norm_topk_prob:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(chosen[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(probs[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


class TreeBatchUnionRouter:
    """High-level Tree-Aware 2-Stage Batch-Union Router for burst & tree verification."""

    def __init__(
        self,
        anchor_scale: float = 0.85,
        depth_slope: float = 0.12,
        max_depth_scale: float = 2.25,
        confidence_beta: float = 0.35,
        rank_scales: Optional[Tuple[float, ...]] = None,
        batch_union: bool = True,
        max_depth: int = 16,
    ) -> None:
        self.depth_scale = make_tree_depth_scale(
            max_depth=max_depth,
            anchor_scale=anchor_scale,
            depth_slope=depth_slope,
            max_scale=max_depth_scale,
        )
        self.confidence_beta = float(confidence_beta)
        self.rank_scales = rank_scales
        self.batch_union = bool(batch_union)

    def _rank_scale_vec(self, topk: int) -> np.ndarray:
        if self.rank_scales is None:
            return np.ones(topk, dtype=np.float32)
        if len(self.rank_scales) == topk:
            return np.array(self.rank_scales, dtype=np.float32)
        return np.array([float(self.rank_scales[0])] + [1.0] * (topk - 1), dtype=np.float32)

    def route_tree_scores(
        self,
        scores: np.ndarray,
        bias: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        route_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route a verified draft tree (NB <= 16) for score+bias MoE routers."""
        nb = 1 if scores.ndim == 1 else int(scores.shape[0])
        nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
        bw = (
            np.ones(nb, dtype=np.float32)
            if path_probs is None
            else make_branch_confidence_scale(path_probs, confidence_beta=self.confidence_beta)
        )
        return route_tree_batch_union_numpy(
            scores=scores,
            bias=bias,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            node_depth=nd,
            depth_scale=self.depth_scale,
            branch_weight=bw,
            rank_scale=self._rank_scale_vec(topk),
            route_scale=route_scale,
            batch_union=self.batch_union,
        )

    def route_tree_softmax(
        self,
        logits: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        depths: Optional[np.ndarray] = None,
        path_probs: Optional[np.ndarray] = None,
        norm_topk_prob: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route a verified draft tree (NB <= 16) for logit-space softmax MoE routers."""
        nb = 1 if logits.ndim == 1 else int(logits.shape[0])
        nd = np.arange(nb, dtype=np.uint32) if depths is None else np.asarray(depths, dtype=np.uint32)
        bw = (
            np.ones(nb, dtype=np.float32)
            if path_probs is None
            else make_branch_confidence_scale(path_probs, confidence_beta=self.confidence_beta)
        )
        return route_softmax_tree_batch_union_numpy(
            logits=logits,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            node_depth=nd,
            depth_scale=self.depth_scale,
            branch_weight=bw,
            rank_scale=self._rank_scale_vec(topk),
            batch_union=self.batch_union,
            norm_topk_prob=norm_topk_prob,
        )


# ---------------------------------------------------------------------------
# Fused Apple Silicon Metal Kernels (1-TG, NB <= 16, zero global scratch)
# ---------------------------------------------------------------------------

HOTROUTE_TREE_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    // Shared threadgroup bitmap of Stage-1 committed experts + cold-miss flag
    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0u) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * uint(NE);
    const uint d_raw = node_depth[b];
    const uint d_idx = (d_raw < uint(MAX_DEPTH)) ? d_raw : uint(MAX_DEPTH - 1);
    const float node_scale = depth_scale[d_idx] * branch_weight[b];

    float base_v[PER];
    float pen1[PER];
    bool taken[PER];

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            base_v[i] = sc[e] + bias[e];
            const float cp = cold_pen[e];
            pen1[i] = (slot_table[e] >= 0 || cp <= 0.0f) ? 0.0f : (cp * node_scale);
        } else {
            base_v[i] = -INFINITY;
            pen1[i] = 0.0f;
        }
        taken[i] = false;
    }

    int chosen[TOPK];
    // Stage 1: Tree-depth-, branch-confidence-, & rank-weighted selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = base_v[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        chosen[k] = bi;
        if (lane == 0u && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast exit: if NO node in the tree/burst batch committed a cold expert
        // (90%+ of layers under LuckyRoute), Stage 2 is identical -> skip!
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }

            // Stage 2: Tree-wide Batch-Union Free-Ride (strictly zero extra SSD reads)
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = base_v[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                    }
                }
                chosen[k] = bi;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            wsum += sc[chosen[j]];
        }
        const float inv = route_scale[0] / (wsum + 1e-20f);
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = sc[chosen[j]] * inv;
        }
    }
"""


HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0u) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * uint(NE);
    const uint d_raw = node_depth[b];
    const uint d_idx = (d_raw < uint(MAX_DEPTH)) ? d_raw : uint(MAX_DEPTH - 1);
    const float node_scale = depth_scale[d_idx] * branch_weight[b];

    float lval[PER];
    float pen1[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float v = lg[e];
            lval[i] = v;
            if (v > local_max) local_max = v;
            const float cp = cold_pen[e];
            pen1[i] = (slot_table[e] >= 0 || cp <= 0.0f) ? 0.0f : (cp * node_scale);
        } else {
            lval[i] = -INFINITY;
            pen1[i] = 0.0f;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float pval[PER];
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float d0 = lval[i] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            pval[i] = ex;
            local_sum += ex;
        } else {
            pval[i] = 0.0f;
        }
    }
    const float inv_sum = 1.0f / (simd_sum(local_sum) + 1e-20f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        pval[i] *= inv_sum;
    }

    int chosen[TOPK];
    float chosen_p[TOPK];
    // Stage 1: Tree-depth-, branch-confidence-, & rank-weighted logit selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bp = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = lval[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                    bp = pval[i];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float op = simd_shuffle_xor(bp, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bp = op;
            }
        }
        chosen[k] = bi;
        chosen_p[k] = bp;
        if (lane == 0u && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                float bp = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = lval[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                            bp = pval[i];
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    const float op = simd_shuffle_xor(bp, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                        bp = op;
                    }
                }
                chosen[k] = bi;
                chosen_p[k] = bp;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        if (NORM_TOPK != 0) {
            for (int j = 0; j < TOPK; ++j) {
                wsum += chosen_p[j];
            }
        }
        const float inv = (NORM_TOPK != 0) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = chosen_p[j] * inv;
        }
    }
"""


def build_tree_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    max_depth: int = 16,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap tree batch-union kernel body into a standalone .metal file for offline `xcrun metal`."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int MAX_DEPTH = {int(max_depth)};
constant int BATCH_UNION = {int(batch_union)};

kernel void hotroute_tree_batch_union(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* cold_pen [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device uint* node_depth [[buffer(4)]],
    const device float* depth_scale [[buffer(5)]],
    const device float* branch_weight [[buffer(6)]],
    const device float* rank_scale [[buffer(7)]],
    const device float* route_scale [[buffer(8)]],
    device uint* out_idx [[buffer(9)]],
    device float* out_w [[buffer(10)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_TREE_BATCH_UNION_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int MAX_DEPTH = {int(max_depth)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void hotroute_softmax_tree_batch_union(
    const device float* logits [[buffer(0)]],
    const device float* cold_pen [[buffer(1)]],
    const device int* slot_table [[buffer(2)]],
    const device uint* node_depth [[buffer(3)]],
    const device float* depth_scale [[buffer(4)]],
    const device float* branch_weight [[buffer(5)]],
    const device float* rank_scale [[buffer(6)]],
    device uint* out_idx [[buffer(7)]],
    device float* out_w [[buffer(8)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind: {kind!r} (expected 'score' or 'softmax')")


@cache
def _tree_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_tree_batch_union",
        input_names=[
            "scores",
            "bias",
            "cold_pen",
            "slot_table",
            "node_depth",
            "depth_scale",
            "branch_weight",
            "rank_scale",
            "route_scale",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_TREE_BATCH_UNION_SRC,
    )


def route_tree_batch_union_metal(
    scores_flat: Any,
    bias: Any,
    cold_pen: Any,
    slot_table: Any,
    node_depth: Any,
    depth_scale: Any,
    branch_weight: Any,
    rank_scale: Any,
    route_scale_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    max_depth: int = 16,
    batch_union: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_tree_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_tree_batch_union requires nb <= 16, got {nb}")
    k = _tree_batch_union_metal_kernel()
    return k(
        inputs=[
            scores_flat,
            bias,
            cold_pen,
            slot_table,
            node_depth,
            depth_scale,
            branch_weight,
            rank_scale,
            route_scale_arr,
        ],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )


@cache
def _softmax_tree_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_softmax_tree_batch_union",
        input_names=[
            "logits",
            "cold_pen",
            "slot_table",
            "node_depth",
            "depth_scale",
            "branch_weight",
            "rank_scale",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_SOFTMAX_TREE_BATCH_UNION_SRC,
    )


def route_softmax_tree_batch_union_metal(
    logits_flat: Any,
    cold_pen: Any,
    slot_table: Any,
    node_depth: Any,
    depth_scale: Any,
    branch_weight: Any,
    rank_scale: Any,
    nb: int,
    ne: int,
    topk: int,
    max_depth: int = 16,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_softmax_tree_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_softmax_tree_batch_union requires nb <= 16, got {nb}")
    k = _softmax_tree_batch_union_metal_kernel()
    return k(
        inputs=[logits_flat, cold_pen, slot_table, node_depth, depth_scale, branch_weight, rank_scale],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("MAX_DEPTH", max_depth),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )


# ---------------------------------------------------------------------------
# 5. Calibrated 4-Family Hardware Profiles & Trace-Based Throughput Simulator
# ---------------------------------------------------------------------------

# Grounded directly in M2 Ultra 192 GB (800 GB/s UMA, ~5.3 GB/s sustained F_NOCACHE NVMe)
# measurements in `benchmarks/results/speed_*.json` and `artifacts/generalization/gen_*.json`.
MODEL_PROFILES: Dict[str, MoEHardwareProfile] = {
    "DeepSeek-V4.1": MoEHardwareProfile(
        name="DeepSeek-V4.1-Flash-1214",
        family="deepseek_v41",
        n_layers=40,
        n_experts=384,
        topk=6,
        resident_fraction=0.50,
        mb_per_expert=18.80,
        ssd_bandwidth_gb_s=5.30,
        gpu_base_ms=59.0,
        gpu_slope_ms_per_tok=1.85,
        draft_ms_per_tok=0.55,
        prefetch_overlap_frac=0.72,
        batch_correlation=0.38,
        cold_zipf_pool_frac=0.26,
        penalty_space="score",
        native_mtp_depth=4,
    ),
    "GLM-5.3-Flash": MoEHardwareProfile(
        name="GLM-5.3-Flash-oQ4e-mtp",
        family="glm5_next",
        n_layers=42,
        n_experts=288,
        topk=8,
        resident_fraction=0.48,
        mb_per_expert=14.16,
        ssd_bandwidth_gb_s=5.30,
        gpu_base_ms=50.0,
        gpu_slope_ms_per_tok=1.70,
        draft_ms_per_tok=0.65,
        prefetch_overlap_frac=0.68,
        batch_correlation=0.36,
        cold_zipf_pool_frac=0.30,
        penalty_space="score",
        native_mtp_depth=3,
    ),
    "Mistral-5-Nano": MoEHardwareProfile(
        name="Mistral-5-Nano-95B-oQ4e-mtp",
        family="mistral_large5",
        n_layers=28,
        n_experts=512,
        topk=10,
        resident_fraction=0.48,
        mb_per_expert=3.34,
        ssd_bandwidth_gb_s=5.30,
        gpu_base_ms=34.0,
        gpu_slope_ms_per_tok=1.20,
        draft_ms_per_tok=0.50,
        prefetch_overlap_frac=0.70,
        batch_correlation=0.34,
        cold_zipf_pool_frac=0.25,
        penalty_space="score",
        native_mtp_depth=3,
    ),
    "Mistral-5-Flash": MoEHardwareProfile(
        name="Mistral-5-Flash-422B-oQ4e-mtp",
        family="mistral_large5",
        n_layers=40,
        n_experts=512,
        topk=10,
        resident_fraction=0.50,
        mb_per_expert=10.50,
        ssd_bandwidth_gb_s=5.30,
        gpu_base_ms=56.0,
        gpu_slope_ms_per_tok=1.95,
        draft_ms_per_tok=0.60,
        prefetch_overlap_frac=0.70,
        batch_correlation=0.34,
        cold_zipf_pool_frac=0.25,
        penalty_space="score",
        native_mtp_depth=3,
    ),
    "Qwen4-35B": MoEHardwareProfile(
        name="Qwen4-35B-A3B-oQ4e-mtp",
        family="qwen4_moe",
        n_layers=40,
        n_experts=256,
        topk=8,
        resident_fraction=0.48,
        mb_per_expert=1.77,
        ssd_bandwidth_gb_s=5.30,
        gpu_base_ms=29.0,
        gpu_slope_ms_per_tok=1.05,
        draft_ms_per_tok=0.45,
        prefetch_overlap_frac=0.70,
        batch_correlation=0.36,
        cold_zipf_pool_frac=0.25,
        penalty_space="logit",
        native_mtp_depth=3,
    ),
}


@dataclass(frozen=True)
class WorkloadRegime:
    """Measured cache hit rates & speculation acceptance characteristics per regime."""

    name: str
    stock_hit_rate: float
    lucky_hit_rate: float
    mtp_alpha: float
    sam_trigger_prob: float  # Probability a coding/agent SAM suffix match fires
    sam_match_len: int  # Average SAM match length when triggered
    sam_alpha: float  # Per-step acceptance inside a SAM match
    tree_branch_gain: float  # Expected acceptance multiplier from 2-way tree branching at top levels


# Calibrated directly from `benchmarks/results/speed_*.json` across all 4 MoE families
FAMILY_REGIMES: Dict[str, Tuple[WorkloadRegime, ...]] = {
    "DeepSeek-V4.1": (
        WorkloadRegime("coding_burst_sam", 0.9495, 0.9975, 0.85, 0.65, 11, 0.95, 1.18),
        WorkloadRegime("coding_warm", 0.9495, 0.9960, 0.84, 0.25, 8, 0.93, 1.20),
        WorkloadRegime("topic_switch", 0.9150, 0.9725, 0.60, 0.05, 5, 0.88, 1.24),
        WorkloadRegime("cold_start", 0.9070, 0.9600, 0.78, 0.00, 0, 0.00, 1.18),
    ),
    "GLM-5.3-Flash": (
        WorkloadRegime("coding_burst_sam", 0.8285, 0.9650, 0.75, 0.65, 11, 0.94, 1.18),
        WorkloadRegime("coding_warm", 0.8285, 0.9568, 0.74, 0.25, 8, 0.92, 1.20),
        WorkloadRegime("topic_switch", 0.8400, 0.9490, 0.60, 0.05, 5, 0.87, 1.22),
        WorkloadRegime("cold_start", 0.8160, 0.9340, 0.65, 0.00, 0, 0.00, 1.16),
    ),
    "Mistral-5-Nano": (
        WorkloadRegime("coding_burst_sam", 0.9240, 0.9870, 0.60, 0.65, 11, 0.94, 1.22),
        WorkloadRegime("coding_warm", 0.9240, 0.9865, 0.59, 0.25, 8, 0.92, 1.24),
        WorkloadRegime("topic_switch", 0.9070, 0.9710, 0.52, 0.05, 5, 0.87, 1.25),
        WorkloadRegime("cold_start", 0.8790, 0.9320, 0.64, 0.00, 0, 0.00, 1.18),
    ),
    "Mistral-5-Flash": (
        WorkloadRegime("coding_burst_sam", 0.9200, 0.9880, 0.76, 0.65, 11, 0.94, 1.20),
        WorkloadRegime("coding_warm", 0.9200, 0.9860, 0.74, 0.25, 8, 0.92, 1.22),
        WorkloadRegime("topic_switch", 0.8950, 0.9680, 0.56, 0.05, 5, 0.87, 1.24),
        WorkloadRegime("cold_start", 0.8750, 0.9450, 0.68, 0.00, 0, 0.00, 1.18),
    ),
    "Qwen4-35B": (
        WorkloadRegime("coding_burst_sam", 0.9455, 0.9880, 0.74, 0.65, 11, 0.94, 1.20),
        WorkloadRegime("coding_warm", 0.9455, 0.9875, 0.73, 0.25, 8, 0.92, 1.22),
        WorkloadRegime("topic_switch", 0.9350, 0.9740, 0.66, 0.05, 5, 0.87, 1.24),
        WorkloadRegime("cold_start", 0.9140, 0.9540, 0.69, 0.00, 0, 0.00, 1.18),
    ),
}


@dataclass(frozen=True)
class StrategySimResult:
    """Aggregated trace-simulation result for one strategy on one (family, regime)."""

    strategy: str
    mean_d: float
    mean_accepted: float
    mean_cold_union: float
    mean_ssd_mb_per_tok: float
    mean_gpu_ms: float
    mean_ssd_ms: float
    throughput_tps: float
    speedup_vs_stock: float


def simulate_family_regime(
    family_key: str,
    regime: WorkloadRegime,
    n_steps: int = 80,
    seed: int = 42,
) -> Dict[str, StrategySimResult]:
    """Run deterministic trace simulation comparing 5 speculative strategies on `(family, regime)`.

    Strategies:
      1. `stock_fixed_mtp`: Stock offload (LuckyRoute OFF) + fixed native MTP depth.
      2. `stock_naive_burst`: Stock offload + naive fixed burst (`d=12`), illustrating SSD collapse.
      3. `lucky_fixed_mtp`: LuckyRoute 3-Head Co-Design + fixed native MTP depth.
      4. `lucky_adaptive_burst`: LuckyRoute + `AdaptiveBurstController` + `SuffixAutomatonDrafter`.
      5. `lucky_tree_burst`: Full Co-Design (LuckyRoute + Adaptive Burst + `CacheGuidedTreePruner`
         + `TreeBatchUnionRouter`, `NB <= 16`).
    """
    hw = MODEL_PROFILES[family_key]
    rng = np.random.default_rng(seed)

    # Pre-generate identical step-level SAM events and hit-rate jitter across all strategies
    sam_fires = rng.random(n_steps) < regime.sam_trigger_prob
    hit_jitter = rng.normal(0.0, 0.003, size=n_steps)
    alpha_jitter = rng.normal(0.0, 0.025, size=n_steps)

    def _step_alphas(step_idx: int, use_sam: bool, d_cap: int = 15) -> Tuple[np.ndarray, int]:
        mtp_a = float(np.clip(regime.mtp_alpha + alpha_jitter[step_idx], 0.35, 0.95))
        mtp_curve = [float(np.clip(mtp_a * (0.985 ** i), 0.20, 0.96)) for i in range(d_cap)]
        if use_sam and sam_fires[step_idx] and regime.sam_match_len > 0:
            ml = min(regime.sam_match_len, d_cap)
            sam_curve = tuple(float(np.clip(regime.sam_alpha * (0.988 ** i), 0.40, 0.98)) for i in range(ml))
            fake_match = SAMDraftMatch(
                match_len=ml,
                tokens=tuple(range(ml)),
                step_alphas=sam_curve,
                source_endpos=0,
            )
            return fuse_sam_and_mtp_alphas(fake_match, mtp_curve, d_cap), ml
        return np.array(mtp_curve, dtype=np.float64), 0

    def _run_fixed(
        name: str,
        hit_base: float,
        fixed_d: int,
        use_sam: bool,
        prefetch_hide: float,
    ) -> StrategySimResult:
        tot_tok = tot_ms = tot_gpu = tot_ssd = tot_cold = 0.0
        for t in range(n_steps):
            hr = float(np.clip(hit_base + hit_jitter[t], 0.50, 0.9995))
            alphas, sam_len = _step_alphas(t, use_sam=use_sam, d_cap=max(fixed_d, 15))
            _, acc, cold_u, gpu_ms, ssd_ms = predict_cycle_metrics(
                draft_len=fixed_d,
                alphas=alphas,
                hit_rate=hr,
                hw=hw,
                sam_prefix_len=min(sam_len, fixed_d),
                prefetch_hide_frac=prefetch_hide,
            )
            tot_tok += acc
            tot_ms += gpu_ms + ssd_ms
            tot_gpu += gpu_ms
            tot_ssd += ssd_ms
            tot_cold += cold_u
        tps = tot_tok / (tot_ms / 1000.0)
        ssd_mb_per_tok = (tot_cold * hw.mb_per_expert) / max(tot_tok, 1e-6)
        return StrategySimResult(
            strategy=name,
            mean_d=float(fixed_d),
            mean_accepted=tot_tok / n_steps,
            mean_cold_union=tot_cold / n_steps,
            mean_ssd_mb_per_tok=ssd_mb_per_tok,
            mean_gpu_ms=tot_gpu / n_steps,
            mean_ssd_ms=tot_ssd / n_steps,
            throughput_tps=tps,
            speedup_vs_stock=1.0,
        )

    # Stock offload uses single-layer reactive prefetch (lower overlap ~0.25 vs Head-2's 0.68-0.72)
    r_stock = _run_fixed("stock_fixed_mtp", regime.stock_hit_rate, hw.native_mtp_depth, False, prefetch_hide=0.25)
    r_naive_burst = _run_fixed("stock_naive_burst", regime.stock_hit_rate, 12, True, prefetch_hide=0.25)
    r_lucky_fixed = _run_fixed(
        "lucky_fixed_mtp", regime.lucky_hit_rate, hw.native_mtp_depth, False, prefetch_hide=hw.prefetch_overlap_frac
    )

    # Strategy 4: LuckyRoute + AdaptiveBurstController + SuffixAutomatonDrafter
    ctrl = AdaptiveBurstController(
        hw=hw,
        cfg=BurstControllerConfig(d_min=1, d_max=15),
        initial_hit_rate=regime.lucky_hit_rate,
        initial_alpha=regime.mtp_alpha,
    )
    tot_d = tot_tok = tot_ms = tot_gpu = tot_ssd = tot_cold = 0.0
    for t in range(n_steps):
        hr = float(np.clip(regime.lucky_hit_rate + hit_jitter[t], 0.50, 0.9995))
        alphas, sam_len = _step_alphas(t, use_sam=True, d_cap=15)
        sam_obj = (
            SAMDraftMatch(
                match_len=sam_len,
                tokens=tuple(range(sam_len)),
                step_alphas=tuple(float(x) for x in alphas[:sam_len]),
                source_endpos=0,
            )
            if sam_len > 0
            else None
        )
        dec = ctrl.select_draft_length(step_alphas=alphas, hit_rate=hr, sam_match=sam_obj, apply_hysteresis=(t > 0))
        ctrl.observe(observed_hit_rate=hr, observed_accept_rate=float(alphas[0]))
        tot_d += dec.draft_len
        tot_tok += dec.expected_accepted
        tot_ms += dec.expected_cycle_ms
        tot_gpu += dec.expected_gpu_ms
        tot_ssd += dec.expected_ssd_ms
        tot_cold += dec.expected_cold_union
    r_adapt = StrategySimResult(
        strategy="lucky_adaptive_burst",
        mean_d=tot_d / n_steps,
        mean_accepted=tot_tok / n_steps,
        mean_cold_union=tot_cold / n_steps,
        mean_ssd_mb_per_tok=(tot_cold * hw.mb_per_expert) / max(tot_tok, 1e-6),
        mean_gpu_ms=tot_gpu / n_steps,
        mean_ssd_ms=tot_ssd / n_steps,
        throughput_tps=tot_tok / (tot_ms / 1000.0),
        speedup_vs_stock=1.0,
    )

    # Strategy 5: Full Co-Design (Adaptive Burst + CacheGuidedTreePruner + TreeBatchUnionRouter)
    # Uses Dinkelbach renewal-reward selection (maximize E[acc] - lambda_hat * E[T_s]) when
    # adding secondary free-ride sibling branches within NB<=16 so tree expansion strictly
    # improves long-run throughput E[sum acc] / E[sum T] even on mixed SAM+MTP streams.
    ctrl_tree = AdaptiveBurstController(
        hw=hw,
        cfg=BurstControllerConfig(d_min=1, d_max=15),
        initial_hit_rate=regime.lucky_hit_rate,
        initial_alpha=regime.mtp_alpha,
    )
    tot_d = tot_tok = tot_ms = tot_gpu = tot_ssd = tot_cold = 0.0
    for t in range(n_steps):
        hr = float(np.clip(regime.lucky_hit_rate + hit_jitter[t], 0.50, 0.9995))
        alphas, sam_len = _step_alphas(t, use_sam=True, d_cap=15)
        sam_obj = (
            SAMDraftMatch(
                match_len=sam_len,
                tokens=tuple(range(sam_len)),
                step_alphas=tuple(float(x) for x in alphas[:sam_len]),
                source_endpos=0,
            )
            if sam_len > 0
            else None
        )
        base_dec = ctrl_tree.select_draft_length(
            step_alphas=alphas, hit_rate=hr, sam_match=sam_obj, apply_hysteresis=(t > 0)
        )
        # Running throughput estimate lambda_hat (tok/s) for Dinkelbach renewal-reward criterion
        lambda_hat = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0.0 else base_dec.expected_tps
        base_surplus = base_dec.expected_accepted - lambda_hat * (base_dec.expected_cycle_ms / 1000.0)
        best_tree_tuple = (
            base_surplus,
            base_dec.draft_len,
            base_dec.expected_accepted,
            base_dec.expected_cold_union,
            base_dec.expected_gpu_ms,
            base_dec.expected_ssd_ms,
        )
        miss_rate = 1.0 - hr
        for k_sib in (2, 4):
            d_p = min(base_dec.draft_len, 15 - k_sib)
            if d_p < 1:
                continue
            linear_acc = expected_tokens_accepted(alphas[:d_p])
            uncertainty = float(np.clip(1.0 - float(alphas[0]), 0.04, 0.55))
            branch_lift = 1.0 + (regime.tree_branch_gain - 1.0) * (0.55 if k_sib == 2 else 0.95) * min(
                1.0, uncertainty / 0.25
            )
            tree_acc = min(1.0 + float(d_p), linear_acc * branch_lift)
            n_primary = 1 + d_p
            cold_primary = expected_total_cold_union(n_primary, miss_rate, hw)
            cold_full = expected_total_cold_union(n_primary + k_sib, miss_rate, hw)
            cold_pruned = cold_primary + 0.35 * max(0.0, cold_full - cold_primary)
            _, acc_t, cold_t, gpu_t, ssd_t = predict_cycle_metrics(
                draft_len=d_p,
                alphas=alphas,
                hit_rate=hr,
                hw=hw,
                sam_prefix_len=min(sam_len, d_p),
                tree_expected_accepted=tree_acc,
                tree_extra_nodes=k_sib,
                cold_union_override=cold_pruned,
            )
            surplus_t = acc_t - lambda_hat * ((gpu_t + ssd_t) / 1000.0)
            if surplus_t > best_tree_tuple[0]:
                best_tree_tuple = (surplus_t, d_p + k_sib, acc_t, cold_t, gpu_t, ssd_t)

        ctrl_tree.observe(observed_hit_rate=hr, observed_accept_rate=float(alphas[0]))
        _, eff_nodes_m1, acc_t, cold_t, gpu_t, ssd_t = best_tree_tuple
        tot_d += eff_nodes_m1
        tot_tok += acc_t
        tot_ms += gpu_t + ssd_t
        tot_gpu += gpu_t
        tot_ssd += ssd_t
        tot_cold += cold_t

    r_tree = StrategySimResult(
        strategy="lucky_tree_burst",
        mean_d=tot_d / n_steps,
        mean_accepted=tot_tok / n_steps,
        mean_cold_union=tot_cold / n_steps,
        mean_ssd_mb_per_tok=(tot_cold * hw.mb_per_expert) / max(tot_tok, 1e-6),
        mean_gpu_ms=tot_gpu / n_steps,
        mean_ssd_ms=tot_ssd / n_steps,
        throughput_tps=tot_tok / (tot_ms / 1000.0),
        speedup_vs_stock=1.0,
    )

    base_tps = max(r_stock.throughput_tps, 1e-6)
    results = {}
    for res in (r_stock, r_naive_burst, r_lucky_fixed, r_adapt, r_tree):
        results[res.strategy] = StrategySimResult(
            strategy=res.strategy,
            mean_d=res.mean_d,
            mean_accepted=res.mean_accepted,
            mean_cold_union=res.mean_cold_union,
            mean_ssd_mb_per_tok=res.mean_ssd_mb_per_tok,
            mean_gpu_ms=res.mean_gpu_ms,
            mean_ssd_ms=res.mean_ssd_ms,
            throughput_tps=res.throughput_tps,
            speedup_vs_stock=res.throughput_tps / base_tps,
        )
    return results


def simulate_all_families(n_steps: int = 80, seed: int = 42) -> Dict[str, Dict[str, Dict[str, StrategySimResult]]]:
    """Run full 4-family (5-model) x 4-regime trace simulation."""
    report: Dict[str, Dict[str, Dict[str, StrategySimResult]]] = {}
    for fam_key, regimes in FAMILY_REGIMES.items():
        report[fam_key] = {}
        for idx, reg in enumerate(regimes):
            report[fam_key][reg.name] = simulate_family_regime(
                fam_key, reg, n_steps=n_steps, seed=seed + 31 * idx
            )
    return report
