"""Submodule of luckyroute.burst_spec."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ._burst_sam import fuse_sam_and_mtp_alphas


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
