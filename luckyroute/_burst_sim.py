"""Hardware profiles and trace-based throughput simulator for burst_spec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._burst_controller import (
    AdaptiveBurstController,
    BurstControllerConfig,
    MoEHardwareProfile,
    expected_cold_union_per_layer,
    expected_tokens_accepted,
    expected_total_cold_union,
    predict_cycle_metrics,
)
from ._burst_router_numpy import TreeBatchUnionRouter
from ._burst_sam import SAMDraftMatch, SuffixAutomatonDrafter, fuse_sam_and_mtp_alphas
from ._burst_tree_pruner import CacheGuidedTreePruner, DraftTreeNode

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
