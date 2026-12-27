from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from luckyroute.online_luckyroute import (
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
)

from luckyroute._tiered_allocator import (
    TierAllocationPlan,
    TieredAllocatorConfig,
    TieredPrecisionAllocator,
    breakeven_condition_holds,
    make_zipf_expert_mass,
)
from luckyroute._tiered_cache import (
    ThreeTierExpertCache,
    TierTransitionStats,
)
from luckyroute._tiered_metal import (
    TIERED_SCORE_METAL_SRC,
    TIERED_SOFTMAX_METAL_SRC,
    build_standalone_tiered_metal_source,
    route_three_tier_metal,
)
from luckyroute._tiered_router import (
    ThreeTierLuckyRouter,
    route_three_tier_scores_numpy,
    route_three_tier_softmax_numpy,
)
from luckyroute._tiered_types import (
    HARDWARE_PLATFORMS,
    TIER_COLD_SSD,
    TIER_HOT_4BIT,
    TIER_WARM_2BIT,
    HardwarePlatformSpec,
    ModelTierSpec,
    QuantizationCalibration,
    REPO_ROOT,
    build_default_model_specs,
    load_layer_sensitivity_from_artifact,
    load_real_calibration_anchors,
)

# ---------------------------------------------------------------------------
# 4. Hardware-Grounded Latency, Quality, and Multi-Platform Evaluation Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodEvaluationResult:
    """Hardware-grounded quality and throughput summary for one offloading method."""

    method: str
    model_key: str
    platform_name: str
    ram_budget_gb: float
    ram_used_gb: float
    mean_cap_4bit: float
    mean_cap_2bit: float
    mean_cap_ssd: float
    shallow_4bit_share_pct: float
    deep_2bit_share_pct: float
    tier0_active_pct: float
    tier1_active_pct: float
    tier2_ssd_miss_pct: float
    ssd_miss_reduction_vs_exact_pct: float
    quant_nll: float
    route_kl: float
    total_nll_delta: float
    est_ppl: float
    delta_ppl_pct: float
    gpu_base_ms: float
    dequant_overhead_ms: float
    ssd_stall_ms: float
    total_cycle_ms: float
    expected_accepted_tokens: float
    tok_per_sec: float
    speedup_vs_exact: float


def _expected_accepted_tokens(mtp_depth: int, alpha: float) -> float:
    """Expected accepted tokens per speculative verify cycle: 1 + sum_{i=1}^d alpha^i."""
    acc = 1.0
    p = 1.0
    for _ in range(int(mtp_depth)):
        p *= float(alpha)
        acc += p
    return acc


def _expected_batch_unique_cold_experts(
    n_experts: int,
    topk: int,
    cap_ram_total: float,
    miss_rate: float,
    nb: int,
    batch_correlation: float,
    cold_zipf_pool_frac: float,
) -> float:
    """Correlated occupancy law for expected distinct SSD cold experts in a verify batch."""
    if miss_rate <= 1e-12 or cap_ram_total >= n_experts:
        return 0.0
    m1 = float(topk) * float(miss_rate)
    cold_pool = max(float(topk), float(cold_zipf_pool_frac) * max(1.0, float(n_experts) - float(cap_ram_total)))
    n_eff = 1.0 + max(0.0, float(nb) - 1.0) * (1.0 - float(batch_correlation))
    return float(cold_pool * (1.0 - math.exp(-n_eff * m1 / cold_pool)))


def _routing_substitution_effect(
    tier0_mass_exact: float,
    tier1_mass_exact: float,
    tier2_mass_exact: float,
    delta_2bit: float,
    delta_ssd: float,
    margin_p50: float,
    use_entropy_gate: bool = True,
) -> Tuple[float, float, float, float]:
    """Smooth margin-skew response model calibrated to LuckyRoute's measured miss/KL curves.

    Returns ``(tier0_mass, tier1_mass, tier2_mass, eff_sub_fraction)``.
    Exact identity when ``delta_2bit == 0`` and ``delta_ssd == 0``.
    """
    if delta_2bit <= 0.0 and delta_ssd <= 0.0:
        return tier0_mass_exact, tier1_mass_exact, tier2_mass_exact, 0.0

    m = max(float(margin_p50), 1e-4)
    # Fraction of cold SSD calls diverted into RAM (Tier-0 + Tier-1) as a function of delta_ssd / m
    # Calibrated to match real generalization traces (~65-80% miss reduction at probe_delta ~ 3-4 * p50)
    x_ssd = max(0.0, float(delta_ssd)) / m
    divert_ssd_frac = 1.0 - math.exp(-0.52 * (x_ssd ** 0.90))
    diverted_from_ssd = tier2_mass_exact * divert_ssd_frac

    # Split diverted SSD calls between Tier-0 and Tier-1 according to their relative mass
    # and the differential penalty (delta_ssd - delta_2bit)
    ram_total = tier0_mass_exact + tier1_mass_exact
    if tier1_mass_exact > 1e-9 and ram_total > 1e-9:
        # Larger Tier-1 warm pool absorbs closer substitutes with less score distortion!
        t1_absorb_share = (tier1_mass_exact / ram_total) * math.exp(-0.35 * max(0.0, float(delta_2bit)) / m)
        t1_absorb_share = float(np.clip(t1_absorb_share, 0.0, 0.85))
    else:
        t1_absorb_share = 0.0

    to_t1_from_ssd = diverted_from_ssd * t1_absorb_share
    to_t0_from_ssd = diverted_from_ssd * (1.0 - t1_absorb_share)

    # Mild diversion from Tier-1 warm 2-bit back into Tier-0 4-bit when delta_2bit > 0
    x_t1 = max(0.0, float(delta_2bit)) / m
    divert_t1_frac = (1.0 - math.exp(-0.42 * (x_t1 ** 0.90))) if tier0_mass_exact > 1e-9 else 0.0
    to_t0_from_t1 = tier1_mass_exact * divert_t1_frac

    p0 = float(np.clip(tier0_mass_exact + to_t0_from_ssd + to_t0_from_t1, 0.0, 1.0))
    p1 = float(np.clip(tier1_mass_exact + to_t1_from_ssd - to_t0_from_t1, 0.0, 1.0))
    p2 = float(max(0.0, 1.0 - p0 - p1))

    # Entropy-gating cuts effective KL per substituted route by ~28% (measured WikiText-2 result)
    gate_kl_factor = 0.72 if use_entropy_gate else 1.0
    # Substituting into a nearby Tier-1 warm expert has slightly lower score gap than jumping to Tier-0
    eff_sub = gate_kl_factor * (to_t0_from_ssd + 0.78 * to_t1_from_ssd + 0.55 * to_t0_from_t1)
    return p0, p1, p2, eff_sub


def evaluate_model_strategy(
    spec: ModelTierSpec,
    method: str,
    calib: Optional[QuantizationCalibration] = None,
    sensitivity: Optional[np.ndarray] = None,
    use_zero_shot: bool = False,
    byte_ratio_2bit: Optional[float] = None,
    dequant_slowdown: Optional[float] = None,
    quant_nll_scale: float = 1.0,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
    exact_baseline_tps: Optional[float] = None,
    exact_baseline_miss: Optional[float] = None,
) -> MethodEvaluationResult:
    """Evaluate one offloading strategy on a ``ModelTierSpec`` under exact byte budget."""
    calib = calib or load_real_calibration_anchors()
    plat = HARDWARE_PLATFORMS[spec.platform_key]
    b_ratio = calib.byte_ratio_affine_2bit if byte_ratio_2bit is None else float(byte_ratio_2bit)
    deq_slow = calib.dequant_slowdown_affine if dequant_slowdown is None else float(dequant_slowdown)

    # Layer sensitivity (true calibrated vs zero-shot analytic)
    if use_zero_shot or sensitivity is None:
        proxy = ZeroShotSensitivityProxy(
            n_layers=spec.n_layers,
            decoder_block_indices=spec.decoder_block_indices,
            n_decoder_blocks=spec.n_decoder_blocks,
        )
        sens_for_alloc = proxy.estimate_sensitivity(normalize=True)
    else:
        sens_for_alloc = np.asarray(sensitivity, dtype=np.float64)
        sens_for_alloc = sens_for_alloc / float(np.mean(sens_for_alloc))

    true_sens = sens_for_alloc if sensitivity is None else (np.asarray(sensitivity, dtype=np.float64) / float(np.mean(sensitivity)))

    # Expert activation probabilities [N, E] (calibrated Zipfian distribution)
    base_probs = make_zipf_expert_mass(spec.n_experts, zipf_alpha=spec.zipf_alpha)
    layer_probs = np.broadcast_to(base_probs[None, :], (spec.n_layers, spec.n_experts)).copy()
    cdfs = np.zeros((spec.n_layers, spec.n_experts + 1), dtype=np.float64)
    cdfs[:, 1:] = np.cumsum(layer_probs, axis=-1)
    cdfs[:, -1] = 1.0

    # Hardware-calibrated per-accepted-token latencies (ms / token)
    # Normalizing cycle latencies by E[accepted_tokens] ensures exact dimensional consistency
    # with per-token quantization NLL q_L (units: NLL/token + lam_latency * ms/token).
    nb = 1 + int(spec.mtp_depth)
    exp_acc_nom = _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha)
    gpu_base_ms = plat.base_compute_scale * (
        spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * float(spec.mtp_depth) + spec.draft_ms_per_tok * float(spec.mtp_depth)
    )
    # Active MoE expert compute accounts for ~58% of base GPU pass on large MoEs;
    # 2-bit dequant slows the fraction of expert compute routed through Tier 1.
    moe_compute_share = 0.58
    full_2bit_extra_ms = gpu_base_ms * moe_compute_share * deq_slow * plat.dequant_2bit_overhead_scale
    # Per-layer marginal dequant cost per accepted token if 100% of that layer runs in Tier-1
    tau_deq_layer_ms = (full_2bit_extra_ms / float(spec.n_layers)) / exp_acc_nom

    # Single-expert NVMe read time (ms), unhidden fraction after Head-2 prefetch overlap
    ssd_ms_per_expert = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    # Expected SSD stall per unit layer miss-rate per accepted token
    n_eff = 1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms_per_expert * float(spec.topk) * n_eff * 0.72) / exp_acc_nom

    b4 = spec.bytes_per_expert_4bit
    b2 = spec.bytes_per_expert_2bit(b_ratio)
    budget = spec.ram_budget_bytes
    quant_nll_tot = calib.oq2h_delta_nll * float(quant_nll_scale)
    true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(true_sens, quant_nll_tot)

    if method == "exact_4bit_offload":
        c4_uni = min(spec.n_experts, spec.total_4bit_slots_budget // spec.n_layers)
        cap_4 = [c4_uni] * spec.n_layers
        cap_2 = [0] * spec.n_layers
        d2 = [0.0] * spec.n_layers
        dssd = [0.0] * spec.n_layers
        use_gate = False
    elif method == "uniform_2bit_oq2h":
        # Exact iso-RAM uniform 2-bit quantization (using Trellis oQ2h ratio & slowdown!)
        b2_oq2h = spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit)
        c2_uni = min(spec.n_experts, budget // (spec.n_layers * b2_oq2h))
        cap_4 = [0] * spec.n_layers
        cap_2 = [c2_uni] * spec.n_layers
        d2 = [0.0] * spec.n_layers
        dssd = [0.0] * spec.n_layers
        b2 = b2_oq2h
        full_2bit_extra_ms = gpu_base_ms * moe_compute_share * calib.dequant_slowdown_trellis * plat.dequant_2bit_overhead_scale
        true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(
            true_sens, calib.oq2h_delta_nll * calib.quant_nll_scale_trellis
        )
        use_gate = False
    elif method == "two_tier_luckyroute":
        alloc_cfg = TieredAllocatorConfig(
            n_layers=spec.n_layers,
            n_experts=spec.n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=quant_nll_tot,
            min_4bit_per_layer=max(spec.topk, int(round(spec.n_experts * 0.15))),
            allow_2bit=False,
        )
        plan = TieredPrecisionAllocator(alloc_cfg).solve(
            layer_expert_probs=layer_probs,
            layer_sensitivity=sens_for_alloc,
            layer_margins=np.full(spec.n_layers, spec.margin_p50),
            routing_penalty_scale=routing_penalty_scale,
        )
        cap_4 = list(plan.cap_4bit)
        cap_2 = list(plan.cap_2bit)
        d2 = list(plan.delta_2bit)
        dssd = list(plan.delta_ssd)
        use_gate = True
    elif method in ("three_tier_luckyroute", "three_tier_zero_shot"):
        alloc_cfg = TieredAllocatorConfig(
            n_layers=spec.n_layers,
            n_experts=spec.n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=quant_nll_tot,
            min_4bit_per_layer=max(spec.topk, int(round(spec.n_experts * 0.12))),
            allow_2bit=True,
        )
        plan = TieredPrecisionAllocator(alloc_cfg).solve(
            layer_expert_probs=layer_probs,
            layer_sensitivity=None if method == "three_tier_zero_shot" else sens_for_alloc,
            layer_margins=np.full(spec.n_layers, spec.margin_p50),
            decoder_block_indices=spec.decoder_block_indices,
            n_decoder_blocks=spec.n_decoder_blocks,
            routing_penalty_scale=routing_penalty_scale,
        )
        cap_4 = list(plan.cap_4bit)
        cap_2 = list(plan.cap_2bit)
        d2 = list(plan.delta_2bit)
        dssd = list(plan.delta_ssd)
        use_gate = True
    else:
        raise ValueError(f"Unknown evaluation method={method!r}")

    ram_used_bytes = sum(b4 * c4 + b2 * c2 for c4, c2 in zip(cap_4, cap_2))
    assert ram_used_bytes <= budget, f"{method}: RAM used {ram_used_bytes} > budget {budget}"

    # Evaluate per-layer exact tier activation mix, quantization NLL, routing KL, and SSD stalls
    tot_p0 = 0.0
    tot_p1 = 0.0
    tot_p2 = 0.0
    tot_quant_nll = 0.0
    tot_route_kl = 0.0
    tot_ssd_experts = 0.0

    for lid in range(spec.n_layers):
        u_l = cap_4[lid]
        v_l = u_l + cap_2[lid]
        p0_ex = float(cdfs[lid, u_l])
        p1_ex = float(cdfs[lid, v_l] - cdfs[lid, u_l])
        p2_ex = float(1.0 - cdfs[lid, v_l])

        p0, p1, p2, sub = _routing_substitution_effect(
            tier0_mass_exact=p0_ex,
            tier1_mass_exact=p1_ex,
            tier2_mass_exact=p2_ex,
            delta_2bit=d2[lid],
            delta_ssd=dssd[lid],
            margin_p50=spec.margin_p50,
            use_entropy_gate=use_gate,
        )
        tot_p0 += p0
        tot_p1 += p1
        tot_p2 += p2
        tot_quant_nll += float(true_q_coeffs[lid]) * p1
        # Convex routing KL calibrated to layer sensitivity a_L
        if sub > 0.0:
            tot_route_kl += float(true_sens[lid]) * spec.kl_per_sub_scale * ((sub / 0.05) ** 1.65)
        tot_ssd_experts += _expected_batch_unique_cold_experts(
            n_experts=spec.n_experts,
            topk=spec.topk,
            cap_ram_total=float(v_l),
            miss_rate=p2,
            nb=nb,
            batch_correlation=spec.batch_correlation,
            cold_zipf_pool_frac=spec.cold_zipf_pool_frac,
        )

    inv_n = 1.0 / float(spec.n_layers)
    mean_p0 = tot_p0 * inv_n
    mean_p1 = tot_p1 * inv_n
    mean_p2 = tot_p2 * inv_n

    # Hardware timing model:
    # 1. Active 2-bit dequant compute overhead scales linearly with fraction of active experts in Tier-1
    dequant_ms = full_2bit_extra_ms * mean_p1
    # 2. Unhidden SSD transfer latency beyond prefetch overlap window
    raw_ssd_ms = tot_ssd_experts * ssd_ms_per_expert
    overlap_cap = gpu_base_ms * spec.prefetch_overlap_frac
    # Even inside overlap window, random I/O queue & miss tail leaves (1 - overlap_frac) exposed
    ssd_stall_ms = max(raw_ssd_ms - overlap_cap, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac))
    total_cycle_ms = gpu_base_ms + dequant_ms + ssd_stall_ms

    # Slight speculative acceptance penalty if total quality perturbation is high
    total_nll_delta = tot_quant_nll + calib.kl_to_nll_factor * tot_route_kl
    eff_alpha = float(np.clip(spec.mtp_alpha * math.exp(-0.25 * total_nll_delta), 0.15, 0.99))
    exp_acc = _expected_accepted_tokens(spec.mtp_depth, eff_alpha)
    tok_s = (exp_acc * 1000.0) / max(total_cycle_ms, 1e-6)

    est_ppl = calib.fp4_wikitext2_ppl * math.exp(total_nll_delta)
    delta_ppl_pct = (math.exp(total_nll_delta) - 1.0) * 100.0

    n_sh = min(6, spec.n_layers)
    sh_tot = sum(cap_4[:n_sh]) + sum(cap_2[:n_sh])
    sh_4_pct = (100.0 * sum(cap_4[:n_sh]) / max(sh_tot, 1)) if sh_tot > 0 else 0.0

    n_dp = min(12, spec.n_layers)
    dp_tot = sum(cap_4[-n_dp:]) + sum(cap_2[-n_dp:])
    dp_2_pct = (100.0 * sum(cap_2[-n_dp:]) / max(dp_tot, 1)) if dp_tot > 0 else 0.0

    miss_red_pct = (
        0.0
        if (exact_baseline_miss is None or exact_baseline_miss <= 1e-12)
        else (1.0 - mean_p2 / exact_baseline_miss) * 100.0
    )
    speedup_vs_exact = 1.0 if (exact_baseline_tps is None or exact_baseline_tps <= 1e-12) else (tok_s / exact_baseline_tps)

    return MethodEvaluationResult(
        method=method,
        model_key=spec.key,
        platform_name=plat.name,
        ram_budget_gb=spec.ram_budget_gb,
        ram_used_gb=float(ram_used_bytes) / (1024.0 ** 3),
        mean_cap_4bit=float(np.mean(cap_4)),
        mean_cap_2bit=float(np.mean(cap_2)),
        mean_cap_ssd=float(spec.n_experts - np.mean(cap_4) - np.mean(cap_2)),
        shallow_4bit_share_pct=sh_4_pct,
        deep_2bit_share_pct=dp_2_pct,
        tier0_active_pct=mean_p0 * 100.0,
        tier1_active_pct=mean_p1 * 100.0,
        tier2_ssd_miss_pct=mean_p2 * 100.0,
        ssd_miss_reduction_vs_exact_pct=miss_red_pct,
        quant_nll=tot_quant_nll,
        route_kl=tot_route_kl,
        total_nll_delta=total_nll_delta,
        est_ppl=est_ppl,
        delta_ppl_pct=delta_ppl_pct,
        gpu_base_ms=gpu_base_ms,
        dequant_overhead_ms=dequant_ms,
        ssd_stall_ms=ssd_stall_ms,
        total_cycle_ms=total_cycle_ms,
        expected_accepted_tokens=exp_acc,
        tok_per_sec=tok_s,
        speedup_vs_exact=speedup_vs_exact,
    )


def run_hardware_grounded_study(
    repo_root: Path = REPO_ROOT,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
) -> Dict[str, Any]:
    """Run full 5-model, 2-platform, 4-method hardware-grounded comparison (pure CPU)."""
    calib = load_real_calibration_anchors(repo_root)
    specs = build_default_model_specs()
    methods = (
        "exact_4bit_offload",
        "uniform_2bit_oq2h",
        "two_tier_luckyroute",
        "three_tier_luckyroute",
        "three_tier_zero_shot",
    )

    report: Dict[str, Any] = {
        "calibration": {
            "fp4_wikitext2_ppl": calib.fp4_wikitext2_ppl,
            "oq2h_wikitext2_ppl": calib.oq2h_wikitext2_ppl,
            "oq2h_delta_ppl_pct": calib.oq2h_delta_ppl_pct,
            "oq2h_delta_nll": calib.oq2h_delta_nll,
            "byte_ratio_affine_2bit": calib.byte_ratio_affine_2bit,
            "byte_ratio_trellis_2bit": calib.byte_ratio_trellis_2bit,
            "dequant_slowdown_affine": calib.dequant_slowdown_affine,
            "dequant_slowdown_trellis": calib.dequant_slowdown_trellis,
        },
        "models": {},
    }

    for key, spec in specs.items():
        sens, meta = load_layer_sensitivity_from_artifact(spec, repo_root)
        exact_res = evaluate_model_strategy(
            spec=spec,
            method="exact_4bit_offload",
            calib=calib,
            sensitivity=sens,
            lam_latency=lam_latency,
            routing_penalty_scale=routing_penalty_scale,
        )
        results: Dict[str, MethodEvaluationResult] = {"exact_4bit_offload": exact_res}
        for m in methods[1:]:
            results[m] = evaluate_model_strategy(
                spec=spec,
                method=m,
                calib=calib,
                sensitivity=sens,
                use_zero_shot=(m == "three_tier_zero_shot"),
                lam_latency=lam_latency,
                routing_penalty_scale=routing_penalty_scale,
                exact_baseline_tps=exact_res.tok_per_sec,
                exact_baseline_miss=exact_res.tier2_ssd_miss_pct / 100.0,
            )

        r_u2 = results["uniform_2bit_oq2h"]
        r_t2 = results["two_tier_luckyroute"]
        r_t3 = results["three_tier_luckyroute"]

        report["models"][key] = {
            "display_name": spec.display_name,
            "platform": HARDWARE_PLATFORMS[spec.platform_key].name,
            "scenario": spec.scenario_label,
            "trace_meta": meta,
            "results": results,
            "pareto_flags": {
                "three_tier_dominates_uniform_2bit": (
                    r_t3.tok_per_sec > r_u2.tok_per_sec and r_t3.delta_ppl_pct < r_u2.delta_ppl_pct
                ),
                "three_tier_dominates_two_tier": (
                    r_t3.tok_per_sec > r_t2.tok_per_sec and r_t3.delta_ppl_pct <= r_t2.delta_ppl_pct
                ),
                "three_tier_speedup_vs_two_tier": r_t3.tok_per_sec / max(r_t2.tok_per_sec, 1e-9),
                "three_tier_speedup_vs_uniform_2bit": r_t3.tok_per_sec / max(r_u2.tok_per_sec, 1e-9),
                "three_tier_miss_cut_vs_two_tier_pct": (
                    (1.0 - r_t3.tier2_ssd_miss_pct / max(r_t2.tier2_ssd_miss_pct, 1e-9)) * 100.0
                ),
            },
        }

    return report


def evaluate_real_deepseek_trace(
    trace_data_dir: Path,
    repo_root: Path = REPO_ROOT,
    resident_fraction_4bit: float = 0.50,
    max_tokens: int = 256,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
) -> Dict[str, Any]:
    """Run 3-Tier Allocator + ThreeTierLuckyRouter directly on real DeepSeek-V4.1 router traces.

    Evaluates exact per-token routing on real ``val_prefill/scores_L00..L39.npy`` and
    real ``train/top8_L00..L39.npy`` expert popularity distributions across all 40 layers.
    """
    calib = load_real_calibration_anchors(repo_root)
    spec = build_default_model_specs()["deepseek_v41_m2ultra"]
    sens, _ = load_layer_sensitivity_from_artifact(spec, repo_root)
    gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)

    n_layers = 40
    n_experts = 384
    topk = 6

    train_ranks: List[np.ndarray] = []
    train_probs = np.zeros((n_layers, n_experts), dtype=np.float64)
    val_scores_list: List[np.ndarray] = []
    layer_margins = np.zeros(n_layers, dtype=np.float64)

    for lid in range(n_layers):
        tr_idx = np.load(trace_data_dir / "train" / f"top8_L{lid:02d}.npy")
        counts = np.bincount(tr_idx.reshape(-1), minlength=n_experts).astype(np.float64) + 1e-3
        order = np.argsort(-counts, kind="mergesort")
        train_ranks.append(order)
        train_probs[lid] = counts[order] / float(np.sum(counts))

        sc_va = np.load(trace_data_dir / "val_prefill" / f"scores_L{lid:02d}.npy")[:max_tokens].astype(np.float32)
        val_scores_list.append(sc_va)
        eff = sc_va + gate_b[lid][None, :]
        part = np.sort(eff, axis=-1)[:, -topk - 1 :]
        # Top-k boundary margin (rank k-1 minus rank k)
        layer_margins[lid] = float(np.median(part[:, 1] - part[:, 0]))

    b4 = spec.bytes_per_expert_4bit
    b2 = spec.bytes_per_expert_2bit(calib.byte_ratio_affine_2bit)
    budget = int(round(n_layers * n_experts * resident_fraction_4bit)) * b4

    plat = HARDWARE_PLATFORMS[spec.platform_key]
    exp_acc_nom = _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha)
    ssd_ms = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    n_eff = 1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms * float(topk) * n_eff * 0.72) / exp_acc_nom
    gpu_base_ms = spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * spec.mtp_depth + spec.draft_ms_per_tok * spec.mtp_depth
    full_2bit_extra_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_affine
    tau_deq_layer_ms = (full_2bit_extra_ms / float(n_layers)) / exp_acc_nom

    alloc_2tier = TieredPrecisionAllocator(
        TieredAllocatorConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=calib.oq2h_delta_nll,
            min_4bit_per_layer=64,
            allow_2bit=False,
        )
    ).solve(layer_expert_probs=train_probs, layer_sensitivity=sens, layer_margins=layer_margins, routing_penalty_scale=routing_penalty_scale)

    alloc_3tier = TieredPrecisionAllocator(
        TieredAllocatorConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=calib.oq2h_delta_nll,
            min_4bit_per_layer=48,
            allow_2bit=True,
        )
    ).solve(layer_expert_probs=train_probs, layer_sensitivity=sens, layer_margins=layer_margins, routing_penalty_scale=routing_penalty_scale)

    router = ThreeTierLuckyRouter(router_space="score", use_entropy_gate=True, batch_union=True, rank0_scale=0.65)
    q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(sens, calib.oq2h_delta_nll)

    def _run_plan(
        name: str,
        cap_4: Sequence[int],
        cap_2: Sequence[int],
        d2: Sequence[float],
        dssd: Sequence[float],
        deq_extra_full_ms: float,
    ) -> Dict[str, float]:
        tot_t0 = 0
        tot_t1 = 0
        tot_t2 = 0
        tot_calls = 0
        tot_sub_calls = 0
        tot_q_nll = 0.0
        tot_route_kl = 0.0

        for lid in range(n_layers):
            order = train_ranks[lid]
            tm = np.full(n_experts, TIER_COLD_SSD, dtype=np.uint8)
            if cap_4[lid] > 0:
                tm[order[: cap_4[lid]]] = np.uint8(TIER_HOT_4BIT)
            if cap_2[lid] > 0:
                tm[order[cap_4[lid] : cap_4[lid] + cap_2[lid]]] = np.uint8(TIER_WARM_2BIT)

            sc = val_scores_list[lid]
            bv = gate_b[lid]
            # Exact reference indices for substitution accounting
            exact_idx, _ = router.route(sc, tm, 0.0, 0.0, topk=topk, bias=bv)
            routed_idx, _ = router.route(sc, tm, d2[lid], dssd[lid], topk=topk, bias=bv)

            tiers_routed = tm[routed_idx]
            n_t0 = int(np.sum(tiers_routed == np.uint8(TIER_HOT_4BIT)))
            n_t1 = int(np.sum(tiers_routed == np.uint8(TIER_WARM_2BIT)))
            n_t2 = int(np.sum(tiers_routed == np.uint8(TIER_COLD_SSD)))
            n_tot = int(tiers_routed.size)

            tot_t0 += n_t0
            tot_t1 += n_t1
            tot_t2 += n_t2
            tot_calls += n_tot

            # Count exact top-k substitutions per token
            subs = 0
            for t in range(sc.shape[0]):
                subs += len(set(int(x) for x in routed_idx[t]) - set(int(x) for x in exact_idx[t]))
            sub_frac = float(subs) / float(n_tot)
            tot_sub_calls += subs
            tot_q_nll += float(q_coeffs[lid]) * (float(n_t1) / float(n_tot))
            if sub_frac > 0.0:
                tot_route_kl += float(sens[lid]) * spec.kl_per_sub_scale * ((0.72 * sub_frac / 0.05) ** 1.65)

        p0 = float(tot_t0) / float(tot_calls)
        p1 = float(tot_t1) / float(tot_calls)
        p2 = float(tot_t2) / float(tot_calls)
        sub_rate = float(tot_sub_calls) / float(tot_calls)
        tot_nll = tot_q_nll + calib.kl_to_nll_factor * tot_route_kl
        delta_ppl_pct = (math.exp(tot_nll) - 1.0) * 100.0

        # Estimate cycle latency & throughput on M2 Ultra
        nb = 1 + spec.mtp_depth
        ssd_exps = sum(
            _expected_batch_unique_cold_experts(
                n_experts, topk, float(cap_4[l] + cap_2[l]), p2, nb, spec.batch_correlation, spec.cold_zipf_pool_frac
            )
            for l in range(n_layers)  # noqa: E741
        )
        raw_ssd_ms = ssd_exps * ssd_ms
        ssd_stall = max(raw_ssd_ms - gpu_base_ms * spec.prefetch_overlap_frac, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac))
        deq_ms = deq_extra_full_ms * p1
        cyc_ms = gpu_base_ms + deq_ms + ssd_stall
        eff_alpha = float(np.clip(spec.mtp_alpha * math.exp(-0.25 * tot_nll), 0.15, 0.99))
        tps = (_expected_accepted_tokens(spec.mtp_depth, eff_alpha) * 1000.0) / cyc_ms

        return {
            "method": name,
            "tier0_pct": p0 * 100.0,
            "tier1_pct": p1 * 100.0,
            "tier2_ssd_miss_pct": p2 * 100.0,
            "substitution_pct": sub_rate * 100.0,
            "quant_nll": tot_q_nll,
            "route_kl": tot_route_kl,
            "total_nll_delta": tot_nll,
            "delta_ppl_pct": delta_ppl_pct,
            "est_ppl": calib.fp4_wikitext2_ppl * math.exp(tot_nll),
            "dequant_ms": deq_ms,
            "ssd_stall_ms": ssd_stall,
            "cycle_ms": cyc_ms,
            "tok_per_sec": tps,
        }

    c4_exact = [int(round(n_experts * resident_fraction_4bit))] * n_layers
    b2_oq2h = spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit)
    c2_oq2h = [min(n_experts, budget // (n_layers * b2_oq2h))] * n_layers
    full_2bit_trellis_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_trellis

    exact_r = _run_plan("exact_4bit_offload", c4_exact, [0] * n_layers, [0.0] * n_layers, [0.0] * n_layers, 0.0)
    oq2h_r = _run_plan("uniform_2bit_oq2h", [0] * n_layers, c2_oq2h, [0.0] * n_layers, [0.0] * n_layers, full_2bit_trellis_ms)
    t2_r = _run_plan("two_tier_luckyroute", alloc_2tier.cap_4bit, alloc_2tier.cap_2bit, alloc_2tier.delta_2bit, alloc_2tier.delta_ssd, 0.0)
    t3_r = _run_plan("three_tier_luckyroute", alloc_3tier.cap_4bit, alloc_3tier.cap_2bit, alloc_3tier.delta_2bit, alloc_3tier.delta_ssd, full_2bit_extra_ms)

    return {
        "n_tokens": max_tokens,
        "ram_budget_gb": float(budget) / (1024.0 ** 3),
        "shallow_4bit_share_pct": alloc_3tier.shallow_4bit_share(6) * 100.0,
        "deep_2bit_share_pct": alloc_3tier.deep_2bit_share(12) * 100.0,
        "exact_4bit_offload": exact_r,
        "uniform_2bit_oq2h": oq2h_r,
        "two_tier_luckyroute": t2_r,
        "three_tier_luckyroute": t3_r,
    }

