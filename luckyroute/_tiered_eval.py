from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np

from luckyroute.online_luckyroute import ZeroShotSensitivityProxy
from luckyroute._tiered_allocator import TieredAllocatorConfig, TieredPrecisionAllocator, make_zipf_expert_mass
from luckyroute._tiered_router import ThreeTierLuckyRouter
from luckyroute._tiered_types import HARDWARE_PLATFORMS, TIER_COLD_SSD, TIER_HOT_4BIT, TIER_WARM_2BIT, ModelTierSpec, QuantizationCalibration, REPO_ROOT, build_default_model_specs, load_layer_sensitivity_from_artifact, load_real_calibration_anchors


@dataclass(frozen=True)
class MethodEvaluationResult:
    method: str; model_key: str; platform_name: str; ram_budget_gb: float; ram_used_gb: float
    mean_cap_4bit: float; mean_cap_2bit: float; mean_cap_ssd: float; shallow_4bit_share_pct: float; deep_2bit_share_pct: float
    tier0_active_pct: float; tier1_active_pct: float; tier2_ssd_miss_pct: float; ssd_miss_reduction_vs_exact_pct: float
    quant_nll: float; route_kl: float; total_nll_delta: float; est_ppl: float; delta_ppl_pct: float
    gpu_base_ms: float; dequant_overhead_ms: float; ssd_stall_ms: float; total_cycle_ms: float
    expected_accepted_tokens: float; tok_per_sec: float; speedup_vs_exact: float


def _expected_accepted_tokens(mtp_depth: int, alpha: float) -> float:
    acc = p = 1.0
    for _ in range(int(mtp_depth)): p *= float(alpha); acc += p
    return acc


def _expected_batch_unique_cold_experts(n_experts: int, topk: int, cap_ram_total: float, miss_rate: float, nb: int, batch_correlation: float, cold_zipf_pool_frac: float) -> float:
    if miss_rate <= 1e-12 or cap_ram_total >= n_experts: return 0.0
    cold_pool = max(float(topk), float(cold_zipf_pool_frac) * max(1.0, float(n_experts) - float(cap_ram_total)))
    return float(cold_pool * (1.0 - math.exp(-(1.0 + max(0.0, float(nb) - 1.0) * (1.0 - float(batch_correlation))) * float(topk) * float(miss_rate) / cold_pool)))


def _routing_substitution_effect(tier0_mass_exact: float, tier1_mass_exact: float, tier2_mass_exact: float, delta_2bit: float, delta_ssd: float, margin_p50: float, use_entropy_gate: bool = True):
    if delta_2bit <= 0.0 and delta_ssd <= 0.0: return tier0_mass_exact, tier1_mass_exact, tier2_mass_exact, 0.0
    m = max(float(margin_p50), 1e-4); diverted_from_ssd = tier2_mass_exact * (1.0 - math.exp(-0.52 * ((max(0.0, float(delta_ssd)) / m) ** 0.90)))
    ram_total = tier0_mass_exact + tier1_mass_exact
    t1_absorb_share = float(np.clip((tier1_mass_exact / ram_total) * math.exp(-0.35 * max(0.0, float(delta_2bit)) / m), 0.0, 0.85)) if (tier1_mass_exact > 1e-9 and ram_total > 1e-9) else 0.0
    to_t1_from_ssd, to_t0_from_ssd = diverted_from_ssd * t1_absorb_share, diverted_from_ssd * (1.0 - t1_absorb_share)
    to_t0_from_t1 = tier1_mass_exact * ((1.0 - math.exp(-0.42 * ((max(0.0, float(delta_2bit)) / m) ** 0.90))) if tier0_mass_exact > 1e-9 else 0.0)
    p0, p1 = float(np.clip(tier0_mass_exact + to_t0_from_ssd + to_t0_from_t1, 0.0, 1.0)), float(np.clip(tier1_mass_exact + to_t1_from_ssd - to_t0_from_t1, 0.0, 1.0))
    return p0, p1, float(max(0.0, 1.0 - p0 - p1)), (0.72 if use_entropy_gate else 1.0) * (to_t0_from_ssd + 0.78 * to_t1_from_ssd + 0.55 * to_t0_from_t1)


def evaluate_model_strategy(spec: ModelTierSpec, method: str, calib: Optional[QuantizationCalibration] = None, sensitivity: Optional[np.ndarray] = None, use_zero_shot: bool = False, byte_ratio_2bit: Optional[float] = None, dequant_slowdown: Optional[float] = None, quant_nll_scale: float = 1.0, lam_latency: float = 0.0022, routing_penalty_scale: float = 0.85, exact_baseline_tps: Optional[float] = None, exact_baseline_miss: Optional[float] = None) -> MethodEvaluationResult:
    calib, plat = calib or load_real_calibration_anchors(), HARDWARE_PLATFORMS[spec.platform_key]
    b_ratio, deq_slow = (calib.byte_ratio_affine_2bit if byte_ratio_2bit is None else float(byte_ratio_2bit)), (calib.dequant_slowdown_affine if dequant_slowdown is None else float(dequant_slowdown))
    sens_for_alloc = ZeroShotSensitivityProxy(n_layers=spec.n_layers, decoder_block_indices=spec.decoder_block_indices, n_decoder_blocks=spec.n_decoder_blocks).estimate_sensitivity(normalize=True) if (use_zero_shot or sensitivity is None) else (np.asarray(sensitivity, dtype=np.float64) / float(np.mean(sensitivity)))
    true_sens = sens_for_alloc if sensitivity is None else (np.asarray(sensitivity, dtype=np.float64) / float(np.mean(sensitivity)))
    layer_probs = np.broadcast_to(make_zipf_expert_mass(spec.n_experts, zipf_alpha=spec.zipf_alpha)[None, :], (spec.n_layers, spec.n_experts)).copy()
    cdfs = np.zeros((spec.n_layers, spec.n_experts + 1), dtype=np.float64); cdfs[:, 1:] = np.cumsum(layer_probs, axis=-1); cdfs[:, -1] = 1.0
    nb, exp_acc_nom = 1 + int(spec.mtp_depth), _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha)
    gpu_base_ms = plat.base_compute_scale * (spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * float(spec.mtp_depth) + spec.draft_ms_per_tok * float(spec.mtp_depth))
    full_2bit_extra_ms = gpu_base_ms * 0.58 * deq_slow * plat.dequant_2bit_overhead_scale; tau_deq_layer_ms = (full_2bit_extra_ms / float(spec.n_layers)) / exp_acc_nom
    ssd_ms_per_expert = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms_per_expert * float(spec.topk) * (1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)) * 0.72) / exp_acc_nom
    b4, b2, budget = spec.bytes_per_expert_4bit, spec.bytes_per_expert_2bit(b_ratio), spec.ram_budget_bytes
    quant_nll_tot = calib.oq2h_delta_nll * float(quant_nll_scale); true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(true_sens, quant_nll_tot)
    if method == "exact_4bit_offload":
        cap_4, cap_2, d2, dssd, use_gate = [min(spec.n_experts, spec.total_4bit_slots_budget // spec.n_layers)] * spec.n_layers, [0] * spec.n_layers, [0.0] * spec.n_layers, [0.0] * spec.n_layers, False
    elif method == "uniform_2bit_oq2h":
        b2 = spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit); cap_4, cap_2, d2, dssd = [0] * spec.n_layers, [min(spec.n_experts, budget // (spec.n_layers * b2))] * spec.n_layers, [0.0] * spec.n_layers, [0.0] * spec.n_layers
        full_2bit_extra_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_trellis * plat.dequant_2bit_overhead_scale; true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(true_sens, calib.oq2h_delta_nll * calib.quant_nll_scale_trellis); use_gate = False
    elif method in ("two_tier_luckyroute", "three_tier_luckyroute", "three_tier_zero_shot"):
        allow_2b = method != "two_tier_luckyroute"; min_4 = max(spec.topk, int(round(spec.n_experts * (0.15 if method == "two_tier_luckyroute" else 0.12))))
        plan = TieredPrecisionAllocator(TieredAllocatorConfig(spec.n_layers, spec.n_experts, b4, b2, budget, tau_ssd_layer_ms, tau_deq_layer_ms, lam_latency, quant_nll_tot, min_4, allow_2bit=allow_2b)).solve(layer_probs, None if method == "three_tier_zero_shot" else sens_for_alloc, np.full(spec.n_layers, spec.margin_p50), spec.decoder_block_indices, spec.n_decoder_blocks, routing_penalty_scale=routing_penalty_scale)
        cap_4, cap_2, d2, dssd, use_gate = list(plan.cap_4bit), list(plan.cap_2bit), list(plan.delta_2bit), list(plan.delta_ssd), True
    else: raise ValueError("Unknown evaluation method=" + repr(method))
    ram_used_bytes = sum(b4 * c4 + b2 * c2 for c4, c2 in zip(cap_4, cap_2))
    assert ram_used_bytes <= budget, method + ": RAM used " + str(ram_used_bytes) + " > budget " + str(budget)
    tot_p0 = tot_p1 = tot_p2 = tot_quant_nll = tot_route_kl = tot_ssd_experts = 0.0
    for lid in range(spec.n_layers):
        u_l, v_l = cap_4[lid], cap_4[lid] + cap_2[lid]
        p0, p1, p2, sub = _routing_substitution_effect(float(cdfs[lid, u_l]), float(cdfs[lid, v_l] - cdfs[lid, u_l]), float(1.0 - cdfs[lid, v_l]), d2[lid], dssd[lid], spec.margin_p50, use_gate)
        tot_p0 += p0; tot_p1 += p1; tot_p2 += p2; tot_quant_nll += float(true_q_coeffs[lid]) * p1
        if sub > 0.0: tot_route_kl += float(true_sens[lid]) * spec.kl_per_sub_scale * ((sub / 0.05) ** 1.65)
        tot_ssd_experts += _expected_batch_unique_cold_experts(spec.n_experts, spec.topk, float(v_l), p2, nb, spec.batch_correlation, spec.cold_zipf_pool_frac)
    inv_n = 1.0 / float(spec.n_layers); mean_p0, mean_p1, mean_p2 = tot_p0 * inv_n, tot_p1 * inv_n, tot_p2 * inv_n
    dequant_ms = full_2bit_extra_ms * mean_p1; raw_ssd_ms = tot_ssd_experts * ssd_ms_per_expert; ssd_stall_ms = max(raw_ssd_ms - gpu_base_ms * spec.prefetch_overlap_frac, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac)); total_cycle_ms = gpu_base_ms + dequant_ms + ssd_stall_ms
    total_nll_delta = tot_quant_nll + calib.kl_to_nll_factor * tot_route_kl; exp_acc = _expected_accepted_tokens(spec.mtp_depth, float(np.clip(spec.mtp_alpha * math.exp(-0.25 * total_nll_delta), 0.15, 0.99))); tok_s = (exp_acc * 1000.0) / max(total_cycle_ms, 1e-6)
    n_sh, n_dp = min(6, spec.n_layers), min(12, spec.n_layers); sh_tot, dp_tot = sum(cap_4[:n_sh]) + sum(cap_2[:n_sh]), sum(cap_4[-n_dp:]) + sum(cap_2[-n_dp:])
    miss_red_pct = 0.0 if (exact_baseline_miss is None or exact_baseline_miss <= 1e-12) else (1.0 - mean_p2 / exact_baseline_miss) * 100.0
    return MethodEvaluationResult(method, spec.key, plat.name, spec.ram_budget_gb, float(ram_used_bytes) / (1024.0 ** 3), float(np.mean(cap_4)), float(np.mean(cap_2)), float(spec.n_experts - np.mean(cap_4) - np.mean(cap_2)), (100.0 * sum(cap_4[:n_sh]) / max(sh_tot, 1)) if sh_tot > 0 else 0.0, (100.0 * sum(cap_2[-n_dp:]) / max(dp_tot, 1)) if dp_tot > 0 else 0.0, mean_p0 * 100.0, mean_p1 * 100.0, mean_p2 * 100.0, miss_red_pct, tot_quant_nll, tot_route_kl, total_nll_delta, calib.fp4_wikitext2_ppl * math.exp(total_nll_delta), (math.exp(total_nll_delta) - 1.0) * 100.0, gpu_base_ms, dequant_ms, ssd_stall_ms, total_cycle_ms, exp_acc, tok_s, 1.0 if (exact_baseline_tps is None or exact_baseline_tps <= 1e-12) else (tok_s / exact_baseline_tps))


def run_hardware_grounded_study(repo_root: Path = REPO_ROOT, lam_latency: float = 0.0022, routing_penalty_scale: float = 0.85):
    calib, specs = load_real_calibration_anchors(repo_root), build_default_model_specs()
    methods = ("exact_4bit_offload", "uniform_2bit_oq2h", "two_tier_luckyroute", "three_tier_luckyroute", "three_tier_zero_shot")
    report = {"calibration": {k: getattr(calib, k) for k in ("fp4_wikitext2_ppl", "oq2h_wikitext2_ppl", "oq2h_delta_ppl_pct", "oq2h_delta_nll", "byte_ratio_affine_2bit", "byte_ratio_trellis_2bit", "dequant_slowdown_affine", "dequant_slowdown_trellis")}, "models": {}}
    for key, spec in specs.items():
        sens, meta = load_layer_sensitivity_from_artifact(spec, repo_root); exact_res = evaluate_model_strategy(spec, "exact_4bit_offload", calib, sens, lam_latency=lam_latency, routing_penalty_scale=routing_penalty_scale)
        results = {"exact_4bit_offload": exact_res}
        for m in methods[1:]: results[m] = evaluate_model_strategy(spec, m, calib, sens, use_zero_shot=(m == "three_tier_zero_shot"), lam_latency=lam_latency, routing_penalty_scale=routing_penalty_scale, exact_baseline_tps=exact_res.tok_per_sec, exact_baseline_miss=exact_res.tier2_ssd_miss_pct / 100.0)
        r_u2, r_t2, r_t3 = results["uniform_2bit_oq2h"], results["two_tier_luckyroute"], results["three_tier_luckyroute"]
        report["models"][key] = {"display_name": spec.display_name, "platform": HARDWARE_PLATFORMS[spec.platform_key].name, "scenario": spec.scenario_label, "trace_meta": meta, "results": results, "pareto_flags": {"three_tier_dominates_uniform_2bit": r_t3.tok_per_sec > r_u2.tok_per_sec and r_t3.delta_ppl_pct < r_u2.delta_ppl_pct, "three_tier_dominates_two_tier": r_t3.tok_per_sec > r_t2.tok_per_sec and r_t3.delta_ppl_pct <= r_t2.delta_ppl_pct, "three_tier_speedup_vs_two_tier": r_t3.tok_per_sec / max(r_t2.tok_per_sec, 1e-9), "three_tier_speedup_vs_uniform_2bit": r_t3.tok_per_sec / max(r_u2.tok_per_sec, 1e-9), "three_tier_miss_cut_vs_two_tier_pct": (1.0 - r_t3.tier2_ssd_miss_pct / max(r_t2.tier2_ssd_miss_pct, 1e-9)) * 100.0}}
    return report


def evaluate_real_deepseek_trace(trace_data_dir: Path, repo_root: Path = REPO_ROOT, resident_fraction_4bit: float = 0.50, max_tokens: int = 256, lam_latency: float = 0.0022, routing_penalty_scale: float = 0.85):
    calib, spec = load_real_calibration_anchors(repo_root), build_default_model_specs()["deepseek_v41_m2ultra"]; sens, _ = load_layer_sensitivity_from_artifact(spec, repo_root); gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)
    n_layers, n_experts, topk = 40, 384, 6; train_ranks, train_probs, val_scores_list, layer_margins = [], np.zeros((n_layers, n_experts), dtype=np.float64), [], np.zeros(n_layers, dtype=np.float64)
    for lid in range(n_layers):
        counts = np.bincount(np.load(trace_data_dir / "train" / ("top8_L" + format(lid, "02d") + ".npy")).reshape(-1), minlength=n_experts).astype(np.float64) + 1e-3; order = np.argsort(-counts, kind="mergesort")
        train_ranks.append(order); train_probs[lid] = counts[order] / float(np.sum(counts)); sc_va = np.load(trace_data_dir / "val_prefill" / ("scores_L" + format(lid, "02d") + ".npy"))[:max_tokens].astype(np.float32); val_scores_list.append(sc_va)
        part = np.sort(sc_va + gate_b[lid][None, :], axis=-1)[:, -topk - 1 :]; layer_margins[lid] = float(np.median(part[:, 1] - part[:, 0]))
    b4, b2, plat = spec.bytes_per_expert_4bit, spec.bytes_per_expert_2bit(calib.byte_ratio_affine_2bit), HARDWARE_PLATFORMS[spec.platform_key]; budget = int(round(n_layers * n_experts * resident_fraction_4bit)) * b4
    exp_acc_nom = _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha); ssd_ms = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms * float(topk) * (1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)) * 0.72) / exp_acc_nom
    gpu_base_ms = spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * spec.mtp_depth + spec.draft_ms_per_tok * spec.mtp_depth; full_2bit_extra_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_affine; tau_deq_layer_ms = (full_2bit_extra_ms / float(n_layers)) / exp_acc_nom
    alloc_2tier = TieredPrecisionAllocator(TieredAllocatorConfig(n_layers, n_experts, b4, b2, budget, tau_ssd_layer_ms, tau_deq_layer_ms, lam_latency, calib.oq2h_delta_nll, 64, allow_2bit=False)).solve(train_probs, sens, layer_margins, routing_penalty_scale=routing_penalty_scale)
    alloc_3tier = TieredPrecisionAllocator(TieredAllocatorConfig(n_layers, n_experts, b4, b2, budget, tau_ssd_layer_ms, tau_deq_layer_ms, lam_latency, calib.oq2h_delta_nll, 48, allow_2bit=True)).solve(train_probs, sens, layer_margins, routing_penalty_scale=routing_penalty_scale)
    router, q_coeffs = ThreeTierLuckyRouter(router_space="score", use_entropy_gate=True, batch_union=True, rank0_scale=0.65), TieredPrecisionAllocator.compute_layer_quant_coeffs(sens, calib.oq2h_delta_nll)
    def _run_plan(name: str, cap_4: Sequence[int], cap_2: Sequence[int], d2: Sequence[float], dssd: Sequence[float], deq_extra_full_ms: float):
        tot_t0 = tot_t1 = tot_t2 = tot_calls = tot_sub_calls = 0; tot_q_nll = tot_route_kl = 0.0
        for lid in range(n_layers):
            order, tm = train_ranks[lid], np.full(n_experts, TIER_COLD_SSD, dtype=np.uint8)
            if cap_4[lid] > 0: tm[order[: cap_4[lid]]] = np.uint8(TIER_HOT_4BIT)
            if cap_2[lid] > 0: tm[order[cap_4[lid] : cap_4[lid] + cap_2[lid]]] = np.uint8(TIER_WARM_2BIT)
            sc, bv = val_scores_list[lid], gate_b[lid]; exact_idx, _ = router.route(sc, tm, 0.0, 0.0, topk=topk, bias=bv); routed_idx, _ = router.route(sc, tm, d2[lid], dssd[lid], topk=topk, bias=bv)
            tiers_routed = tm[routed_idx]; n_t0, n_t1, n_t2, n_tot = int(np.sum(tiers_routed == np.uint8(TIER_HOT_4BIT))), int(np.sum(tiers_routed == np.uint8(TIER_WARM_2BIT))), int(np.sum(tiers_routed == np.uint8(TIER_COLD_SSD))), int(tiers_routed.size)
            tot_t0 += n_t0; tot_t1 += n_t1; tot_t2 += n_t2; tot_calls += n_tot
            subs = sum(len(set(int(x) for x in routed_idx[t]) - set(int(x) for x in exact_idx[t])) for t in range(sc.shape[0]))
            tot_sub_calls += subs; tot_q_nll += float(q_coeffs[lid]) * (float(n_t1) / float(n_tot))
            if subs > 0: tot_route_kl += float(sens[lid]) * spec.kl_per_sub_scale * ((0.72 * (float(subs) / float(n_tot)) / 0.05) ** 1.65)
        p0, p1, p2, sub_rate = float(tot_t0) / float(tot_calls), float(tot_t1) / float(tot_calls), float(tot_t2) / float(tot_calls), float(tot_sub_calls) / float(tot_calls)
        tot_nll = tot_q_nll + calib.kl_to_nll_factor * tot_route_kl; raw_ssd_ms = sum(_expected_batch_unique_cold_experts(n_experts, topk, float(cap_4[l] + cap_2[l]), p2, 1 + spec.mtp_depth, spec.batch_correlation, spec.cold_zipf_pool_frac) for l in range(n_layers)) * ssd_ms  # noqa: E741
        ssd_stall = max(raw_ssd_ms - gpu_base_ms * spec.prefetch_overlap_frac, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac)); deq_ms = deq_extra_full_ms * p1; cyc_ms = gpu_base_ms + deq_ms + ssd_stall
        return {"method": name, "tier0_pct": p0 * 100.0, "tier1_pct": p1 * 100.0, "tier2_ssd_miss_pct": p2 * 100.0, "substitution_pct": sub_rate * 100.0, "quant_nll": tot_q_nll, "route_kl": tot_route_kl, "total_nll_delta": tot_nll, "delta_ppl_pct": (math.exp(tot_nll) - 1.0) * 100.0, "est_ppl": calib.fp4_wikitext2_ppl * math.exp(tot_nll), "dequant_ms": deq_ms, "ssd_stall_ms": ssd_stall, "cycle_ms": cyc_ms, "tok_per_sec": (_expected_accepted_tokens(spec.mtp_depth, float(np.clip(spec.mtp_alpha * math.exp(-0.25 * tot_nll), 0.15, 0.99))) * 1000.0) / cyc_ms}
    c4_exact, b2_oq2h = [int(round(n_experts * resident_fraction_4bit))] * n_layers, spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit)
    return {"n_tokens": max_tokens, "ram_budget_gb": float(budget) / (1024.0 ** 3), "shallow_4bit_share_pct": alloc_3tier.shallow_4bit_share(6) * 100.0, "deep_2bit_share_pct": alloc_3tier.deep_2bit_share(12) * 100.0, "exact_4bit_offload": _run_plan("exact_4bit_offload", c4_exact, [0] * n_layers, [0.0] * n_layers, [0.0] * n_layers, 0.0), "uniform_2bit_oq2h": _run_plan("uniform_2bit_oq2h", [0] * n_layers, [min(n_experts, budget // (n_layers * b2_oq2h))] * n_layers, [0.0] * n_layers, [0.0] * n_layers, gpu_base_ms * 0.58 * calib.dequant_slowdown_trellis), "two_tier_luckyroute": _run_plan("two_tier_luckyroute", alloc_2tier.cap_4bit, alloc_2tier.cap_2bit, alloc_2tier.delta_2bit, alloc_2tier.delta_ssd, 0.0), "three_tier_luckyroute": _run_plan("three_tier_luckyroute", alloc_3tier.cap_4bit, alloc_3tier.cap_2bit, alloc_3tier.delta_2bit, alloc_3tier.delta_ssd, full_2bit_extra_ms)}
