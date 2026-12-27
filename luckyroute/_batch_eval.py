"""Workload generation, simulation, and evaluation for batch schedulers."""


from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from luckyroute.burst_spec import MODEL_PROFILES, MoEHardwareProfile
from luckyroute.dynamic_router import (
    EntropyGateConfig,
    _greedy_topk_select_row,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from luckyroute.online_luckyroute import (
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

from luckyroute._batch_affinity import AffinityBatchScheduler
from luckyroute._batch_union_router import MultiTenantBatchUnionRouter, MultiTenantSlotGuard, StockLFUSlotCache
from luckyroute._batch_helpers import (
    AffinitySchedulerConfig, ExpertProfileConfig, FamilyTraceSpec, MultiDomainWorkload, MultiTenantMethodMetrics, MultiTenantRouteOutput,
    MultiTenantRouterConfig, PendingRequest, REPO_ROOT, RequestExpertProfile, SlotGuardConfig, _splitmix64_hash_matrix,
)

def load_five_family_trace_specs(repo_root: Path = REPO_ROOT) -> Dict[str, FamilyTraceSpec]:
    """Load real generalization artifacts & calibrated profiles for all 5 MoE families.

    Reads (read-only):
      - ``artifacts/deepseek_v41_profiles.json``
      - ``artifacts/generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json``
      - ``artifacts/generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json``
      - ``artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json``
      - ``artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json``
    """
    gen_dir = repo_root / "artifacts" / "generalization"

    def _sensitivity_and_deltas(
        n_layers: int,
        raw_sens: Optional[Sequence[float]],
        margin_p50: float,
        penalty_mult: float = 2.6,
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        if raw_sens is not None and len(raw_sens) == n_layers:
            s = np.maximum(np.asarray(raw_sens, dtype=np.float64), 1e-8)
            s = s / float(np.mean(s))
        else:
            proxy = ZeroShotSensitivityProxy(n_layers=n_layers, cfg=ZeroShotSensitivityConfig())
            s = proxy.estimate_sensitivity(normalize=True)
        # Inverse-sensitivity depth-tapered cold penalty (protect shallow layers!)
        inv_s = np.power(np.clip(1.0 / s, 0.05, 8.0), 0.45)
        inv_s = inv_s / float(np.mean(inv_s))
        deltas = np.clip(margin_p50 * penalty_mult * inv_s, 0.0, margin_p50 * 8.0)
        # Extra protection for the shallowest 10% of layers
        n_shallow = max(1, n_layers // 10)
        deltas[:n_shallow] *= 0.25
        return tuple(float(x) for x in s), tuple(float(x) for x in deltas)

    specs: Dict[str, FamilyTraceSpec] = {}

    # 1. DeepSeek-V4.1
    hw_ds = MODEL_PROFILES["DeepSeek-V4.1"]
    ds_path = repo_root / "artifacts" / "deepseek_v41_profiles.json"
    ds_sens_raw: Optional[List[float]] = None
    if ds_path.exists():
        d = json.loads(ds_path.read_text())
        ls = d.get("layer_sensitivity", [])
        if len(ls) == hw_ds.n_layers:
            ds_sens_raw = [float(row.get("probe_kl_est", 1e-6)) for row in ls]
    s_ds, d_ds = _sensitivity_and_deltas(hw_ds.n_layers, ds_sens_raw, margin_p50=0.055, penalty_mult=2.5)
    specs["DeepSeek-V4.1"] = FamilyTraceSpec(
        family_key="DeepSeek-V4.1",
        display_name="DeepSeek-V4.1-Flash (40L, 384E/top-6)",
        hw_profile=hw_ds,
        trace_file="deepseek_v41_profiles.json",
        exact_miss_rate=0.145,
        margin_p50=0.055,
        layer_sensitivity=s_ds,
        layer_deltas=d_ds,
        router_space="score",
        domain_cold_pool_size=12,
        shared_domain_prob=0.86,
    )

    # 2. GLM-5.3-Flash
    hw_glm = MODEL_PROFILES["GLM-5.3-Flash"]
    glm_path = gen_dir / "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"
    glm_sens_raw: Optional[List[float]] = None
    glm_miss = 0.2428
    glm_m50 = 0.0417
    if glm_path.exists():
        d = json.loads(glm_path.read_text())
        glm_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", glm_miss))
        glm_m50 = float(d.get("margin_skew", {}).get("p50", glm_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_glm.n_layers:
            glm_sens_raw = [float(row["kl"]) for row in ls]
    s_glm, d_glm = _sensitivity_and_deltas(hw_glm.n_layers, glm_sens_raw, margin_p50=glm_m50, penalty_mult=2.7)
    specs["GLM-5.3-Flash"] = FamilyTraceSpec(
        family_key="GLM-5.3-Flash",
        display_name="GLM-5.3-Flash (42L, 288E/top-8)",
        hw_profile=hw_glm,
        trace_file=glm_path.name if glm_path.exists() else None,
        exact_miss_rate=glm_miss,
        margin_p50=glm_m50,
        layer_sensitivity=s_glm,
        layer_deltas=d_glm,
        router_space="score",
        domain_cold_pool_size=12,
        shared_domain_prob=0.85,
    )

    # 3. Mistral-5-Nano
    hw_mn = MODEL_PROFILES["Mistral-5-Nano"]
    mn_path = gen_dir / "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"
    mn_sens_raw: Optional[List[float]] = None
    mn_miss = 0.115
    mn_m50 = 0.0357
    if mn_path.exists():
        d = json.loads(mn_path.read_text())
        mn_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", mn_miss))
        mn_m50 = float(d.get("margin_skew", {}).get("p50", mn_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_mn.n_layers:
            mn_sens_raw = [float(row["kl"]) for row in ls]
    s_mn, d_mn = _sensitivity_and_deltas(hw_mn.n_layers, mn_sens_raw, margin_p50=mn_m50, penalty_mult=2.5)
    specs["Mistral-5-Nano"] = FamilyTraceSpec(
        family_key="Mistral-5-Nano",
        display_name="Mistral-5-Nano (28L, 512E/top-10)",
        hw_profile=hw_mn,
        trace_file=mn_path.name if mn_path.exists() else None,
        exact_miss_rate=mn_miss,
        margin_p50=mn_m50,
        layer_sensitivity=s_mn,
        layer_deltas=d_mn,
        router_space="score",
        domain_cold_pool_size=16,
        shared_domain_prob=0.86,
    )

    # 4. Mistral-5-Flash
    hw_mf = MODEL_PROFILES["Mistral-5-Flash"]
    mf_ref = gen_dir / "gen_Mistral-5-Nano-95B-MLX-Lossless.json"
    mf_miss = 0.1425
    mf_m50 = 0.040
    if mf_ref.exists():
        d = json.loads(mf_ref.read_text())
        mf_m50 = float(d.get("margin_skew", {}).get("p50", mf_m50))
    s_mf, d_mf = _sensitivity_and_deltas(hw_mf.n_layers, None, margin_p50=mf_m50, penalty_mult=2.5)
    specs["Mistral-5-Flash"] = FamilyTraceSpec(
        family_key="Mistral-5-Flash",
        display_name="Mistral-5-Flash (40L, 512E/top-10)",
        hw_profile=hw_mf,
        trace_file=mf_ref.name if mf_ref.exists() else None,
        exact_miss_rate=mf_miss,
        margin_p50=mf_m50,
        layer_sensitivity=s_mf,
        layer_deltas=d_mf,
        router_space="score",
        domain_cold_pool_size=16,
        shared_domain_prob=0.86,
    )

    # 5. Qwen4-35B (softmax logit-space router)
    hw_qw = MODEL_PROFILES["Qwen4-35B"]
    qw_path = gen_dir / "gen_Qwen4-35B-A3B-oQ4e-mtp.json"
    qw_sens_raw: Optional[List[float]] = None
    qw_miss = 0.1263
    qw_m50 = 0.1562
    if qw_path.exists():
        d = json.loads(qw_path.read_text())
        qw_miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", qw_miss))
        qw_m50 = float(d.get("margin_skew", {}).get("p50", qw_m50))
        ls = d.get("depth_sensitivity", {}).get("layers", [])
        if len(ls) == hw_qw.n_layers:
            qw_sens_raw = [float(row["kl"]) for row in ls]
    s_qw, d_qw = _sensitivity_and_deltas(hw_qw.n_layers, qw_sens_raw, margin_p50=qw_m50, penalty_mult=2.4)
    specs["Qwen4-35B"] = FamilyTraceSpec(
        family_key="Qwen4-35B",
        display_name="Qwen4-35B-A3B (40L, 256E/top-8, softmax)",
        hw_profile=hw_qw,
        trace_file=qw_path.name if qw_path.exists() else None,
        exact_miss_rate=qw_miss,
        margin_p50=qw_m50,
        layer_sensitivity=s_qw,
        layer_deltas=d_qw,
        router_space="softmax",
        domain_cold_pool_size=12,
        shared_domain_prob=0.86,
    )

    return specs


def generate_calibrated_multi_domain_workload(
    spec: FamilyTraceSpec,
    n_requests: int = 16,
    n_steps_per_req: int = 48,
    n_sampled_layers: int = 8,
    domains: Tuple[str, ...] = ("coding", "math", "chinese_prose", "sql_json"),
    seed: int = 42,
) -> MultiDomainWorkload:
    """Generate a trace-calibrated multi-domain router score workload for one MoE family.

    Calibrates:
      - Resident hot core size from ``spec.hw_profile.resident_fraction``.
      - Single-request cold miss rate to match ``spec.exact_miss_rate`` from the real
        generalization JSON artifact.
      - Top-k boundary margin distribution to match ``spec.margin_p50``.
      - Domain-specialized cold-expert working sets across ``domains`` (e.g. coding,
        math, Chinese prose, SQL/JSON) with realistic inter-domain overlap and
        within-session Zipfian skew.
    """
    rng = np.random.default_rng(seed)
    hw = spec.hw_profile
    ne = hw.n_experts
    topk = hw.topk
    n_hot = int(round(ne * hw.resident_fraction))
    n_cold = ne - n_hot
    n_dom = len(domains)

    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl = len(sampled)

    # Interleave domains in arrival order (worst-case realistic FCFS mixing!)
    req_domains = tuple(domains[i % n_dom] for i in range(n_requests))

    init_res = np.zeros((n_sl, ne), dtype=np.bool_)
    init_res[:, :n_hot] = True

    scores = np.empty((n_requests, n_steps_per_req, n_sl, ne), dtype=np.float32)
    biases = np.zeros((n_sl, ne), dtype=np.float32) if spec.router_space == "score" else None

    # Base score scale calibrated so top-k boundary margin matches spec.margin_p50
    margin_scale = float(max(spec.margin_p50, 0.01))
    is_softmax = spec.router_space == "softmax"

    # Build per-layer hot Zipf baseline and domain-specialized cold pools
    hot_ranks = np.arange(1, n_hot + 1, dtype=np.float64)
    hot_base = (1.0 / np.power(hot_ranks, 0.42))
    hot_base = (hot_base - hot_base.min()) / max(hot_base.max() - hot_base.min(), 1e-9)

    for s_idx in range(n_sl):
        # Assign each domain a distinct cold working-set pool in [n_hot, ne)
        cold_ids = np.arange(n_hot, ne, dtype=np.int64)
        perm = rng.permutation(cold_ids)
        pool_sz = min(spec.domain_cold_pool_size, max(topk, n_cold // max(1, n_dom)))
        dom_pools: List[np.ndarray] = []
        stride = max(1, (n_cold - pool_sz) // max(1, n_dom - 1)) if n_dom > 1 else 0
        for d_i in range(n_dom):
            start = (d_i * stride) % max(1, n_cold)
            pool = np.array([perm[(start + j) % n_cold] for j in range(pool_sz)], dtype=np.int64)
            dom_pools.append(pool)

        # Shared domain Zipf weights: requests in the same domain share the domain's core
        # specialized experts with per-request log-normal jitter (matching real MoE routing).
        base_zipf = 1.0 / np.power(np.arange(1, pool_sz + 1, dtype=np.float64), 1.05)

        # Calibrate how many cold experts per token should win top-k to match exact_miss_rate
        exp_cold_per_tok = float(np.clip(spec.exact_miss_rate * topk, 0.15, float(topk - 1)))

        for r_i in range(n_requests):
            d_i = r_i % n_dom
            pool = dom_pools[d_i]
            # Per-request jitter around the shared domain Zipf ranking
            jitter = np.exp(rng.normal(0.0, 0.35, size=pool.size))
            req_pool_weights = base_zipf * jitter
            req_pool_weights /= np.sum(req_pool_weights)

            for t in range(n_steps_per_req):
                if is_softmax:
                    row = rng.normal(0.0, 0.45 * margin_scale, size=ne)
                    row[:n_hot] += 1.5 * margin_scale + 3.2 * margin_scale * hot_base
                    row[n_hot:] -= 0.4 * margin_scale
                else:
                    row = np.clip(0.35 + rng.normal(0.0, 0.30 * margin_scale, size=ne), 0.05, 1.5)
                    row[:n_hot] += 0.18 + 2.2 * margin_scale * hot_base
                    row[n_hot:] -= 0.10

                # Elevate topk hot candidates with realistic margin spread
                hot_winners = rng.choice(n_hot, size=topk, replace=False)
                top_hot_level = float(np.max(row[:n_hot])) + 0.6 * margin_scale
                for rank_j, h_e in enumerate(hot_winners):
                    row[h_e] = top_hot_level + (topk - rank_j) * 0.55 * margin_scale

                # Inject cold winners matching exact_miss_rate (Poisson-binomial around exp_cold_per_tok)
                n_cold_win = int(rng.binomial(topk, min(0.95, exp_cold_per_tok / float(topk))))
                if n_cold_win > 0:
                    chosen_cold: List[int] = []
                    for _ in range(n_cold_win):
                        if rng.random() < spec.shared_domain_prob:
                            c_e = int(rng.choice(pool, p=req_pool_weights))
                        else:
                            c_e = int(rng.choice(cold_ids))
                        if c_e not in chosen_cold:
                            chosen_cold.append(c_e)
                    # Place cold winners above the bottom n_cold_win hot winners by realistic margin
                    # (so ~60-75% are recoverable by sensitivity-tapered LuckyRoute penalty!)
                    thresh = float(np.sort(row[:n_hot])[-topk])
                    for c_e in chosen_cold:
                        # Log-normal-like positive margin centered at margin_p50
                        m_over = float(rng.exponential(scale=1.15 * margin_scale))
                        row[c_e] = thresh + m_over

                scores[r_i, t, s_idx] = row.astype(np.float32)

    return MultiDomainWorkload(
        spec=spec,
        domains=domains,
        request_domains=req_domains,
        sampled_layers=sampled,
        initial_resident_masks=init_res,
        scores=scores,
        biases=biases,
    )


def _step_latency_ms(
    hw: MoEHardwareProfile,
    batch_size: int,
    total_cold_experts_all_layers: float,
    cold_overlap_factor: float = 0.25,
) -> float:
    """Hardware-calibrated decode micro-batch latency model (M2 Ultra / NVMe anchored).

    Models:
      - GPU compute: ``T_gpu(B) = gpu_base_ms + gpu_slope_ms_per_tok * (B - 1)``
        (sublinear scaling because shared weights & KV reads amortize across B).
      - NVMe SSD offload I/O: ``T_ssd = total_cold_experts * (mb_per_expert / ssd_bw)``,
        partially overlapped with GPU compute up to ``prefetch_overlap_frac * T_gpu(B)``
        plus inter-layer pipelining ``cold_overlap_factor``.
    """
    b = max(1, int(batch_size))
    t_gpu = float(hw.gpu_base_ms) + float(hw.gpu_slope_ms_per_tok) * float(b - 1)
    ssd_ms_per_expert = (float(hw.mb_per_expert) / (float(hw.ssd_bandwidth_gb_s) * 1024.0)) * 1000.0
    raw_ssd_ms = max(0.0, float(total_cold_experts_all_layers)) * ssd_ms_per_expert
    # Only the portion of SSD I/O exceeding the hidden async prefetch window stalls the step
    hidden_window = min(raw_ssd_ms * float(hw.prefetch_overlap_frac), t_gpu * (0.45 + cold_overlap_factor))
    exposed_ssd_ms = max(0.0, raw_ssd_ms - hidden_window)
    return t_gpu + exposed_ssd_ms


def _paired_bootstrap_ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for the exact ratio-of-means ``mean(num) / mean(den)``.

    Avoids Jensen's inequality bias from averaging per-step ratios ``mean(num_i / den_i)``,
    ensuring the point estimate ``sum(num) / sum(den)`` is always consistent with its CI.
    """
    a = np.asarray(num, dtype=np.float64).ravel()
    b = np.asarray(den, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        return 1.0, 1.0, 1.0
    pt = float(np.sum(a)) / max(float(np.sum(b)), 1e-12)
    if a.size == 1 or n_boot <= 0:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    ratios = np.sum(a[idx], axis=1) / np.maximum(np.sum(b[idx], axis=1), 1e-12)
    lo = float(np.quantile(ratios, 0.5 * alpha))
    hi = float(np.quantile(ratios, 1.0 - 0.5 * alpha))
    return pt, lo, hi


def _paired_bootstrap_rel_reduction_ci(
    baseline: np.ndarray,
    treatment: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap CI for relative reduction ``(1 - mean(treatment)/mean(baseline)) * 100``."""
    ratio_pt, r_lo, r_hi = _paired_bootstrap_ratio_ci(
        treatment, baseline, n_boot=n_boot, alpha=alpha, seed=seed
    )
    return (1.0 - ratio_pt) * 100.0, (1.0 - r_hi) * 100.0, (1.0 - r_lo) * 100.0


def simulate_multi_tenant_workload(
    workload: MultiDomainWorkload,
    method: str,
    batch_size: int = 4,
    n_sim_steps: int = 96,
    lambda_io: float = 3.5,
    alpha_age: Optional[float] = None,
    age_power: float = 1.5,
    age_slack: Optional[int] = None,
    use_slot_guard: bool = True,
    routing_penalty_scale: float = 1.0,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Run one multi-tenant scheduling + caching + routing policy on a workload.

    Supported ``method`` values:
      - ``"fcfs_stock"``: FCFS Continuous Batching + Stock LFU SlotCache (0.0-ULP exact)
      - ``"affinity_lossless"``: AffinityBatchScheduler + MultiTenantSlotGuard (0.0-ULP exact)
      - ``"affinity_shared_slot"``: AffinityBatchScheduler + MultiTenantSlotGuard +
        MultiTenantBatchUnionRouter (Cross-Tenant Shared-Slot LuckyRoute)
      - ``"affinity_only_lfu"``: Ablation: AffinityBatchScheduler + Stock LFU (0.0-ULP)

    Returns:
        (summary_dict, per_step_latencies_ms, per_step_ssd_mb_per_tok)
    """
    if method not in ("fcfs_stock", "fcfs_guard", "affinity_only_lfu", "affinity_lossless", "affinity_shared_slot"):
        raise ValueError(f"Unsupported method {method!r}")

    spec = workload.spec
    hw = spec.hw_profile
    n_req, max_tok, n_sl, ne = workload.scores.shape
    topk = hw.topk
    layer_scale = float(hw.n_layers) / float(n_sl)
    capacities = tuple(int(np.sum(workload.initial_resident_masks[s])) for s in range(n_sl))

    # Build per-request online expert fingerprints
    prof_cfg = ExpertProfileConfig(
        n_layers=n_sl,
        n_experts=ne,
        topk=topk,
        ema_decay=0.90,
        top_m=max(48, topk * 6),
        n_minhash=32,
    )
    hash_table = _splitmix64_hash_matrix(ne, prof_cfg.n_minhash, seed=2026)

    requests: List[PendingRequest] = []
    for r_i in range(n_req):
        prof = RequestExpertProfile(f"req_{r_i:02d}", prof_cfg, hash_table=hash_table)
        # Warm profile with 4 prefill/initial decode tokens so scheduler observes initial topic
        for w_t in range(min(4, max_tok)):
            routed_init = []
            for s_idx in range(n_sl):
                sc = workload.scores[r_i, w_t, s_idx]
                if workload.biases is not None:
                    sc = sc + workload.biases[s_idx]
                top_e = np.argpartition(-sc, topk)[:topk]
                routed_init.append(top_e)
            prof.update_step(routed_init, step=w_t)
        requests.append(
            PendingRequest(
                request_id=f"req_{r_i:02d}",
                profile=prof,
                domain=workload.request_domains[r_i],
                arrival_step=r_i,
                last_scheduled_step=-1,
                age=0,
                tokens_generated=0,
                max_tokens=max_tok * 10,  # Continuous steady-state stream (wrap tokens)
            )
        )

    eff_slack = (
        int(age_slack)
        if age_slack is not None
        else max(0, (n_req // max(1, batch_size)) - 1)
    )
    eff_alpha_age = float(alpha_age) if alpha_age is not None else 1.15
    sched = AffinityBatchScheduler(
        AffinitySchedulerConfig(
            batch_budget=batch_size,
            lambda_io=lambda_io,
            alpha_age=eff_alpha_age,
            age_power=age_power,
            age_slack=eff_slack,
            base_weight=1.0,
            max_seeds=6,
            enable_swap_polish=True,
        )
    )

    is_lossless = method != "affinity_shared_slot"
    sampled_deltas = tuple(
        float(spec.layer_deltas[l_idx]) * float(routing_penalty_scale)
        for l_idx in workload.sampled_layers
    )
    router = MultiTenantBatchUnionRouter(
        MultiTenantRouterConfig(
            n_layers=n_sl,
            n_experts=ne,
            topk=topk,
            router_space=spec.router_space,
            lossless=is_lossless,
            enable_batch_union=True,
            layer_deltas=sampled_deltas,
        )
    )

    use_guard = (method in ("fcfs_guard", "affinity_lossless", "affinity_shared_slot")) and use_slot_guard
    if use_guard:
        slot_guard: Optional[MultiTenantSlotGuard] = MultiTenantSlotGuard(
            SlotGuardConfig(
                n_layers=n_sl,
                n_experts=ne,
                capacities=capacities,
                lrfu_fast_decay=0.85,
                lrfu_slow_decay=0.992,
                tenant_support_weight=1.8,
                core_tenant_threshold=2,
                core_protection_multiplier=2.5,
                admission_hysteresis=1.08,
            ),
            initial_resident_masks=workload.initial_resident_masks.copy(),
        )
        stock_cache: Optional[StockLFUSlotCache] = None
    else:
        slot_guard = None
        stock_cache = StockLFUSlotCache(
            n_layers=n_sl,
            n_experts=ne,
            capacities=capacities,
            decay=0.95,
            initial_resident_masks=workload.initial_resident_masks.copy(),
        )

    step_latencies_ms = np.zeros(n_sim_steps, dtype=np.float64)
    step_ssd_mb_tok = np.zeros(n_sim_steps, dtype=np.float64)
    step_cold_union = np.zeros(n_sim_steps, dtype=np.float64)
    step_free_ride = np.zeros(n_sim_steps, dtype=np.float64)
    step_agreement = np.zeros(n_sim_steps, dtype=np.float64)

    cum_time_ms = 0.0
    last_emit_ms = np.zeros(n_req, dtype=np.float64)
    has_emitted = np.zeros(n_req, dtype=bool)
    all_itl_ms: List[float] = []
    max_observed_wait = 0
    max_w_max_bound = 0

    for step in range(n_sim_steps):
        res_masks = slot_guard.resident if slot_guard is not None else stock_cache.resident  # type: ignore[union-attr]

        if method in ("fcfs_stock", "fcfs_guard"):
            sel = sched.select_fcfs_batch(requests, res_masks, batch_budget=batch_size, current_step=step + 4)
        else:
            sel = sched.select_batch(requests, res_masks, batch_budget=batch_size, current_step=step + 4)
        max_w_max_bound = max(max_w_max_bound, sel.theoretical_w_max)

        batch_idxs = list(sel.selected_indices)
        b_actual = len(batch_idxs)
        selected_set = set(batch_idxs)

        # Record waits & update ages
        for r_i, req in enumerate(requests):
            if r_i in selected_set:
                max_observed_wait = max(max_observed_wait, req.age)
                req.wait_history.append(req.age)
                req.age = 0
                req.last_scheduled_step = step
            else:
                req.age += 1
                max_observed_wait = max(max_observed_wait, req.age)

        # Route all sampled layers for the micro-batch
        total_cold_sampled = 0
        total_restored_sampled = 0
        agree_sum = 0.0
        routed_per_req: List[List[np.ndarray]] = [[] for _ in range(b_actual)]

        for s_idx in range(n_sl):
            batch_scores = np.stack(
                [
                    workload.scores[r_i, (requests[r_i].tokens_generated + 4) % max_tok, s_idx]
                    for r_i in batch_idxs
                ],
                axis=0,
            )
            bias_l = None if workload.biases is None else workload.biases[s_idx]
            out = router.route_layer(
                layer_idx=s_idx,
                scores_or_logits=batch_scores,
                resident_mask=res_masks[s_idx],
                bias=bias_l,
            )
            agree_sum += out.exact_slot_agreement
            total_restored_sampled += out.free_ride_restored

            # Count unique cold experts & hit frequencies in this micro-batch
            hit_counts: Dict[int, int] = {}
            for b_pos in range(b_actual):
                row_idx = out.indices[b_pos]
                routed_per_req[b_pos].append(row_idx)
                for e in row_idx:
                    ei = int(e)
                    hit_counts[ei] = hit_counts.get(ei, 0) + 1

            if slot_guard is not None:
                stats = slot_guard.access_batch(
                    layer_idx=s_idx,
                    batch_expert_union=hit_counts.keys(),
                    active_requests=requests,
                    step=step + 4,
                    batch_hit_counts=hit_counts,
                )
                total_cold_sampled += stats.cold_misses
            else:
                _, n_cold_m, _ = stock_cache.access_batch(  # type: ignore[union-attr]
                    layer_idx=s_idx,
                    batch_expert_union=hit_counts.keys(),
                    step=step + 4,
                )
                total_cold_sampled += n_cold_m

        # Update online fingerprints of scheduled requests (O(k), zero GPU syncs)
        for b_pos, r_i in enumerate(batch_idxs):
            requests[r_i].profile.update_step(routed_per_req[b_pos], step=step + 4)
            requests[r_i].tokens_generated += 1

        # Scale sampled cold reads to full model layer count
        total_cold_full = float(total_cold_sampled) * layer_scale
        step_ms = _step_latency_ms(hw, b_actual, total_cold_full)
        ssd_mb_per_tok = (total_cold_full * float(hw.mb_per_expert)) / float(max(1, b_actual))

        step_latencies_ms[step] = step_ms
        step_ssd_mb_tok[step] = ssd_mb_per_tok
        step_cold_union[step] = float(total_cold_sampled) / float(n_sl)
        step_free_ride[step] = float(total_restored_sampled) * layer_scale
        step_agreement[step] = agree_sum / float(n_sl)

        cum_time_ms += step_ms
        for r_i in batch_idxs:
            if has_emitted[r_i]:
                itl = cum_time_ms - float(last_emit_ms[r_i])
                all_itl_ms.append(itl)
                requests[r_i].itl_ms_history.append(itl)
            last_emit_ms[r_i] = cum_time_ms
            has_emitted[r_i] = True

    total_tokens = float(batch_size * n_sim_steps)
    total_sec = float(np.sum(step_latencies_ms)) / 1000.0
    tok_s = total_tokens / max(total_sec, 1e-9)

    itl_arr = np.asarray(all_itl_ms, dtype=np.float64) if all_itl_ms else np.array([float(np.mean(step_latencies_ms))])
    summary = {
        "method": method,
        "family_key": spec.family_key,
        "batch_size": batch_size,
        "n_requests": n_req,
        "n_steps": n_sim_steps,
        "throughput_tok_s": tok_s,
        "ssd_mb_per_tok": float(np.mean(step_ssd_mb_tok)),
        "mean_cold_union_per_layer": float(np.mean(step_cold_union)),
        "mean_step_ms": float(np.mean(step_latencies_ms)),
        "itl_p50_ms": float(np.quantile(itl_arr, 0.50)),
        "itl_p95_ms": float(np.quantile(itl_arr, 0.95)),
        "itl_p99_ms": float(np.quantile(itl_arr, 0.99)),
        "max_wait_steps": int(max_observed_wait),
        "theoretical_w_max": int(max_w_max_bound),
        "exact_slot_agreement": float(np.mean(step_agreement)),
        "free_ride_restored_per_step": float(np.mean(step_free_ride)),
        "is_lossless_0ulp": bool(is_lossless),
    }
    return summary, step_latencies_ms, step_ssd_mb_tok


def evaluate_five_family_multi_tenant_suite(
    batch_sizes: Sequence[int] = (4, 8),
    n_requests: int = 16,
    n_sim_steps: int = 80,
    n_sampled_layers: int = 8,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Evaluate all 5 MoE families across batch sizes with paired bootstrap 95% CIs."""
    specs = load_five_family_trace_specs(repo_root=repo_root)
    results: Dict[str, Any] = {
        "n_requests": int(n_requests),
        "n_sim_steps": int(n_sim_steps),
        "batch_sizes": [int(b) for b in batch_sizes],
        "families": {},
    }

    for f_idx, (fam_key, spec) in enumerate(specs.items()):
        workload = generate_calibrated_multi_domain_workload(
            spec=spec,
            n_requests=n_requests,
            n_steps_per_req=max(48, (n_sim_steps * max(batch_sizes)) // max(1, n_requests) + 8),
            n_sampled_layers=n_sampled_layers,
            seed=seed + f_idx * 17,
        )
        fam_out: Dict[str, Any] = {
            "display_name": spec.display_name,
            "trace_file": spec.trace_file,
            "exact_miss_rate": spec.exact_miss_rate,
            "margin_p50": spec.margin_p50,
            "router_space": spec.router_space,
            "by_batch_size": {},
        }

        for b_sz in batch_sizes:
            fcfs_sum, fcfs_lat, fcfs_ssd = simulate_multi_tenant_workload(
                workload, method="fcfs_stock", batch_size=b_sz, n_sim_steps=n_sim_steps
            )
            loss_sum, loss_lat, loss_ssd = simulate_multi_tenant_workload(
                workload, method="affinity_lossless", batch_size=b_sz, n_sim_steps=n_sim_steps
            )
            ss_sum, ss_lat, ss_ssd = simulate_multi_tenant_workload(
                workload, method="affinity_shared_slot", batch_size=b_sz, n_sim_steps=n_sim_steps
            )

            def _pack(s: Dict[str, Any], lat: np.ndarray, ssd: np.ndarray) -> MultiTenantMethodMetrics:
                # Exact paired bootstrap CI for ratio-of-means throughput speedup & SSD reduction
                spd_pt, spd_lo, spd_hi = _paired_bootstrap_ratio_ci(
                    fcfs_lat, lat, n_boot=n_boot, seed=seed
                )
                red_pt, red_lo, red_hi = _paired_bootstrap_rel_reduction_ci(
                    fcfs_ssd, ssd, n_boot=n_boot, seed=seed + 1
                )

                return MultiTenantMethodMetrics(
                    method=s["method"],
                    family_key=fam_key,
                    batch_size=int(b_sz),
                    n_requests=int(n_requests),
                    n_steps=int(n_sim_steps),
                    throughput_tok_s=float(s["throughput_tok_s"]),
                    speedup_vs_fcfs=spd_pt,
                    speedup_ci95=(float(spd_lo), float(spd_hi)),
                    ssd_mb_per_tok=float(s["ssd_mb_per_tok"]),
                    ssd_reduction_pct=float(red_pt),
                    ssd_reduction_ci95=(float(red_lo), float(red_hi)),
                    mean_cold_union_per_layer=float(s["mean_cold_union_per_layer"]),
                    mean_step_ms=float(s["mean_step_ms"]),
                    itl_p50_ms=float(s["itl_p50_ms"]),
                    itl_p95_ms=float(s["itl_p95_ms"]),
                    itl_p99_ms=float(s["itl_p99_ms"]),
                    max_wait_steps=int(s["max_wait_steps"]),
                    theoretical_w_max=int(s["theoretical_w_max"]),
                    exact_slot_agreement=float(s["exact_slot_agreement"]),
                    free_ride_restored_per_step=float(s["free_ride_restored_per_step"]),
                    is_lossless_0ulp=bool(s["is_lossless_0ulp"]),
                )

            fam_out["by_batch_size"][str(b_sz)] = {
                "fcfs_stock": _pack(fcfs_sum, fcfs_lat, fcfs_ssd).__dict__,
                "affinity_lossless": _pack(loss_sum, loss_lat, loss_ssd).__dict__,
                "affinity_shared_slot": _pack(ss_sum, ss_lat, ss_ssd).__dict__,
            }
        results["families"][fam_key] = fam_out

    return results


def evaluate_real_deepseek_multi_session_trace(
    trace_data_dir: Path,
    batch_size: int = 4,
    n_requests: int = 16,
    n_sim_steps: int = 64,
    n_sampled_layers: int = 8,
    resident_fraction: float = 0.50,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run direct token-by-token evaluation on real 40-layer DeepSeek-V4.1 router traces.

    Uses real ``train/scores_L00..L39.npy`` (10,240 tokens collected across diverse code/doc
    files) and ``gate_biases_fp32.npy`` with ZERO synthetic scores. Partitions the trace into
    ``n_requests`` concurrent document sessions and compares FCFS Stock Offload, Lossless
    Affinity Co-Scheduling (0.0-ULP), and Affinity + Multi-Tenant Shared-Slot LuckyRoute.
    """
    specs = load_five_family_trace_specs(repo_root=repo_root)
    spec = specs["DeepSeek-V4.1"]
    hw = spec.hw_profile
    gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)

    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl = len(sampled)
    ne = hw.n_experts
    topk = hw.topk
    n_hot = int(round(ne * resident_fraction))

    # Load first sampled layer to determine total tokens and segment into Q concurrent streams
    sc0 = np.load(trace_data_dir / "train" / f"scores_L{sampled[0]:02d}.npy")
    n_total_tok = int(sc0.shape[0])
    seg_len = min(128, n_total_tok // max(1, n_requests))
    stride = n_total_tok // max(1, n_requests)

    scores = np.empty((n_requests, seg_len, n_sl, ne), dtype=np.float32)
    biases = np.empty((n_sl, ne), dtype=np.float32)
    init_res = np.zeros((n_sl, ne), dtype=np.bool_)

    # Global popularity baseline from validation split (strictly disjoint from train streams!)
    for s_idx, lid in enumerate(sampled):
        sc_full = np.load(trace_data_dir / "train" / f"scores_L{lid:02d}.npy").astype(np.float32)
        val_top = np.load(trace_data_dir / "val_prefill" / f"top8_L{lid:02d}.npy")[:, :topk]
        cnt = np.bincount(val_top.ravel(), minlength=ne)
        init_res[s_idx, np.argsort(-cnt)[:n_hot]] = True
        biases[s_idx] = gate_b[lid]
        for r_i in range(n_requests):
            st = r_i * stride
            scores[r_i, :, s_idx, :] = sc_full[st : st + seg_len]

    workload = MultiDomainWorkload(
        spec=spec,
        domains=("real_corpus_streams",),
        request_domains=tuple(f"stream_{i:02d}" for i in range(n_requests)),
        sampled_layers=sampled,
        initial_resident_masks=init_res,
        scores=scores,
        biases=biases,
    )

    fcfs_s, fcfs_lat, fcfs_ssd = simulate_multi_tenant_workload(
        workload, method="fcfs_stock", batch_size=batch_size, n_sim_steps=n_sim_steps
    )
    loss_s, loss_lat, loss_ssd = simulate_multi_tenant_workload(
        workload, method="affinity_lossless", batch_size=batch_size, n_sim_steps=n_sim_steps
    )
    ss_s, ss_lat, ss_ssd = simulate_multi_tenant_workload(
        workload, method="affinity_shared_slot", batch_size=batch_size, n_sim_steps=n_sim_steps
    )

    def _ci_pack(s: Dict[str, Any], lat: np.ndarray, ssd: np.ndarray) -> Dict[str, Any]:
        spd_pt, spd_lo, spd_hi = _paired_bootstrap_ratio_ci(fcfs_lat, lat, n_boot=1000, seed=seed)
        red_pt, red_lo, red_hi = _paired_bootstrap_rel_reduction_ci(
            fcfs_ssd, ssd, n_boot=1000, seed=seed + 1
        )
        out = dict(s)
        out["speedup_vs_fcfs"] = float(spd_pt)
        out["speedup_ci95"] = [float(spd_lo), float(spd_hi)]
        out["ssd_reduction_pct"] = float(red_pt)
        out["ssd_reduction_ci95"] = [float(red_lo), float(red_hi)]
        return out

    return {
        "trace_source": str(trace_data_dir),
        "n_requests": n_requests,
        "batch_size": batch_size,
        "n_sim_steps": n_sim_steps,
        "n_sampled_layers": n_sl,
        "resident_fraction": resident_fraction,
        "fcfs_stock": _ci_pack(fcfs_s, fcfs_lat, fcfs_ssd),
        "affinity_lossless": _ci_pack(loss_s, loss_lat, loss_ssd),
        "affinity_shared_slot": _ci_pack(ss_s, ss_lat, ss_ssd),
    }

