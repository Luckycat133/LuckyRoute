"""Workload generation, simulation, and evaluation for batch schedulers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from luckyroute.burst_spec import MODEL_PROFILES, MoEHardwareProfile
from luckyroute.online_luckyroute import ZeroShotSensitivityConfig, ZeroShotSensitivityProxy
from luckyroute._batch_affinity import AffinityBatchScheduler
from luckyroute._batch_union_router import MultiTenantBatchUnionRouter, MultiTenantSlotGuard, StockLFUSlotCache
from luckyroute._batch_helpers import (
    AffinitySchedulerConfig, ExpertProfileConfig, FamilyTraceSpec, MultiDomainWorkload,
    MultiTenantMethodMetrics, MultiTenantRouterConfig, PendingRequest, REPO_ROOT,
    RequestExpertProfile, SlotGuardConfig, _splitmix64_hash_matrix,
)


def _sensitivity_and_deltas(n_layers: int, raw_sens: Optional[Sequence[float]], margin_p50: float, penalty_mult: float = 2.6):
    if raw_sens is not None and len(raw_sens) == n_layers:
        s = np.maximum(np.asarray(raw_sens, dtype=np.float64), 1e-8)
        s = s / float(np.mean(s))
    else:
        s = ZeroShotSensitivityProxy(n_layers=n_layers, cfg=ZeroShotSensitivityConfig()).estimate_sensitivity(normalize=True)
    inv_s = np.power(np.clip(1.0 / s, 0.05, 8.0), 0.45)
    inv_s = inv_s / float(np.mean(inv_s))
    deltas = np.clip(margin_p50 * penalty_mult * inv_s, 0.0, margin_p50 * 8.0)
    deltas[: max(1, n_layers // 10)] *= 0.25
    return tuple(float(x) for x in s), tuple(float(x) for x in deltas)


def load_five_family_trace_specs(repo_root: Path = REPO_ROOT) -> Dict[str, FamilyTraceSpec]:
    gen_dir = repo_root / "artifacts" / "generalization"
    specs: Dict[str, FamilyTraceSpec] = {}
    configs = [
        ("DeepSeek-V4.1", "DeepSeek-V4.1-Flash (40L, 384E/top-6)", "deepseek_v41_profiles.json", 0.145, 0.055, 2.5, "score", 12, 0.86, True),
        ("GLM-5.3-Flash", "GLM-5.3-Flash (42L, 288E/top-8)", "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json", 0.2428, 0.0417, 2.7, "score", 12, 0.85, False),
        ("Mistral-5-Nano", "Mistral-5-Nano (28L, 512E/top-10)", "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json", 0.115, 0.0357, 2.5, "score", 16, 0.86, False),
        ("Mistral-5-Flash", "Mistral-5-Flash (40L, 512E/top-10)", "gen_Mistral-5-Nano-95B-MLX-Lossless.json", 0.1425, 0.040, 2.5, "score", 16, 0.86, None),
        ("Qwen4-35B", "Qwen4-35B-A3B (40L, 256E/top-8, softmax)", "gen_Qwen4-35B-A3B-oQ4e-mtp.json", 0.1263, 0.1562, 2.4, "softmax", 12, 0.86, False),
    ]
    for key, disp, fname, miss, m50, pmult, rspace, pool, sprob, is_ds in configs:
        hw = MODEL_PROFILES[key]
        path = (repo_root / "artifacts" / fname) if is_ds else (gen_dir / fname)
        sens_raw = None
        if path.exists():
            d = json.loads(path.read_text())
            if is_ds:
                ls = d.get("layer_sensitivity", [])
                if len(ls) == hw.n_layers: sens_raw = [float(r.get("probe_kl_est", 1e-6)) for r in ls]
            elif is_ds is False:
                miss = float(d.get("pareto", {}).get("exact", {}).get("miss_rate", miss))
                m50 = float(d.get("margin_skew", {}).get("p50", m50))
                ls = d.get("depth_sensitivity", {}).get("layers", [])
                if len(ls) == hw.n_layers: sens_raw = [float(r["kl"]) for r in ls]
            else:
                m50 = float(d.get("margin_skew", {}).get("p50", m50))
        s, deltas = _sensitivity_and_deltas(hw.n_layers, sens_raw, m50, pmult)
        specs[key] = FamilyTraceSpec(key, disp, hw, fname if path.exists() else None, miss, m50, s, deltas, rspace, pool, sprob)
    return specs


def generate_calibrated_multi_domain_workload(spec: FamilyTraceSpec, n_requests: int = 16, n_steps_per_req: int = 48, n_sampled_layers: int = 8, domains: Tuple[str, ...] = ("coding", "math", "chinese_prose", "sql_json"), seed: int = 42) -> MultiDomainWorkload:
    rng, hw = np.random.default_rng(seed), spec.hw_profile
    ne, topk, n_dom = hw.n_experts, hw.topk, len(domains)
    n_hot = int(round(ne * hw.resident_fraction))
    n_cold = ne - n_hot
    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl = len(sampled)
    init_res = np.zeros((n_sl, ne), dtype=np.bool_); init_res[:, :n_hot] = True
    scores = np.empty((n_requests, n_steps_per_req, n_sl, ne), dtype=np.float32)
    biases = np.zeros((n_sl, ne), dtype=np.float32) if spec.router_space == "score" else None
    margin_scale, is_softmax = float(max(spec.margin_p50, 0.01)), spec.router_space == "softmax"
    hot_ranks = np.arange(1, n_hot + 1, dtype=np.float64)
    hot_base = (1.0 / np.power(hot_ranks, 0.42))
    hot_base = (hot_base - hot_base.min()) / max(hot_base.max() - hot_base.min(), 1e-9)
    cold_ids = np.arange(n_hot, ne, dtype=np.int64)
    exp_cold = float(np.clip(spec.exact_miss_rate * topk, 0.15, float(topk - 1)))
    for s_idx in range(n_sl):
        perm = rng.permutation(cold_ids)
        pool_sz = min(spec.domain_cold_pool_size, max(topk, n_cold // max(1, n_dom)))
        stride = max(1, (n_cold - pool_sz) // max(1, n_dom - 1)) if n_dom > 1 else 0
        dom_pools = [np.array([perm[(d_i * stride + j) % n_cold] for j in range(pool_sz)], dtype=np.int64) for d_i in range(n_dom)]
        base_zipf = 1.0 / np.power(np.arange(1, pool_sz + 1, dtype=np.float64), 1.05)
        for r_i in range(n_requests):
            pool = dom_pools[r_i % n_dom]
            w_pool = base_zipf * np.exp(rng.normal(0.0, 0.35, size=pool.size)); w_pool /= np.sum(w_pool)
            for t in range(n_steps_per_req):
                row = (rng.normal(0.0, 0.45 * margin_scale, size=ne) if is_softmax else np.clip(0.35 + rng.normal(0.0, 0.30 * margin_scale, size=ne), 0.05, 1.5))
                row[:n_hot] += (1.5 * margin_scale + 3.2 * margin_scale * hot_base) if is_softmax else (0.18 + 2.2 * margin_scale * hot_base)
                row[n_hot:] -= 0.4 * margin_scale if is_softmax else 0.10
                top_hot = float(np.max(row[:n_hot])) + 0.6 * margin_scale
                for rank_j, h_e in enumerate(rng.choice(n_hot, size=topk, replace=False)):
                    row[h_e] = top_hot + (topk - rank_j) * 0.55 * margin_scale
                n_cw = int(rng.binomial(topk, min(0.95, exp_cold / float(topk))))
                if n_cw > 0:
                    chosen_cold = list({int(rng.choice(pool, p=w_pool) if rng.random() < spec.shared_domain_prob else rng.choice(cold_ids)) for _ in range(n_cw)})[:n_cw]
                    thresh = float(np.sort(row[:n_hot])[-topk])
                    for c_e in chosen_cold:
                        row[c_e] = thresh + float(rng.exponential(scale=1.15 * margin_scale))
                scores[r_i, t, s_idx] = row.astype(np.float32)
    return MultiDomainWorkload(spec, domains, tuple(domains[i % n_dom] for i in range(n_requests)), sampled, init_res, scores, biases)


def _step_latency_ms(hw: MoEHardwareProfile, batch_size: int, total_cold_experts_all_layers: float, cold_overlap_factor: float = 0.25) -> float:
    b = max(1, int(batch_size))
    t_gpu = float(hw.gpu_base_ms) + float(hw.gpu_slope_ms_per_tok) * float(b - 1)
    raw_ssd = max(0.0, float(total_cold_experts_all_layers)) * (float(hw.mb_per_expert) / (float(hw.ssd_bandwidth_gb_s) * 1024.0)) * 1000.0
    return t_gpu + max(0.0, raw_ssd - min(raw_ssd * float(hw.prefetch_overlap_frac), t_gpu * (0.45 + cold_overlap_factor)))


def _paired_bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    a, b = np.asarray(num, dtype=np.float64).ravel(), np.asarray(den, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size: return 1.0, 1.0, 1.0
    pt = float(np.sum(a)) / max(float(np.sum(b)), 1e-12)
    if a.size == 1 or n_boot <= 0: return pt, pt, pt
    idx = np.random.default_rng(seed).integers(0, a.size, size=(n_boot, a.size))
    ratios = np.sum(a[idx], axis=1) / np.maximum(np.sum(b[idx], axis=1), 1e-12)
    return pt, float(np.quantile(ratios, 0.5 * alpha)), float(np.quantile(ratios, 1.0 - 0.5 * alpha))


def _paired_bootstrap_rel_reduction_ci(baseline: np.ndarray, treatment: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    ratio_pt, r_lo, r_hi = _paired_bootstrap_ratio_ci(treatment, baseline, n_boot=n_boot, alpha=alpha, seed=seed)
    return (1.0 - ratio_pt) * 100.0, (1.0 - r_hi) * 100.0, (1.0 - r_lo) * 100.0


def simulate_multi_tenant_workload(workload: MultiDomainWorkload, method: str, batch_size: int = 4, n_sim_steps: int = 96, lambda_io: float = 3.5, alpha_age: Optional[float] = None, age_power: float = 1.5, age_slack: Optional[int] = None, use_slot_guard: bool = True, routing_penalty_scale: float = 1.0) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    if method not in ("fcfs_stock", "fcfs_guard", "affinity_only_lfu", "affinity_lossless", "affinity_shared_slot"):
        raise ValueError(f"Unsupported method {method!r}")
    spec, hw = workload.spec, workload.spec.hw_profile
    n_req, max_tok, n_sl, ne = workload.scores.shape
    topk, layer_scale = hw.topk, float(hw.n_layers) / float(n_sl)
    capacities = tuple(int(np.sum(workload.initial_resident_masks[s])) for s in range(n_sl))
    prof_cfg = ExpertProfileConfig(n_sl, ne, topk, ema_decay=0.90, top_m=max(48, topk * 6), n_minhash=32)
    hash_table = _splitmix64_hash_matrix(ne, prof_cfg.n_minhash, seed=2026)
    requests: List[PendingRequest] = []
    for r_i in range(n_req):
        prof = RequestExpertProfile(f"req_{r_i:02d}", prof_cfg, hash_table=hash_table)
        for w_t in range(min(4, max_tok)):
            routed_init = [np.argpartition(-(workload.scores[r_i, w_t, s] + (workload.biases[s] if workload.biases is not None else 0.0)), topk)[:topk] for s in range(n_sl)]
            prof.update_step(routed_init, step=w_t)
        requests.append(PendingRequest(f"req_{r_i:02d}", prof, workload.request_domains[r_i], r_i, -1, 0, max_tokens=max_tok * 10))
    sched = AffinityBatchScheduler(AffinitySchedulerConfig(batch_size, lambda_io, 1.15 if alpha_age is None else float(alpha_age), age_power, max(0, (n_req // max(1, batch_size)) - 1) if age_slack is None else int(age_slack), max_seeds=6, enable_swap_polish=True))
    is_lossless = method != "affinity_shared_slot"
    router = MultiTenantBatchUnionRouter(MultiTenantRouterConfig(n_sl, ne, topk, spec.router_space, lossless=is_lossless, enable_batch_union=True, layer_deltas=tuple(float(spec.layer_deltas[l]) * float(routing_penalty_scale) for l in workload.sampled_layers)))
    use_guard = (method in ("fcfs_guard", "affinity_lossless", "affinity_shared_slot")) and use_slot_guard
    slot_guard = MultiTenantSlotGuard(SlotGuardConfig(n_sl, ne, capacities, 0.85, 0.992, tenant_support_weight=1.8, core_tenant_threshold=2, core_protection_multiplier=2.5, admission_hysteresis=1.08), workload.initial_resident_masks.copy()) if use_guard else None
    stock_cache = None if use_guard else StockLFUSlotCache(n_sl, ne, capacities, decay=0.95, initial_resident_masks=workload.initial_resident_masks.copy())
    step_lat, step_ssd, step_cold, step_free, step_agree = [np.zeros(n_sim_steps, dtype=np.float64) for _ in range(5)]
    cum_time_ms, last_emit_ms, has_emitted, all_itl_ms = 0.0, np.zeros(n_req), np.zeros(n_req, dtype=bool), []
    max_wait = max_w_max = 0
    for step in range(n_sim_steps):
        res_masks = slot_guard.resident if slot_guard is not None else stock_cache.resident  # type: ignore[union-attr]
        sel = sched.select_fcfs_batch(requests, res_masks, batch_size, step + 4) if method in ("fcfs_stock", "fcfs_guard") else sched.select_batch(requests, res_masks, batch_size, step + 4)
        max_w_max = max(max_w_max, sel.theoretical_w_max)
        batch_idxs, selected_set = list(sel.selected_indices), set(sel.selected_indices)
        for r_i, req in enumerate(requests):
            if r_i in selected_set: max_wait = max(max_wait, req.age); req.wait_history.append(req.age); req.age = 0; req.last_scheduled_step = step
            else: req.age += 1; max_wait = max(max_wait, req.age)
        total_cold = total_restored = 0; agree_sum = 0.0
        routed_per_req: List[List[np.ndarray]] = [[] for _ in range(len(batch_idxs))]
        for s_idx in range(n_sl):
            batch_scores = np.stack([workload.scores[r_i, (requests[r_i].tokens_generated + 4) % max_tok, s_idx] for r_i in batch_idxs], axis=0)
            out = router.route_layer(s_idx, batch_scores, res_masks[s_idx], None if workload.biases is None else workload.biases[s_idx])
            agree_sum += out.exact_slot_agreement; total_restored += out.free_ride_restored
            hit_counts: Dict[int, int] = {}
            for b_pos in range(len(batch_idxs)):
                routed_per_req[b_pos].append(out.indices[b_pos])
                for e in out.indices[b_pos]: hit_counts[int(e)] = hit_counts.get(int(e), 0) + 1
            if slot_guard is not None:
                total_cold += slot_guard.access_batch(s_idx, hit_counts.keys(), requests, step + 4, hit_counts).cold_misses
            else:
                total_cold += stock_cache.access_batch(s_idx, hit_counts.keys(), step + 4)[1]  # type: ignore[union-attr]
        for b_pos, r_i in enumerate(batch_idxs):
            requests[r_i].profile.update_step(routed_per_req[b_pos], step=step + 4); requests[r_i].tokens_generated += 1
        cold_full = float(total_cold) * layer_scale
        step_ms = _step_latency_ms(hw, len(batch_idxs), cold_full)
        step_lat[step], step_ssd[step], step_cold[step], step_free[step], step_agree[step] = step_ms, (cold_full * float(hw.mb_per_expert)) / max(1, len(batch_idxs)), float(total_cold) / n_sl, float(total_restored) * layer_scale, agree_sum / n_sl
        cum_time_ms += step_ms
        for r_i in batch_idxs:
            if has_emitted[r_i]: itl = cum_time_ms - float(last_emit_ms[r_i]); all_itl_ms.append(itl); requests[r_i].itl_ms_history.append(itl)
            last_emit_ms[r_i], has_emitted[r_i] = cum_time_ms, True
    itl_arr = np.asarray(all_itl_ms, dtype=np.float64) if all_itl_ms else np.array([float(np.mean(step_lat))])
    summary = {"method": method, "family_key": spec.family_key, "batch_size": batch_size, "n_requests": n_req, "n_steps": n_sim_steps, "throughput_tok_s": float(batch_size * n_sim_steps) / max(float(np.sum(step_lat)) / 1000.0, 1e-9), "ssd_mb_per_tok": float(np.mean(step_ssd)), "mean_cold_union_per_layer": float(np.mean(step_cold)), "mean_step_ms": float(np.mean(step_lat)), "itl_p50_ms": float(np.quantile(itl_arr, 0.50)), "itl_p95_ms": float(np.quantile(itl_arr, 0.95)), "itl_p99_ms": float(np.quantile(itl_arr, 0.99)), "max_wait_steps": int(max_wait), "theoretical_w_max": int(max_w_max), "exact_slot_agreement": float(np.mean(step_agree)), "free_ride_restored_per_step": float(np.mean(step_free)), "is_lossless_0ulp": bool(is_lossless)}
    return summary, step_lat, step_ssd


def _pack_metrics(s: Dict[str, Any], fam_key: str, b_sz: int, n_requests: int, n_sim_steps: int, fcfs_lat: np.ndarray, lat: np.ndarray, fcfs_ssd: np.ndarray, ssd: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    spd_pt, spd_lo, spd_hi = _paired_bootstrap_ratio_ci(fcfs_lat, lat, n_boot=n_boot, seed=seed)
    red_pt, red_lo, red_hi = _paired_bootstrap_rel_reduction_ci(fcfs_ssd, ssd, n_boot=n_boot, seed=seed + 1)
    return MultiTenantMethodMetrics(s["method"], fam_key, int(b_sz), int(n_requests), int(n_sim_steps), float(s["throughput_tok_s"]), spd_pt, (float(spd_lo), float(spd_hi)), float(s["ssd_mb_per_tok"]), float(red_pt), (float(red_lo), float(red_hi)), float(s["mean_cold_union_per_layer"]), float(s["mean_step_ms"]), float(s["itl_p50_ms"]), float(s["itl_p95_ms"]), float(s["itl_p99_ms"]), int(s["max_wait_steps"]), int(s["theoretical_w_max"]), float(s["exact_slot_agreement"]), float(s["free_ride_restored_per_step"]), bool(s["is_lossless_0ulp"])).__dict__


def evaluate_five_family_multi_tenant_suite(batch_sizes: Sequence[int] = (4, 8), n_requests: int = 16, n_sim_steps: int = 80, n_sampled_layers: int = 8, repo_root: Path = REPO_ROOT, seed: int = 42, n_boot: int = 1000) -> Dict[str, Any]:
    specs = load_five_family_trace_specs(repo_root=repo_root)
    results: Dict[str, Any] = {"n_requests": int(n_requests), "n_sim_steps": int(n_sim_steps), "batch_sizes": [int(b) for b in batch_sizes], "families": {}}
    for f_idx, (fam_key, spec) in enumerate(specs.items()):
        workload = generate_calibrated_multi_domain_workload(spec, n_requests, max(48, (n_sim_steps * max(batch_sizes)) // max(1, n_requests) + 8), n_sampled_layers, seed=seed + f_idx * 17)
        by_b: Dict[str, Any] = {}
        for b_sz in batch_sizes:
            fcfs_s, fcfs_l, fcfs_d = simulate_multi_tenant_workload(workload, "fcfs_stock", b_sz, n_sim_steps)
            loss_s, loss_l, loss_d = simulate_multi_tenant_workload(workload, "affinity_lossless", b_sz, n_sim_steps)
            ss_s, ss_l, ss_d = simulate_multi_tenant_workload(workload, "affinity_shared_slot", b_sz, n_sim_steps)
            by_b[str(b_sz)] = {m: _pack_metrics(s, fam_key, b_sz, n_requests, n_sim_steps, fcfs_l, l, fcfs_d, d, n_boot, seed) for m, s, l, d in (("fcfs_stock", fcfs_s, fcfs_l, fcfs_d), ("affinity_lossless", loss_s, loss_l, loss_d), ("affinity_shared_slot", ss_s, ss_l, ss_d))}
        results["families"][fam_key] = {"display_name": spec.display_name, "trace_file": spec.trace_file, "exact_miss_rate": spec.exact_miss_rate, "margin_p50": spec.margin_p50, "router_space": spec.router_space, "by_batch_size": by_b}
    return results


def evaluate_real_deepseek_multi_session_trace(trace_data_dir: Path, batch_size: int = 4, n_requests: int = 16, n_sim_steps: int = 64, n_sampled_layers: int = 8, resident_fraction: float = 0.50, repo_root: Path = REPO_ROOT, seed: int = 42) -> Dict[str, Any]:
    spec = load_five_family_trace_specs(repo_root=repo_root)["DeepSeek-V4.1"]
    hw, gate_b = spec.hw_profile, np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)
    sampled = tuple(int(x) for x in np.linspace(0, hw.n_layers - 1, min(n_sampled_layers, hw.n_layers)).round())
    n_sl, ne, topk = len(sampled), hw.n_experts, hw.topk
    n_hot = int(round(ne * resident_fraction))
    n_total_tok = int(np.load(trace_data_dir / "train" / f"scores_L{sampled[0]:02d}.npy").shape[0])
    seg_len, stride = min(128, n_total_tok // max(1, n_requests)), n_total_tok // max(1, n_requests)
    scores, biases, init_res = np.empty((n_requests, seg_len, n_sl, ne), dtype=np.float32), np.empty((n_sl, ne), dtype=np.float32), np.zeros((n_sl, ne), dtype=np.bool_)
    for s_idx, lid in enumerate(sampled):
        sc_full = np.load(trace_data_dir / "train" / f"scores_L{lid:02d}.npy").astype(np.float32)
        cnt = np.bincount(np.load(trace_data_dir / "val_prefill" / f"top8_L{lid:02d}.npy")[:, :topk].ravel(), minlength=ne)
        init_res[s_idx, np.argsort(-cnt)[:n_hot]] = True; biases[s_idx] = gate_b[lid]
        for r_i in range(n_requests): scores[r_i, :, s_idx, :] = sc_full[r_i * stride : r_i * stride + seg_len]
    workload = MultiDomainWorkload(spec, ("real_corpus_streams",), tuple(f"stream_{i:02d}" for i in range(n_requests)), sampled, init_res, scores, biases)
    runs = {m: simulate_multi_tenant_workload(workload, m, batch_size, n_sim_steps) for m in ("fcfs_stock", "affinity_lossless", "affinity_shared_slot")}
    fcfs_l, fcfs_d = runs["fcfs_stock"][1], runs["fcfs_stock"][2]
    out: Dict[str, Any] = {"trace_source": str(trace_data_dir), "n_requests": n_requests, "batch_size": batch_size, "n_sim_steps": n_sim_steps, "n_sampled_layers": n_sl, "resident_fraction": resident_fraction}
    for m, (s, lat, ssd) in runs.items():
        sp_p, sp_l, sp_h = _paired_bootstrap_ratio_ci(fcfs_l, lat, n_boot=1000, seed=seed)
        rd_p, rd_l, rd_h = _paired_bootstrap_rel_reduction_ci(fcfs_d, ssd, n_boot=1000, seed=seed + 1)
        out[m] = {**s, "speedup_vs_fcfs": float(sp_p), "speedup_ci95": [float(sp_l), float(sp_h)], "ssd_reduction_pct": float(rd_p), "ssd_reduction_ci95": [float(rd_l), float(rd_h)]}
    return out
