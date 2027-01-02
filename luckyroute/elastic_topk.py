"""3-Action Elastic-K LuckyRoute: Joint Fetch / Substitute / Drop Co-Design."""
from __future__ import annotations
import json, math, ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from luckyroute._fastcore import LIB as _FC_LIB

ACTION_KEEP, ACTION_SUBSTITUTE, ACTION_DROP = 0, 1, 2

@dataclass(frozen=True)
class ElasticTopKConfig:
    n_layers: int = 40; topk: int = 6; shallow_protected_layers: int = 10; k_min_deep: int = 4
    lam_ssd: float = 0.08; lam_ram: float = 0.012; drop_distortion_scale: float = 1.0
    sub_score_weight: float = 0.65; sub_sim_weight: float = 0.35; kl_power: float = 1.65
    use_entropy_gate: bool = True; entropy_inv_temp: float = 1.5; entropy_g_min: float = 0.25; entropy_eta: float = 1.0
    batch_union: bool = True; rank0_protected: bool = True; max_drop_weight: float = 0.14

@dataclass
class ThreeActionBatchResult:
    indices: np.ndarray; weights: np.ndarray; actions: np.ndarray; active_mask: np.ndarray
    exact_unique_experts: int; routed_unique_experts: int; exact_cold_misses: int; routed_cold_misses: int
    n_kept: int; n_substituted: int; n_dropped: int; free_rides_recovered: int; distortion_proxy: float

def compute_layer_k_min(lid, n_layers, topk, shallow_protected_layers, k_min_deep) -> int:
    if lid < shallow_protected_layers or k_min_deep >= topk: return int(topk)
    frac = min(1.0, max(0.0, float(lid - shallow_protected_layers) / float(max(1, n_layers - shallow_protected_layers - 1))))
    return max(int(k_min_deep), min(int(topk), int(round(float(topk) - frac * float(topk - k_min_deep)))))

def compute_token_entropy_gate(scores_2d, inv_temp=1.5, g_min=0.25, eta=1.0) -> np.ndarray:
    nb, ne = scores_2d.shape
    if ne <= 1: return np.ones(nb, np.float32)
    ex = np.exp(np.maximum((scores_2d - np.max(scores_2d, axis=-1, keepdims=True)) * float(inv_temp), np.float32(-80.0)), dtype=np.float32)
    probs = ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))
    h_norm = np.clip(-np.sum(probs * np.log(np.maximum(probs, np.float32(1e-20))), axis=-1) / math.log(float(ne)), 0.0, 1.0)
    return (float(g_min) + (1.0 - float(g_min)) * np.power(np.maximum(1.0 - h_norm, 1e-12), float(eta))).astype(np.float32)

def _rank_candidates_for_substitution(eff_row, resident_mask, exclude_set, orig_expert, sim_matrix):
    cand = np.where(resident_mask, eff_row, np.float32(-np.inf)).copy()
    if exclude_set:
        ex = np.array([e for e in exclude_set if 0 <= e < cand.size], np.int64)
        if ex.size: cand[ex] = np.float32(-np.inf)
    best_e = int(np.argmax(cand))
    if not np.isfinite(cand[best_e]): return -1, float("inf"), 0.0
    sim = float(np.clip(sim_matrix[orig_expert, best_e], 0.0, 1.0)) if sim_matrix is not None else 0.25
    return best_e, max(0.0, float(eff_row[orig_expert]) - float(cand[best_e])), sim

def route_three_action_batch_union_numpy(lid, scores, bias, resident_mask, layer_sensitivity, cfg, *, route_scale=1.0, sim_matrix=None, allow_drop=True, allow_substitute=True) -> ThreeActionBatchResult:
    scores_2d = np.asarray(scores, np.float32); scores_2d = scores_2d[None, :] if scores_2d.ndim == 1 else scores_2d
    nb, ne = scores_2d.shape; topk = int(cfg.topk); res_mask = np.asarray(resident_mask, bool).ravel()
    if cfg.lam_ssd <= 0.0 and cfg.lam_ram <= 0.0:
        eff = scores_2d if bias is None else (scores_2d + np.asarray(bias, np.float32)[None, :])
        exact_idx = np.argsort(-eff, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
        exact_raw_w = np.take_along_axis(scores_2d, exact_idx.astype(np.int64), axis=-1)
        exact_norm_w = exact_raw_w / (np.sum(exact_raw_w, axis=-1, keepdims=True) + np.float32(1e-20))
        exact_set = set(int(e) for e in exact_idx.ravel()); exact_cold = {e for e in exact_set if not res_mask[e]}
        return ThreeActionBatchResult(exact_idx.copy(), (exact_norm_w * np.float32(route_scale)).astype(np.float32), np.zeros((nb, topk), np.int8), np.ones((nb, topk), bool), len(exact_set), len(exact_set), len(exact_cold), len(exact_cold), nb * topk, 0, 0, 0, 0.0)
    k_min = compute_layer_k_min(lid, cfg.n_layers, topk, cfg.shallow_protected_layers, cfg.k_min_deep)
    a_l, p = max(1e-9, float(layer_sensitivity)), float(cfg.kl_power)
    if _FC_LIB is not None and hasattr(_FC_LIB, "fast_elastic_topk_full_f32"):
        scores_c = np.ascontiguousarray(scores_2d, np.float32)
        bias_c = np.ascontiguousarray(bias, np.float32) if bias is not None else np.empty(1, np.float32)
        res_mask_c = np.ascontiguousarray(res_mask, np.uint8)
        sim_c = np.ascontiguousarray(sim_matrix, np.float32) if sim_matrix is not None else np.empty((1, 1), np.float32)
        out_idx = np.empty((nb, topk), np.uint32); out_w = np.empty((nb, topk), np.float32)
        out_actions = np.empty((nb, topk), np.int8); out_active = np.empty((nb, topk), np.uint8)
        out_dist = np.empty((nb, topk), np.float64); out_stats = np.zeros(10, np.int32)
        _FC_LIB.fast_elastic_topk_full_f32(
            nb, ne, topk, int(k_min), int(bool(cfg.rank0_protected)), int(bool(allow_drop)),
            int(bool(allow_substitute)), int(bool(cfg.batch_union)), int(sim_matrix is not None),
            int(bias is not None), int(bool(cfg.use_entropy_gate)),
            float(cfg.entropy_inv_temp), float(cfg.entropy_g_min), float(cfg.entropy_eta),
            float(a_l), float(p), float(cfg.lam_ssd), float(cfg.lam_ram),
            float(cfg.drop_distortion_scale), float(cfg.sub_score_weight),
            float(cfg.sub_sim_weight), float(cfg.max_drop_weight), float(route_scale),
            scores_c.ctypes.data, bias_c.ctypes.data, res_mask_c.ctypes.data, sim_c.ctypes.data,
            out_idx.ctypes.data, out_w.ctypes.data, out_actions.ctypes.data,
            out_active.ctypes.data, out_dist.ctypes.data, out_stats.ctypes.data,
        )
        total_dist = float(np.frombuffer(out_stats.tobytes()[16:24], dtype=np.float64)[0])
        return ThreeActionBatchResult(
            out_idx, out_w, out_actions, out_active.astype(bool),
            int(out_stats[6]), int(out_stats[7]), int(out_stats[8]), int(out_stats[9]),
            int(out_stats[0]), int(out_stats[1]), int(out_stats[2]), int(out_stats[3]), total_dist,
        )
    eff = scores_2d if bias is None else (scores_2d + np.asarray(bias, np.float32)[None, :])
    exact_idx = np.argsort(-eff, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
    exact_raw_w = np.take_along_axis(scores_2d, exact_idx.astype(np.int64), axis=-1)
    exact_norm_w = exact_raw_w / (np.sum(exact_raw_w, axis=-1, keepdims=True) + np.float32(1e-20))
    exact_set = set(int(e) for e in exact_idx.ravel()); exact_cold = {e for e in exact_set if not res_mask[e]}
    gates = compute_token_entropy_gate(eff, cfg.entropy_inv_temp, cfg.entropy_g_min, cfg.entropy_eta) if cfg.use_entropy_gate else np.ones(nb, np.float32)
    committed, routed_idx = set(), exact_idx.copy()
    actions, active, dist = np.zeros((nb, topk), np.int8), np.ones((nb, topk), bool), np.zeros((nb, topk), np.float64)
    res_ids = np.flatnonzero(res_mask)
    for b in range(nb):
        e0 = int(exact_idx[b, 0])
        if res_mask[e0] or cfg.rank0_protected or not allow_substitute:
            committed.add(e0)
        else:
            inv_g = 1.0 / max(float(gates[b]), 1e-4)
            sub_e, s_gap, sim = _rank_candidates_for_substitution(eff[b], res_mask, {e0}, e0, sim_matrix)
            mag = cfg.sub_score_weight * s_gap + cfg.sub_sim_weight * float(exact_norm_w[b, 0]) * (1.0 - sim)
            c_sub = (a_l * inv_g * (mag ** p) + (0.0 if sub_e in committed else cfg.lam_ram)) if sub_e >= 0 else float("inf")
            if c_sub < (0.0 if e0 in committed else (cfg.lam_ram + cfg.lam_ssd)):
                routed_idx[b, 0], actions[b, 0], dist[b, 0] = np.uint32(sub_e), ACTION_SUBSTITUTE, a_l * inv_g * (mag ** p); committed.add(sub_e)
            else: committed.add(e0)
    inv_gs = 1.0 / np.maximum(gates.astype(np.float64), 1e-4)
    for r in range(1, topk):
        can_drop, w_rs = allow_drop and (r >= k_min), exact_norm_w[:, r].astype(np.float64)
        for b in range(nb):
            e_orig, w_r, inv_g = int(exact_idx[b, r]), float(w_rs[b]), float(inv_gs[b])
            used = set(int(x) for x in routed_idx[b, :r][active[b, :r]]); in_u = e_orig in committed
            c_keep = 0.0 if in_u else (float(cfg.lam_ram) + (0.0 if res_mask[e_orig] else float(cfg.lam_ssd)))
            c_sub, sub_e, sub_dist = float("inf"), -1, 0.0
            if allow_substitute and not in_u:
                best_e, s_gap, sim = _rank_candidates_for_substitution(eff[b], res_mask, used | {e_orig}, e_orig, sim_matrix)
                if best_e >= 0:
                    mag = cfg.sub_score_weight * s_gap + cfg.sub_sim_weight * w_r * (1.0 - sim)
                    sub_dist = a_l * inv_g * (mag ** p); c_sub, sub_e = sub_dist + (0.0 if best_e in committed else float(cfg.lam_ram)), best_e
                if committed and res_ids.size:
                    comm_res = [ce for ce in committed if ce < ne and res_mask[ce] and ce not in used and ce != e_orig]
                    if comm_res:
                        ce_arr = np.array(comm_res, np.int64); ce_scores = eff[b, ce_arr]; bi = int(np.argmax(ce_scores)); ce_best = int(ce_arr[bi])
                        ce_sim = float(np.clip(sim_matrix[e_orig, ce_best], 0.0, 1.0)) if sim_matrix is not None else 0.25
                        ce_mag = cfg.sub_score_weight * max(0.0, float(eff[b, e_orig]) - float(ce_scores[bi])) + cfg.sub_sim_weight * w_r * (1.0 - ce_sim)
                        ce_dist = a_l * inv_g * (ce_mag ** p)
                        if ce_dist < c_sub: c_sub = sub_dist = ce_dist; sub_e = ce_best
            drop_dist = a_l * inv_g * ((float(cfg.drop_distortion_scale) * w_r) ** p)
            c_drop = drop_dist if (can_drop and w_r <= float(cfg.max_drop_weight)) else float("inf")
            if c_keep <= c_sub and c_keep <= c_drop: committed.add(e_orig)
            elif c_drop <= c_sub: routed_idx[b, r], actions[b, r], active[b, r], dist[b, r] = routed_idx[b, 0], ACTION_DROP, False, drop_dist
            else: routed_idx[b, r], actions[b, r], dist[b, r] = np.uint32(sub_e), ACTION_SUBSTITUTE, sub_dist; committed.add(sub_e)
    free_rides = 0
    if cfg.batch_union and nb > 1:
        comm_arr = np.fromiter(committed, np.int64); in_comm = np.isin(exact_idx.astype(np.int64), comm_arr)
        for b in range(nb):
            used = set(int(x) for x in routed_idx[b][active[b]])
            for r in range(topk):
                if actions[b, r] != ACTION_KEEP and in_comm[b, r] and int(exact_idx[b, r]) not in used:
                    e_orig = int(exact_idx[b, r]); routed_idx[b, r], actions[b, r], active[b, r], dist[b, r] = np.uint32(e_orig), ACTION_KEEP, True, 0.0; used.add(e_orig); free_rides += 1
    masked = np.where(active, np.take_along_axis(scores_2d, routed_idx.astype(np.int64), -1), np.float32(0.0)).astype(np.float32)
    out_w = (masked / (np.sum(masked, axis=-1, keepdims=True) + np.float32(1e-20)) * np.float32(route_scale)).astype(np.float32)
    active_ids = set(int(x) for x in routed_idx[active]); routed_cold = {e for e in active_ids if not res_mask[e]}
    return ThreeActionBatchResult(routed_idx, out_w, actions, active, len(exact_set), len(active_ids), len(exact_cold), len(routed_cold), int(np.sum(actions == ACTION_KEEP)), int(np.sum(actions == ACTION_SUBSTITUTE)), int(np.sum(actions == ACTION_DROP)), free_rides, float(np.sum(dist)))

def evaluate_real_deepseek_elastic_topk(trace_data_dir: Path, profiles_json: Path, *, nb=8, n_batches=24, resident_fraction=0.48, lam_ssd=0.08, lam_ram=0.012, k_min_deep=4, shallow_protected_layers=10) -> Dict[str, Any]:
    gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32); prof = json.loads(profiles_json.read_text())
    n_layers, n_experts, topk = int(gate_b.shape[0]), int(gate_b.shape[1]), int(prof.get("topk", 6))
    sens_raw = prof.get("layer_sensitivities") or prof.get("sensitivities")
    sens = np.asarray(sens_raw, np.float64) if (sens_raw and len(sens_raw) == n_layers) else np.exp(-np.linspace(0.0, math.log(238.0), n_layers))
    sens /= max(float(np.max(sens)), 1e-12)
    modes = {"exact": (False, False, 0.0, 0.0), "two_action_sub": (False, True, lam_ssd, lam_ram), "three_action_elastic": (True, True, lam_ssd, lam_ram)}
    totals = {m: {"unique_ram_reads": 0, "cold_ssd_misses": 0, "dropped": 0, "substituted": 0, "kept": 0, "free_rides": 0, "distortion": 0.0, "slots": 0} for m in modes}
    cap = int(round(resident_fraction * n_experts)); layer_ids = list(range(0, n_layers, 2))
    for lid in layer_ids:
        p = trace_data_dir / "train" / f"scores_L{lid:02d}.npy"
        if not p.exists(): continue
        sc = np.load(p).astype(np.float32); half = sc.shape[0] // 2
        res_mask = np.ones(n_experts, bool) if cap >= n_experts else np.isin(np.arange(n_experts), np.argsort(-np.bincount(np.argpartition(-(sc[:half] + gate_b[lid][None, :]), topk, axis=-1)[:, :topk].ravel(), minlength=n_experts))[:cap])
        eval_sc = sc[half:]
        for bi in range(min(n_batches, eval_sc.shape[0] // nb)):
            batch_sc = eval_sc[bi * nb:(bi + 1) * nb]
            for m, (ad, asub, lssd, lram) in modes.items():
                r = route_three_action_batch_union_numpy(lid, batch_sc, gate_b[lid], res_mask, float(sens[lid]), ElasticTopKConfig(n_layers, topk, shallow_protected_layers, k_min_deep, lssd, lram), allow_drop=ad, allow_substitute=asub)
                t = totals[m]; t["unique_ram_reads"] += r.routed_unique_experts; t["cold_ssd_misses"] += r.routed_cold_misses; t["dropped"] += r.n_dropped; t["substituted"] += r.n_substituted; t["kept"] += r.n_kept; t["free_rides"] += r.free_rides_recovered; t["distortion"] += r.distortion_proxy; t["slots"] += nb * topk
    ex = totals["exact"]
    return {"resident_fraction": resident_fraction, "nb": nb, "n_layers_sampled": len(layer_ids), "n_batches": n_batches, "modes": {m: {**t, "ram_unique_cut_pct": round((1.0 - t["unique_ram_reads"] / max(1, ex["unique_ram_reads"])) * 100.0, 2), "ssd_miss_cut_pct": round((1.0 - t["cold_ssd_misses"] / max(1, ex["cold_ssd_misses"])) * 100.0, 2) if ex["cold_ssd_misses"] > 0 else 0.0, "effective_k": round(topk * (1.0 - t["dropped"] / max(1, t["slots"])), 3), "distortion_per_token": round(t["distortion"] / max(1, t["slots"] / topk), 6)} for m, t in totals.items()}}
