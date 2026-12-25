"""Head 1: Sensitivity-Allocated Residency-Aware Router Calibration.

Given a live dynamic resident set R_L (e.g. slots_obj._slot_table_mx >= 0),
Head 1 modifies ONLY the router selection bias (never the unperturbed scores
used for top-k weight normalization):

    eff_bias_L = rbias_L - where(in_ram_L, 0.0, cold_penalty_L)

where:
  - Uniform mode (ablation): cold_penalty_L[e] = delta
  - Sensitivity-allocated mode: cold_penalty_L[e] = delta_L^* (solved via
    convex/greedy marginal-KL knapsack across all 40 layers)
  - Redundancy-modulated mode: cold_penalty_L[e] = delta_L^* * (1 - alpha + alpha * red(e, R_L))
    where red(e, R_L) = max_{r in R_L} <u_e, u_r> is computed live from the
    compact 32-dim expert embeddings so cold experts with a near-twin in RAM
    are suppressed more aggressively than unique specialists.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LayerSensitivityCurve:
    layer: int
    deltas: List[float]
    miss_rates: List[float]
    kl_divs: List[float]
    top1_agrees: List[float]


def solve_sensitivity_allocation(
    curves: Sequence[LayerSensitivityCurve],
    target_avg_miss_rate: float,
) -> Dict[str, object]:
    """Greedy marginal-KL knapsack solver for per-layer delta_L^*.

    Starts at delta=0 for every layer and greedily advances the layer with the
    lowest marginal KL per unit of saved miss rate (delta_KL / delta_miss_saved)
    until the average miss rate across all layers <= target_avg_miss_rate.
    """
    n_layers = len(curves)
    idx = [0] * n_layers

    def cur_avg_miss() -> float:
        return sum(curves[l].miss_rates[idx[l]] for l in range(n_layers)) / n_layers

    def cur_sum_kl() -> float:
        return sum(curves[l].kl_divs[idx[l]] for l in range(n_layers))

    while cur_avg_miss() > target_avg_miss_rate:
        best_choice: Optional[Tuple[float, int, int]] = None
        for l in range(n_layers):
            c = curves[l]
            i = idx[l]
            if i + 1 >= len(c.deltas):
                continue
            # Look ahead to all higher delta points to skip local non-convexities
            best_ratio_l = float("inf")
            best_j_l = -1
            for j in range(i + 1, len(c.deltas)):
                saved = c.miss_rates[i] - c.miss_rates[j]
                if saved <= 1e-7:
                    continue
                dkl = max(c.kl_divs[j] - c.kl_divs[i], 0.0)
                ratio = dkl / saved
                if ratio < best_ratio_l:
                    best_ratio_l = ratio
                    best_j_l = j
            if best_j_l > i:
                if best_choice is None or best_ratio_l < best_choice[0]:
                    best_choice = (best_ratio_l, l, best_j_l)
        if best_choice is None:
            break
        _, chosen_l, chosen_j = best_choice
        idx[chosen_l] = chosen_j

    deltas_out = [float(curves[l].deltas[idx[l]]) for l in range(n_layers)]
    miss_out = [float(curves[l].miss_rates[idx[l]]) for l in range(n_layers)]
    kl_out = [float(curves[l].kl_divs[idx[l]]) for l in range(n_layers)]
    return {
        "target_avg_miss_rate": float(target_avg_miss_rate),
        "achieved_avg_miss_rate": float(np.mean(miss_out)),
        "estimated_sum_kl": float(np.sum(kl_out)),
        "deltas": deltas_out,
        "per_layer_miss_rate": miss_out,
        "per_layer_kl": kl_out,
    }


def compute_dynamic_redundancy(
    expert_embs_layer: np.ndarray,
    in_ram_mask: np.ndarray,
) -> np.ndarray:
    """For each expert e in [0..E-1], compute max_{r in R_L} <u_e, u_r> in [0, 1]."""
    u = expert_embs_layer.astype(np.float32)  # [E, 32]
    ram_idx = np.where(in_ram_mask)[0]
    if ram_idx.size == 0:
        return np.zeros(u.shape[0], dtype=np.float32)
    sims = u @ u[ram_idx].T  # [E, |R_L|]
    max_sim = np.max(sims, axis=-1)
    return np.clip(max_sim, 0.0, 1.0)


def offline_miss_curve_summary(data_dir: Path, deltas: Sequence[float]) -> Dict[str, object]:
    """Quickly compute exact offline cold-miss reduction curve on val_prefill across deltas."""
    meta = json.loads((data_dir / "meta.json").read_text())
    n_layers = int(meta["n_layers"])
    topk = int(meta["topk"])
    gate_b = np.load(data_dir / "gate_biases_fp32.npy")
    hot_mask = np.load(data_dir / "hot_mask_048.npy")

    summary: Dict[str, Dict[str, float]] = {}
    per_layer_miss: Dict[str, List[float]] = {f"{d:.3f}": [] for d in deltas}

    for lid in range(n_layers):
        sc = np.load(data_dir / "val_prefill" / f"scores_L{lid:02d}.npy").astype(np.float32)
        eff0 = sc + gate_b[lid][None, :]
        hot = hot_mask[lid].astype(bool)
        n = eff0.shape[0]
        for d in deltas:
            eff = eff0 - np.where(hot[None, :], 0.0, d) if d > 0 else eff0
            top = np.argpartition(-eff, topk, axis=-1)[:, :topk]
            cold = int(np.sum(~hot[top]))
            per_layer_miss[f"{d:.3f}"].append(cold / (n * topk))

    for d in deltas:
        k = f"{d:.3f}"
        vals = per_layer_miss[k]
        summary[k] = {
            "mean_miss_rate": float(np.mean(vals)),
            "hit_rate": float(1.0 - np.mean(vals)),
            "p10_layer_miss": float(np.percentile(vals, 10)),
            "p90_layer_miss": float(np.percentile(vals, 90)),
        }
    return {"summary": summary, "per_layer_miss": per_layer_miss}
