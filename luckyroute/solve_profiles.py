"""Solve optimal 40-layer sensitivity-allocated profiles from measured live block/boundary KL + val_prefill miss curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from ._safety import atomic_write_text, env_path, read_text_bounded, require_positive_int, safe_topk_indices
from .hot_router import LayerSensitivityCurve, solve_sensitivity_allocation

_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = env_path(
    "LUCKYROUTE_DATA_DIR",
    Path("artifacts/traces/moe_predictor/data"),
)
ARTIFACTS_DIR = env_path("LUCKYROUTE_ARTIFACTS_DIR", _REPO_ROOT / "artifacts")
HEAD2_WEIGHTS = ARTIFACTS_DIR / "hotroute_head2.safetensors"

# Exact measured live full-vocab KL(p_teacher || p_student) at probe delta=0.35 on DeepSeek-V4.1-Flash-1214
# (true 184-expert 0.48 residency, 96-token unseen multi-domain probe)
MEASURED_BLOCK_KL_D035: Dict[str, float] = {
    "0-3": 0.12851,
    "4-7": 0.13218,
    "8-11": 0.12465,
    "12-15": 0.07146,
    "16-19": 0.07748,
    "20-23": 0.03853,
    "24-27": 0.01897,
    "28-31": 0.01074,
    "32-35": 0.00768,
    "36-39": 0.00371,
}
MEASURED_EXACT_KL_D035: Dict[int, float] = {
    0: 0.03620,
    1: 0.07606,
    38: 0.00097,
    39: 0.00032,
}


DEFAULT_KL_GAMMA = 2.361

def build_optimal_profiles(
    data_dir: Path = DATA_DIR,
    out_path: Path = ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json",
    kl_gamma: float = DEFAULT_KL_GAMMA,
) -> Dict:
    data_dir = Path(data_dir)
    out_path = Path(out_path)
    meta = json.loads(read_text_bounded(data_dir / "meta.json"))
    n_layers = require_positive_int(meta["n_layers"], "n_layers")
    topk = require_positive_int(meta["topk"], "topk")
    gate_b = np.load(data_dir / "gate_biases_fp32.npy")  # [40, 384]
    hot_mask = np.load(data_dir / "hot_mask_048.npy")  # [40, 384]

    delta_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.28, 0.38, 0.50, 0.68, 0.90, 1.20]
    probe_delta = 0.35

    miss_grid: List[List[float]] = []
    miss_saved_probe: List[float] = []

    for lid in range(n_layers):
        sc = np.load(data_dir / "val_prefill" / f"scores_L{lid:02d}.npy").astype(np.float32)  # [2048, 384]
        eff0 = sc + gate_b[lid][None, :]
        ram = hot_mask[lid].astype(bool)

        row = []
        for d in delta_grid:
            eff = eff0 - np.where(ram[None, :], 0.0, d) if d > 0 else eff0
            top = safe_topk_indices(eff, topk, axis=-1)
            row.append(float(np.mean(~ram[top])))
        miss_grid.append(row)

        eff_p = eff0 - np.where(ram[None, :], 0.0, probe_delta)
        m0 = row[0]
        mp = float(np.mean(~ram[safe_topk_indices(eff_p, topk, axis=-1)]))
        miss_saved_probe.append(max(m0 - mp, 1e-4))

    # Map measured block & exact boundary KL accurately onto all layers
    # (Use block_kl / 4 for non-boundary layers to avoid sub-additive subtraction bias!)
    layer_kl_d035 = [0.0] * n_layers
    for key, blk_kl in MEASURED_BLOCK_KL_D035.items():
        lo, hi = map(int, key.split("-"))
        ls = list(range(lo, hi + 1))
        per_l_avg = blk_kl / len(ls)
        for l in ls:  # noqa: E741
            if l >= n_layers:
                continue
            if l in MEASURED_EXACT_KL_D035:
                layer_kl_d035[l] = MEASURED_EXACT_KL_D035[l]
            else:
                layer_kl_d035[l] = per_l_avg

    curves: List[LayerSensitivityCurve] = []
    for lid in range(n_layers):
        m0 = miss_grid[lid][0]
        ref_sv = miss_saved_probe[lid]
        ref_kl = layer_kl_d035[lid]
        # Quadratic KL growth with saved misses (captures steep tail cost of extreme deltas)
        kls = [
            float(ref_kl * ((max(m0 - m_d, 0.0) / ref_sv) ** float(kl_gamma))) if m0 > m_d else 0.0
            for m_d in miss_grid[lid]
        ]
        curves.append(
            LayerSensitivityCurve(
                layer=lid,
                deltas=delta_grid,
                miss_rates=miss_grid[lid],
                kl_divs=kls,
                top1_agrees=[1.0] * len(delta_grid),
            )
        )

    base_miss = float(np.mean([r[0] for r in miss_grid]))
    alloc_cons = solve_sensitivity_allocation(curves, base_miss * 0.50)  # -50% misses
    alloc_bal = solve_sensitivity_allocation(curves, base_miss * 0.30)   # -70% misses
    alloc_fast = solve_sensitivity_allocation(curves, base_miss * 0.18)  # -82% misses
    alloc_aggr = solve_sensitivity_allocation(curves, base_miss * 0.10)  # -90% misses

    print(f"[Solve] Val base cold miss = {base_miss*100:.2f}%")
    for label, alloc in [
        ("conservative (-50%)", alloc_cons),
        ("balanced     (-70%)", alloc_bal),
        ("fast         (-82%)", alloc_fast),
        ("aggressive   (-90%)", alloc_aggr),
    ]:
        ds = alloc["deltas"]
        print(
            f"  {label}: achieved_miss={alloc['achieved_avg_miss_rate']*100:5.2f}% | "
            f"est_sum_KL={alloc['estimated_sum_kl']:.4f} | "
            f"L00-03={ds[:4]} | L12-15={ds[12:16]} | L24-27={ds[24:28]} | L36-39={ds[36:]}"
        )

    # Smooth depth-tapered profiles (never drop extreme margin > 0.65 specialists!)
    # Guard n_layers == 1 denominator cleanly.
    denom = max(n_layers - 1, 1)
    taper_cons = [round(0.06 + 0.28 * ((l / denom) ** 1.3), 3) for l in range(n_layers)]  # noqa: E741
    taper_bal = [round(0.10 + 0.48 * ((l / denom) ** 1.25), 3) for l in range(n_layers)]  # noqa: E741
    taper_fast = [round(0.18 + 0.72 * ((l / denom) ** 1.15), 3) for l in range(n_layers)]  # noqa: E741
    taper_turbo = [round(0.24 + 0.86 * ((l / denom) ** 1.10), 3) for l in range(n_layers)]  # noqa: E741

    doc = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "n_layers": n_layers,
        "head2_weights": str(HEAD2_WEIGHTS),
        "layer_sensitivity": [
            {
                "layer": lid,
                "measured_kl_d035": round(layer_kl_d035[lid], 6),
                "val_miss_saved_d035": round(miss_saved_probe[lid], 5),
                "kl_per_miss_saved": round(layer_kl_d035[lid] / miss_saved_probe[lid], 5),
            }
            for lid in range(n_layers)
        ],
        "profiles": {
            "exact": {"mode": "off", "deltas": [0.0] * n_layers, "redundancy_alpha": 0.0, "use_head2": False, "batch_union": False},
            "prefetch_only": {"mode": "prefetch", "deltas": [0.0] * n_layers, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "uniform_d020": {"mode": "uniform", "deltas": [0.20] * n_layers, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "uniform_d040": {"mode": "uniform", "deltas": [0.40] * n_layers, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "uniform_d070": {"mode": "uniform", "deltas": [0.70] * n_layers, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "taper_cons": {"mode": "calibrated", "deltas": taper_cons, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "taper_cons_red": {"mode": "calibrated", "deltas": taper_cons, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": False},
            "taper_bal": {"mode": "calibrated", "deltas": taper_bal, "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "taper_bal_red": {"mode": "calibrated", "deltas": taper_bal, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": False},
            "taper_bal_bu": {"mode": "calibrated", "deltas": taper_bal, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15},
            "taper_bal_bu_rp": {"mode": "calibrated", "deltas": taper_bal, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15, "rank_scales": [0.65, 1.0, 1.0, 1.0, 1.0, 1.0]},
            "taper_fast_red": {"mode": "calibrated", "deltas": taper_fast, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": False},
            "taper_fast_bu": {"mode": "calibrated", "deltas": taper_fast, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15},
            "taper_fast_rp": {"mode": "calibrated", "deltas": taper_fast, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": False, "spec_anchor_scale": 1.0, "spec_pos_slope": 0.0, "rank_scales": [0.65, 1.0, 1.0, 1.0, 1.0, 1.0]},
            "taper_fast_bu_rp": {"mode": "calibrated", "deltas": taper_fast, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15, "rank_scales": [0.65, 1.0, 1.0, 1.0, 1.0, 1.0]},
            "taper_turbo_bu_rp": {"mode": "calibrated", "deltas": taper_turbo, "redundancy_alpha": 0.45, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.80, "spec_pos_slope": 0.18, "rank_scales": [0.55, 0.90, 1.0, 1.0, 1.0, 1.0]},
            "conservative": {"mode": "calibrated", "deltas": alloc_cons["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "balanced": {"mode": "calibrated", "deltas": alloc_bal["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "balanced_red": {"mode": "calibrated", "deltas": alloc_bal["deltas"], "redundancy_alpha": 0.45, "use_head2": True, "batch_union": False},
            "balanced_bu": {"mode": "calibrated", "deltas": alloc_bal["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15},
            "fast": {"mode": "calibrated", "deltas": alloc_fast["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "fast_bu": {"mode": "calibrated", "deltas": alloc_fast["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15},
            "aggressive": {"mode": "calibrated", "deltas": alloc_aggr["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": False},
            "aggressive_bu": {"mode": "calibrated", "deltas": alloc_aggr["deltas"], "redundancy_alpha": 0.0, "use_head2": True, "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.15},
        },
    }
    atomic_write_text(out_path, json.dumps(doc, indent=2))
    print(f"[Solve] Wrote optimal profiles to {out_path}")
    return doc


if __name__ == "__main__":
    build_optimal_profiles()
