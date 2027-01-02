#!/usr/bin/env python3
"""Live GPU WikiText-2 PPL, full-vocab KL, and 10-point convexity sweep.

Pure-CPU math helpers are at module top level (zero MLX import). MLX and
repo routing helpers are imported lazily inside `--mode live-gpu`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL_DIR = os.environ.get("LUCKYROUTE_MODEL_DIR", str(Path.home() / ".omlx" / "models" / "DeepSeek-V4.1-Flash-1214"))
DEFAULT_PROFILES_JSON = REPO_ROOT / "artifacts" / "deepseek_v41_profiles_v2.json"
DEFAULT_JOINT_ALLOC_JSON = REPO_ROOT / "artifacts" / "deepseek_v41_joint_alloc.json"
DEFAULT_HEAD2_WEIGHTS = REPO_ROOT / "artifacts" / "hotroute_head2.safetensors"

SWEEP_DELTAS: List[float] = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.85]
EVAL_MODES: List[str] = [
    "exact",
    "uniform_d040",
    "cecar_matched",
    "calibrated_luckyroute",
    "zero_shot_online",
    "elastic_k",
]


# ---------------------------------------------------------------------------
# Pure-CPU Math & Formatting Helpers (zero MLX import)
# ---------------------------------------------------------------------------


def _extract_miss_frac(res: Dict[str, Any]) -> float:
    """Return cold miss rate as a fraction in [0, 1] from eval_chunks_nll output."""
    if "cold_miss_rate" in res and res["cold_miss_rate"] is not None:
        return float(res["cold_miss_rate"])
    return float(res.get("cold_miss_rate_pct", 0.0)) / 100.0


def route_elastic_bu_mlx(
    mx: Any,
    scores: Any,
    bias: Any,
    in_ram_mx: Optional[Any],
    *,
    lid: int,
    n_layers: int,
    topk: int,
    route_scale: float,
    pen: Optional[Any] = None,
    shallow_protected_layers: int = 8,
    k_min_deep: int = 3,
    lam_ssd: float = 1.0,
    lam_ram: float = 0.0,
    max_drop_weight: float = 0.35,
) -> Tuple[Any, Any]:
    """Run live Metal Elastic-K 3-action Fetch/Sub/Drop routing via route_elastic_bu."""
    from luckyroute.elastic_topk import compute_layer_k_min
    from luckyroute.metal_kernels import route_elastic_batch_union_metal

    ne = int(scores.shape[-1])
    scores_2d = scores.reshape(-1, ne)
    nb = int(scores_2d.shape[0])
    bias_2d = bias.reshape(-1, ne) if bias.ndim > 1 else mx.broadcast_to(bias.reshape(1, ne), (nb, ne))

    if in_ram_mx is not None:
        slot_table_mx = mx.where(in_ram_mx, 0, -1).astype(mx.int32)
    else:
        slot_table_mx = mx.zeros((ne,), dtype=mx.int32)

    if pen is None:
        pen_mx = mx.zeros((ne,), dtype=mx.float32)
    else:
        pen_mx = pen if hasattr(pen, "dtype") else mx.array(pen, dtype=mx.float32)

    rs = mx.array([0.60] + [1.0] * max(0, topk - 1), dtype=mx.float32)
    rsc = mx.array([float(route_scale)], dtype=mx.float32)

    k_min_val = compute_layer_k_min(
        lid,
        n_layers,
        topk,
        shallow_protected_layers,
        k_min_deep,
    )
    sens_l = math.exp(-math.log(238.0) * (float(lid) / max(1.0, float(n_layers - 1))))
    ep = mx.array(
        [
            float(lam_ssd),
            float(lam_ram),
            1.0,
            float(max_drop_weight),
            float(sens_l),
            1.65,
            1.0,
        ],
        dtype=mx.float32,
    )

    idx_chunks = []
    w_chunks = []
    for start in range(0, nb, 16):
        end = min(nb, start + 16)
        chunk_nb = end - start
        ps = mx.ones((chunk_nb,), dtype=mx.float32)
        kmin_arr = mx.full((chunk_nb,), k_min_val, dtype=mx.int32)
        # route_elastic_batch_union_metal returns (idx_e, w_e, _) with w_e already scaled by rsc.
        idx_e, w_e, _ = route_elastic_batch_union_metal(
            scores_2d[start:end].reshape(-1),
            bias_2d[start:end].reshape(-1),
            pen_mx,
            slot_table_mx,
            ps,
            rs,
            rsc,
            kmin_arr,
            ep,
            nb=chunk_nb,
            ne=ne,
            topk=topk,
            batch_union=False,
        )
        idx_chunks.append(idx_e.reshape(chunk_nb, topk))
        w_chunks.append(w_e.reshape(chunk_nb, topk))

    prefix = scores.shape[:-1]
    idx_all = mx.concatenate(idx_chunks, axis=0) if len(idx_chunks) > 1 else idx_chunks[0]
    w_all = mx.concatenate(w_chunks, axis=0) if len(w_chunks) > 1 else w_chunks[0]
    return idx_all.reshape(*prefix, topk), w_all.reshape(*prefix, topk).astype(mx.float32)


def compute_ols_power_law(
    s: Sequence[float],
    kl: Sequence[float],
) -> Dict[str, float]:
    """Fit KL(s) ≈ a * s^gamma via OLS in log-log space.

    Returns dict with gamma_hat, a_hat, log_a_hat, r2_kl, r2_log.
    """
    pairs = [
        (float(x), float(y))
        for x, y in zip(s, kl)
        if math.isfinite(float(x))
        and math.isfinite(float(y))
        and float(x) > 0.0
        and float(y) > 0.0
    ]
    n = len(pairs)
    if n < 2:
        return {
            "gamma_hat": float("nan"),
            "a_hat": float("nan"),
            "log_a_hat": float("nan"),
            "r2_kl": float("nan"),
            "r2_log": float("nan"),
        }

    xs = [math.log(p[0]) for p in pairs]
    ys = [math.log(p[1]) for p in pairs]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))

    if s_xx <= 0.0:
        gamma_hat = 0.0
        log_a_hat = mean_y
    else:
        gamma_hat = s_xy / s_xx
        log_a_hat = mean_y - gamma_hat * mean_x

    a_hat = math.exp(log_a_hat)

    # R^2 in log-log space
    ss_tot_log = sum((y - mean_y) ** 2 for y in ys)
    preds_log = [log_a_hat + gamma_hat * x for x in xs]
    ss_res_log = sum((y - p) ** 2 for y, p in zip(ys, preds_log))
    r2_log = 1.0 - (ss_res_log / ss_tot_log) if ss_tot_log > 0.0 else 1.0

    # R^2 in linear KL space
    kl_vals = [p[1] for p in pairs]
    mean_kl = sum(kl_vals) / n
    preds_kl = [a_hat * (p[0] ** gamma_hat) for p in pairs]
    ss_tot_kl = sum((y - mean_kl) ** 2 for y in kl_vals)
    ss_res_kl = sum((y - p) ** 2 for y, p in zip(kl_vals, preds_kl))
    r2_kl = 1.0 - (ss_res_kl / ss_tot_kl) if ss_tot_kl > 0.0 else 1.0

    return {
        "gamma_hat": float(gamma_hat),
        "a_hat": float(a_hat),
        "log_a_hat": float(log_a_hat),
        "r2_kl": float(r2_kl),
        "r2_log": float(r2_log),
    }


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return float("nan")
    s_vals = sorted(vals)
    if len(s_vals) == 1:
        return float(s_vals[0])
    pos = q * (len(s_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s_vals[lo])
    frac = pos - lo
    return float(s_vals[lo] * (1.0 - frac) + s_vals[hi] * frac)


def fit_power_law_bootstrap(
    s_vals: Sequence[float],
    kl_vals: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit power law KL(s) ≈ a * s^gamma with non-parametric bootstrap CIs."""
    valid_pairs: List[Tuple[float, float]] = [
        (float(s), float(k))
        for s, k in zip(s_vals, kl_vals)
        if math.isfinite(float(s))
        and math.isfinite(float(k))
        and float(s) > 0.0
        and float(k) > 0.0
    ]
    n_points = len(valid_pairs)
    df = max(0, n_points - 2)

    if n_points < 2:
        return {
            "n_points": n_points,
            "df": df,
            "gamma_hat": float("nan"),
            "a_hat": float("nan"),
            "log_a_hat": float("nan"),
            "r2_kl": float("nan"),
            "r2_log": float("nan"),
            "gamma_ci_95": [float("nan"), float("nan")],
            "a_ci_95": [float("nan"), float("nan")],
            "n_boot_valid": 0,
        }

    base_fit = compute_ols_power_law(
        [p[0] for p in valid_pairs],
        [p[1] for p in valid_pairs],
    )

    import random

    rng = random.Random(seed)
    boot_gammas: List[float] = []
    boot_as: List[float] = []
    for _ in range(max(0, int(n_boot))):
        sample = [valid_pairs[rng.randrange(n_points)] for _ in range(n_points)]
        xs = [p[0] for p in sample]
        if len(set(xs)) < 2:
            continue
        fit = compute_ols_power_law(xs, [p[1] for p in sample])
        g = fit["gamma_hat"]
        a = fit["a_hat"]
        if math.isfinite(g) and math.isfinite(a) and a > 0.0:
            boot_gammas.append(g)
            boot_as.append(a)

    gamma_ci_95 = (
        [_percentile(boot_gammas, 0.025), _percentile(boot_gammas, 0.975)]
        if len(boot_gammas) >= 2
        else [float("nan"), float("nan")]
    )
    a_ci_95 = (
        [_percentile(boot_as, 0.025), _percentile(boot_as, 0.975)]
        if len(boot_as) >= 2
        else [float("nan"), float("nan")]
    )

    return {
        "n_points": n_points,
        "df": df,
        "gamma_hat": base_fit["gamma_hat"],
        "a_hat": base_fit["a_hat"],
        "log_a_hat": base_fit["log_a_hat"],
        "r2_kl": base_fit["r2_kl"],
        "r2_log": base_fit["r2_log"],
        "gamma_ci_95": gamma_ci_95,
        "a_ci_95": a_ci_95,
        "n_boot_valid": len(boot_gammas),
    }


def format_summary_markdown(report: Dict[str, Any]) -> str:
    """Render a concise Markdown summary of convexity fit and mode results."""
    lines: List[str] = []
    labels = {
        "uniform_d040": "Uniform penalty 0.40",
        "cecar_matched": "Resident margin 0.42",
        "calibrated_luckyroute": "Calibrated LuckyRoute",
        "zero_shot_online": "Online calibration",
        "elastic_k": "Variable expert count",
    }
    title = report.get("benchmark", "WikiText-2 gate penalty sweep")
    model = Path(report.get("model_dir", "")).name
    if model.startswith("DeepSeek-V4.1"):
        lines.extend([
            "# DeepSeek-V4.1 on WikiText-2",
            "",
            "GPU teacher forcing with simulated residency. Cold miss rates are fractions of "
            "routed assignments under fixed masks. These runs measure no serving throughput.",
            "",
            "The resident-margin control demotes absent experts within 0.42 of the "
            "resident cutoff. It has no learned reuse-distance predictor.",
        ])
    else:
        lines.append(f"# {title}")
        if model:
            lines.append(f"\nModel `{model}`")
    conv = report.get("convexity_fit") or {}
    if conv:
        g = conv.get("gamma_hat", float("nan"))
        a = conv.get("a_hat", float("nan"))
        df = conv.get("df", 0)
        n_pts = conv.get("n_points", 0)
        r2_log = conv.get("r2_log", float("nan"))
        ci = conv.get("gamma_ci_95", [float("nan"), float("nan")])
        lines.append("")
        lines.append("## Log–log regression")
        lines.append(
            f"Fit across {n_pts} penalty values (df={df}), gamma_hat={g:.4f} "
            f"[95% resampled range {ci[0]:.4f}, {ci[1]:.4f}], a_hat={a:.6f}, R2_log={r2_log:.4f}"
        )

    sweep = report.get("sweep") or []
    if sweep:
        lines.append("")
        lines.append("## Uniform Penalty Sweep")
        lines.append("| delta | s (sub_frac) | cold_miss | kl_mean | ppl | delta_ppl_% |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for row in sweep:
            lines.append(
                f"| {row.get('delta', 0):.2f} "
                f"| {row.get('s', 0):.5f} "
                f"| {_extract_miss_frac(row):.5f} "
                f"| {row.get('kl_mean', 0):.5f} "
                f"| {row.get('ppl', 0):.4f} "
                f"| {row.get('delta_ppl_pct', 0):+.2f}% |"
            )

    modes = report.get("modes") or {}
    if modes:
        lines.append("")
        lines.append("## Evaluation Modes")
        lines.append("| mode | ppl | delta_ppl_% | kl_mean | cold_miss |")
        lines.append("|---|---:|---:|---:|---:|")
        for mode_name in EVAL_MODES:
            if mode_name not in modes:
                continue
            m = modes[mode_name]
            lines.append(
                f"| {labels.get(mode_name, mode_name)} "
                f"| {m.get('ppl', 0):.4f} "
                f"| {m.get('delta_ppl_pct', 0):+.2f}% "
                f"| {m.get('kl_mean', 0):.5f} "
                f"| {_extract_miss_frac(m):.5f} |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Checkpoint & System Helpers
# ---------------------------------------------------------------------------


def _read_vm_swapusage() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        return out.strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def _write_checkpoint(out_json: Optional[Path], report: Dict[str, Any]) -> None:
    if out_json is None:
        return
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Single-Load Live GPU Runner
# ---------------------------------------------------------------------------


def run_live_gpu(
    model_dir: str = DEFAULT_MODEL_DIR,
    profiles_json: Path = DEFAULT_PROFILES_JSON,
    head2_weights: Path = DEFAULT_HEAD2_WEIGHTS,
    n_chunks: int = 8,
    chunk_len: int = 256,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Load DeepSeek-V4.1 once and evaluate exact, 10-point sweep, and modes."""
    import mlx.core as mx
    import numpy as np
    from omlx.patches.deepseek_v41 import decode_moe
    from omlx.patches.deepseek_v41.loading import load as load_v41

    from benchmarks.ppl_bench import (
        HOT_FILE,
        eval_chunks_nll,
        load_wikitext2_text,
        warm_hot_slots,
    )
    from benchmarks.prior_art_ablation import (
        compute_dynamic_redundancy,
        load_expert_embeddings_numpy,
        route_margin_bounded_cecar,
        route_static_luckyroute,
        route_uniform_penalty,
    )
    from luckyroute import elastic_topk
    from luckyroute.omlx_plugin import HotRouteConfig, HotRouteRuntime

    mx.set_cache_limit(128 * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"):
        max_ws = int(mx.metal.device_info().get("max_recommended_working_set_size", 150 * 1024**3))
        mx.set_wired_limit(min(170 * 1024**3, max_ws))

    model, processor = load_v41(
        model_dir,
        engram_ssd_offload=True,
        preserve_mtp=False,
        moe_expert_offload_resident_fraction=0.48,
        ced_prefill=False,
        a8_prefill=False,
    )
    tok = processor.tokenizer
    tokenizer = tok
    lm = model.language_model
    warm_hot_slots(lm, HOT_FILE)

    text = load_wikitext2_text(min_chars=n_chunks * chunk_len * 8)
    toks = tokenizer.encode(text)
    chunks = [toks[i * chunk_len : (i + 1) * chunk_len + 1] for i in range(n_chunks)]

    prof_doc = json.loads(profiles_json.read_text()) if profiles_json.exists() else {}
    profiles_map = prof_doc.get("profiles", {})
    taper_bal = profiles_map.get("taper_bal", {}).get("deltas", None)
    joint_alloc = profiles_map.get("lucky_pareto_v4", {}).get("slot_caps", None)
    if joint_alloc is None and DEFAULT_JOINT_ALLOC_JSON.exists():
        joint_doc = json.loads(DEFAULT_JOINT_ALLOC_JSON.read_text())
        joint_alloc = joint_doc.get("slot_caps", joint_doc.get("profiles", {}).get("lucky_pareto_v4", {}).get("slot_caps", None))
    expert_embs = load_expert_embeddings_numpy(head2_weights) if head2_weights.exists() else None

    n_layers = len(lm.layers)
    n_experts = int(getattr(lm._config, "n_routed_experts", 0) or getattr(lm._config, "num_local_experts", 0) or 256)
    topk = int(getattr(lm._config, "n_activated_experts", None) or getattr(lm._config, "num_experts_per_tok", 6))
    route_scale = float(getattr(lm._config, "route_scale", getattr(lm._config, "routed_scaling_factor", 2.5)))

    if taper_bal is None or len(taper_bal) < n_layers:
        taper_bal = [0.40] * n_layers

    # Disjoint validation pass for active_masks and zero_shot_online controller
    val_ids = toks[n_chunks * chunk_len : n_chunks * chunk_len + 2048]
    if not val_ids:
        val_ids = toks[: min(len(toks), 2048)]
    val_chunks = [val_ids[i * 512 : (i + 1) * 512] for i in range(max(1, len(val_ids) // 512))]
    val_counts = [np.zeros(n_experts, dtype=np.int64) for _ in range(n_layers)]

    online_rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", zero_shot_online=True),
        n_layers=n_layers,
    )
    online_rt.topk = topk

    gate_state: Dict[str, Any] = {
        "policy": "exact",
        "delta": 0.0,
        "count_cold": False,
        "cold_list": [],
        "total_routes": 0,
        "record_val": False,
        "update_online_val": False,
        "active_masks": None,
        "rt": None,
    }

    gate_cls = type(lm.layers[0].ffn.gate)
    for lid, blk in enumerate(lm.layers):
        object.__setattr__(blk.ffn.gate, "_hr_lid", lid)
    orig_gate_call = gate_cls.__call__

    def _hr_gate_call(g_obj, x, image_mask=None, sequence_start=False):
        gc_cfg = g_obj._config
        lid = getattr(g_obj, "_hr_lid", 0)
        raw = (x.astype(mx.float32) @ g_obj.weight.astype(mx.float32).T) / gc_cfg.gate_temp
        scores = (
            mx.softmax(raw, -1)
            if gc_cfg.score_func == "softmax"
            else (mx.sigmoid(raw) if gc_cfg.score_func == "sigmoid" else mx.sqrt(mx.logaddexp(raw, 0)))
        )
        bias = g_obj.bias
        if image_mask is not None and "bias_vl" in g_obj:
            bias = mx.where(image_mask[..., None], g_obj.bias_vl, bias)
        if "_sink_penalty" in g_obj:
            penalty = g_obj._sink_penalty
            if sequence_start:
                penalty = mx.where(mx.arange(x.shape[-2])[:, None] > 0, penalty, 0.0)
            bias = bias + penalty

        k = gc_cfg.n_activated_experts
        r_scale = float(getattr(gc_cfg, "route_scale", route_scale))
        norm_topk = bool(getattr(gc_cfg, "norm_topk_prob", True))

        if gate_state["record_val"]:
            idx = mx.argsort(-(scores + bias), axis=-1)[..., :k]
            weights = mx.take_along_axis(scores, idx, -1)
            if norm_topk and k > 1:
                weights = weights / (mx.sum(weights, -1, keepdims=True) + 1e-20)
            mx.eval(idx)
            flat = np.array(idx, dtype=np.int64).reshape(-1)
            np.add.at(val_counts[lid], flat, 1)
            return idx, weights * r_scale

        policy = gate_state["policy"]
        active_masks = gate_state.get("active_masks")
        in_ram_mx = active_masks[lid] if active_masks is not None and lid < len(active_masks) else None

        if policy == "exact":
            idx = mx.argsort(-(scores + bias), axis=-1)[..., :k]
            weights = mx.take_along_axis(scores, idx, -1)
            if norm_topk and k > 1:
                weights = weights / (mx.sum(weights, -1, keepdims=True) + 1e-20)
            if gate_state.get("update_online_val") and online_rt is not None:
                scores_2d = np.array(scores, dtype=np.float32).reshape(-1, scores.shape[-1])
                n_routes = int(scores_2d.shape[0] * k)
                in_ram_val = (
                    np.array(in_ram_mx, dtype=bool)
                    if in_ram_mx is not None
                    else np.ones(n_experts, dtype=bool)
                )
                cold_mask = ~in_ram_val[np.array(idx, dtype=np.int64).reshape(-1)]
                n_miss = int(np.sum(cold_mask))
                probs = np.clip(scores_2d, 1e-12, 1.0)
                probs = probs / np.sum(probs, axis=-1, keepdims=True)
                entropy = float(-np.mean(np.sum(probs * np.log(probs), axis=-1)))
                bias_1d = bias.reshape(-1, bias.shape[-1])[-1] if bias.ndim > 1 else bias
                sorted_sc = np.sort(scores_2d + np.array(bias_1d, dtype=np.float32).reshape(-1)[None, :], axis=-1)
                margin = float(np.mean(sorted_sc[:, -1] - sorted_sc[:, -2])) if sorted_sc.shape[1] >= 2 else 0.0
                n_slices = 4
                total_routes = max(1, n_routes)
                slice_routes = min(16 * k, total_routes)
                slice_miss = int(round(n_miss * (slice_routes / total_routes)))
                for _ in range(n_slices):
                    online_rt.record_layer_miss(
                        lid,
                        n_miss=slice_miss,
                        n_routes=slice_routes,
                        router_entropy=entropy,
                        router_margin=margin,
                    )
            inds, out_weights = idx, weights * r_scale
        elif policy == "elastic_k":
            inds, out_weights = route_elastic_bu_mlx(
                mx,
                scores,
                bias,
                in_ram_mx,
                lid=lid,
                n_layers=n_layers,
                topk=k,
                route_scale=r_scale,
            )
        else:
            base_sel = scores + bias
            in_ram_b = (
                in_ram_mx
                if in_ram_mx is not None
                else mx.ones((scores.shape[-1],), dtype=mx.bool_)
            )
            if policy == "uniform_sweep":
                idx = mx.argsort(
                    -mx.where(in_ram_b, base_sel, base_sel - float(gate_state["delta"])), axis=-1
                )[..., :k]
            elif policy == "cecar_matched":
                tau = 0.42
                res_sel = mx.where(in_ram_b, base_sel, -1e9)
                kth_res = mx.sort(res_sel, axis=-1)[..., ::-1][..., k - 1 : k]
                demote = (~in_ram_b) & ((base_sel - kth_res) <= tau)
                idx = mx.argsort(-mx.where(demote, base_sel - 1e4, base_sel), axis=-1)[..., :k]
            elif policy == "calibrated_luckyroute":
                red = (
                    compute_dynamic_redundancy(expert_embs[lid], np.array(in_ram_b, dtype=bool))
                    if (expert_embs is not None and lid < len(expert_embs))
                    else np.ones((scores.shape[-1],), dtype=np.float32)
                )
                cp_mx = mx.where(
                    in_ram_b,
                    0.0,
                    mx.array(float(taper_bal[lid]) * (0.55 + 0.45 * red), dtype=mx.float32),
                )
                top0 = mx.argmax(base_sel - 0.60 * cp_mx, axis=-1, keepdims=True)
                sel_rest = mx.where(mx.arange(scores.shape[-1]) == top0, -1e9, base_sel - cp_mx)
                idx = mx.concatenate([top0, mx.argsort(-sel_rest, axis=-1)[..., : k - 1]], axis=-1)
            elif policy == "zero_shot_online":
                rt_obj = gate_state.get("rt") or online_rt
                pen = rt_obj.cold_penalty_vec(lid, in_ram_b, cache_ver=-1) if rt_obj is not None else None
                idx = mx.argsort(-(base_sel - pen if pen is not None else base_sel), axis=-1)[..., :k]
            else:
                raise ValueError(f"Unknown policy: {policy}")
            weights = mx.take_along_axis(scores, idx, -1)
            if norm_topk and k > 1:
                weights = weights / (mx.sum(weights, -1, keepdims=True) + 1e-20)
            inds, out_weights = idx, weights * r_scale

        if gate_state["count_cold"] and in_ram_mx is not None:
            cold = mx.sum(~in_ram_mx[inds.reshape(-1)])
            gate_state["cold_list"].append(cold)
            gate_state["total_routes"] += int(inds.size)
        return inds, out_weights

    gate_cls.__call__ = _hr_gate_call
    decode_moe.set_hotroute_runtime(None)

    report: Dict[str, Any] = {
        "benchmark": "Live GPU WikiText-2 PPL & 10-Point Convexity Sweep",
        "model_dir": model_dir,
        "n_layers": n_layers,
        "n_chunks": n_chunks,
        "chunk_len": chunk_len,
        "vm_swapusage": _read_vm_swapusage(),
        "sweep": [],
        "convexity_fit": {},
        "modes": {},
    }

    resumed_sweep_deltas: set[float] = set()
    resumed_modes: set[str] = set()
    if resume and out_json is not None and out_json.exists():
        try:
            existing = json.loads(out_json.read_text())
            if isinstance(existing, dict):
                if isinstance(existing.get("sweep"), list):
                    report["sweep"] = list(existing["sweep"])
                if isinstance(existing.get("convexity_fit"), dict):
                    report["convexity_fit"] = dict(existing["convexity_fit"])
                if isinstance(existing.get("modes"), dict):
                    report["modes"] = dict(existing["modes"])
                    resumed_modes = set(report["modes"].keys())
        except Exception:
            pass

    teacher_logps = None
    sweep_by_delta: Dict[float, Dict[str, Any]] = {}
    for row in report["sweep"]:
        if isinstance(row, dict) and "delta" in row:
            d_val = float(row["delta"])
            sweep_by_delta[d_val] = row
            resumed_sweep_deltas.add(d_val)

    try:
        # Validation pass for disjoint active_masks
        gate_state["record_val"] = True
        gate_state["update_online_val"] = False
        for vc in val_chunks:
            c_tmp = lm.make_cache()
            out_tmp = model(mx.array([vc], dtype=mx.int32), cache=c_tmp)
            mx.eval(out_tmp)
            del c_tmp, out_tmp
            mx.clear_cache()
        gate_state["record_val"] = False

        def _make_masks(caps: Sequence[int]) -> List[Any]:
            ms = []
            for lid in range(n_layers):
                order = np.argsort(-val_counts[lid], kind="stable")
                m = np.zeros(n_experts, dtype=bool)
                cap = min(n_experts, max(1, int(caps[lid])))
                m[order[:cap]] = True
                ms.append(mx.array(m))
            mx.eval(*ms)
            return ms

        uniform_masks = _make_masks([192] * n_layers)
        joint_masks = (
            _make_masks([int(c) for c in joint_alloc])
            if isinstance(joint_alloc, list) and len(joint_alloc) >= n_layers
            else uniform_masks
        )

        # Online controller warmup over val_chunks using exact routing + uniform_masks
        gate_state["policy"] = "exact"
        gate_state["active_masks"] = uniform_masks
        gate_state["update_online_val"] = True
        for vc in val_chunks:
            c_tmp = lm.make_cache()
            out_tmp = model(mx.array([vc], dtype=mx.int32), cache=c_tmp)
            mx.eval(out_tmp)
            del c_tmp, out_tmp
            mx.clear_cache()
        gate_state["update_online_val"] = False
        if online_rt is not None:
            assert getattr(online_rt, "_online_delta_version", 0) > 0, (
                "online_rt._online_delta_version must be > 0 after warmup"
            )

        # (a) Exact baseline first (always run once to obtain teacher_logps)
        gate_state["policy"] = "exact"
        gate_state["active_masks"] = uniform_masks
        exact_res, teacher_logps = eval_chunks_nll(
            model, lm, chunks, teacher_logps=None, gate_state=gate_state, rt=None
        )
        base_ppl = float(exact_res.get("ppl", 0.0))
        base_miss = _extract_miss_frac(exact_res)
        exact_entry = dict(exact_res)
        exact_entry["cold_miss_rate"] = base_miss
        exact_entry["cold_miss_rate_pct"] = base_miss * 100.0
        exact_entry["delta_ppl_pct"] = 0.0
        report["modes"]["exact"] = exact_entry
        _write_checkpoint(out_json, report)

        # (b) 10-point uniform penalty sweep
        gate_state["policy"] = "uniform_sweep"
        gate_state["active_masks"] = uniform_masks
        for delta in SWEEP_DELTAS:
            if float(delta) in resumed_sweep_deltas:
                continue
            gate_state["delta"] = float(delta)
            res, _ = eval_chunks_nll(
                model, lm, chunks, teacher_logps=teacher_logps, gate_state=gate_state, rt=None
            )
            miss = _extract_miss_frac(res)
            ppl = float(res.get("ppl", 0.0))
            kl_mean = float(res.get("kl_mean", 0.0))
            s_val = max(0.0, base_miss - miss)
            delta_ppl_pct = ((ppl - base_ppl) / base_ppl * 100.0) if base_ppl > 0 else 0.0
            row = {
                "delta": float(delta),
                "s": float(s_val),
                "cold_miss_rate": miss,
                "cold_miss_rate_pct": miss * 100.0,
                "kl_mean": kl_mean,
                "ppl": ppl,
                "delta_ppl_pct": float(delta_ppl_pct),
            }
            report["sweep"].append(row)
            sweep_by_delta[float(delta)] = row

        if not resumed_sweep_deltas or not report.get("convexity_fit"):
            s_list = [r["s"] for r in report["sweep"]]
            kl_list = [r["kl_mean"] for r in report["sweep"]]
            report["convexity_fit"] = fit_power_law_bootstrap(s_list, kl_list, n_boot=1000, seed=42)
            _write_checkpoint(out_json, report)

        # (c) Evaluation modes
        if 0.40 in sweep_by_delta and "uniform_d040" not in resumed_modes:
            d040 = sweep_by_delta[0.40]
            report["modes"]["uniform_d040"] = {
                "ppl": d040["ppl"],
                "delta_ppl_pct": d040["delta_ppl_pct"],
                "kl_mean": d040["kl_mean"],
                "cold_miss_rate": d040["cold_miss_rate"],
                "reused_from_sweep_delta": 0.40,
            }
            _write_checkpoint(out_json, report)

        for pol in ("cecar_matched", "calibrated_luckyroute", "zero_shot_online", "elastic_k"):
            if pol in resumed_modes:
                continue
            gate_state["policy"] = pol
            gate_state["active_masks"] = joint_masks if pol == "calibrated_luckyroute" else uniform_masks
            gate_state["rt"] = online_rt if pol == "zero_shot_online" else None
            res, _ = eval_chunks_nll(
                model, lm, chunks, teacher_logps=teacher_logps, gate_state=gate_state, rt=gate_state["rt"]
            )
            ppl = float(res.get("ppl", 0.0))
            entry = dict(res)
            entry["delta_ppl_pct"] = ((ppl - base_ppl) / base_ppl * 100.0) if base_ppl > 0 else 0.0
            report["modes"][pol] = entry
            _write_checkpoint(out_json, report)
    finally:
        gate_cls.__call__ = orig_gate_call

    report["vm_swapusage_end"] = _read_vm_swapusage()
    _write_checkpoint(out_json, report)

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_summary_markdown(report))

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_dry_run(out_json: Optional[Path] = None, out_md: Optional[Path] = None) -> Dict[str, Any]:
    gamma_true = 2.3
    a_true = 0.05
    base_miss = 0.30
    base_ppl = 10.0

    sweep: List[Dict[str, Any]] = []
    for delta in SWEEP_DELTAS:
        s_val = min(base_miss, 0.02 + 0.22 * delta)
        kl_mean = a_true * (s_val ** gamma_true)
        ppl = base_ppl * math.exp(kl_mean)
        delta_ppl_pct = (ppl - base_ppl) / base_ppl * 100.0
        sweep.append(
            {
                "delta": delta,
                "s": s_val,
                "cold_miss_rate": max(0.0, base_miss - s_val),
                "kl_mean": kl_mean,
                "ppl": ppl,
                "delta_ppl_pct": delta_ppl_pct,
            }
        )

    fit = fit_power_law_bootstrap(
        [r["s"] for r in sweep],
        [r["kl_mean"] for r in sweep],
        n_boot=200,
        seed=42,
    )
    modes = {
        "exact": {"ppl": base_ppl, "delta_ppl_pct": 0.0, "kl_mean": 0.0, "cold_miss_rate": base_miss},
        "uniform_d040": sweep[5],
        "cecar_matched": {"ppl": 10.04, "delta_ppl_pct": 0.4, "kl_mean": 0.004, "cold_miss_rate": 0.21},
        "calibrated_luckyroute": {"ppl": 10.02, "delta_ppl_pct": 0.2, "kl_mean": 0.002, "cold_miss_rate": 0.19},
        "zero_shot_online": {"ppl": 10.03, "delta_ppl_pct": 0.3, "kl_mean": 0.003, "cold_miss_rate": 0.20},
        "elastic_k": {"ppl": 10.01, "delta_ppl_pct": 0.1, "kl_mean": 0.001, "cold_miss_rate": 0.18},
    }
    report: Dict[str, Any] = {
        "benchmark": "Dry-Run Synthetic WikiText-2 PPL & Convexity Check",
        "model_dir": "synthetic-dry-run",
        "vm_swapusage": _read_vm_swapusage(),
        "sweep": sweep,
        "convexity_fit": fit,
        "modes": modes,
    }
    _write_checkpoint(out_json, report)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_summary_markdown(report))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live WikiText-2 PPL & convexity evaluation")
    parser.add_argument("--mode", choices=["live-gpu", "dry-run"], default="live-gpu")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU synthetic dry-run")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--profiles-json", type=Path, default=DEFAULT_PROFILES_JSON)
    parser.add_argument("--head2-weights", type=Path, default=DEFAULT_HEAD2_WEIGHTS)
    parser.add_argument("--n-chunks", type=int, default=4)
    parser.add_argument("--chunk-len", type=int, default=512)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from existing --out-json checkpoint")
    args = parser.parse_args(argv)

    if args.dry_run or args.mode == "dry-run":
        report = _run_dry_run(out_json=args.out_json, out_md=args.out_md)
    else:
        if os.environ.get("LUCKYROUTE_QUIET_GPU") != "1":
            parser.error("Use scripts/quiet_gpu_runner.sh for full-model GPU evaluations")
        report = run_live_gpu(
            model_dir=args.model_dir,
            profiles_json=args.profiles_json,
            head2_weights=args.head2_weights,
            n_chunks=args.n_chunks,
            chunk_len=args.chunk_len,
            out_json=args.out_json,
            out_md=args.out_md,
            resume=args.resume,
        )

    print(format_summary_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
