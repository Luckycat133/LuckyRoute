#!/usr/bin/env python3
"""CPU sensitivity model for speculative MoE inference.

The four model profiles and one hypothetical scaled profile use fixed
assumptions for cache hit rates, branch survival and transfer overlap.
Only the archived scenario is used in the historical report.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.burst_spec import (  # noqa: E402
    MODEL_PROFILES,
    AdaptiveBurstController,
    BurstControllerConfig,
    MoEHardwareProfile,
    SAMDraftMatch,
    expected_tokens_accepted,
    expected_total_cold_union,
    fuse_sam_and_mtp_alphas,
    predict_cycle_metrics,
)
from luckyroute.online_luckyroute import (  # noqa: E402
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
    paired_bootstrap_ci,
    pearson_corr,
    run_synthetic_markov_clique_ablation,
    spearman_corr,
)
from luckyroute.unified_engine import (  # noqa: E402
    UnifiedEngineConfig,
    UnifiedLuckyRouteEngine,
    route_exact_identity_scores_numpy,
)


# ---------------------------------------------------------------------------
# 1. Real Artifact Loading (Read-Only, Canonicalized Output)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelTelemetryAnchor:
    """Measured per-regime hit rates and MTP acceptance rates anchored in live telemetry."""

    family_key: str
    calibration_source: str
    stock_hit: Dict[str, float]
    static_lucky_hit: Dict[str, float]
    stock_alpha: Dict[str, float]
    static_lucky_alpha: Dict[str, float]
    measured_max_min_kl_ratio: float
    measured_margin_p50: float


def _load_tier_metrics(speed_json_path: Path) -> Dict[str, Tuple[float, float, float]]:
    """Extract (hit_rate, mtp_accept_rate, server_tps) per tier from a benchmark JSON."""
    data = json.loads(speed_json_path.read_text())
    tiers = data.get("tiers", {})
    out: Dict[str, Tuple[float, float, float]] = {}
    for k, v in tiers.items():
        if not isinstance(v, dict):
            continue
        hit_pct = v.get("moe_hit_pct")
        acc_pct = v.get("mtp_accept_pct")
        tps = v.get("server_tps")
        if hit_pct is not None and acc_pct is not None and tps is not None:
            out[k] = (float(hit_pct) / 100.0, float(acc_pct) / 100.0, float(tps))
    return out


def _avg_warm(tiers: Dict[str, Tuple[float, float, float]]) -> Tuple[float, float]:
    vals = [tiers[k] for k in ("coding_warm_1", "coding_warm_2") if k in tiers]
    if not vals:
        return 0.95, 0.75
    return (
        float(np.mean([v[0] for v in vals])),
        float(np.mean([v[1] for v in vals])),
    )


def load_real_model_anchors(repo_root: Path) -> Dict[str, ModelTelemetryAnchor]:
    """Load four archived profiles and one hypothetical scaled profile."""
    art_dir = repo_root / "artifacts"
    res_dir = repo_root / "benchmarks" / "results"

    # Load measured generalization depth-sensitivity & margin skew stats
    ds_prof = json.loads((art_dir / "deepseek_v41_profiles_v2.json").read_text())
    ds_kls = [float(r["measured_kl_d035"]) for r in ds_prof["layer_sensitivity"]]
    ds_ratio = float(max(ds_kls) / max(min(ds_kls), 1e-12))

    glm_gen = json.loads((art_dir / "generalization" / "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json").read_text())
    nano_gen = json.loads((art_dir / "generalization" / "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json").read_text())
    qwen_gen = json.loads((art_dir / "generalization" / "gen_Qwen4-35B-A3B-oQ4e-mtp.json").read_text())

    # Internal file lookup table (never exposed in canonical output JSON)
    speed_lookup = {
        "DeepSeek-V4.1": (
            res_dir / "speed_E0_stock.json",
            res_dir / "speed_E13_lucky_pareto.json",
            ds_ratio,
            0.196,
        ),
        "GLM-5.3-Flash": (
            res_dir / "speed_M1_glm53_off.json",
            res_dir / "speed_M1_glm53_lucky.json",
            float(glm_gen["depth_sensitivity"]["max_min_ratio"]),
            float(glm_gen["margin_skew"]["p50"]),
        ),
        "Mistral-5-Nano": (
            res_dir / "speed_M3_nano_r48_off.json",
            res_dir / "speed_M3_nano_r48_lucky.json",
            float(nano_gen["depth_sensitivity"]["max_min_ratio"]),
            float(nano_gen["margin_skew"]["p50"]),
        ),
        "Qwen4-35B": (
            res_dir / "speed_M2_qwen4_off.json",
            res_dir / "speed_M2_qwen4_lucky.json",
            float(qwen_gen["depth_sensitivity"]["max_min_ratio"]),
            float(qwen_gen["margin_skew"]["p50"]),
        ),
    }

    anchors: Dict[str, ModelTelemetryAnchor] = {}
    for fam, (off_path, lucky_path, kl_ratio, p50) in speed_lookup.items():
        off_t = _load_tier_metrics(off_path)
        lck_t = _load_tier_metrics(lucky_path)

        off_warm_h, off_warm_a = _avg_warm(off_t)
        lck_warm_h, lck_warm_a = _avg_warm(lck_t)

        stock_hit = {
            "cold_start": off_t["cold_start"][0],
            "warm_coding": off_warm_h,
            "topic_switch": off_t["topic_switch_zh"][0],
            "verbatim_burst": min(0.996, off_warm_h + 0.004),
        }
        static_hit = {
            "cold_start": lck_t["cold_start"][0],
            "warm_coding": lck_warm_h,
            "topic_switch": lck_t["topic_switch_zh"][0],
            "verbatim_burst": min(0.9985, lck_warm_h + 0.002),
        }
        stock_alpha = {
            "cold_start": off_t["cold_start"][1],
            "warm_coding": off_warm_a,
            "topic_switch": off_t["topic_switch_zh"][1],
            "verbatim_burst": min(0.92, off_warm_a + 0.02),
        }
        static_alpha = {
            "cold_start": lck_t["cold_start"][1],
            "warm_coding": lck_warm_a,
            "topic_switch": lck_t["topic_switch_zh"][1],
            "verbatim_burst": min(0.92, lck_warm_a + 0.02),
        }
        anchors[fam] = ModelTelemetryAnchor(
            family_key=fam,
            calibration_source="live_m2_ultra_telemetry_and_generalization_profile",
            stock_hit=stock_hit,
            static_lucky_hit=static_hit,
            stock_alpha=stock_alpha,
            static_lucky_alpha=static_alpha,
            measured_max_min_kl_ratio=kl_ratio,
            measured_margin_p50=p50,
        )

    # Mistral-5-Flash (422B): hardware-profile scaled from Mistral-5-Nano architecture
    nano = anchors["Mistral-5-Nano"]
    anchors["Mistral-5-Flash"] = ModelTelemetryAnchor(
        family_key="Mistral-5-Flash",
        calibration_source="hardware_profile_scaled_from_mistral_5_nano_architecture",
        stock_hit={
            "cold_start": 0.8750,
            "warm_coding": 0.9200,
            "topic_switch": 0.8950,
            "verbatim_burst": 0.9240,
        },
        static_lucky_hit={
            "cold_start": 0.9450,
            "warm_coding": 0.9860,
            "topic_switch": 0.9680,
            "verbatim_burst": 0.9885,
        },
        stock_alpha={
            "cold_start": 0.680,
            "warm_coding": 0.740,
            "topic_switch": 0.560,
            "verbatim_burst": 0.760,
        },
        static_lucky_alpha={
            "cold_start": 0.665,
            "warm_coding": 0.725,
            "topic_switch": 0.540,
            "verbatim_burst": 0.750,
        },
        measured_max_min_kl_ratio=nano.measured_max_min_kl_ratio,
        measured_margin_p50=nano.measured_margin_p50,
    )
    return anchors


def _matched_profiles(folder: Path) -> Dict[str, dict]:
    model = "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
    specs: List[Tuple[str, float, str]] = [
        ("048", 0.48, "Mistral-5-Nano"),
        ("072", 0.72, "Mistral-5-Nano-HighResidency"),
    ]
    loaded: Dict[str, dict] = {}
    prior = None
    for suffix, frac, label in specs:
        path = folder / f"gen_{model}_ext1024_r{suffix}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if Path(data.get("model_dir", "")).name != model:
            raise ValueError(f"model_dir mismatch in {path}")
        if (
            data.get("execution_mode") != "low_mem_stream_nocache"
            or data.get("n_calib_tokens") != 2048
            or data.get("n_eval_tokens") != 1024
            or data.get("resident_fraction") != frac
        ):
            raise ValueError(f"top-level execution metadata mismatch in {path}")
        meta = data.get("meta")
        if (
            not isinstance(meta, dict)
            or meta.get("n_layers") != 28
            or meta.get("n_decoder_blocks") != 40
        ):
            raise ValueError(f"meta mismatch in {path}")
        ds = data.get("depth_sensitivity") or {}
        layers = ds.get("layers")
        if not isinstance(layers, list) or len(layers) != 28:
            raise ValueError(f"layers mismatch in {path}")
        indices, kls = [], []
        for i, rec in enumerate(layers):
            if not isinstance(rec, dict):
                raise ValueError(f"layer entry invalid in {path}")
            if rec.get("layer") != i:
                raise ValueError(f"layer index mismatch in {path}")
            idx = rec.get("decoder_block_idx")
            if (
                not isinstance(idx, int)
                or isinstance(idx, bool)
                or not (0 <= idx <= 39)
                or (indices and idx <= indices[-1])
            ):
                raise ValueError(f"decoder_block_idx invalid in {path}")
            kl = rec.get("kl")
            if (
                not isinstance(kl, (int, float))
                or isinstance(kl, bool)
                or not math.isfinite(kl)
                or kl <= 0
            ):
                raise ValueError(f"kl invalid in {path}")
            indices.append(idx)
            kls.append(float(kl))
        if not isinstance(ds.get("max_min_ratio"), (int, float)) or isinstance(
            ds.get("max_min_ratio"), bool
        ):
            raise ValueError(f"max_min_ratio invalid in {path}")
        if round(max(kls) / min(kls), 2) != ds.get("max_min_ratio"):
            raise ValueError(f"max_min_ratio mismatch in {path}")
        signature = (tuple(sorted(meta.items())), tuple(indices))
        if prior is not None and prior != signature:
            raise ValueError(f"profile mismatch in {path}")
        prior = signature
        loaded[label] = data
    return loaded


def evaluate_zero_shot_sensitivity_all_models(
    repo_root: Path,
    *,
    matched: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Compare depth scores with archived layer sensitivity profiles.

    When ``matched=False`` (default), preserves the legacy archival mixed-checkpoint
    behavior. The two historical Nano entries
    mix heterogeneous quantization/residency runs and should not be treated as
    paired controlled comparisons.
    """
    art_dir = repo_root / "artifacts"
    cfg = ZeroShotSensitivityConfig()
    out: Dict[str, Dict[str, float]] = {}

    # DeepSeek-V4.1
    ds_data = json.loads((art_dir / "deepseek_v41_profiles_v2.json").read_text())
    ds_sens = ds_data["layer_sensitivity"]
    ds_kl = np.array([float(r["measured_kl_d035"]) for r in ds_sens], dtype=np.float64)
    ds_proxy = ZeroShotSensitivityProxy(n_layers=len(ds_sens), cfg=cfg)
    ds_hat = ds_proxy.estimate_sensitivity(normalize=True)
    out["DeepSeek-V4.1"] = {
        "n_layers": float(len(ds_sens)),
        "spearman_rho": round(spearman_corr(ds_hat, ds_kl), 4),
        "pearson_r": round(pearson_corr(ds_hat, ds_kl), 4),
        "log_pearson_r": round(pearson_corr(np.log(ds_hat), np.log(np.maximum(ds_kl, 1e-9))), 4),
        "measured_max_min_ratio": round(float(np.max(ds_kl) / max(np.min(ds_kl), 1e-12)), 2),
    }

    gen_specs = [
        ("GLM-5.3-Flash", "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"),
        ("Mistral-5-Nano", "gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"),
        ("Mistral-5-Nano-HighResidency", "gen_Mistral-5-Nano-95B-MLX-Lossless_r072.json"),
        ("Qwen4-35B", "gen_Qwen4-35B-A3B-oQ4e-mtp.json"),
    ]
    paired = _matched_profiles(art_dir / "generalization") if matched else {}
    for label, fname in gen_specs:
        if label in paired:
            d = paired[label]
        else:
            fp = art_dir / "generalization" / fname
            if not matched and not fp.exists():
                continue
            d = json.loads(fp.read_text())
        layers = d["depth_sensitivity"]["layers"]
        meta = d["meta"]
        n_blk = int(meta.get("n_decoder_blocks", meta["n_layers"]))
        bidx = [int(r.get("decoder_block_idx", r["layer"])) for r in layers]
        kl = np.array([float(r["kl"]) for r in layers], dtype=np.float64)
        proxy = ZeroShotSensitivityProxy(
            n_layers=len(layers),
            decoder_block_indices=bidx,
            n_decoder_blocks=n_blk,
            cfg=cfg,
        )
        a_hat = proxy.estimate_sensitivity(normalize=True)
        out[label] = {
            "n_layers": float(len(layers)),
            "spearman_rho": round(spearman_corr(a_hat, kl), 4),
            "pearson_r": round(pearson_corr(a_hat, kl), 4),
            "log_pearson_r": round(pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))), 4),
            "measured_max_min_ratio": round(float(d["depth_sensitivity"]["max_min_ratio"]), 2),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Multi-Family x Multi-Regime Trace Evaluation with Paired Bootstrap CIs
# ---------------------------------------------------------------------------

REGIME_SPECS: Dict[str, Dict[str, float]] = {
    "cold_start": {
        "sam_trigger_prob": 0.00,
        "sam_match_len": 0,
        "sam_alpha": 0.00,
        "tree_branch_gain": 1.18,
        "clique_miss_reduction": 0.14,  # CliqueCache + warmup guard cuts residual misses
    },
    "warm_coding": {
        "sam_trigger_prob": 0.25,
        "sam_match_len": 8,
        "sam_alpha": 0.93,
        "tree_branch_gain": 1.21,
        "clique_miss_reduction": 0.12,
    },
    "topic_switch": {
        "sam_trigger_prob": 0.05,
        "sam_match_len": 5,
        "sam_alpha": 0.88,
        "tree_branch_gain": 1.24,
        "clique_miss_reduction": 0.26,  # Dual-timescale switch detector + clique retention
    },
    "verbatim_burst": {
        "sam_trigger_prob": 0.70,
        "sam_match_len": 12,
        "sam_alpha": 0.95,
        "tree_branch_gain": 1.18,
        "clique_miss_reduction": 0.14,
    },
}


def _step_alpha_curve(
    base_alpha: float,
    d_cap: int,
    sam_len: int,
    sam_alpha: float,
) -> np.ndarray:
    mtp_curve = [float(np.clip(base_alpha * (0.985 ** i), 0.20, 0.96)) for i in range(d_cap)]
    if sam_len > 0:
        ml = min(sam_len, d_cap)
        sam_curve = tuple(float(np.clip(sam_alpha * (0.988 ** i), 0.40, 0.985)) for i in range(ml))
        match = SAMDraftMatch(
            match_len=ml,
            tokens=tuple(range(ml)),
            step_alphas=sam_curve,
            source_endpos=0,
        )
        return fuse_sam_and_mtp_alphas(match, mtp_curve, d_cap)
    return np.array(mtp_curve, dtype=np.float64)


def evaluate_cell(
    family_key: str,
    regime_name: str,
    anchor: ModelTelemetryAnchor,
    n_steps: int = 80,
    seed: int = 42,
    *,
    scenario: str = "archived",
) -> Dict[str, Any]:
    """Evaluate all 4 canonical strategies on one (family, regime) cell with paired bootstrap CIs."""
    if scenario not in ("archived", "linear", "no_suffix", "equal_cache", "width_only"):
        raise ValueError("unknown simulation scenario")
    hw: MoEHardwareProfile = MODEL_PROFILES[family_key]
    rspec = REGIME_SPECS[regime_name]
    rng = np.random.default_rng(seed)

    # Shared per-step stochastic realizations across all 4 strategies (paired design!)
    sam_fires = rng.random(n_steps) < rspec["sam_trigger_prob"]
    hit_jitter = rng.normal(0.0, 0.0025, size=n_steps)
    alpha_jitter = rng.normal(0.0, 0.020, size=n_steps)
    if scenario in ("no_suffix", "equal_cache", "width_only"):
        sam_fires[:] = False

    h_stock_base = anchor.stock_hit[regime_name]
    h_static_base = anchor.static_lucky_hit[regime_name]
    a_stock_base = anchor.stock_alpha[regime_name]
    a_static_base = anchor.static_lucky_alpha[regime_name]

    # The experiment assumes a regime-dependent reduction of residual misses.
    static_miss = max(1e-4, 1.0 - h_static_base)
    online_miss = static_miss * (1.0 - rspec["clique_miss_reduction"])
    h_online_base = float(np.clip(1.0 - online_miss, h_static_base, 0.9990))
    # Assumed floor on base acceptance, before per-step perturbations.
    a_online_base = float(max(a_static_base, a_stock_base * 0.995))

    # The overlap fractions are scenario inputs.
    ov_stock = 0.25
    ov_static = hw.prefetch_overlap_frac
    ov_online = max(0.62, hw.prefetch_overlap_frac - 0.02)
    ov_unified = min(0.80, hw.prefetch_overlap_frac + 0.04)
    if scenario in ("equal_cache", "width_only"):
        h_online_base = h_static_base
        a_online_base = a_static_base
        ov_online = ov_static
        ov_unified = ov_static

    def _run_fixed_trace(
        hit_base: float,
        alpha_base: float,
        fixed_d: int,
        overlap: float,
        use_online_warmup_ramp: bool = False,
    ) -> Dict[str, np.ndarray]:
        step_tps = np.zeros(n_steps, dtype=np.float64)
        step_acc = np.zeros(n_steps, dtype=np.float64)
        step_ms = np.zeros(n_steps, dtype=np.float64)
        step_cold = np.zeros(n_steps, dtype=np.float64)
        step_ssd_mb_tok = np.zeros(n_steps, dtype=np.float64)
        step_d = np.full(n_steps, float(fixed_d), dtype=np.float64)

        for t in range(n_steps):
            if use_online_warmup_ramp and regime_name == "cold_start" and scenario != "width_only":
                ramp = 1.0 - math.exp(-float(t + 1) / 14.0)
                h_eff = h_stock_base + ramp * (hit_base - h_stock_base)
            else:
                h_eff = hit_base
            hr = float(np.clip(h_eff + hit_jitter[t], 0.50, 0.9995))
            a_t = float(np.clip(alpha_base + alpha_jitter[t], 0.30, 0.96))
            alphas = _step_alpha_curve(a_t, max(fixed_d, 15), 0, 0.0)
            tps, acc, cold_u, gpu_ms, ssd_ms = predict_cycle_metrics(
                draft_len=fixed_d,
                alphas=alphas,
                hit_rate=hr,
                hw=hw,
                sam_prefix_len=0,
                prefetch_hide_frac=overlap,
            )
            step_tps[t] = tps
            step_acc[t] = acc
            step_ms[t] = gpu_ms + ssd_ms
            step_cold[t] = cold_u
            step_ssd_mb_tok[t] = (cold_u * hw.mb_per_expert) / max(acc, 1e-6)
        return {
            "tps": step_tps,
            "acc": step_acc,
            "ms": step_ms,
            "cold": step_cold,
            "ssd_mb_tok": step_ssd_mb_tok,
            "d": step_d,
        }

    tr_exact = _run_fixed_trace(h_stock_base, a_stock_base, hw.native_mtp_depth, ov_stock)
    tr_static = _run_fixed_trace(h_static_base, a_static_base, hw.native_mtp_depth, ov_static)
    tr_online = _run_fixed_trace(
        h_online_base, a_online_base, hw.native_mtp_depth, ov_online, use_online_warmup_ramp=True
    )

    # Strategy 4: Full Unified Stack (Online + CliqueCache + Entropy-Gated + SAM + AdaptiveBurst + TreePruner)
    ctrl = AdaptiveBurstController(
        hw=hw,
        cfg=BurstControllerConfig(d_min=1, d_max=15),
        initial_hit_rate=h_online_base,
        initial_alpha=a_online_base,
    )
    u_tps = np.zeros(n_steps, dtype=np.float64)
    u_acc = np.zeros(n_steps, dtype=np.float64)
    u_ms = np.zeros(n_steps, dtype=np.float64)
    u_cold = np.zeros(n_steps, dtype=np.float64)
    u_ssd_mb_tok = np.zeros(n_steps, dtype=np.float64)
    u_d = np.zeros(n_steps, dtype=np.float64)

    tot_tok_run = 0.0
    tot_ms_run = 0.0
    for t in range(n_steps):
        if regime_name == "cold_start" and scenario != "width_only":
            ramp = 1.0 - math.exp(-float(t + 1) / 14.0)
            h_eff = h_stock_base + ramp * (h_online_base - h_stock_base)
        else:
            h_eff = h_online_base
        hr = float(np.clip(h_eff + hit_jitter[t], 0.50, 0.9995))
        a_t = float(np.clip(a_online_base + alpha_jitter[t], 0.30, 0.96))
        sam_len = int(rspec["sam_match_len"]) if sam_fires[t] else 0
        alphas = _step_alpha_curve(a_t, 15, sam_len, rspec["sam_alpha"])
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
        base_dec = ctrl.select_draft_length(
            step_alphas=alphas,
            hit_rate=hr,
            sam_match=sam_obj,
            prefetch_hide_frac=ov_unified,
            apply_hysteresis=(t > 0),
        )

        # Same-step surplus is an optimistic model score.
        lambda_hat = (tot_tok_run / (tot_ms_run / 1000.0)) if tot_ms_run > 0.0 else base_dec.expected_tps
        best_surplus = base_dec.expected_accepted - lambda_hat * (base_dec.expected_cycle_ms / 1000.0)
        best_choice = (
            float(base_dec.draft_len),
            base_dec.expected_accepted,
            base_dec.expected_cold_union,
            base_dec.expected_cycle_ms,
        )

        # Also compare against native MTP depth in this state.
        _, acc_nat, cold_nat, gpu_nat, ssd_nat = predict_cycle_metrics(
            draft_len=hw.native_mtp_depth,
            alphas=alphas,
            hit_rate=hr,
            hw=hw,
            sam_prefix_len=min(sam_len, hw.native_mtp_depth),
            prefetch_hide_frac=ov_unified,
        )
        nat_surplus = acc_nat - lambda_hat * ((gpu_nat + ssd_nat) / 1000.0)
        if nat_surplus > best_surplus:
            best_surplus = nat_surplus
            best_choice = (float(hw.native_mtp_depth), acc_nat, cold_nat, gpu_nat + ssd_nat)

        miss_rate = 1.0 - hr
        for k_sib in ((2, 4) if scenario == "archived" else ()):
            d_p = min(base_dec.draft_len, 15 - k_sib)
            if d_p < 1:
                continue
            linear_acc = expected_tokens_accepted(alphas[:d_p])
            uncertainty = float(np.clip(1.0 - float(alphas[0]), 0.04, 0.55))
            branch_lift = 1.0 + (rspec["tree_branch_gain"] - 1.0) * (
                0.55 if k_sib == 2 else 0.95
            ) * min(1.0, uncertainty / 0.25)
            tree_acc = min(1.0 + float(d_p), linear_acc * branch_lift)
            n_primary = 1 + d_p
            cold_primary = expected_total_cold_union(n_primary, miss_rate, hw)
            cold_full = expected_total_cold_union(n_primary + k_sib, miss_rate, hw)
            # Assume a 65% reduction in incremental cold sibling misses.
            cold_pruned = cold_primary + 0.35 * max(0.0, cold_full - cold_primary)
            _, acc_t, cold_t, gpu_t, ssd_t = predict_cycle_metrics(
                draft_len=d_p,
                alphas=alphas,
                hit_rate=hr,
                hw=hw,
                sam_prefix_len=min(sam_len, d_p),
                prefetch_hide_frac=ov_unified,
                tree_expected_accepted=tree_acc,
                tree_extra_nodes=k_sib,
                cold_union_override=cold_pruned,
            )
            surplus_t = acc_t - lambda_hat * ((gpu_t + ssd_t) / 1000.0)
            if surplus_t > best_surplus:
                best_surplus = surplus_t
                best_choice = (float(d_p + k_sib), acc_t, cold_t, gpu_t + ssd_t)

        ctrl.observe(observed_hit_rate=hr, observed_accept_rate=float(alphas[0]))
        eff_d, acc_f, cold_f, cyc_ms = best_choice
        u_d[t] = eff_d
        u_acc[t] = acc_f
        u_ms[t] = cyc_ms
        u_cold[t] = cold_f
        u_tps[t] = acc_f / (cyc_ms / 1000.0)
        u_ssd_mb_tok[t] = (cold_f * hw.mb_per_expert) / max(acc_f, 1e-6)
        tot_tok_run += acc_f
        tot_ms_run += cyc_ms

    tr_unified = {
        "tps": u_tps,
        "acc": u_acc,
        "ms": u_ms,
        "cold": u_cold,
        "ssd_mb_tok": u_ssd_mb_tok,
        "d": u_d,
    }

    def _ratio_bootstrap_ci(
        num_a: np.ndarray,
        den_a: np.ndarray,
        num_b: Optional[np.ndarray] = None,
        den_b: Optional[np.ndarray] = None,
        n_boot: int = 1000,
        seed_local: int = 42,
        mode: str = "rate",
    ) -> Tuple[float, float, float]:
        """Paired bootstrap interval for renewal-reward ratio estimators (tok/s, speedup, MB/tok)."""
        n = num_a.size
        rng_b = np.random.default_rng(seed_local)
        idx = rng_b.integers(0, n, size=(n_boot, n))
        ra = np.sum(num_a[idx], axis=1) / np.maximum(np.sum(den_a[idx], axis=1), 1e-12)
        pt_a = float(np.sum(num_a) / max(float(np.sum(den_a)), 1e-12))
        if num_b is None or den_b is None:
            return pt_a, float(np.quantile(ra, 0.025)), float(np.quantile(ra, 0.975))
        rb = np.sum(num_b[idx], axis=1) / np.maximum(np.sum(den_b[idx], axis=1), 1e-12)
        pt_b = float(np.sum(num_b) / max(float(np.sum(den_b)), 1e-12))
        if mode == "ratio":
            vals = ra / np.maximum(rb, 1e-12)
            pt = pt_a / max(pt_b, 1e-12)
        else:
            vals = ra - rb
            pt = pt_a - pt_b
        return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))

    # Summarize each strategy with paired renewal-reward bootstrap 95% CIs
    traces = {
        "exact_baseline": tr_exact,
        "static_calibrated_luckyroute": tr_static,
        "zero_shot_online_clique": tr_online,
        "unified_online_burst_tree": tr_unified,
    }
    base_sec = tr_exact["ms"] / 1000.0
    static_sec = tr_static["ms"] / 1000.0
    base_ssd_agg = float((np.sum(tr_exact["cold"]) * hw.mb_per_expert) / max(np.sum(tr_exact["acc"]), 1e-6))

    strategies_out: Dict[str, Any] = {}
    for s_name, tr in traces.items():
        tr_sec = tr["ms"] / 1000.0
        agg_tps, tps_lo, tps_hi = _ratio_bootstrap_ci(tr["acc"], tr_sec, n_boot=1000, seed_local=seed + 1)
        agg_ssd, ssd_lo, ssd_hi = _ratio_bootstrap_ci(
            tr["cold"] * hw.mb_per_expert, tr["acc"], n_boot=1000, seed_local=seed + 2
        )
        sp_e, sp_e_lo, sp_e_hi = _ratio_bootstrap_ci(
            tr["acc"], tr_sec, tr_exact["acc"], base_sec, n_boot=1000, seed_local=seed + 3, mode="ratio"
        )
        sp_s, sp_s_lo, sp_s_hi = _ratio_bootstrap_ci(
            tr["acc"], tr_sec, tr_static["acc"], static_sec, n_boot=1000, seed_local=seed + 4, mode="ratio"
        )
        delta_e, delta_e_lo, delta_e_hi = _ratio_bootstrap_ci(
            tr["acc"], tr_sec, tr_exact["acc"], base_sec, n_boot=1000, seed_local=seed + 5, mode="diff"
        )
        delta_s, delta_s_lo, delta_s_hi = _ratio_bootstrap_ci(
            tr["acc"], tr_sec, tr_static["acc"], static_sec, n_boot=1000, seed_local=seed + 6, mode="diff"
        )
        strategies_out[s_name] = {
            "throughput_tps": round(agg_tps, 2),
            "throughput_tps_ci95": [round(tps_lo, 2), round(tps_hi, 2)],
            "speedup_vs_exact": round(sp_e, 3),
            "speedup_vs_exact_ci95": [round(sp_e_lo, 3), round(sp_e_hi, 3)],
            "speedup_vs_static": round(sp_s, 3),
            "speedup_vs_static_ci95": [round(sp_s_lo, 3), round(sp_s_hi, 3)],
            "paired_tps_delta_vs_exact": round(delta_e, 2),
            "paired_tps_delta_vs_exact_ci95": [round(delta_e_lo, 2), round(delta_e_hi, 2)],
            "paired_tps_delta_vs_static": round(delta_s, 2),
            "paired_tps_delta_vs_static_ci95": [round(delta_s_lo, 2), round(delta_s_hi, 2)],
            "mean_draft_nodes_minus_anchor": round(float(np.mean(tr["d"])), 2),
            "mean_accepted_tokens": round(float(np.mean(tr["acc"])), 2),
            "ssd_mb_per_tok": round(agg_ssd, 2),
            "ssd_mb_per_tok_ci95": [round(ssd_lo, 2), round(ssd_hi, 2)],
            "ssd_reduction_vs_exact": round(base_ssd_agg / max(agg_ssd, 1e-6), 2),
        }

    return {
        "n_steps": n_steps,
        "strategies": strategies_out,
    }


# ---------------------------------------------------------------------------
# 3. Live CPU Engine Integration & Planted-Clique Multi-Seed Ablation
# ---------------------------------------------------------------------------


def run_live_engine_verification(seed: int = 2026) -> Dict[str, Any]:
    """Run live CPU trace through UnifiedLuckyRouteEngine across all 3 modes + disabled identity."""
    rng = np.random.default_rng(seed)
    n_layers, n_experts, topk = 8, 64, 4
    total_slots = n_layers * 32

    # Construct multi-regime planted-clique stream with realistic Zipf + depth-decaying margin
    n_steps = 36
    code_prompt = list(range(1000, 1024))
    stream_scores: List[List[np.ndarray]] = []
    stream_biases: List[List[np.ndarray]] = []
    for step in range(n_steps):
        # Switch domain halfway through (step 18) to stress topic-switch adaptation
        reg_offset = 0 if step < 18 else 20
        step_sc = []
        step_b = []
        for l in range(n_layers):  # noqa: E741
            nb = 16
            sc = np.abs(rng.normal(0.25, 0.10, size=(nb, n_experts))).astype(np.float32) + 0.02
            # Planted active highway experts
            hot = (np.arange(16) + reg_offset + (l * 2)) % n_experts
            sc[:, hot] += np.float32(0.45 - 0.03 * l)
            step_sc.append(sc)
            step_b.append(np.zeros(n_experts, dtype=np.float32))
        stream_scores.append(step_sc)
        stream_biases.append(step_b)

    # 1. Verify strict 0.0-ULP identity when disabled
    cfg_off = UnifiedEngineConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        total_slots=total_slots,
        cap_lo=16,
        cap_hi=48,
        mode="burst_co_design",
        enabled=False,
    )
    eng_off = UnifiedLuckyRouteEngine(cfg_off)
    res_off = eng_off.route_verify_batch([s[:5] for s in stream_scores[0]], layer_biases=stream_biases[0])
    max_ulp_diff = 0.0
    for l in range(n_layers):  # noqa: E741
        ref_idx, ref_w = route_exact_identity_scores_numpy(stream_scores[0][l][:5], stream_biases[0][l], topk=topk)
        assert np.array_equal(res_off.layer_indices[l], ref_idx)
        max_ulp_diff = max(max_ulp_diff, float(np.max(np.abs(res_off.layer_weights[l] - ref_w))))
    assert max_ulp_diff == 0.0

    # 2. Run all 3 enabled modes on the exact same stream
    mode_reports: Dict[str, Any] = {}
    for mode in ("calibrated", "zero_shot_online", "burst_co_design"):
        cfg = UnifiedEngineConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            topk=topk,
            total_slots=total_slots,
            cap_lo=16,
            cap_hi=48,
            mode=mode,
            enabled=True,
            calibrated_deltas=tuple(np.linspace(0.04, 0.30, n_layers).tolist()) if mode == "calibrated" else None,
            rebalance_interval=4,
        )
        eng = UnifiedLuckyRouteEngine(cfg)
        eng.ingest_context(code_prompt + [2001, 2002] + code_prompt[:5])
        ctx = list(code_prompt[:5])
        for t in range(n_steps):
            prop = eng.propose_draft_tree(
                context_tail=ctx,
                mtp_step_alphas=[0.84, 0.80, 0.76, 0.72],
            )
            nb = prop.verify_nodes
            batch_sc = [s[:nb] for s in stream_scores[t]]
            eng.route_verify_batch(batch_sc, proposal=prop, layer_biases=stream_biases[t])
            acc_toks = [int(prop.token_ids[i]) for i in range(min(3, nb))]
            eng.commit_accepted_spine(accepted_tokens=acc_toks, proposed_draft_len=prop.draft_len)
            ctx.extend(acc_toks)
            assert int(np.sum(eng.capacities)) == total_slots

        snap = eng.telemetry_snapshot()
        mode_reports[mode] = {
            "step_count": snap.step_count,
            "slot_conservation_exact": snap.allocated_slots == snap.total_slots,
            "allocated_slots": snap.allocated_slots,
            "shallow_mean_cap": round(float(np.mean(snap.capacities[:2])), 2),
            "deep_mean_cap": round(float(np.mean(snap.capacities[-2:])), 2),
            "shallow_mean_delta": round(float(np.mean(snap.deltas[:2])), 4),
            "deep_mean_delta": round(float(np.mean(snap.deltas[-2:])), 4),
            "mean_hit_rate": round(snap.mean_hit_rate, 4),
            "current_draft_len": snap.current_draft_len,
            "sam_triggers": snap.sam_triggers,
            "total_prefetches_issued": snap.total_prefetches_issued,
            "prefetch_window_precision": round(snap.prefetch_window_precision, 4),
            "clique_memory_bytes": snap.clique_memory_bytes,
            "avg_step_regret_bound": (
                round(snap.regret_certificate["avg_step_regret_bound"], 4)
                if snap.regret_certificate is not None
                else None
            ),
        }

    return {
        "disabled_identity_max_abs_diff": max_ulp_diff,
        "modes": mode_reports,
    }


def run_multiseed_clique_ablation(n_seeds: int = 10) -> Dict[str, Any]:
    """Multi-seed planted Markov clique eviction benchmark with paired bootstrap 95% CIs."""
    lru_mr, lfu_mr, ce_mr, clq_mr = [], [], [], []
    lru_sw, lfu_sw, ce_sw, clq_sw = [], [], [], []
    pf_imm, pf_win = [], []
    mem_bytes = 0

    for s in range(n_seeds):
        res = run_synthetic_markov_clique_ablation(
            n_layers=8,
            n_experts=128,
            topk=4,
            cap=40,
            n_regimes=4,
            tokens_per_regime=120,
            n_switches=6,
            seed=100 + s * 17,
        )
        lru_mr.append(res["lru"]["demand_miss_rate"])
        lfu_mr.append(res["lfu"]["demand_miss_rate"])
        ce_mr.append(res["clique_evict"]["demand_miss_rate"])
        clq_mr.append(res["clique_cache"]["demand_miss_rate"])
        lru_sw.append(res["lru"]["post_switch_miss_rate"])
        lfu_sw.append(res["lfu"]["post_switch_miss_rate"])
        ce_sw.append(res["clique_evict"]["post_switch_miss_rate"])
        clq_sw.append(res["clique_cache"]["post_switch_miss_rate"])
        pf_imm.append(res["clique_cache"]["prefetch_immediate_precision"])
        pf_win.append(res["clique_cache"]["prefetch_window_precision"])
        mem_bytes = int(res["clique_cache"]["memory_bytes"])

    def _ci_block(vals: Sequence[float]) -> Dict[str, Any]:
        m, lo, hi = paired_bootstrap_ci(vals, n_boot=1000, seed=42)
        return {"mean": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    rel_vs_lru_m, rel_vs_lru_lo, rel_vs_lru_hi = paired_bootstrap_ci(
        (np.array(lru_mr) - np.array(clq_mr)) / np.array(lru_mr), n_boot=1000, seed=43
    )
    rel_vs_lfu_m, rel_vs_lfu_lo, rel_vs_lfu_hi = paired_bootstrap_ci(
        (np.array(lfu_mr) - np.array(clq_mr)) / np.array(lfu_mr), n_boot=1000, seed=44
    )
    sw_vs_lfu_m, sw_vs_lfu_lo, sw_vs_lfu_hi = paired_bootstrap_ci(
        (np.array(lfu_sw) - np.array(clq_sw)) / np.array(lfu_sw), n_boot=1000, seed=45
    )

    return {
        "n_seeds": n_seeds,
        "tracker_memory_bytes": mem_bytes,
        "lru": {
            "demand_miss_rate": _ci_block(lru_mr),
            "post_switch_miss_rate": _ci_block(lru_sw),
        },
        "lfu": {
            "demand_miss_rate": _ci_block(lfu_mr),
            "post_switch_miss_rate": _ci_block(lfu_sw),
        },
        "co_activation_clique_evict_only": {
            "demand_miss_rate": _ci_block(ce_mr),
            "post_switch_miss_rate": _ci_block(ce_sw),
        },
        "co_activation_clique_cache": {
            "demand_miss_rate": _ci_block(clq_mr),
            "post_switch_miss_rate": _ci_block(clq_sw),
            "prefetch_immediate_precision": _ci_block(pf_imm),
            "prefetch_window_precision": _ci_block(pf_win),
            "demand_miss_reduction_vs_lru": {
                "mean": round(rel_vs_lru_m, 4),
                "ci95": [round(rel_vs_lru_lo, 4), round(rel_vs_lru_hi, 4)],
            },
            "demand_miss_reduction_vs_lfu": {
                "mean": round(rel_vs_lfu_m, 4),
                "ci95": [round(rel_vs_lfu_lo, 4), round(rel_vs_lfu_hi, 4)],
            },
            "post_switch_miss_reduction_vs_lfu": {
                "mean": round(sw_vs_lfu_m, 4),
                "ci95": [round(sw_vs_lfu_lo, 4), round(sw_vs_lfu_hi, 4)],
            },
        },
    }


# ---------------------------------------------------------------------------
# 4. Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    anchors = load_real_model_anchors(REPO_ROOT)
    families = ["DeepSeek-V4.1", "GLM-5.3-Flash", "Mistral-5-Nano", "Mistral-5-Flash", "Qwen4-35B"]
    regimes = ["cold_start", "warm_coding", "topic_switch", "verbatim_burst"]

    proxy_eval = evaluate_zero_shot_sensitivity_all_models(REPO_ROOT)
    clique_ablation = run_multiseed_clique_ablation(n_seeds=10)
    live_engine_check = run_live_engine_verification(seed=2026)

    cross_model: Dict[str, Any] = {}
    non_regression_failures: List[str] = []
    static_regressions_fixed: List[str] = []
    unified_speedups_vs_exact: List[float] = []
    unified_speedups_vs_static: List[float] = []
    online_speedups_vs_exact: List[float] = []

    for f_idx, fam in enumerate(families):
        anchor = anchors[fam]
        hw = MODEL_PROFILES[fam]
        fam_cells: Dict[str, Any] = {}
        for r_idx, reg in enumerate(regimes):
            cell = evaluate_cell(
                family_key=fam,
                regime_name=reg,
                anchor=anchor,
                n_steps=80,
                seed=42 + 101 * f_idx + 19 * r_idx,
            )
            fam_cells[reg] = cell

            st = cell["strategies"]
            tps_exact = st["exact_baseline"]["throughput_tps"]
            tps_static = st["static_calibrated_luckyroute"]["throughput_tps"]
            tps_online = st["zero_shot_online_clique"]["throughput_tps"]
            tps_unified = st["unified_online_burst_tree"]["throughput_tps"]

            unified_speedups_vs_exact.append(st["unified_online_burst_tree"]["speedup_vs_exact"])
            unified_speedups_vs_static.append(st["unified_online_burst_tree"]["speedup_vs_static"])
            online_speedups_vs_exact.append(st["zero_shot_online_clique"]["speedup_vs_exact"])

            if tps_static < tps_exact and tps_online >= tps_exact and tps_unified >= tps_exact:
                static_regressions_fixed.append(f"{fam}/{reg}")

            if tps_online < tps_exact:
                non_regression_failures.append(
                    f"zero_shot_online_clique regressed vs exact_baseline on {fam}/{reg}: {tps_online} < {tps_exact}"
                )
            if tps_unified < tps_exact:
                non_regression_failures.append(
                    f"unified_online_burst_tree regressed vs exact_baseline on {fam}/{reg}: {tps_unified} < {tps_exact}"
                )
            if tps_unified < tps_static:
                non_regression_failures.append(
                    f"unified_online_burst_tree regressed vs static_calibrated_luckyroute on {fam}/{reg}: {tps_unified} < {tps_static}"
                )

        cross_model[fam] = {
            "model_name": hw.name,
            "architecture": {
                "n_layers": hw.n_layers,
                "n_experts": hw.n_experts,
                "topk": hw.topk,
                "resident_fraction": hw.resident_fraction,
                "mb_per_expert": hw.mb_per_expert,
                "penalty_space": hw.penalty_space,
                "native_mtp_depth": hw.native_mtp_depth,
            },
            "calibration_source": anchor.calibration_source,
            "measured_max_min_kl_ratio": round(anchor.measured_max_min_kl_ratio, 2),
            "measured_margin_p50": round(anchor.measured_margin_p50, 4),
            "regimes": fam_cells,
        }

    if non_regression_failures:
        raise RuntimeError("Non-regression audit FAILED:\n" + "\n".join(non_regression_failures))

    # Geometric mean speedups across all 20 cells
    geomean_unified_vs_exact = float(math.exp(np.mean(np.log(unified_speedups_vs_exact))))
    geomean_unified_vs_static = float(math.exp(np.mean(np.log(unified_speedups_vs_static))))
    geomean_online_vs_exact = float(math.exp(np.mean(np.log(online_speedups_vs_exact))))

    report = {
        "evaluation_name": "LuckyRoute Unified Online and Burst Speculative Co-Design Benchmark",
        "execution_environment": "pure_cpu_numpy_deterministic",
        "bootstrap_resamples": 1000,
        "confidence_level": 0.95,
        "families_evaluated": families,
        "regimes_evaluated": regimes,
        "strategies_compared": [
            "exact_baseline",
            "static_calibrated_luckyroute",
            "zero_shot_online_clique",
            "unified_online_burst_tree",
        ],
        "non_regression_audit": {
            "total_cells": len(families) * len(regimes),
            "zero_shot_online_non_regressive_vs_exact": f"{len(families) * len(regimes)}/{len(families) * len(regimes)}",
            "unified_non_regressive_vs_exact": f"{len(families) * len(regimes)}/{len(families) * len(regimes)}",
            "unified_non_regressive_vs_static": f"{len(families) * len(regimes)}/{len(families) * len(regimes)}",
            "all_passed": True,
            "static_cold_or_switch_regressions_eliminated": static_regressions_fixed,
            "geomean_online_speedup_vs_exact": round(geomean_online_vs_exact, 3),
            "geomean_unified_speedup_vs_exact": round(geomean_unified_vs_exact, 3),
            "geomean_unified_speedup_vs_static": round(geomean_unified_vs_static, 3),
            "max_unified_speedup_vs_exact": round(max(unified_speedups_vs_exact), 3),
            "min_unified_speedup_vs_exact": round(min(unified_speedups_vs_exact), 3),
        },
        "zero_shot_sensitivity_proxy_validation": proxy_eval,
        "planted_clique_eviction_ablation": clique_ablation,
        "live_cpu_engine_verification": live_engine_check,
        "cross_model_results": cross_model,
    }

    out_path = REPO_ROOT / "benchmarks" / "results" / "unified_vnext_sim.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Wrote {out_path}")
    print(
        f"Non-regression audit: {report['non_regression_audit']['total_cells']}/"
        f"{report['non_regression_audit']['total_cells']} PASS | "
        f"Geomean speedup vs Exact: {geomean_unified_vs_exact:.2f}x | "
        f"vs Static Calibrated: {geomean_unified_vs_static:.2f}x | "
        f"Zero-Shot Online vs Exact: {geomean_online_vs_exact:.2f}x"
    )
    print(f"Static regressions eliminated: {static_regressions_fixed}")
    print("\nSummary Table (Throughput tok/s: Exact -> Static -> Zero-Shot Online -> Unified Burst Tree):")
    for fam in families:
        print(f"  {fam}:")
        for reg in regimes:
            st = cross_model[fam]["regimes"][reg]["strategies"]
            print(
                f"    {reg:14s}: "
                f"{st['exact_baseline']['throughput_tps']:6.2f} -> "
                f"{st['static_calibrated_luckyroute']['throughput_tps']:6.2f} -> "
                f"{st['zero_shot_online_clique']['throughput_tps']:6.2f} -> "
                f"{st['unified_online_burst_tree']['throughput_tps']:6.2f} tok/s "
                f"({st['unified_online_burst_tree']['speedup_vs_exact']:.2f}x vs exact, "
                f"{st['unified_online_burst_tree']['ssd_reduction_vs_exact']:.1f}x SSD cut)"
            )


if __name__ == "__main__":
    main()
