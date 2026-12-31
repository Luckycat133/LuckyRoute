from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from luckyroute._omlx_runtime import HotRouteRuntime
from luckyroute._omlx_config import (
    ENV_CAUSAL_UNION,
    ENV_CLIQUE_PREFETCH,
    ENV_ELASTIC_K,
    ENV_ENTROPY_GATE,
    ENV_PREFILL_BYPASS_NB,
    ENV_ZERO_SHOT_ONLINE,
    HotRouteConfig,
    PREFILL_BATCH_THRESHOLD,
    _OFF_PROFILES,
    _env_flag,
)


def _prefill_threshold(override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    raw = os.environ.get(ENV_PREFILL_BYPASS_NB, "").strip()
    try:
        return int(raw) if raw else PREFILL_BATCH_THRESHOLD
    except ValueError as exc:
        raise ValueError(f"{ENV_PREFILL_BYPASS_NB} must be an integer, got {raw!r}") from exc


def build_zero_shot_online_runtime(
    n_layers: int,
    n_experts: int,
    topk: int,
    resident_fraction: float = 0.50,
    model_type: str = "generic_moe",
    model_name: str = "",
    score_func: str = "sqrtsoftplus",
    penalty_space: str = "score",
    entropy_gate: bool = True,
    clique_prefetch: bool = False,
    target_miss_rate: Optional[float] = None,
    lam_miss_init: float = 0.15,
    rebalance_interval: int = 4,
    batch_union: bool = True,
    *,
    causal_batch_union: Optional[bool] = None,
    prefill_bypass_threshold: Optional[int] = None,
) -> HotRouteRuntime:
    """Create a Zero-Calibration Online Self-Calibrating HotRouteRuntime with ZERO offline artifacts."""
    cfg = HotRouteConfig(
        mode="zero_shot_online",
        deltas=[0.0] * int(n_layers),
        use_head2=False,
        batch_union=bool(batch_union),
        causal_batch_union=_env_flag(ENV_CAUSAL_UNION) if causal_batch_union is None else causal_batch_union,
        prefill_bypass_threshold=_prefill_threshold(prefill_bypass_threshold),
        caps_resident_fraction=float(resident_fraction),
        model_type=str(model_type),
        model_name=str(model_name),
        n_experts=int(n_experts),
        topk=int(topk),
        score_func=str(score_func),
        penalty_space=str(penalty_space),
        layer_aware_spec_slope=True,
        adaptive_shift_boost=False,
        entropy_gate=bool(entropy_gate),
        zero_shot_online=True,
        online_target_miss_rate=target_miss_rate,
        online_lam_miss_init=float(lam_miss_init),
        online_rebalance_interval=int(rebalance_interval),
        clique_prefetch=bool(clique_prefetch),
    )
    return HotRouteRuntime(cfg, n_layers=int(n_layers))


def load_profile_runtime(
    profile_path: Optional[Path],
    profile_name: str,
    head2_weights_path: Optional[Path] = None,
    *,
    n_layers: Optional[int] = None,
    n_experts: Optional[int] = None,
    topk: Optional[int] = None,
    resident_fraction: Optional[float] = None,
    model_type: Optional[str] = None,
    penalty_space: Optional[str] = None,
    score_func: Optional[str] = None,
) -> HotRouteRuntime:
    """Load a calibrated profile runtime or zero-shot online runtime (respecting opt-in vNext env flags)."""
    env_online = _env_flag(ENV_ZERO_SHOT_ONLINE, False)
    prof_norm = str(profile_name or "").strip().lower()
    want_zero_shot = (prof_norm not in _OFF_PROFILES) and (
        env_online or prof_norm == "zero_shot_online"
    )

    data: Dict[str, Any] = {}
    resolved_path: Optional[Path] = Path(profile_path) if profile_path is not None else None
    if resolved_path is not None and resolved_path.exists():
        data = json.loads(resolved_path.read_text())
    elif not want_zero_shot:
        if resolved_path is None:
            raise FileNotFoundError("profile_path is required unless zero-shot online mode is enabled")
        data = json.loads(resolved_path.read_text())

    profiles_map = data.get("profiles") or {}
    if profile_name in profiles_map:
        prof = profiles_map[profile_name]
    elif want_zero_shot:
        prof = {"mode": "zero_shot_online", "head2_enabled": False, "batch_union": True}
    else:
        prof = data["profiles"][profile_name]

    resolved_h2 = head2_weights_path
    if resolved_h2 is None and data.get("head2_weights") and resolved_path is not None:
        raw_h2 = Path(str(data["head2_weights"]))
        resolved_h2 = raw_h2 if raw_h2.is_absolute() else (resolved_path.parent / raw_h2)

    caps_generic = prof.get("caps")
    caps_legacy = prof.get("caps_050")
    caps = caps_generic if caps_generic is not None else caps_legacy
    caps_rf = (
        resident_fraction
        if resident_fraction is not None
        else prof.get(
            "caps_resident_fraction",
            data.get("resident_fraction", 0.50 if (caps_legacy is not None or want_zero_shot) else None),
        )
    )

    eff_n_layers = int(
        n_layers
        or data.get("n_layers")
        or (len(prof["deltas"]) if prof.get("deltas") else (len(caps) if caps else 40))
    )
    eff_model_type = str(model_type or data.get("model_type") or "deepseek_v41")
    eff_model_name = str(data.get("model_name") or data.get("model") or "")
    eff_n_experts = int(
        n_experts if n_experts is not None else data.get("n_experts", 384 if eff_model_type == "deepseek_v41" else 0)
    )
    eff_topk = int(
        topk if topk is not None else data.get("topk", 6 if eff_model_type == "deepseek_v41" else 0)
    )
    eff_score_func = str(score_func or data.get("score_func", "sqrtsoftplus"))
    eff_penalty_space = str(penalty_space or data.get("penalty_space", "score"))

    deltas = prof.get("deltas")
    mode = prof.get("mode")
    if prof_norm in _OFF_PROFILES:
        mode = "off"
    elif want_zero_shot:
        mode = "zero_shot_online"
    elif mode is None:
        mode = "off" if (not deltas or all(float(d) <= 0.0 for d in deltas)) else "calibrated"
    use_head2 = bool(prof.get("head2_enabled", prof.get("use_head2", not want_zero_shot)))

    # Opt-in vNext modes: profile fields take effect if set, otherwise resolved from env vars (default "0")
    cfg_entropy_gate = prof.get("entropy_gate")
    cfg_zero_shot = True if want_zero_shot else prof.get("zero_shot_online")
    cfg_clique = prof.get("clique_prefetch")

    cfg = HotRouteConfig(
        mode=str(mode),
        deltas=None if want_zero_shot else deltas,
        redundancy_alpha=0.0 if want_zero_shot else float(prof.get("redundancy_alpha", 0.0)),
        use_head2=use_head2,
        head2_weights_path=None if want_zero_shot else resolved_h2,
        batch_union=bool(prof.get("batch_union", want_zero_shot)),
        causal_batch_union=bool(prof.get("causal_batch_union", _env_flag(ENV_CAUSAL_UNION, False))),
        prefill_bypass_threshold=_prefill_threshold(prof.get("prefill_bypass_threshold")),
        spec_anchor_scale=float(prof.get("spec_anchor_scale", 0.85)),
        spec_pos_slope=float(prof.get("spec_pos_slope", 0.15)),
        rank_scales=prof.get("rank_scales"),
        rank0_scales=prof.get("rank0_scales"),
        head2_max_src_layer=prof.get("head2_max_src_layer"),
        caps_050=None if want_zero_shot else (caps_legacy if caps_legacy is not None else caps_generic),
        caps=None if want_zero_shot else caps,
        caps_resident_fraction=float(caps_rf) if caps_rf is not None else None,
        model_type=eff_model_type,
        model_name=eff_model_name,
        n_experts=eff_n_experts,
        topk=eff_topk,
        score_func=eff_score_func,
        penalty_space=eff_penalty_space,
        layer_aware_spec_slope=bool(prof.get("layer_aware_spec_slope", want_zero_shot)),
        adaptive_shift_boost=bool(prof.get("adaptive_shift_boost", False)),
        entropy_gate=cfg_entropy_gate,
        zero_shot_online=cfg_zero_shot,
        clique_prefetch=cfg_clique,
        elastic_k=prof.get("elastic_k"),
        elastic_k_min_deep=int(prof.get("elastic_k_min_deep", 4)),
        elastic_shallow_protected_layers=int(prof.get("elastic_shallow_protected_layers", 10)),
        elastic_lam_ssd=float(prof.get("elastic_lam_ssd", 0.08)),
        elastic_lam_ram=float(prof.get("elastic_lam_ram", 0.015)),
        elastic_max_drop_weight=float(prof.get("elastic_max_drop_weight", 0.14)),
    )
    mass = "max_gate_tv" in prof and mode not in ("off", "prefetch")
    uniform = "reuse_uniform_delta" in prof and mode not in ("off", "prefetch")
    if uniform and mass:
        raise ValueError("reuse_uniform_delta and max_gate_tv are mutually exclusive")
    if uniform or mass:
        limit = prof["reuse_uniform_delta" if uniform else "max_gate_tv"]
    paid = prof.get("credit_paid", False)
    if type(paid) is not bool or (paid and not mass):
        raise ValueError("credit_paid must be boolean and requires an active max_gate_tv")
    if prof.get("logical_residents") is not None:
        from .logical_routing import FrozenHotRuntime, FrozenMassRuntime
        ids = prof["logical_residents"]
        if mass or uniform:
            return FrozenMassRuntime(cfg, eff_n_layers, ids, threshold=limit, paid=paid, uniform=uniform)
        return FrozenHotRuntime(cfg, eff_n_layers, ids)
    if mass or uniform:
        from .mass_runtime import MassGuardRuntime
        return MassGuardRuntime(cfg, eff_n_layers, limit, paid=paid, uniform=uniform)
    return HotRouteRuntime(cfg, n_layers=eff_n_layers)
