"""LuckyRoute v1/v2 One-Knob Champion Runtime Preset Loader."""
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, Mapping, MutableMapping, Optional, Tuple

@dataclass(frozen=True)
class RuntimePreset:
    name: str; description: str; model_id: Optional[str]; hardware_tier: str; resident_fraction: Optional[float]
    is_lossless_routing: bool; env: Tuple[Tuple[str, str], ...]; verified_metrics: Tuple[Tuple[str, float], ...] = (); aliases: Tuple[str, ...] = ()
    def env_dict(self) -> Dict[str, str]: return dict(self.env)
    def metrics_dict(self) -> Dict[str, float]: return dict(self.verified_metrics)

_V11_ENV = (("OMLX_HOTROUTE_PROFILE", "lucky_speed_v3"), ("OMLX_LR_ZERO_SYNC_FROM_LAYER", "0"), ("OMLX_LR_VERIFY_MMA", "1"), ("OMLX_LR_DSPARK_SHORT_WINDOW", "1"), ("OMLX_LR_DSPARK_GPU_SAMPLE", "1"), ("OMLX_LR_DSPARK_EXPECT_L0", "1"), ("OMLX_LR_MTP_DEPTH", "7"), ("OMLX_LR_MLX_CACHE_LIMIT_MB", "512"), ("OMLX_LR_DRAFT_CUT", "0.06"), ("OMLX_LR_NOCACHE", "1"), ("OMLX_LR_HOT_INIT", "1"), ("OMLX_LR_FUSED_OFFLOAD_MOE", "1"))
_M2U = "M2 Ultra 192GB (172 GiB wired)"
_DSV41 = "DeepSeek-V4.1-Flash-1214"
_NANO95 = "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
_PRESETS: Tuple[RuntimePreset, ...] = (
    RuntimePreset("v11_dsv41_m2u", "DeepSeek-V4.1 M2 Ultra v11c champion (r=0.43, zs=0, VerifyMMA, DSpark short-window/GPU-sample/L0, d=7, cut=0.06).", _DSV41, _M2U, 0.43, False, _V11_ENV, (("peak_tok_s", 74.0), ("cold_mean_tok_s", 42.1), ("warm_mean_tok_s", 39.675), ("mean_hit_pct", 95.53), ("mean_mtp_tpc", 4.58)), ("dsv41_v11", "v11_dsv41")),
    RuntimePreset("v12_dsv41_m2u_lossless", "DeepSeek-V4.1 M2 Ultra v12 lossless-queue preset: v11_dsv41_m2u + OMLX_LR_DSPARK_SHORT_QUEUE=1 (benchmark pending).", _DSV41, _M2U, 0.43, False, _V11_ENV + (("OMLX_LR_DSPARK_SHORT_QUEUE", "1"),), (), ("dsv41_v12", "v12_dsv41")),
    RuntimePreset("v10_glm53_m2u", "GLM-5.3-Flash M2 Ultra v10g champion (r=0.48, zs=4, decode fusion, KDA-512, tight online miss target).", "Jundot-GLM-5.3-Flash-oQ4e-mtp", _M2U, 0.48, False, (("OMLX_HOTROUTE_PROFILE", "zero_shot_online"), ("OMLX_LR_ZERO_SYNC_FROM_LAYER", "4"), ("OMLX_LR_GLM5_DECODE_FUSION", "1"), ("OMLX_LR_GLM5_KDA_512", "1"), ("OMLX_HOTROUTE_ONLINE_TARGET_MISS", "0.08"), ("OMLX_HOTROUTE_ONLINE_LAM_INIT", "0.35"), ("OMLX_LR_MTP_DEPTH", "5"), ("OMLX_LR_NOCACHE", "1"), ("OMLX_LR_GENERIC_HOT_INIT", "1")), (("cold_mean_tok_s", 35.425), ("warm_mean_tok_s", 34.8), ("peak_tok_s", 38.6), ("mean_hit_pct", 89.53), ("mean_mtp_tpc", 2.447)), ("glm53_v10", "v10_glm53")),
    RuntimePreset("v9_nano95_m2u", "Mistral-5-Nano-95B M2 Ultra v9 champion (r=0.48, zs=6 direct-slot routing).", _NANO95, _M2U, 0.48, False, (("OMLX_HOTROUTE_PROFILE", "lucky_speed"), ("OMLX_LR_ZERO_SYNC_FROM_LAYER", "6"), ("OMLX_LR_NOCACHE", "1"), ("OMLX_LR_GENERIC_HOT_INIT", "1"), ("OMLX_LR_MISTRAL_BYPASS_NB", "16")), (("cold_mean_tok_s", 82.775), ("warm_mean_tok_s", 77.275), ("peak_tok_s", 87.5), ("mean_hit_pct", 87.28)), ("nano95_v9", "v9_nano95")),
    RuntimePreset("v9_nano95_m2u_zs12", "Mistral-5-Nano-95B M2 Ultra v9b conservative preset (r=0.48, zs=12 direct-slot routing).", _NANO95, _M2U, 0.48, False, (("OMLX_HOTROUTE_PROFILE", "lucky_speed"), ("OMLX_LR_ZERO_SYNC_FROM_LAYER", "12"), ("OMLX_LR_NOCACHE", "1"), ("OMLX_LR_GENERIC_HOT_INIT", "1"), ("OMLX_LR_MISTRAL_BYPASS_NB", "16")), (("cold_mean_tok_s", 76.5), ("warm_mean_tok_s", 74.475), ("peak_tok_s", 85.3), ("mean_hit_pct", 85.55)), ("nano95_v9b", "v9b_nano95")),
    RuntimePreset("lossless_safe", "Strictly 0.0-ULP lossless I/O and kernel accelerators only (routing disabled).", None, "Portable (Apple Silicon)", None, True, (("OMLX_HOTROUTE_PROFILE", "off"), ("OMLX_LR_NOCACHE", "1"), ("OMLX_LR_HOT_INIT", "1"), ("OMLX_LR_GENERIC_HOT_INIT", "1"), ("OMLX_LR_FUSED_OFFLOAD_MOE", "1"), ("OMLX_LR_ZERO_SYNC_FROM_LAYER", "-1"), ("OMLX_LR_MLX_CACHE_LIMIT_MB", "512")), (), ("lossless", "exact_0ulp")),
)
PRESET_REGISTRY: Dict[str, RuntimePreset] = {p.name: p for p in _PRESETS}
_ALIAS_INDEX: Dict[str, str] = {k.lower(): p.name for p in _PRESETS for k in (p.name, *p.aliases)}

def list_presets() -> Tuple[str, ...]: return tuple(PRESET_REGISTRY.keys())
def resolve_preset(name: str) -> RuntimePreset:
    if not isinstance(name, str) or not name.strip(): raise ValueError("Preset name must be a non-empty string")
    k = _ALIAS_INDEX.get(name.strip().lower())
    if k is None: raise KeyError(f"Unknown LuckyRoute preset {name!r}. Available: {', '.join(list_presets())}")
    return PRESET_REGISTRY[k]
def apply_preset_env(name: str, environ: Optional[MutableMapping[str, str]] = None, *, override: bool = False) -> Dict[str, str]:
    preset, target, applied = resolve_preset(name), (os.environ if environ is None else environ), {}
    for k, v in preset.env:
        ex = target.get(k)
        if override or ex is None or str(ex).strip() == "": target[k] = applied[k] = v
    return applied
def build_preset_env(name: str, base_env: Optional[Mapping[str, str]] = None, *, override: bool = False) -> Dict[str, str]:
    env = dict(os.environ if base_env is None else base_env); apply_preset_env(name, environ=env, override=override); return env
__all__ = ["PRESET_REGISTRY", "RuntimePreset", "apply_preset_env", "build_preset_env", "list_presets", "resolve_preset"]
