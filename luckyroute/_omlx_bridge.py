"""Model-loading entry points called by the optional oMLX bridge."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from ._omlx_config import ENV_ZERO_SHOT_ONLINE, _OFF_PROFILES, _env_flag
from ._omlx_loader import load_profile_runtime
from ._omlx_runtime import HotRouteRuntime
from ._online_calibration import hamilton_round_capacities, project_box_simplex_kl
from ._safety import read_text_bounded

_LOG = logging.getLogger(__name__)


def _model_key(value: Optional[str]) -> str:
    return (value or "").strip().lower().replace("-", "_").removesuffix("_text")


def _profile_path(model_dir: Path) -> Optional[Path]:
    override = os.environ.get("OMLX_HOTROUTE_PROFILES_JSON", "").strip()
    if override:
        return Path(override).expanduser()
    repo = Path(os.environ.get("OMLX_HOTROUTE_REPO") or Path(__file__).resolve().parents[1])
    bundles = repo / "artifacts" / "bundles"
    candidates = [
        model_dir / "luckyroute" / "profiles.json",
        bundles / f"{model_dir.name}_profiles.json",
        bundles / model_dir.name / "profiles.json",
        bundles / f"{model_dir.name}_r48" / "profiles.json",
    ]
    if bundles.is_dir():
        for match in sorted(bundles.glob(f"{model_dir.name}_r*/profiles.json")):
            if match not in candidates:
                candidates.append(match)
    if model_dir.name.startswith("DeepSeek-V4.1"):
        candidates.append(repo / "artifacts" / "deepseek_v41_profiles_v2.json")
    return next((path for path in candidates if path.is_file()), None)


def _verified_profile(
    model_dir: Path, model_type: Optional[str], n_layers: int, n_experts: int, name: str,
) -> Optional[Tuple[Path, dict[str, Any]]]:
    """Match geometry and model family before reading any sidecar weights."""
    path = _profile_path(model_dir)
    if path is None:
        _LOG.warning("No LuckyRoute profile file for %s", model_dir.name)
        return None
    try:
        data = json.loads(read_text_bounded(path))
        key = _model_key(data.get("model_type"))
        experts = data.get("n_experts")
        # Earlier DeepSeek-V4.1 bundles stored only a model name and layer count.
        if not key and str(data.get("model", "")).startswith("DeepSeek-V4.1"):
            key = "deepseek_v41"
            experts = 384 if experts is None else experts
        if data.get("n_layers") != n_layers or experts != n_experts:
            raise ValueError("layer or expert count mismatch")
        if key and model_type and key != _model_key(model_type):
            raise ValueError("model type mismatch")
        profile = data["profiles"][name]
        if not isinstance(profile, dict):
            raise ValueError("invalid profile")
        deltas = profile.get("deltas")
        if deltas is not None:
            values = np.asarray(deltas)
            if (values.shape != (n_layers,) or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all() or np.any(values < 0)):
                raise ValueError("invalid layer penalties")
    except (AttributeError, KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        _LOG.warning("Skipping LuckyRoute profile %r for %s (%s)", name, model_dir.name, exc)
        return None
    return path, profile


def get_luckyroute_runtime(
    model_dir: str | Path, model_type: Optional[str], n_layers: int, n_experts: int,
) -> Optional[HotRouteRuntime]:
    """Return None for inactive or incompatible profiles, preserving host routing."""
    name = os.environ.get("OMLX_HOTROUTE_PROFILE", "").strip()
    if name.lower() in _OFF_PROFILES or n_layers <= 0 or n_experts <= 0:
        return None
    online = name.lower() == "zero_shot_online" or _env_flag(ENV_ZERO_SHOT_ONLINE)
    path = None
    if not online:
        result = _verified_profile(Path(model_dir), model_type, n_layers, n_experts, name)
        if result is None:
            return None
        path, _ = result
    raw_head = os.environ.get("OMLX_HOTROUTE_HEAD2_WEIGHTS", "").strip()
    try:
        return load_profile_runtime(
            path, name, head2_weights_path=Path(raw_head).expanduser() if raw_head else None,
            n_layers=n_layers, n_experts=n_experts, model_type=model_type,
        )
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        _LOG.warning("Could not initialize LuckyRoute profile %r (%s)", name, exc)
        return None


def resolve_layer_capacities(
    model_dir: str | Path,
    model_type: Optional[str],
    n_layers: int,
    n_experts: int,
    resident_fraction: float,
    minimum: int,
) -> list[int]:
    """Conserve the host's rounded slot budget without materializing model tensors."""
    if n_layers <= 0:
        return []
    lo = max(0, min(minimum, n_experts))
    base = min(n_experts, max(lo, round(n_experts * resident_fraction)))
    uniform = [base] * n_layers
    name = os.environ.get("OMLX_HOTROUTE_PROFILE", "").strip()
    if (name.lower() in _OFF_PROFILES or base in (lo, n_experts)
            or not _env_flag("OMLX_HOTROUTE_USE_CAPS", True)):
        return uniform
    if name.lower() == "zero_shot_online" or _env_flag(ENV_ZERO_SHOT_ONLINE):
        # The online controller updates its own allocation after warm-up.
        return uniform
    result = _verified_profile(Path(model_dir), model_type, n_layers, n_experts, name)
    if result is None:
        return uniform
    _, profile = result
    caps = profile.get("caps")
    if caps is None:
        caps = profile.get("caps_050")
    if caps is None:
        return uniform
    try:
        ref = np.asarray(caps, dtype=np.float64)
        if ref.shape != (n_layers,) or not np.isfinite(ref).all() or (ref <= 0).any() or (ref > n_experts).any():
            raise ValueError("invalid per-layer capacities")
        slots = base * n_layers
        projected = project_box_simplex_kl(ref, slots, lo, n_experts)
        return hamilton_round_capacities(projected, slots, lo, n_experts).tolist()
    except (TypeError, ValueError, OverflowError) as exc:
        _LOG.warning("Using uniform capacities for profile %r (%s)", name, exc)
        return uniform
