"""Cellar-independent runtime bootstrap for accelerated oMLX 0.8.9 + LuckyRoute.

Mounts the SHA-256-verified oMLX 0.8.9 lossless Metal/I/O/MTP + LuckyRoute
overlay via `sys.meta_path` without modifying `/opt/homebrew/Cellar/omlx/0.8.9/`.

Usage (with oMLX's Python interpreter):
    PYTHONPATH=/path/to/LuckyRoute /opt/homebrew/opt/omlx/libexec/bin/python3 \\
        -m luckyroute.omlx_accel_089 serve --model-dir ... --base-path ... --port 8099

Toggle LuckyRoute routing cleanly via `OMLX_HOTROUTE_PROFILE`:
    - `OMLX_HOTROUTE_PROFILE=off` (or unset): 100% 0.0-ULP lossless kernels only.
    - `OMLX_HOTROUTE_PROFILE=lucky_pareto_v4` (or `lucky_pareto` / `zero_shot_online`):
      lossless kernels + LuckyRoute routing + Head-0 capacities + clique prefetch.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .omlx_installer import DEFAULT_REPO_ROOT
from .omlx_patches_089 import materialize_omlx_089_overlay

_LOG = logging.getLogger("luckyroute.omlx_accel_089")
_ACTIVE_FINDER: Optional["_OverlayMetaPathFinder"] = None


class _OverlayMetaPathFinder(importlib.abc.MetaPathFinder):
    """Redirect selected `omlx.*` and vendored `mlx_vlm.*` imports to the overlay."""

    _GLM5_COMPAT_MOD = "omlx.patches.mlx_vlm_glm5_next_compat"

    def __init__(self, module_map: Dict[str, str], overlay_dir: str) -> None:
        self.module_map = dict(module_map)
        self.overlay_dir = str(Path(overlay_dir).resolve())
        self._busy: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]] = None,
        target: Any = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        file_path = self.module_map.get(fullname)
        if file_path is not None:
            return importlib.util.spec_from_file_location(fullname, file_path)
        if fullname == self._GLM5_COMPAT_MOD and fullname not in self._busy:
            return self._wrap_glm5_compat_spec(fullname, path, target)
        return None

    def _wrap_glm5_compat_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Any,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        self._busy.add(fullname)
        try:
            try:
                idx = sys.meta_path.index(self)
                rest = sys.meta_path[idx + 1 :]
            except ValueError:
                rest = list(sys.meta_path)
            spec = None
            for finder in rest:
                find_fn = getattr(finder, "find_spec", None)
                if not callable(find_fn):
                    continue
                spec = find_fn(fullname, path, target)
                if spec is not None:
                    break
        finally:
            self._busy.discard(fullname)

        if spec is None or spec.loader is None:
            return spec
        orig_exec = getattr(spec.loader, "exec_module", None)
        if not callable(orig_exec):
            return spec

        overlay_dir = self.overlay_dir

        def exec_module(module: Any, _orig: Any = orig_exec) -> None:
            _orig(module)
            _patch_glm5_compat_module(module, overlay_dir)

        spec.loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def _patch_glm5_compat_module(mod: Any, overlay_dir: str) -> None:
    """Allow `apply_mlx_vlm_glm5_next_compat_patch()` to accept overlay `language.py`."""
    if getattr(mod, "_luckyroute_overlay_patched", False):
        return
    overlay_vendor = str(
        (
            Path(overlay_dir)
            / "patches"
            / "mlx_vlm_glm5_next_compat"
            / "vendor"
            / "mlx_vlm"
        ).resolve()
    )

    def apply_mlx_vlm_glm5_next_compat_patch() -> bool:
        if mod._APPLIED:
            return False
        try:
            import importlib as _il
            import mlx_vlm
            import mlx_vlm.models
            from omlx.patches.deepseek_v4 import apply_pooling_cache_support

            apply_pooling_cache_support()
            mod._append_package_path(mlx_vlm, mod._VENDOR_MLX_VLM)
            mod._append_package_path(mlx_vlm.models, mod._VENDOR_MLX_VLM / "models")
            for name in [
                n
                for n in list(sys.modules)
                if n == "mlx_vlm.models.glm5_next"
                or n.startswith("mlx_vlm.models.glm5_next.")
            ]:
                del sys.modules[name]
            _il.import_module("mlx_vlm.models.glm5_next")
            language = _il.import_module("mlx_vlm.models.glm5_next.language")
            resolved = str(Path(language.__file__).resolve())
            allowed = (str(mod._VENDOR_MLX_VLM.resolve()), overlay_vendor)
            if not any(resolved.startswith(prefix) for prefix in allowed):
                mod.logger.error(
                    "GLM-5.3 compat patch did not take effect: language.py resolves to %s",
                    language.__file__,
                )
                return False
            from mlx_vlm.prompt_utils import MODEL_CONFIG, MessageFormat

            MODEL_CONFIG.setdefault("glm5_next", MessageFormat.LIST_WITH_IMAGE_FIRST)
        except Exception as exc:  # noqa: BLE001
            mod.logger.warning("GLM-5.3 mlx-vlm registration failed: %s", exc)
            return False
        mod._APPLIED = True
        mod.logger.info("GLM-5.3 mlx-vlm compatibility patch applied (LuckyRoute overlay)")
        return True

    mod.apply_mlx_vlm_glm5_next_compat_patch = apply_mlx_vlm_glm5_next_compat_patch
    mod._luckyroute_overlay_patched = True


def activate_omlx_089_overlay(
    omlx_dir: Optional[Path | str] = None,
    overlay_dir: Optional[Path | str] = None,
    *,
    luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT,
) -> Dict[str, Any]:
    """Materialize the oMLX 0.8.9 overlay and register it at `sys.meta_path[0]`."""
    global _ACTIVE_FINDER
    repo_str = str(Path(luckyroute_repo).expanduser().resolve()) if luckyroute_repo else None
    if repo_str and repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    info = materialize_omlx_089_overlay(
        omlx_dir=omlx_dir,
        overlay_dir=overlay_dir,
        luckyroute_repo=luckyroute_repo,
    )
    finder = _OverlayMetaPathFinder(info["module_map"], info["overlay_dir"])
    # Replace any prior overlay finder cleanly.
    sys.meta_path[:] = [
        f for f in sys.meta_path if not isinstance(f, _OverlayMetaPathFinder)
    ]
    sys.meta_path.insert(0, finder)
    _ACTIVE_FINDER = finder

    # Evict already-imported target modules only if they did not come from this overlay.
    for mod_name, target_path in info["module_map"].items():
        loaded = sys.modules.get(mod_name)
        if loaded is not None and getattr(loaded, "__file__", None) != target_path:
            del sys.modules[mod_name]

    loaded_glm5 = sys.modules.get(_OverlayMetaPathFinder._GLM5_COMPAT_MOD)
    if loaded_glm5 is not None:
        _patch_glm5_compat_module(loaded_glm5, info["overlay_dir"])

    _LOG.info(
        "LuckyRoute oMLX 0.8.9 overlay active (%d modules, overlay=%s, profile=%s)",
        len(info["module_map"]),
        info["overlay_dir"],
        os.environ.get("OMLX_HOTROUTE_PROFILE", "off") or "off",
    )
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Activate the Cellar-independent oMLX 0.8.9 overlay and invoke `omlx.cli`."""
    args = list(sys.argv[1:] if argv is None else argv)
    overlay_override = os.environ.get("LUCKYROUTE_OMLX089_OVERLAY_DIR", "").strip() or None
    omlx_override = os.environ.get("LUCKYROUTE_OMLX089_PKG_DIR", "").strip() or None

    if args and args[0] == "--check-overlay":
        info = activate_omlx_089_overlay(omlx_dir=omlx_override, overlay_dir=overlay_override)
        import json

        print(
            json.dumps(
                {
                    "status": info["status"],
                    "omlx_dir": info["omlx_dir"],
                    "overlay_dir": info["overlay_dir"],
                    "bundle_digest": info["bundle_digest"],
                    "module_count": len(info["module_map"]),
                    "profile": os.environ.get("OMLX_HOTROUTE_PROFILE", "off") or "off",
                },
                indent=2,
            )
        )
        return 0

    activate_omlx_089_overlay(omlx_dir=omlx_override, overlay_dir=overlay_override)
    from omlx import cli as omlx_cli

    sys.argv = ["omlx", *args]
    result = omlx_cli.main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
