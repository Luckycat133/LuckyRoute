"""Cellar-independent runtime bootstrap for accelerated oMLX 0.8.9 + LuckyRoute."""
from __future__ import annotations
import importlib, importlib.abc, importlib.machinery, importlib.util, json, logging, os, sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from .omlx_installer import DEFAULT_REPO_ROOT
from .omlx_patches_089 import materialize_omlx_089_overlay

_LOG = logging.getLogger("luckyroute.omlx_accel_089")
_ACTIVE_FINDER: Optional["_OverlayMetaPathFinder"] = None

class _OverlayMetaPathFinder(importlib.abc.MetaPathFinder):
    _GLM5_COMPAT_MOD = "omlx.patches.mlx_vlm_glm5_next_compat"
    def __init__(self, module_map: Dict[str, str], overlay_dir: str) -> None:
        self.module_map, self.overlay_dir, self._busy = dict(module_map), str(Path(overlay_dir).resolve()), set()
    def find_spec(self, fullname: str, path: Optional[Sequence[str]] = None, target: Any = None) -> Optional[importlib.machinery.ModuleSpec]:
        if (fp := self.module_map.get(fullname)) is not None:
            return importlib.util.spec_from_file_location(fullname, fp)
        if fullname != self._GLM5_COMPAT_MOD or fullname in self._busy: return None
        self._busy.add(fullname)
        try:
            idx = sys.meta_path.index(self) if self in sys.meta_path else -1
            rest = sys.meta_path[idx + 1 :] if idx >= 0 else list(sys.meta_path)
            spec = next((s for f in rest if callable(getattr(f, "find_spec", None)) and (s := f.find_spec(fullname, path, target)) is not None), None)
        finally:
            self._busy.discard(fullname)
        if spec and spec.loader and callable(orig := getattr(spec.loader, "exec_module", None)):
            od = self.overlay_dir
            spec.loader.exec_module = lambda m, _o=orig: (_o(m), _patch_glm5_compat_module(m, od))  # type: ignore[method-assign]
        return spec

def _patch_glm5_compat_module(mod: Any, overlay_dir: str) -> None:
    if getattr(mod, "_luckyroute_overlay_patched", False): return
    overlay_vendor = str((Path(overlay_dir) / "patches/mlx_vlm_glm5_next_compat/vendor/mlx_vlm").resolve())
    def apply_mlx_vlm_glm5_next_compat_patch() -> bool:
        if mod._APPLIED: return False
        try:
            import mlx_vlm, mlx_vlm.models
            from omlx.patches.deepseek_v4 import apply_pooling_cache_support
            apply_pooling_cache_support()
            mod._append_package_path(mlx_vlm, mod._VENDOR_MLX_VLM)
            mod._append_package_path(mlx_vlm.models, mod._VENDOR_MLX_VLM / "models")
            for n in [k for k in list(sys.modules) if k == "mlx_vlm.models.glm5_next" or k.startswith("mlx_vlm.models.glm5_next.")]:
                del sys.modules[n]
            importlib.import_module("mlx_vlm.models.glm5_next")
            lang = importlib.import_module("mlx_vlm.models.glm5_next.language")
            resolved = str(Path(lang.__file__).resolve())
            if not any(resolved.startswith(p) for p in (str(mod._VENDOR_MLX_VLM.resolve()), overlay_vendor)):
                mod.logger.error("GLM-5.3 compat patch did not take effect: language.py resolves to %s", lang.__file__)
                return False
            from mlx_vlm.prompt_utils import MODEL_CONFIG, MessageFormat
            MODEL_CONFIG.setdefault("glm5_next", MessageFormat.LIST_WITH_IMAGE_FIRST)
        except Exception as exc:
            mod.logger.warning("GLM-5.3 mlx-vlm registration failed: %s", exc)
            return False
        mod._APPLIED = True
        mod.logger.info("GLM-5.3 mlx-vlm compatibility patch applied (LuckyRoute overlay)")
        return True
    mod.apply_mlx_vlm_glm5_next_compat_patch, mod._luckyroute_overlay_patched = apply_mlx_vlm_glm5_next_compat_patch, True

def activate_omlx_089_overlay(omlx_dir: Optional[Path | str] = None, overlay_dir: Optional[Path | str] = None, *, luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT) -> Dict[str, Any]:
    global _ACTIVE_FINDER
    if luckyroute_repo and (rs := str(Path(luckyroute_repo).expanduser().resolve())) not in sys.path:
        sys.path.insert(0, rs)
    info = materialize_omlx_089_overlay(omlx_dir=omlx_dir, overlay_dir=overlay_dir, luckyroute_repo=luckyroute_repo)
    finder = _OverlayMetaPathFinder(info["module_map"], info["overlay_dir"])
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _OverlayMetaPathFinder)]
    sys.meta_path.insert(0, finder)
    _ACTIVE_FINDER = finder
    for mod_name, target_path in info["module_map"].items():
        if (loaded := sys.modules.get(mod_name)) is not None and getattr(loaded, "__file__", None) != target_path:
            del sys.modules[mod_name]
    if (loaded_glm5 := sys.modules.get(_OverlayMetaPathFinder._GLM5_COMPAT_MOD)) is not None:
        _patch_glm5_compat_module(loaded_glm5, info["overlay_dir"])
    _LOG.info("LuckyRoute oMLX 0.8.9 overlay active (%d modules, overlay=%s, profile=%s)", len(info["module_map"]), info["overlay_dir"], os.environ.get("OMLX_HOTROUTE_PROFILE", "off") or "off")
    return info

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    od, pd = os.environ.get("LUCKYROUTE_OMLX089_OVERLAY_DIR", "").strip() or None, os.environ.get("LUCKYROUTE_OMLX089_PKG_DIR", "").strip() or None
    if args and args[0] == "--check-overlay":
        info = activate_omlx_089_overlay(omlx_dir=pd, overlay_dir=od)
        print(json.dumps({"status": info["status"], "omlx_dir": info["omlx_dir"], "overlay_dir": info["overlay_dir"], "bundle_digest": info["bundle_digest"], "module_count": len(info["module_map"]), "profile": os.environ.get("OMLX_HOTROUTE_PROFILE", "off") or "off"}, indent=2))
        return 0
    activate_omlx_089_overlay(omlx_dir=pd, overlay_dir=od)
    from omlx import cli as omlx_cli
    sys.argv = ["omlx", *args]
    res = omlx_cli.main()
    return int(res) if isinstance(res, int) else 0

if __name__ == "__main__": raise SystemExit(main())
