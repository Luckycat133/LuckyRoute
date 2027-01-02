"""Manage the LuckyRoute bridge on oMLX hosts that expose routing hooks."""
from __future__ import annotations
import ast, glob, hashlib, importlib.util, json, os, shutil, tempfile
from pathlib import Path
from typing import Any, Dict, Optional
from ._safety import atomic_write_text, read_text_bounded, reject_symlink, safe_resolve_under

PATCH_TARGETS: tuple[str, ...] = (
    "moe_expert_offload.py", "deepseek_v4/moe_offload.py", "deepseek_v41/decode_moe.py",
    "mistral_large5/moe_offload.py", "mistral_large5/moe.py", "qwen35_moe_router.py",
    "mlx_vlm_glm5_next_compat/vendor/mlx_vlm/models/glm5_next/language.py",
)
BRIDGE_REL_PATH, BACKUP_DIR_NAME, MANIFEST_NAME = Path("patches/moe_luckyroute.py"), ".luckyroute_backup", "manifest.json"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENTRY_POINTS = {"get_luckyroute_runtime", "resolve_layer_capacities"}

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""): h.update(chunk)
    return h.hexdigest()

def _render_bridge_shim(luckyroute_repo: Optional[Path] = None) -> str:
    repo_literal = repr(str(luckyroute_repo.resolve())) if luckyroute_repo is not None else "None"
    lines = [
        "from __future__ import annotations", "import importlib, os, sys", "from pathlib import Path", "from typing import Any",
        f"_DEFAULT_REPO = {repo_literal}",
        "def _ensure_luckyroute_importable() -> Any:",
        "    try: return importlib.import_module(\"luckyroute.omlx_plugin\")",
        "    except ImportError: pass",
        "    for c in [*( [Path(e)] if (e := os.environ.get(\"OMLX_HOTROUTE_REPO\", \"\").strip()) else [] ), *( [Path(_DEFAULT_REPO)] if _DEFAULT_REPO else [] )]:",
        "        if c.is_dir():",
        "            cs = str(c)",
        "            if cs not in sys.path: sys.path.insert(0, cs)",
        "            try: return importlib.import_module(\"luckyroute.omlx_plugin\")",
        "            except ImportError: continue",
        "    return importlib.import_module(\"luckyroute.omlx_plugin\")",
        "def get_luckyroute_runtime(*a: Any, **kw: Any) -> Any: return _ensure_luckyroute_importable().get_luckyroute_runtime(*a, **kw)",
        "def resolve_layer_capacities(*a: Any, **kw: Any) -> Any: return _ensure_luckyroute_importable().resolve_layer_capacities(*a, **kw)",
    ]
    return "\n".join(lines) + "\n"

def detect_omlx_dir(omlx_pkg_dir: Optional[Path | str] = None) -> Optional[Path]:
    if omlx_pkg_dir is not None:
        p = Path(omlx_pkg_dir).expanduser().resolve()
        return p if p.exists() else None
    try: spec = importlib.util.find_spec("omlx")
    except (ImportError, ValueError): spec = None
    if spec is not None:
        for loc in (*(spec.submodule_search_locations or ()), *([Path(spec.origin).parent] if spec.origin else ())):
            if (p := Path(loc).resolve()).exists(): return p
    for m in sorted(glob.glob("/opt/homebrew/opt/omlx/libexec/lib/python3.*/site-packages/omlx")):
        if (p := Path(m).resolve()).exists(): return p
    return None

def _resolve_omlx_dir(omlx_dir: Optional[Path | str]) -> Path:
    if omlx_dir is not None: return Path(omlx_dir).expanduser().resolve()
    if (d := detect_omlx_dir()) is None: raise FileNotFoundError("Could not auto-detect oMLX installation directory; pass --omlx-pkg-dir or omlx_dir.")
    return d.expanduser().resolve()

def _module_symbols(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(read_text_bounded(path), filename=str(path))
    provided = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)} | {i.asname or i.name for n in tree.body if isinstance(n, ast.ImportFrom) for i in n.names}
    req, aliases = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import): aliases.update(i.asname or i.name for i in n.names if i.name.split(".")[-1] == "moe_luckyroute")
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[-1] == "moe_luckyroute": req.update(i.name for i in n.names)
            else: aliases.update(i.asname or i.name for i in n.names if i.name == "moe_luckyroute")
    if aliases: req.update(n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases)
    return provided, req

def check_status(omlx_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    root, bridge_path = _resolve_omlx_dir(omlx_dir), safe_resolve_under(_resolve_omlx_dir(omlx_dir) / BRIDGE_REL_PATH, _resolve_omlx_dir(omlx_dir))
    backup_dir = reject_symlink(root / BACKUP_DIR_NAME)
    manifest_path = reject_symlink(backup_dir / MANIFEST_NAME)
    manifest = None
    if manifest_path.is_file():
        try: manifest = json.loads(read_text_bounded(manifest_path))
        except (OSError, ValueError): pass
    req, targets = set(), {}
    for rel in PATCH_TARGETS:
        p = root / "patches" / rel
        targets[rel] = p.is_file()
        if p.is_file(): req.update(_module_symbols(p)[1])
    sha = _sha256_file(bridge_path) if bridge_path.is_file() else None
    if manifest_path.is_file(): owner = "managed" if (isinstance(manifest, dict) and sha is not None and manifest.get("installed_sha256") == sha) else "modified"
    elif sha is not None: owner = "native" if _ENTRY_POINTS <= _module_symbols(bridge_path)[0] else "external"
    else: owner = "absent"
    return {"omlx_dir": str(root), "bridge_path": str(bridge_path), "bridge_installed": sha is not None, "bridge_ownership": owner, "bridge_sha256": sha, "backup_exists": manifest_path.is_file(), "backup_dir": str(backup_dir), "manifest": manifest, "patch_targets": targets, "host_bridge_references": sorted(req), "unsupported_by_shim": sorted(req - _ENTRY_POINTS)}

def _verify_backup(status: Dict[str, Any]) -> Optional[Path]:
    if status["bridge_ownership"] != "managed": raise ValueError("Managed bridge was modified or its manifest is invalid. Preserving both files.")
    manifest = status["manifest"]
    entry = manifest.get("entries", {}).get(str(BRIDGE_REL_PATH)) if isinstance(manifest.get("entries"), dict) else None
    if manifest.get("schema_version") != 1 or not isinstance(entry, dict) or type(entry.get("existed")) is not bool: raise ValueError("Invalid LuckyRoute bridge backup manifest")
    if not entry["existed"]: return None
    if entry.get("backup_rel") != str(BRIDGE_REL_PATH): raise ValueError("Unexpected LuckyRoute backup location")
    orig = safe_resolve_under(Path(status["backup_dir"]) / BRIDGE_REL_PATH, Path(status["backup_dir"]))
    if not orig.is_file() or _sha256_file(orig) != entry.get("original_sha256"): raise ValueError("Original bridge backup is missing or modified. Preserving the installed bridge.")
    return orig

def _restore_original(original: Path, target: Path) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent); os.close(fd)
    try: shutil.copy2(original, tmp); os.replace(tmp, target)
    finally: Path(tmp).unlink(missing_ok=True)

def install_omlx_bridge(omlx_dir: Optional[Path | str] = None, luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT, dry_run: bool = False) -> Dict[str, Any]:
    status = check_status(omlx_dir)
    target, backup = Path(status["bridge_path"]), Path(status["backup_dir"])
    manifest_path, status["dry_run"] = backup / MANIFEST_NAME, dry_run
    if status["bridge_ownership"] == "native": return {**status, "status": "native_preserved"}
    if status["unsupported_by_shim"]: return {**status, "status": "unsupported_host_hooks"}
    manifest = status["manifest"]
    if status["backup_exists"]: _verify_backup(status)
    repo = Path(luckyroute_repo).expanduser().resolve() if luckyroute_repo is not None else None
    shim = _render_bridge_shim(repo)
    digest = hashlib.sha256(shim.encode("utf-8")).hexdigest()
    if status["bridge_sha256"] == digest: return {**status, "status": "already_installed"}
    if dry_run: return {**status, "status": "would_install"}
    orig = safe_resolve_under(backup / BRIDGE_REL_PATH, backup)
    if manifest is None:
        if orig.exists(): raise ValueError("Existing bridge backup has no manifest. Preserving it.")
        entry = {"existed": status["bridge_installed"], "backup_rel": str(BRIDGE_REL_PATH) if status["bridge_installed"] else None, "original_sha256": status["bridge_sha256"]}
        if entry["existed"]: orig.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(target, orig)
        manifest = {"schema_version": 1, "entries": {str(BRIDGE_REL_PATH): entry}}
    updated = {**manifest, "installed_sha256": digest, "luckyroute_repo": str(repo) if repo else None}
    try:
        atomic_write_text(manifest_path, json.dumps(updated, indent=2) + "\n", mode=0o600)
        atomic_write_text(target, shim)
    except Exception:
        if status["backup_exists"]: atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n", mode=0o600)
        else:
            manifest_path.unlink(missing_ok=True)
            if status["bridge_installed"]: orig.unlink(missing_ok=True)
        raise
    return {**check_status(omlx_dir), "status": "installed", "dry_run": False}

def uninstall_omlx_bridge(omlx_dir: Optional[Path | str] = None, dry_run: bool = False) -> Dict[str, Any]:
    status = check_status(omlx_dir)
    status["dry_run"] = dry_run
    if not status["backup_exists"]: return {**status, "status": "unmanaged_preserved" if status["bridge_installed"] else "not_installed"}
    orig = _verify_backup(status)
    if dry_run: return {**status, "status": "would_restore" if orig is not None else "would_remove"}
    target, backup = Path(status["bridge_path"]), Path(status["backup_dir"])
    if orig is None: target.unlink(); action = "removed"
    else: _restore_original(orig, target); orig.unlink(); action = "restored"
    (backup / MANIFEST_NAME).unlink()
    for d in (backup / "patches", backup):
        if not d.is_symlink() and d.is_dir() and not any(d.iterdir()): d.rmdir()
    return {"status": action, "omlx_dir": status["omlx_dir"], "bridge_path": str(target), "dry_run": False}
