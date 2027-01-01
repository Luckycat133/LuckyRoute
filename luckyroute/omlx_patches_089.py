"""SHA-256-backed lossless Metal/hardware/I/O + LuckyRoute patcher for oMLX 0.8.9.

Supports two safe modes:
1. Cellar-independent overlay materialization (`materialize_omlx_089_overlay`) so
   accelerated oMLX 0.8.9 kernels + LuckyRoute hooks run via `omlx_accel_089`
   without modifying Homebrew Cellar files at all.
2. Reversible, SHA-256-verified in-place installation (`install_omlx_089_patches` /
   `uninstall_omlx_089_patches`) backed by `.luckyroute_089_backup/manifest.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from ._safety import atomic_write_text, read_text_bounded, reject_symlink, safe_resolve_under
from .omlx_installer import (
    DEFAULT_REPO_ROOT,
    _render_bridge_shim,
    _resolve_omlx_dir,
    _sha256_file,
    install_omlx_bridge,
    uninstall_omlx_bridge,
)

BUNDLE_PATH = Path(__file__).resolve().parent / "_omlx089_patches" / "omlx089_bundle.json.gz"
BACKUP_089_DIR_NAME = ".luckyroute_089_backup"
MANIFEST_089_NAME = "manifest.json"
TARGET_OMLX_VERSION = "0.8.9"

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_bundle(bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    """Load the compressed SHA-256-verified oMLX 0.8.9 unified diff bundle."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"oMLX 0.8.9 patch bundle not found: {bundle_path}")
    with gzip.open(bundle_path, "rb") as f:
        data = json.loads(f.read().decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Invalid oMLX 0.8.9 patch bundle schema")
    return data


def apply_unified_diff(base_text: str, diff_text: str) -> str:
    """Apply a standard unified diff strictly, verifying every context and deleted line."""
    if not diff_text:
        return base_text
    base_lines = base_text.splitlines(keepends=True)
    diff_lines = diff_text.splitlines(keepends=True)
    out: List[str] = []
    src_idx = 0
    i = 0
    n = len(diff_lines)
    while i < n and not diff_lines[i].startswith("@@ "):
        i += 1
    while i < n:
        header = diff_lines[i]
        m = _HUNK_RE.match(header)
        if m is None:
            raise ValueError(f"Malformed unified diff hunk header: {header!r}")
        old_start = int(m.group(1))
        old_count = 1 if m.group(2) is None else int(m.group(2))
        target_idx = old_start - 1 if old_count > 0 else old_start
        if target_idx < src_idx or target_idx > len(base_lines):
            raise ValueError(
                f"Hunk out of range at old_start={old_start} (src_idx={src_idx}, len={len(base_lines)})"
            )
        out.extend(base_lines[src_idx:target_idx])
        src_idx = target_idx
        i += 1
        while i < n and not diff_lines[i].startswith("@@ "):
            line = diff_lines[i]
            i += 1
            if line.startswith("\\ No newline at end of file"):
                continue
            tag = line[:1]
            payload = line[1:]
            if tag == " ":
                if src_idx >= len(base_lines) or base_lines[src_idx] != payload:
                    raise ValueError(f"Context mismatch at line {src_idx + 1}")
                out.append(base_lines[src_idx])
                src_idx += 1
            elif tag == "-":
                if src_idx >= len(base_lines) or base_lines[src_idx] != payload:
                    raise ValueError(f"Delete mismatch at line {src_idx + 1}")
                src_idx += 1
            elif tag == "+":
                out.append(payload)
            else:
                raise ValueError(f"Unexpected diff line prefix: {tag!r}")
    out.extend(base_lines[src_idx:])
    return "".join(out)


def _detect_omlx_version(root: Path) -> Optional[str]:
    ver_file = root / "_version.py"
    if not ver_file.is_file():
        return None
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', read_text_bounded(ver_file))
    return m.group(1) if m else None


def _render_patched_bytes(root: Path, entry: Dict[str, Any], payload: str) -> bytes:
    rel = entry["rel_path"]
    kind = entry["kind"]
    target = safe_resolve_under(root / rel, root)
    if kind == "create":
        result = payload.encode("utf-8")
    elif kind == "modify":
        if not target.is_file():
            raise FileNotFoundError(f"Expected base oMLX file missing: {target}")
        base_bytes = target.read_bytes()
        base_sha = _sha256_bytes(base_bytes)
        if base_sha != entry["base_sha256"]:
            raise ValueError(
                f"Base SHA-256 mismatch for {rel}: expected {entry['base_sha256'][:12]}, "
                f"found {base_sha[:12]}"
            )
        patched_text = apply_unified_diff(base_bytes.decode("utf-8"), payload)
        result = patched_text.encode("utf-8")
    else:
        raise ValueError(f"Unsupported patch kind {kind!r} for {rel}")
    actual_sha = _sha256_bytes(result)
    if actual_sha != entry["patched_sha256"]:
        raise ValueError(
            f"Patched SHA-256 mismatch for {rel}: expected {entry['patched_sha256'][:12]}, "
            f"got {actual_sha[:12]}"
        )
    return result


def check_omlx_089_status(
    omlx_dir: Optional[Path | str] = None,
    *,
    bundle_path: Path = BUNDLE_PATH,
) -> Dict[str, Any]:
    """Inspect whether an oMLX installation is stock 0.8.9, patched, or diverged."""
    root = _resolve_omlx_dir(omlx_dir)
    bundle = load_bundle(bundle_path)
    version = _detect_omlx_version(root)
    backup_dir = reject_symlink(root / BACKUP_089_DIR_NAME)
    manifest_path = reject_symlink(backup_dir / MANIFEST_089_NAME)
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(read_text_bounded(manifest_path))
        except (OSError, ValueError):
            manifest = None

    states: Dict[str, str] = {}
    counts = {"stock": 0, "patched": 0, "modified": 0, "missing": 0}
    for entry in bundle["entries"]:
        rel = entry["rel_path"]
        target = safe_resolve_under(root / rel, root)
        if not target.is_file():
            st = "stock" if entry["kind"] == "create" else "missing"
        else:
            sha = _sha256_file(target)
            if sha == entry["patched_sha256"]:
                st = "patched"
            elif entry["base_sha256"] is not None and sha == entry["base_sha256"]:
                st = "stock"
            else:
                st = "modified"
        states[rel] = st
        counts[st] += 1

    total = len(bundle["entries"])
    if counts["patched"] == total:
        overall = "installed"
    elif counts["stock"] == total:
        overall = "stock"
    else:
        overall = "partial_or_modified"

    return {
        "omlx_dir": str(root),
        "omlx_version": version,
        "target_version": bundle["target_omlx_version"],
        "status": overall,
        "total_files": total,
        "counts": counts,
        "backup_exists": manifest_path.is_file(),
        "backup_dir": str(backup_dir),
        "file_states": states,
    }


def materialize_omlx_089_overlay(
    omlx_dir: Optional[Path | str] = None,
    overlay_dir: Optional[Path | str] = None,
    *,
    luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT,
    bundle_path: Path = BUNDLE_PATH,
) -> Dict[str, Any]:
    """Materialize the 35 patched oMLX 0.8.9 modules + bridge shim into an isolated overlay.

    Reads stock Cellar files strictly read-only; never modifies `omlx_dir`.
    """
    root = _resolve_omlx_dir(omlx_dir)
    bundle = load_bundle(bundle_path)
    bundle_digest = _sha256_file(bundle_path)[:16]
    if overlay_dir is None:
        overlay_root = (
            Path(tempfile.gettempdir()) / f"luckyroute_omlx089_overlay_{bundle_digest}"
        )
    else:
        overlay_root = Path(overlay_dir).expanduser().resolve()
    overlay_root.mkdir(parents=True, exist_ok=True)

    module_map: Dict[str, str] = {}
    written = 0
    reused = 0
    for entry in bundle["entries"]:
        rel = entry["rel_path"]
        out_path = safe_resolve_under(overlay_root / rel, overlay_root)
        if out_path.is_file() and _sha256_file(out_path) == entry["patched_sha256"]:
            reused += 1
        else:
            src_target = safe_resolve_under(root / rel, root)
            if src_target.is_file() and _sha256_file(src_target) == entry["patched_sha256"]:
                patched_bytes = src_target.read_bytes()
            else:
                patched_bytes = _render_patched_bytes(root, entry, bundle["payloads"][rel])
            atomic_write_text(out_path, patched_bytes.decode("utf-8"))
            written += 1
        mod_name = "omlx." + rel[:-3].replace("/", ".")
        module_map[mod_name] = str(out_path)
        # Vendored mlx_vlm modules are imported at runtime under `mlx_vlm.*`
        # after `apply_mlx_vlm_*_compat_patch()` adds the vendor tree to __path__.
        if "/vendor/" in rel:
            vendor_rel = rel.split("/vendor/", 1)[1]
            if vendor_rel.endswith(".py"):
                module_map[vendor_rel[:-3].replace("/", ".")] = str(out_path)

    # Also materialize patches/moe_luckyroute.py bridge shim inside the overlay.
    repo = Path(luckyroute_repo).expanduser().resolve() if luckyroute_repo is not None else None
    shim_text = _render_bridge_shim(repo)
    shim_path = safe_resolve_under(overlay_root / "patches" / "moe_luckyroute.py", overlay_root)
    shim_sha = _sha256_bytes(shim_text.encode("utf-8"))
    if not (shim_path.is_file() and _sha256_file(shim_path) == shim_sha):
        atomic_write_text(shim_path, shim_text)
        written += 1
    else:
        reused += 1
    module_map["omlx.patches.moe_luckyroute"] = str(shim_path)

    return {
        "status": "ready",
        "omlx_dir": str(root),
        "overlay_dir": str(overlay_root),
        "bundle_digest": bundle_digest,
        "written": written,
        "reused": reused,
        "module_map": module_map,
    }


def install_omlx_089_patches(
    omlx_dir: Optional[Path | str] = None,
    *,
    luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT,
    dry_run: bool = False,
    bundle_path: Path = BUNDLE_PATH,
) -> Dict[str, Any]:
    """Install SHA-256-verified oMLX 0.8.9 patches + LuckyRoute bridge shim in place."""
    root = _resolve_omlx_dir(omlx_dir)
    bundle = load_bundle(bundle_path)
    status = check_omlx_089_status(root, bundle_path=bundle_path)
    if status["status"] == "installed":
        bridge = install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=dry_run)
        return {**status, "action": "already_installed", "bridge": bridge, "dry_run": dry_run}
    if status["counts"]["modified"] or status["counts"]["missing"]:
        bad = [k for k, v in status["file_states"].items() if v in ("modified", "missing")]
        raise ValueError(
            f"Refusing to patch non-stock oMLX files ({len(bad)} diverged/missing): {bad[:5]}"
        )

    # Pre-render and verify every single file in memory BEFORE touching disk.
    rendered: Dict[str, bytes] = {}
    for entry in bundle["entries"]:
        rel = entry["rel_path"]
        rendered[rel] = _render_patched_bytes(root, entry, bundle["payloads"][rel])

    if dry_run:
        bridge = install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=True)
        return {
            **status,
            "action": "would_install",
            "bridge": bridge,
            "dry_run": True,
        }

    backup_dir = reject_symlink(root / BACKUP_089_DIR_NAME)
    manifest_path = reject_symlink(backup_dir / MANIFEST_089_NAME)
    if manifest_path.exists():
        raise ValueError(f"Existing backup manifest found at {manifest_path}; uninstall first.")

    manifest_entries: Dict[str, Dict[str, Any]] = {}
    backup_dir.mkdir(parents=True, exist_ok=True)
    for entry in bundle["entries"]:
        rel = entry["rel_path"]
        target = safe_resolve_under(root / rel, root)
        if entry["kind"] == "modify":
            bpath = safe_resolve_under(backup_dir / rel, backup_dir)
            bpath.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, bpath)
            manifest_entries[rel] = {
                "kind": "modify",
                "base_sha256": entry["base_sha256"],
                "patched_sha256": entry["patched_sha256"],
                "backup_rel": rel,
            }
        else:
            manifest_entries[rel] = {
                "kind": "create",
                "base_sha256": None,
                "patched_sha256": entry["patched_sha256"],
                "backup_rel": None,
            }

    manifest = {
        "schema_version": 1,
        "target_omlx_version": bundle["target_omlx_version"],
        "bundle_sha256": _sha256_file(bundle_path),
        "entries": manifest_entries,
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n", mode=0o600)

    applied: List[str] = []
    try:
        for rel, data in rendered.items():
            target = safe_resolve_under(root / rel, root)
            atomic_write_text(target, data.decode("utf-8"))
            applied.append(rel)
    except Exception:
        # Roll back every written file cleanly.
        for rel in applied:
            entry = manifest_entries[rel]
            target = safe_resolve_under(root / rel, root)
            if entry["kind"] == "create":
                target.unlink(missing_ok=True)
            else:
                bpath = safe_resolve_under(backup_dir / entry["backup_rel"], backup_dir)
                if bpath.is_file():
                    shutil.copy2(bpath, target)
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise

    bridge = install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=False)
    after = check_omlx_089_status(root, bundle_path=bundle_path)
    return {**after, "action": "installed", "bridge": bridge, "dry_run": False}


def uninstall_omlx_089_patches(
    omlx_dir: Optional[Path | str] = None,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Restore every SHA-256-verified backup file and remove added files + bridge shim."""
    root = _resolve_omlx_dir(omlx_dir)
    backup_dir = reject_symlink(root / BACKUP_089_DIR_NAME)
    manifest_path = reject_symlink(backup_dir / MANIFEST_089_NAME)
    if not manifest_path.is_file():
        bridge = uninstall_omlx_bridge(root, dry_run=dry_run)
        return {
            "status": "not_installed",
            "omlx_dir": str(root),
            "bridge": bridge,
            "dry_run": dry_run,
        }

    manifest = json.loads(read_text_bounded(manifest_path))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Invalid oMLX 0.8.9 backup manifest")
    entries = manifest.get("entries")
    if not isinstance(entries, dict):
        raise ValueError("Missing entries in oMLX 0.8.9 backup manifest")

    # Verify every target and backup digest before mutating anything.
    for rel, info in entries.items():
        target = safe_resolve_under(root / rel, root)
        if not target.is_file() or _sha256_file(target) != info.get("patched_sha256"):
            raise ValueError(
                f"Installed file {rel} was modified externally; refusing destructive uninstall."
            )
        if info.get("kind") == "modify":
            bpath = safe_resolve_under(backup_dir / info["backup_rel"], backup_dir)
            if not bpath.is_file() or _sha256_file(bpath) != info.get("base_sha256"):
                raise ValueError(
                    f"Backup for {rel} is missing or corrupted; preserving installed files."
                )

    if dry_run:
        bridge = uninstall_omlx_bridge(root, dry_run=True)
        return {
            "status": "would_restore",
            "omlx_dir": str(root),
            "files_to_restore": len(entries),
            "bridge": bridge,
            "dry_run": True,
        }

    for rel, info in entries.items():
        target = safe_resolve_under(root / rel, root)
        if info["kind"] == "create":
            target.unlink(missing_ok=True)
        else:
            bpath = safe_resolve_under(backup_dir / info["backup_rel"], backup_dir)
            fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            os.close(fd)
            try:
                shutil.copy2(bpath, tmp)
                os.replace(tmp, target)
            finally:
                Path(tmp).unlink(missing_ok=True)

    shutil.rmtree(backup_dir)
    bridge = uninstall_omlx_bridge(root, dry_run=False)
    return {
        "status": "restored",
        "omlx_dir": str(root),
        "restored_files": len(entries),
        "bridge": bridge,
        "dry_run": False,
    }
