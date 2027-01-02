"""SHA-256-backed lossless Metal/hardware/I/O + LuckyRoute patcher for oMLX 0.8.9."""
from __future__ import annotations
import gzip, hashlib, json, os, re, shutil, tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from ._safety import atomic_write_text, read_text_bounded, reject_symlink, safe_resolve_under
from .omlx_installer import DEFAULT_REPO_ROOT, _render_bridge_shim, _resolve_omlx_dir, _sha256_file, install_omlx_bridge, uninstall_omlx_bridge

BUNDLE_PATH = Path(__file__).resolve().parent / "_omlx089_patches" / "omlx089_bundle.json.gz"
BACKUP_089_DIR_NAME, MANIFEST_089_NAME, TARGET_OMLX_VERSION = ".luckyroute_089_backup", "manifest.json", "0.8.9"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_sha256_bytes = lambda d: hashlib.sha256(d).hexdigest()

def load_bundle(bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    if not bundle_path.is_file(): raise FileNotFoundError(f"oMLX 0.8.9 patch bundle not found: {bundle_path}")
    with gzip.open(bundle_path, "rb") as f: data = json.loads(f.read().decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1: raise ValueError("Invalid oMLX 0.8.9 patch bundle schema")
    return data

def apply_unified_diff(base_text: str, diff_text: str) -> str:
    if not diff_text: return base_text
    base_lines, diff_lines = base_text.splitlines(keepends=True), diff_text.splitlines(keepends=True)
    out, src_idx, i, n = [], 0, 0, len(diff_lines)
    while i < n and not diff_lines[i].startswith("@@ "): i += 1
    while i < n:
        m = _HUNK_RE.match(diff_lines[i])
        if m is None: raise ValueError(f"Malformed unified diff hunk header: {diff_lines[i]!r}")
        old_start, old_cnt = int(m.group(1)), (1 if m.group(2) is None else int(m.group(2)))
        target_idx = old_start - 1 if old_cnt > 0 else old_start
        if target_idx < src_idx or target_idx > len(base_lines): raise ValueError(f"Hunk out of range at old_start={old_start}")
        out.extend(base_lines[src_idx:target_idx]); src_idx = target_idx; i += 1
        while i < n and not diff_lines[i].startswith("@@ "):
            line = diff_lines[i]; i += 1
            if line.startswith("\\ No newline at end of file"): continue
            tag, payload = line[:1], line[1:]
            if tag == " ":
                if src_idx >= len(base_lines) or base_lines[src_idx] != payload: raise ValueError(f"Context mismatch at line {src_idx + 1}")
                out.append(base_lines[src_idx]); src_idx += 1
            elif tag == "-":
                if src_idx >= len(base_lines) or base_lines[src_idx] != payload: raise ValueError(f"Delete mismatch at line {src_idx + 1}")
                src_idx += 1
            elif tag == "+": out.append(payload)
            else: raise ValueError(f"Unexpected diff line prefix: {tag!r}")
    out.extend(base_lines[src_idx:])
    return "".join(out)

def _detect_omlx_version(root: Path) -> Optional[str]:
    vf = root / "_version.py"
    if not vf.is_file(): return None
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', read_text_bounded(vf))
    return m.group(1) if m else None

def _render_patched_bytes(root: Path, entry: Dict[str, Any], payload: str) -> bytes:
    rel, kind = entry["rel_path"], entry["kind"]
    target = safe_resolve_under(root / rel, root)
    if kind == "create": result = payload.encode("utf-8")
    elif kind == "modify":
        if not target.is_file(): raise FileNotFoundError(f"Expected base oMLX file missing: {target}")
        base_bytes = target.read_bytes()
        if _sha256_bytes(base_bytes) != entry["base_sha256"]: raise ValueError(f"Base SHA-256 mismatch for {rel}")
        result = apply_unified_diff(base_bytes.decode("utf-8"), payload).encode("utf-8")
    else: raise ValueError(f"Unsupported patch kind {kind!r} for {rel}")
    if _sha256_bytes(result) != entry["patched_sha256"]: raise ValueError(f"Patched SHA-256 mismatch for {rel}")
    return result

def check_omlx_089_status(omlx_dir: Optional[Path | str] = None, *, bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    root, bundle = _resolve_omlx_dir(omlx_dir), load_bundle(bundle_path)
    backup_dir, manifest_path = reject_symlink(root / BACKUP_089_DIR_NAME), reject_symlink(reject_symlink(root / BACKUP_089_DIR_NAME) / MANIFEST_089_NAME)
    states, counts = {}, {"stock": 0, "patched": 0, "modified": 0, "missing": 0}
    for entry in bundle["entries"]:
        rel, target = entry["rel_path"], safe_resolve_under(root / entry["rel_path"], root)
        if not target.is_file(): st = "stock" if entry["kind"] == "create" else "missing"
        else:
            sha = _sha256_file(target)
            st = "patched" if sha == entry["patched_sha256"] else ("stock" if entry["base_sha256"] is not None and sha == entry["base_sha256"] else "modified")
        states[rel] = st; counts[st] += 1
    total = len(bundle["entries"])
    overall = "installed" if counts["patched"] == total else ("stock" if counts["stock"] == total else "partial_or_modified")
    return {"omlx_dir": str(root), "omlx_version": _detect_omlx_version(root), "target_version": bundle["target_omlx_version"], "status": overall, "total_files": total, "counts": counts, "backup_exists": manifest_path.is_file(), "backup_dir": str(backup_dir), "file_states": states}

def materialize_omlx_089_overlay(omlx_dir: Optional[Path | str] = None, overlay_dir: Optional[Path | str] = None, *, luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT, bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    root, bundle = _resolve_omlx_dir(omlx_dir), load_bundle(bundle_path)
    digest = _sha256_file(bundle_path)[:16]
    overlay_root = (Path(tempfile.gettempdir()) / f"luckyroute_omlx089_overlay_{digest}") if overlay_dir is None else Path(overlay_dir).expanduser().resolve()
    overlay_root.mkdir(parents=True, exist_ok=True)
    module_map, written, reused = {}, 0, 0
    for entry in bundle["entries"]:
        rel = entry["rel_path"]
        out_path = safe_resolve_under(overlay_root / rel, overlay_root)
        if out_path.is_file() and _sha256_file(out_path) == entry["patched_sha256"]: reused += 1
        else:
            src_target = safe_resolve_under(root / rel, root)
            patched_bytes = src_target.read_bytes() if (src_target.is_file() and _sha256_file(src_target) == entry["patched_sha256"]) else _render_patched_bytes(root, entry, bundle["payloads"][rel])
            atomic_write_text(out_path, patched_bytes.decode("utf-8")); written += 1
        module_map["omlx." + rel[:-3].replace("/", ".")] = str(out_path)
        if "/vendor/" in rel and (vr := rel.split("/vendor/", 1)[1]).endswith(".py"): module_map[vr[:-3].replace("/", ".")] = str(out_path)
    repo = Path(luckyroute_repo).expanduser().resolve() if luckyroute_repo is not None else None
    shim_text, shim_path = _render_bridge_shim(repo), safe_resolve_under(overlay_root / "patches/moe_luckyroute.py", overlay_root)
    if not (shim_path.is_file() and _sha256_file(shim_path) == _sha256_bytes(shim_text.encode("utf-8"))): atomic_write_text(shim_path, shim_text); written += 1
    else: reused += 1
    module_map["omlx.patches.moe_luckyroute"] = str(shim_path)
    return {"status": "ready", "omlx_dir": str(root), "overlay_dir": str(overlay_root), "bundle_digest": digest, "written": written, "reused": reused, "module_map": module_map}

def install_omlx_089_patches(omlx_dir: Optional[Path | str] = None, *, luckyroute_repo: Optional[Path | str] = DEFAULT_REPO_ROOT, dry_run: bool = False, bundle_path: Path = BUNDLE_PATH) -> Dict[str, Any]:
    root, bundle = _resolve_omlx_dir(omlx_dir), load_bundle(bundle_path)
    status = check_omlx_089_status(root, bundle_path=bundle_path)
    if status["status"] == "installed": return {**status, "action": "already_installed", "bridge": install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=dry_run), "dry_run": dry_run}
    if status["counts"]["modified"] or status["counts"]["missing"]:
        bad = [k for k, v in status["file_states"].items() if v in ("modified", "missing")]
        raise ValueError(f"Refusing to patch non-stock oMLX files ({len(bad)} diverged/missing): {bad[:5]}")
    rendered = {e["rel_path"]: _render_patched_bytes(root, e, bundle["payloads"][e["rel_path"]]) for e in bundle["entries"]}
    if dry_run: return {**status, "action": "would_install", "bridge": install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=True), "dry_run": True}
    backup_dir = reject_symlink(root / BACKUP_089_DIR_NAME); manifest_path = reject_symlink(backup_dir / MANIFEST_089_NAME)
    if manifest_path.exists(): raise ValueError(f"Existing backup manifest found at {manifest_path}; uninstall first.")
    backup_dir.mkdir(parents=True, exist_ok=True); manifest_entries = {}
    for entry in bundle["entries"]:
        rel, target = entry["rel_path"], safe_resolve_under(root / entry["rel_path"], root)
        if entry["kind"] == "modify":
            bpath = safe_resolve_under(backup_dir / rel, backup_dir); bpath.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(target, bpath)
            manifest_entries[rel] = {"kind": "modify", "base_sha256": entry["base_sha256"], "patched_sha256": entry["patched_sha256"], "backup_rel": rel}
        else: manifest_entries[rel] = {"kind": "create", "base_sha256": None, "patched_sha256": entry["patched_sha256"], "backup_rel": None}
    atomic_write_text(manifest_path, json.dumps({"schema_version": 1, "target_omlx_version": bundle["target_omlx_version"], "bundle_sha256": _sha256_file(bundle_path), "entries": manifest_entries}, indent=2) + "\n", mode=0o600)
    applied = []
    try:
        for rel, data in rendered.items(): atomic_write_text(safe_resolve_under(root / rel, root), data.decode("utf-8")); applied.append(rel)
    except Exception:
        for rel in applied:
            entry, target = manifest_entries[rel], safe_resolve_under(root / rel, root)
            if entry["kind"] == "create": target.unlink(missing_ok=True)
            elif (bp := safe_resolve_under(backup_dir / entry["backup_rel"], backup_dir)).is_file(): shutil.copy2(bp, target)
        shutil.rmtree(backup_dir, ignore_errors=True); raise
    bridge = install_omlx_bridge(root, luckyroute_repo=luckyroute_repo, dry_run=False)
    return {**check_omlx_089_status(root, bundle_path=bundle_path), "action": "installed", "bridge": bridge, "dry_run": False}

def uninstall_omlx_089_patches(omlx_dir: Optional[Path | str] = None, *, dry_run: bool = False) -> Dict[str, Any]:
    root = _resolve_omlx_dir(omlx_dir)
    backup_dir, manifest_path = reject_symlink(root / BACKUP_089_DIR_NAME), reject_symlink(reject_symlink(root / BACKUP_089_DIR_NAME) / MANIFEST_089_NAME)
    if not manifest_path.is_file(): return {"status": "not_installed", "omlx_dir": str(root), "bridge": uninstall_omlx_bridge(root, dry_run=dry_run), "dry_run": dry_run}
    manifest = json.loads(read_text_bounded(manifest_path))
    entries = manifest.get("entries") if isinstance(manifest, dict) and manifest.get("schema_version") == 1 else None
    if not isinstance(entries, dict): raise ValueError("Invalid oMLX 0.8.9 backup manifest")
    for rel, info in entries.items():
        target = safe_resolve_under(root / rel, root)
        if not target.is_file() or _sha256_file(target) != info.get("patched_sha256"): raise ValueError(f"Installed file {rel} was modified externally")
        if info.get("kind") == "modify":
            bp = safe_resolve_under(backup_dir / info["backup_rel"], backup_dir)
            if not bp.is_file() or _sha256_file(bp) != info.get("base_sha256"): raise ValueError(f"Backup for {rel} is missing or corrupted")
    if dry_run: return {"status": "would_restore", "omlx_dir": str(root), "files_to_restore": len(entries), "bridge": uninstall_omlx_bridge(root, dry_run=True), "dry_run": True}
    for rel, info in entries.items():
        target = safe_resolve_under(root / rel, root)
        if info["kind"] == "create": target.unlink(missing_ok=True)
        else:
            bp = safe_resolve_under(backup_dir / info["backup_rel"], backup_dir)
            fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent); os.close(fd)
            try: shutil.copy2(bp, tmp); os.replace(tmp, target)
            finally: Path(tmp).unlink(missing_ok=True)
    shutil.rmtree(backup_dir)
    return {"status": "restored", "omlx_dir": str(root), "restored_files": len(entries), "bridge": uninstall_omlx_bridge(root, dry_run=False), "dry_run": False}
