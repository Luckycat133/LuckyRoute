"""CPU-only verifier for recorded omlx serving runtime and optional checkpoint digests."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "benchmarks/results/ranked_serving.json"
REQUIRED_ENGINE_FILES: tuple[str, ...] = ("decode_moe.py", "moe_offload.py", "mtp.py", "batch_generator.py")
ENGINE_SUBPATHS: dict[str, tuple[str, ...]] = {
    "decode_moe.py": ("patches/deepseek_v41/decode_moe.py",),
    "moe_offload.py": ("patches/deepseek_v41/moe_offload.py",),
    "mtp.py": ("patches/deepseek_v41/mtp.py",),
    "batch_generator.py": ("patches/mlx_lm_mtp/batch_generator.py",),
}
REQUIRED_PACKAGES: tuple[str, ...] = ("omlx", "mlx", "datasets")
MODEL_FILES: tuple[str, ...] = ("config.json", "tokenizer.json", "model.safetensors.index.json")
SCOPE_DISCLAIMER = (
    "Recorded subset only: verifies manifest versions and selected file SHA-256 "
    "digests; NOT proof of a completely identical runtime or full model weights."
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestValidationError(ValueError):
    """Raised when a manifest is missing, malformed, or lacks required digests."""


def is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _HEX64_RE.fullmatch(value) is not None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    try:
        payload = json.loads(manifest_path.read_bytes().decode("utf-8"))
    except OSError as exc:
        raise ManifestValidationError(f"manifest_read_error:{type(exc).__name__}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"manifest_parse_error:{type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise ManifestValidationError("manifest_not_object")
    manifest = payload.get("manifest", payload)
    if not isinstance(manifest, dict):
        raise ManifestValidationError("manifest_section_not_object")
    sha_map = manifest.get("sha256")
    if not isinstance(sha_map, dict):
        raise ManifestValidationError("manifest_missing_sha256")
    for name in REQUIRED_ENGINE_FILES:
        if not is_valid_sha256_hex(sha_map.get(name)):
            raise ManifestValidationError(f"invalid_manifest_digest:{name}")
    versions = manifest.get("versions")
    if not isinstance(versions, dict):
        raise ManifestValidationError("manifest_missing_versions")
    for pkg in REQUIRED_PACKAGES:
        ver = versions.get(pkg)
        if not isinstance(ver, str) or not ver.strip():
            raise ManifestValidationError(f"manifest_missing_version:{pkg}")
    return manifest


def resolve_omlx_package_root() -> Path | None:
    try:
        spec = importlib.util.find_spec("omlx")
    except Exception:
        return None
    if spec is None:
        return None
    for loc in spec.submodule_search_locations or ():
        path = Path(loc)
        if path.is_dir():
            return path.resolve()
    if spec.origin:
        origin = Path(spec.origin)
        if origin.name == "__init__.py" and origin.parent.is_dir():
            return origin.parent.resolve()
    return None


def _verify_files(
    mismatches: dict[str, dict[str, Any]],
    prefix: str,
    names: tuple[str, ...],
    sha_map: dict[str, Any],
    resolver: Any,
    *,
    require_digest: bool,
    missing_root_obs: str | None = None,
) -> int:
    matched = 0
    for name in names:
        key = f"{prefix}:{name}"
        expected = sha_map.get(name)
        if require_digest and not is_valid_sha256_hex(expected):
            mismatches[key] = {"name": key, "expected": expected, "observed": "invalid_manifest_digest"}
            continue
        if not require_digest and name not in sha_map:
            continue
        if missing_root_obs is not None:
            mismatches[key] = {"name": key, "expected": expected, "observed": missing_root_obs}
            continue
        target = resolver(name)
        if target is None or not target.is_file():
            mismatches[key] = {"name": key, "expected": expected, "observed": "missing_file"}
            continue
        try:
            observed = sha256_bytes(target.read_bytes())
        except OSError as exc:
            mismatches[key] = {"name": key, "expected": expected, "observed": f"read_error:{type(exc).__name__}"}
            continue
        if observed == expected:
            matched += 1
        else:
            mismatches[key] = {"name": key, "expected": expected, "observed": observed}
    return matched


def check_runtime_against_manifest(
    manifest: dict[str, Any],
    *,
    package_root: Path | None = None,
    versions: dict[str, str | None] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    sha_map = manifest.get("sha256") if isinstance(manifest.get("sha256"), dict) else {}
    expected_versions = manifest.get("versions") if isinstance(manifest.get("versions"), dict) else {}
    mismatches: dict[str, dict[str, Any]] = {}
    matched_count = 0
    for pkg in REQUIRED_PACKAGES:
        expected_ver = expected_versions.get(pkg)
        if versions is not None:
            observed_ver = versions.get(pkg)
        else:
            try:
                observed_ver = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                observed_ver = None
            except Exception as exc:
                observed_ver = f"error:{type(exc).__name__}"
        if isinstance(observed_ver, str) and observed_ver == expected_ver:
            matched_count += 1
        else:
            key = f"version:{pkg}"
            mismatches[key] = {"name": key, "expected": expected_ver, "observed": observed_ver}
    resolved_root = package_root if package_root is not None else (resolve_omlx_package_root() if versions is None else None)
    missing_root = "missing_package_root" if resolved_root is None else None
    matched_count += _verify_files(
        mismatches,
        "engine",
        REQUIRED_ENGINE_FILES,
        sha_map,
        lambda n: next((resolved_root / r for r in ENGINE_SUBPATHS.get(n, ()) if (resolved_root / r).is_file()), None) if resolved_root else None,
        require_digest=True,
        missing_root_obs=missing_root,
    )
    if model_dir is not None:
        matched_count += _verify_files(
            mismatches,
            "model",
            MODEL_FILES,
            sha_map,
            lambda n: model_dir / n,
            require_digest=True,
        )
    mismatch_list = [mismatches[k] for k in sorted(mismatches)]
    return {
        "ok": len(mismatch_list) == 0 and matched_count > 0,
        "scope": SCOPE_DISCLAIMER,
        "matched_count": matched_count,
        "mismatch_count": len(mismatch_list),
        "mismatches": mismatch_list,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--model-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        report = check_runtime_against_manifest(manifest, model_dir=args.model_dir)
    except ManifestValidationError as exc:
        report = {
            "ok": False,
            "scope": SCOPE_DISCLAIMER,
            "matched_count": 0,
            "mismatch_count": 1,
            "mismatches": [{"name": "manifest", "expected": "valid_manifest", "observed": str(exc)}],
        }
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
