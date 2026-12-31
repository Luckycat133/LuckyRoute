"""Tests for scripts/check_serving_runtime.py (CPU-only, no live omlx required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_serving_runtime as csr  # noqa: E402


def _write_file(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return csr.sha256_bytes(content)


def _build_fake_engine(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    pkg_root = tmp_path / "omlx"
    digests: dict[str, str] = {}
    payloads = {
        "decode_moe.py": b"def decode_moe(): return 1\n",
        "moe_offload.py": b"def offload(): return 1\n",
        "mtp.py": b"def mtp(): return 1\n",
        "batch_generator.py": b"def gen(): return 1\n",
    }
    for name, rel in csr.ENGINE_SUBPATHS.items():
        target = pkg_root / rel[0]
        digests[name] = _write_file(target, payloads[name])
    return pkg_root, digests


def _make_manifest(digests: dict[str, str], versions: dict[str, str] | None = None) -> dict:
    return {
        "versions": versions or {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"},
        "sha256": dict(digests),
    }


def test_archived_manifest_structurally_sufficient_without_live_omlx() -> None:
    manifest = csr.load_manifest(csr.DEFAULT_MANIFEST_PATH)
    for name in csr.REQUIRED_ENGINE_FILES:
        assert csr.is_valid_sha256_hex(manifest["sha256"][name])
    for pkg in csr.REQUIRED_PACKAGES:
        assert isinstance(manifest["versions"][pkg], str) and manifest["versions"][pkg]


def test_fake_engine_matching(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    manifest = _make_manifest(digests)
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
    )
    assert report["ok"] is True
    assert report["mismatch_count"] == 0
    assert report["matched_count"] == len(csr.REQUIRED_PACKAGES) + len(csr.REQUIRED_ENGINE_FILES)
    assert report["mismatches"] == []
    assert "subset" in report["scope"].lower()


def test_fake_engine_missing_file(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    (pkg_root / "patches/deepseek_v41/mtp.py").unlink()
    manifest = _make_manifest(digests)
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
    )
    assert report["ok"] is False
    assert report["mismatch_count"] == 1
    entry = report["mismatches"][0]
    assert entry["name"] == "engine:mtp.py"
    assert entry["expected"] == digests["mtp.py"]
    assert entry["observed"] == "missing_file"


def test_fake_engine_wrong_digest(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    (pkg_root / "patches/deepseek_v41/decode_moe.py").write_bytes(b"mutated")
    manifest = _make_manifest(digests)
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
    )
    assert report["ok"] is False
    assert any(m["name"] == "engine:decode_moe.py" for m in report["mismatches"])


def test_optional_model_dir_matching_and_mismatch(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    model_dir = tmp_path / "checkpoint"
    model_digests = {
        "config.json": _write_file(model_dir / "config.json", b"{}"),
        "tokenizer.json": _write_file(model_dir / "tokenizer.json", b"{}"),
        "model.safetensors.index.json": _write_file(
            model_dir / "model.safetensors.index.json", b"{}"
        ),
    }
    manifest = _make_manifest({**digests, **model_digests})
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    ok_report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
        model_dir=model_dir,
    )
    assert ok_report["ok"] is True

    (model_dir / "config.json").write_bytes(b"{\"architectures\": []}")
    bad_report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
        model_dir=model_dir,
    )
    assert bad_report["ok"] is False
    assert any(m["name"] == "model:config.json" for m in bad_report["mismatches"])


@pytest.mark.parametrize(
    "bad_digest",
    [
        "A" * 64,
        "a" * 63,
        "a" * 65,
        "g" * 64,
        None,
        123,
    ],
)
def test_invalid_manifest_digests_fail(tmp_path: Path, bad_digest: object) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    manifest = _make_manifest(digests)
    manifest["sha256"]["mtp.py"] = bad_digest
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({"manifest": manifest}), encoding="utf-8")

    with pytest.raises(csr.ManifestValidationError):
        csr.load_manifest(manifest_file)


def test_zero_matches_is_not_ok(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    manifest = _make_manifest(digests)
    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions={"omlx": "0.0.0", "mlx": "0.0.0", "datasets": "0.0.0"},
    )
    # Mutate all engine files so matched_count == 0.
    for rel in csr.ENGINE_SUBPATHS.values():
        (pkg_root / rel[0]).write_bytes(b"changed")
    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions={"omlx": "0.0.0", "mlx": "0.0.0", "datasets": "0.0.0"},
    )
    assert report["matched_count"] == 0
    assert report["ok"] is False
    assert report["mismatch_count"] == len(csr.REQUIRED_PACKAGES) + len(csr.REQUIRED_ENGINE_FILES)


def test_rejects_exact_bytes_only_under_other_architecture(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    (pkg_root / "patches/deepseek_v41/mtp.py").unlink()
    other_arch_path = pkg_root / "patches/other_arch/mtp.py"
    other_arch_path.parent.mkdir(parents=True, exist_ok=True)
    other_arch_path.write_bytes(b"def mtp(): return 1\n")
    manifest = _make_manifest(digests)
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    report = csr.check_runtime_against_manifest(
        manifest,
        package_root=pkg_root,
        versions=versions,
    )
    assert report["ok"] is False
    assert report["mismatch_count"] >= 1
    assert any(m["name"] == "engine:mtp.py" for m in report["mismatches"])


def test_model_dir_missing_metadata_fails(tmp_path: Path) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = _make_manifest(digests)
    versions = {"omlx": "0.8.6", "mlx": "0.32.5", "datasets": "5.2.0"}

    try:
        report = csr.check_runtime_against_manifest(
            manifest,
            package_root=pkg_root,
            versions=versions,
            model_dir=model_dir,
        )
    except csr.ManifestValidationError:
        return
    assert report["ok"] is False
    assert report["mismatch_count"] >= 1


def test_cli_default_stub_metadata_and_package_root_no_tmp_path_on_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pkg_root, digests = _build_fake_engine(tmp_path)
    (pkg_root / "patches/deepseek_v41/mtp.py").unlink()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps({"manifest": _make_manifest(digests)}), encoding="utf-8"
    )

    monkeypatch.setattr(csr, "DEFAULT_MANIFEST_PATH", manifest_file)
    monkeypatch.setattr(csr, "resolve_omlx_package_root", lambda: pkg_root)
    monkeypatch.setattr(
        csr.importlib.metadata,
        "version",
        _make_manifest(digests)["versions"].__getitem__,
    )

    rc = csr.main([])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc != 0
    assert payload["ok"] is False
    assert [m["name"] for m in payload["mismatches"]] == ["engine:mtp.py"]
    assert str(tmp_path) not in captured.out

