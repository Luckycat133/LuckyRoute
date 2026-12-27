"""Tests for luckyroute.omlx_installer using a temporary fake oMLX directory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.cli import main as cli_main
from luckyroute.omlx_installer import (
    PATCH_TARGETS,
    check_status,
    detect_omlx_dir,
    install_omlx_bridge,
    uninstall_omlx_bridge,
)


def _make_fake_omlx(tmp_path: Path, *, with_existing_bridge: bool = False) -> Path:
    omlx_dir = tmp_path / "omlx"
    patches_dir = omlx_dir / "patches"
    patches_dir.mkdir(parents=True)

    for rel in PATCH_TARGETS:
        target = patches_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# stub {rel}\n", encoding="utf-8")

    if with_existing_bridge:
        (patches_dir / "moe_luckyroute.py").write_text(
            "def get_luckyroute_runtime(): return 'original'\n",
            encoding="utf-8",
        )
    return omlx_dir


def test_check_status_targets_and_uninstalled(tmp_path: Path) -> None:
    omlx_dir = _make_fake_omlx(tmp_path)
    st = check_status(omlx_dir)
    assert st["bridge_installed"] is False
    assert st["backup_exists"] is False
    for rel in PATCH_TARGETS:
        assert st["patch_targets"][rel] is True


def test_install_idempotency_and_backup_preservation(tmp_path: Path) -> None:
    omlx_dir = _make_fake_omlx(tmp_path, with_existing_bridge=True)
    orig_bridge = omlx_dir / "patches" / "moe_luckyroute.py"
    orig_content = orig_bridge.read_text(encoding="utf-8")

    res1 = install_omlx_bridge(omlx_dir, luckyroute_repo=REPO_ROOT)
    assert res1["status"] == "installed"
    assert res1["backup_exists"] is True

    backup_bridge = omlx_dir / ".luckyroute_backup" / "patches" / "moe_luckyroute.py"
    assert backup_bridge.is_file()
    assert backup_bridge.read_text(encoding="utf-8") == orig_content

    manifest_path = omlx_dir / ".luckyroute_backup" / "manifest.json"
    manifest_before = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_before["entries"]["patches/moe_luckyroute.py"]["existed"] is True

    # Re-running is idempotent and does not clobber the original backup.
    res2 = install_omlx_bridge(omlx_dir, luckyroute_repo=REPO_ROOT)
    assert res2["status"] == "already_installed"
    assert backup_bridge.read_text(encoding="utf-8") == orig_content

    # Shim exposes expected functions.
    shim_text = orig_bridge.read_text(encoding="utf-8")
    assert "def get_luckyroute_runtime(" in shim_text
    assert "def resolve_layer_capacities(" in shim_text
    assert "OMLX_HOTROUTE_REPO" in shim_text


def test_uninstall_restores_original_and_removes_when_absent(tmp_path: Path) -> None:
    # Case 1: original existed -> restored
    omlx_orig = _make_fake_omlx(tmp_path / "case1", with_existing_bridge=True)
    orig_text = (omlx_orig / "patches" / "moe_luckyroute.py").read_text(encoding="utf-8")
    install_omlx_bridge(omlx_orig, luckyroute_repo=REPO_ROOT)
    un1 = uninstall_omlx_bridge(omlx_orig)
    assert un1["status"] == "restored"
    assert (omlx_orig / "patches" / "moe_luckyroute.py").read_text(encoding="utf-8") == orig_text
    assert not (omlx_orig / ".luckyroute_backup").exists()

    # Case 2: no original -> removed
    omlx_new = _make_fake_omlx(tmp_path / "case2", with_existing_bridge=False)
    install_omlx_bridge(omlx_new, luckyroute_repo=REPO_ROOT)
    assert (omlx_new / "patches" / "moe_luckyroute.py").is_file()
    un2 = uninstall_omlx_bridge(omlx_new)
    assert un2["status"] == "removed"
    assert not (omlx_new / "patches" / "moe_luckyroute.py").exists()
    assert not (omlx_new / ".luckyroute_backup").exists()


def test_cli_install_check_dry_run_and_uninstall(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    omlx_dir = _make_fake_omlx(tmp_path)

    cli_main(["install-omlx", "--omlx-pkg-dir", str(omlx_dir), "--check"])
    out = json.loads(capsys.readouterr().out)
    assert out["bridge_installed"] is False

    cli_main(["install-omlx", "--omlx-pkg-dir", str(omlx_dir), "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "would_install"
    assert not (omlx_dir / "patches" / "moe_luckyroute.py").exists()

    cli_main(["install-omlx", "--omlx-pkg-dir", str(omlx_dir)])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "installed"

    cli_main(["uninstall-omlx", "--omlx-pkg-dir", str(omlx_dir), "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "would_remove"
    assert (omlx_dir / "patches" / "moe_luckyroute.py").is_file()

    cli_main(["uninstall-omlx", "--omlx-pkg-dir", str(omlx_dir)])
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "removed"


def test_detect_omlx_dir_explicit(tmp_path: Path) -> None:
    omlx_dir = _make_fake_omlx(tmp_path)
    assert detect_omlx_dir(omlx_dir) == omlx_dir.resolve()
    assert detect_omlx_dir(tmp_path / "does_not_exist") is None


def test_check_status_autodetect_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    omlx_dir = _make_fake_omlx(tmp_path)
    monkeypatch.setattr("luckyroute.omlx_installer.detect_omlx_dir", lambda _=None: omlx_dir)
    st = check_status(None)
    assert st["omlx_dir"] == str(omlx_dir.resolve())
    assert st["bridge_installed"] is False
