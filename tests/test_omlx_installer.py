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


def test_generated_shim_routes_and_conserves_slots(tmp_path, monkeypatch):
    """Execute the generated source using only CPU arrays and a tiny local profile."""
    import runpy
    import numpy as np

    omlx = _make_fake_omlx(tmp_path)
    (omlx / "patches/moe_expert_offload.py").write_text(
        "from .moe_luckyroute import get_luckyroute_runtime, resolve_layer_capacities\n"
    )
    result = install_omlx_bridge(omlx)
    assert result["bridge_ownership"] == "managed"
    assert result["host_bridge_references"] == ["get_luckyroute_runtime", "resolve_layer_capacities"]
    bridge = runpy.run_path(result["bridge_path"])
    runtime = bridge["get_luckyroute_runtime"]
    resolve = bridge["resolve_layer_capacities"]
    model = tmp_path / "tiny"
    local = model / "luckyroute"
    local.mkdir(parents=True)
    doc = {
        "model_type": "tiny_moe", "n_layers": 3, "n_experts": 8, "topk": 2,
        "profiles": {"active": {
            "batch_union": True, "deltas": [1, 1, 1], "caps": [8, 5, 3],
            "spec_anchor_scale": 1.0, "spec_pos_slope": 0, "use_head2": False,
        }},
    }
    profile = local / "profiles.json"
    profile.write_text(json.dumps(doc))
    for flag in ("PROFILES_JSON", "HEAD2_WEIGHTS", "USE_CAPS", "ZERO_SHOT_ONLINE", "ENTROPY_GATE", "ELASTIC_K"):
        monkeypatch.delenv(f"OMLX_HOTROUTE_{flag}", raising=False)
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "active")
    monkeypatch.setenv("OMLX_HOTROUTE_CAUSAL_UNION", "1")
    monkeypatch.setenv("OMLX_HOTROUTE_PREFILL_BYPASS_NB", "2")
    args = (model, "tiny-moe_text", 3, 8)
    rt = runtime(*args)
    assert rt.cfg.causal_batch_union and rt.cfg.prefill_bypass_threshold == 2
    assert rt.model_type == "tiny-moe_text"
    slots = np.array([0, 1] + [-1] * 6, np.int32)
    rows = np.array([[1.5, 1, 1.08] + [0.1] * 5, [1.5, 1, 4] + [0.1] * 5], np.float32)
    ids, _ = rt.route_softmax(0, rows, slots, 2)
    assert ids.tolist() == [[0, 1], [2, 0]]
    for fraction in (0.1, 0.48, 0.5, 0.72, 0.96):
        caps = resolve(*args, fraction, 2)
        assert sum(caps) == max(2, round(fraction * 8)) * 3
        assert min(caps) >= 2 and max(caps) <= 8
        assert caps[0] >= caps[1] >= caps[2]
    assert resolve(*args, 0.5, 2) != [4, 4, 4]
    monkeypatch.setenv("OMLX_HOTROUTE_USE_CAPS", "0")
    assert resolve(*args, 0.5, 2) == [4, 4, 4]
    monkeypatch.delenv("OMLX_HOTROUTE_USE_CAPS")
    for wrong in ((model, "other", 3, 8), (model, args[1], 3, 7), (model, args[1], 4, 8)):
        assert runtime(*wrong) is None
        assert resolve(*wrong, 0.5, 2) == [4] * wrong[2]
    doc["profiles"]["active"]["deltas"] = [1]
    profile.write_text(json.dumps(doc))
    assert runtime(*args) is None
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILES_JSON", str(tmp_path / "missing.json"))
    assert runtime(*args) is None
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    assert runtime(*args).zero_shot_online_enabled
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "off")
    assert runtime(*args) is None


def test_native_bridge_and_unmanaged_files_are_preserved(tmp_path):
    omlx = _make_fake_omlx(tmp_path)
    target = omlx / "patches/moe_luckyroute.py"
    native = (
        "def get_luckyroute_runtime(*args): return None\n"
        "def resolve_layer_capacities(*args): return []\n"
        "def effective_bias(*args): return None\n"
    )
    target.write_text(native)
    for dry_run in (True, False):
        assert install_omlx_bridge(omlx, dry_run=dry_run)["status"] == "native_preserved"
        assert uninstall_omlx_bridge(omlx, dry_run=dry_run)["status"] == "unmanaged_preserved"
        assert target.read_text() == native
        assert not (omlx / ".luckyroute_backup").exists()


def test_missing_native_helper_is_reported_without_partial_install(tmp_path):
    omlx = _make_fake_omlx(tmp_path)
    (omlx / "patches/qwen35_moe_router.py").write_text(
        "from . import moe_luckyroute as alias\n"
        "def route(*args): return alias.route_softmax(*args)\n"
    )
    result = install_omlx_bridge(omlx)
    assert result["status"] == "unsupported_host_hooks"
    assert result["unsupported_by_shim"] == ["route_softmax"]
    assert not (omlx / "patches/moe_luckyroute.py").exists()
    assert not (omlx / ".luckyroute_backup").exists()


@pytest.mark.parametrize("change", ["target", "backup", "deleted", "manifest", "traversal"])
def test_modified_installation_or_backup_cannot_overwrite_files(tmp_path, change):
    omlx = _make_fake_omlx(tmp_path, with_existing_bridge=True)
    result = install_omlx_bridge(omlx)
    target = Path(result["bridge_path"])
    directory = omlx / ".luckyroute_backup"
    backup = directory / "patches/moe_luckyroute.py"
    manifest = directory / "manifest.json"
    if change == "target":
        target.write_text("# host upgrade\n")
    elif change == "backup":
        backup.write_text("# changed backup\n")
    elif change == "deleted":
        backup.unlink()
    elif change == "manifest":
        manifest.write_text("{}")
    else:
        data = json.loads(manifest.read_text())
        data["entries"]["patches/moe_luckyroute.py"]["backup_rel"] = "../other.py"
        manifest.write_text(json.dumps(data))
    before = target.read_bytes()
    for fn in (install_omlx_bridge, uninstall_omlx_bridge):
        with pytest.raises(ValueError):
            fn(omlx)
        assert target.read_bytes() == before
        assert manifest.is_file()


def test_uninstall_leaves_non_owned_files_and_failed_install_rolls_back(tmp_path, monkeypatch):
    from luckyroute import omlx_installer as installer

    omlx = _make_fake_omlx(tmp_path, with_existing_bridge=True)
    target = omlx / "patches/moe_luckyroute.py"
    before = target.read_bytes()
    original_write = installer.atomic_write_text

    def fail_shim(path, text, **kwargs):
        if path == target.resolve():
            raise OSError("simulated failure")
        return original_write(path, text, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(installer, "atomic_write_text", fail_shim)
        with pytest.raises(OSError):
            install_omlx_bridge(omlx)
    assert target.read_bytes() == before
    assert check_status(omlx)["backup_exists"] is False
    install_omlx_bridge(omlx)
    user_file = omlx / ".luckyroute_backup/note.md"
    user_file.write_text("preserve this")
    uninstall_omlx_bridge(omlx)
    assert target.read_bytes() == before
    assert user_file.read_text() == "preserve this"
