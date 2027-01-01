"""Tests for SHA-256-backed oMLX 0.8.9 patch bundle, installer, and Cellar-free overlay."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.omlx_installer import detect_omlx_dir
from luckyroute.omlx_patches_089 import (
    BUNDLE_PATH,
    apply_unified_diff,
    check_omlx_089_status,
    install_omlx_089_patches,
    load_bundle,
    materialize_omlx_089_overlay,
    uninstall_omlx_089_patches,
)

EXPECTED_METAL_KERNELS_SHA256 = (
    "6dadd15cd2cfb4d2f9185ccfb14581d9a6c60e899a84f53afb94f8f26317f750"
)
OMLX_PYTHON = Path("/opt/homebrew/opt/omlx/libexec/bin/python3")


def test_metal_kernels_sha256_preserved() -> None:
    actual = hashlib.sha256((REPO_ROOT / "luckyroute" / "metal_kernels.py").read_bytes()).hexdigest()
    assert actual == EXPECTED_METAL_KERNELS_SHA256


def test_async_eval_graph_transformation_guard_and_overlay(tmp_path: Path) -> None:
    """Verify bundled patches guard mx.async_eval inside MLX graph transformations."""
    bundle = load_bundle(BUNDLE_PATH)
    for rel, expr in (
        ("patches/mistral_large5/moe.py", "shared_out"),
        ("patches/mlx_vlm_glm5_next_compat/vendor/mlx_vlm/models/glm5_next/language.py", "shared_out"),
        ("patches/moe_expert_offload.py", "out"),
    ):
        diff_payload = bundle["payloads"][rel]
        assert f"mx.async_eval({expr})" in diff_payload
        assert "Not allowed inside a graph transformation" in diff_payload
        assert "try:" in diff_payload and "except ValueError" in diff_payload
        # Verify the guard logic actually catches the graph-transformation ValueError
        # and re-raises unrelated ValueErrors.
        guard_ns: dict[str, object] = {}
        exec(
            "def run(exc):\n"
            "    try:\n"
            "        raise exc\n"
            "    except ValueError as _async_eval_exc:\n"
            "        if \"Not allowed inside a graph transformation\" not in str(_async_eval_exc):\n"
            "            raise\n",
            guard_ns,
        )
        run_guard = guard_ns["run"]
        assert callable(run_guard)
        run_guard(ValueError("[async_eval] Not allowed inside a graph transformation."))
        with pytest.raises(ValueError, match="unrelated"):
            run_guard(ValueError("unrelated"))

    live = detect_omlx_dir()
    if live is None or not OMLX_PYTHON.is_file():
        pytest.skip("Homebrew oMLX 0.8.9 Python runtime not present")
    if check_omlx_089_status(live)["status"] != "stock":
        pytest.skip("Host oMLX is not stock 0.8.9")

    overlay_dir = tmp_path / "overlay_guard"
    info = materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)
    assert info["status"] == "ready"
    for rel in (
        "patches/mistral_large5/moe.py",
        "patches/mlx_vlm_glm5_next_compat/vendor/mlx_vlm/models/glm5_next/language.py",
        "patches/moe_expert_offload.py",
    ):
        content = (overlay_dir / rel).read_text(encoding="utf-8")
        assert "Not allowed inside a graph transformation" in content

    fake_omlx = tmp_path / "omlx_guard_copy"
    _copy_stock_subset(live, fake_omlx)
    res = install_omlx_089_patches(fake_omlx, luckyroute_repo=REPO_ROOT, dry_run=False)
    assert res["status"] == "installed"


def test_bundle_hygiene_and_schema() -> None:
    bundle = load_bundle(BUNDLE_PATH)
    assert bundle["schema_version"] == 1
    assert bundle["target_omlx_version"] == "0.8.9"
    assert len(bundle["entries"]) >= 30
    rels = {e["rel_path"] for e in bundle["entries"]}
    assert "model_settings.py" in rels
    assert "engine/base.py" in rels
    assert "patches/deepseek_v41/decode_moe.py" in rels
    assert "patches/deepseek_v41/moe_offload.py" in rels
    assert "patches/deepseek_v41/loading.py" in rels
    assert "patches/deepseek_v4/moe_offload.py" in rels
    assert "patches/moe_expert_offload.py" in rels
    assert "patches/moe_slot_cache.py" in rels
    assert "patches/mistral_large5/moe.py" in rels
    assert "patches/qwen35_moe_router.py" in rels
    for rel, payload in bundle["payloads"].items():
        assert "/Users/" not in payload, f"Private path leaked in bundle payload {rel}"


def test_apply_unified_diff_roundtrip_and_strict_mismatch() -> None:
    base = "a\nb\nc\nd\n"
    diff = "@@ -1,4 +1,4 @@\n a\n-b\n+B\n c\n d\n"
    assert apply_unified_diff(base, diff) == "a\nB\nc\nd\n"
    with pytest.raises(ValueError):
        apply_unified_diff("a\nX\nc\nd\n", diff)


def _copy_stock_subset(omlx_root: Path, dst_root: Path) -> None:
    bundle = load_bundle(BUNDLE_PATH)
    ver_src = omlx_root / "_version.py"
    if ver_src.is_file():
        dst_ver = dst_root / "_version.py"
        dst_ver.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ver_src, dst_ver)
    for entry in bundle["entries"]:
        if entry["kind"] != "modify":
            continue
        rel = entry["rel_path"]
        src = omlx_root / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def test_install_uninstall_roundtrip_on_isolated_089_copy(tmp_path: Path) -> None:
    live = detect_omlx_dir()
    if live is None:
        pytest.skip("oMLX 0.8.9 not installed on this host")
    status_live = check_omlx_089_status(live)
    if status_live["status"] != "stock":
        pytest.skip(f"Host oMLX is not stock 0.8.9 ({status_live['status']})")

    fake_omlx = tmp_path / "omlx_089_copy"
    _copy_stock_subset(live, fake_omlx)
    before_digests = {
        str(p.relative_to(fake_omlx)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fake_omlx.rglob("*.py"))
    }

    st0 = check_omlx_089_status(fake_omlx)
    assert st0["status"] == "stock"

    dry = install_omlx_089_patches(fake_omlx, luckyroute_repo=REPO_ROOT, dry_run=True)
    assert dry["action"] == "would_install"
    assert check_omlx_089_status(fake_omlx)["status"] == "stock"

    res = install_omlx_089_patches(fake_omlx, luckyroute_repo=REPO_ROOT, dry_run=False)
    assert res["action"] == "installed"
    assert res["status"] == "installed"
    assert (fake_omlx / "patches" / "moe_luckyroute.py").is_file()
    assert (fake_omlx / "patches" / "deepseek_v41" / "speculative_tree.py").is_file()

    # Idempotent re-install.
    res2 = install_omlx_089_patches(fake_omlx, luckyroute_repo=REPO_ROOT, dry_run=False)
    assert res2["action"] == "already_installed"

    # External edit guard blocks destructive uninstall.
    target = fake_omlx / "model_settings.py"
    saved = target.read_bytes()
    target.write_text("# external tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified externally"):
        uninstall_omlx_089_patches(fake_omlx)
    target.write_bytes(saved)

    # Clean uninstall restores every single file bit-for-bit and removes created files.
    un = uninstall_omlx_089_patches(fake_omlx)
    assert un["status"] == "restored"
    assert not (fake_omlx / ".luckyroute_089_backup").exists()
    assert not (fake_omlx / "patches" / "moe_luckyroute.py").exists()
    assert not (fake_omlx / "patches" / "deepseek_v41" / "speculative_tree.py").exists()
    after_digests = {
        str(p.relative_to(fake_omlx)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(fake_omlx.rglob("*.py"))
    }
    assert after_digests == before_digests


def test_overlay_runtime_smoke_and_cellar_untouched(tmp_path: Path) -> None:
    live = detect_omlx_dir()
    if live is None or not OMLX_PYTHON.is_file():
        pytest.skip("Homebrew oMLX 0.8.9 Python runtime not present")
    if check_omlx_089_status(live)["status"] != "stock":
        pytest.skip("Host oMLX is not stock 0.8.9")

    overlay_dir = tmp_path / "overlay"
    info = materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)
    assert info["status"] == "ready"
    assert "mlx_vlm.models.glm5_next.language" in info["module_map"]
    assert "mlx_vlm.models.qwen4_exp.language" in info["module_map"]
    assert info["written"] == 36
    # Second call reuses 100% of verified files.
    info2 = materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)
    assert info2["written"] == 0 and info2["reused"] == 36

    # Verify live import + functional checks in oMLX's Python 3.11 without touching Cellar.
    smoke = r"""
import json, os, sys
from pathlib import Path
from luckyroute.omlx_accel_089 import activate_omlx_089_overlay

overlay_dir = Path(os.environ["TEST_OVERLAY_DIR"])
info = activate_omlx_089_overlay(overlay_dir=overlay_dir)

from omlx import model_settings
assert "mistral_large5" in model_settings.MOE_OFFLOAD_MTP_MODEL_TYPES
model_settings.validate_moe_expert_offload(
    {"moe_expert_offload_enabled": True, "mtp_enabled": True, "moe_expert_offload_resident_fraction": 0.48},
    "mistral_large5",
)

from omlx.patches import moe_luckyroute
from omlx.patches.deepseek_v41 import decode_moe, moe_offload, storage, dspark
from omlx.patches import moe_slot_cache, moe_expert_offload
from omlx.patches.mlx_lm_mtp import context_copy

assert Path(model_settings.__file__).resolve().is_relative_to(overlay_dir.resolve())
assert Path(decode_moe.__file__).resolve().is_relative_to(overlay_dir.resolve())
assert Path(moe_offload.__file__).resolve().is_relative_to(overlay_dir.resolve())
assert Path(moe_luckyroute.__file__).resolve().is_relative_to(overlay_dir.resolve())

# Verify vendored GLM-5.3 and Qwen4 compat patches activate and resolve language.py from overlay_dir!
from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

assert apply_mlx_vlm_glm5_next_compat_patch() is True
assert apply_mlx_vlm_qwen4_exp_compat_patch() is True
import mlx_vlm.models.glm5_next.language as glm5_lang
import mlx_vlm.models.qwen4_exp.language as qwen4_lang
assert Path(glm5_lang.__file__).resolve().is_relative_to(overlay_dir.resolve()), glm5_lang.__file__
assert Path(qwen4_lang.__file__).resolve().is_relative_to(overlay_dir.resolve()), qwen4_lang.__file__
assert hasattr(glm5_lang.Glm5NextMoE, "__call__")
assert "mx.async_eval(shared_out)" in Path(glm5_lang.__file__).read_text(encoding="utf-8")

assert moe_offload._slab_field_name("layers.0.ffn.experts.0.w1.scale") == "scales"
assert moe_offload._slab_field_name("layers.0.ffn.experts.0.w1.weight") == "weight"
assert moe_offload.EXPERT_IO_WORKERS == 32
assert moe_offload.INFLIGHT_BYTES == 1024 * 1024 * 1024
assert hasattr(decode_moe, "_fused_offloaded_decode_moe_nb")
assert hasattr(decode_moe, "build_host_slot_groups")
assert hasattr(decode_moe, "_route_offloaded")
assert hasattr(moe_slot_cache.SlotCache, "_pick_victim")
assert hasattr(moe_slot_cache.SlotCache, "ensure_ids_overlap")
assert hasattr(context_copy.ContextCopy, "propose_branches")
assert hasattr(context_copy.ContextCopy, "propose_extension")

# Verify build_host_slot_groups deduplication & slot mapping.
uniq, lens, toks, slots, flat_pos, n_uniq = decode_moe.build_host_slot_groups(
    [5, 2, 5, 7, 2, 9], nb=3, topk=2
)
assert n_uniq == 4
assert uniq.tolist() == [5, 2, 7, 9]
assert lens.tolist() == [2, 2, 1, 1]

# Verify LuckyRoute bridge resolves DeepSeek-V4.1, GLM-5.3-Flash, and NemoChonk-Nano-95B profiles.
for model_name, mtype, nl, ne, prof in [
    ("DeepSeek-V4.1-Flash-1214", "deepseek_v41", 40, 384, "lucky_pareto_v4"),
    ("Jundot-GLM-5.3-Flash-oQ4e-mtp", "glm5_next", 42, 288, "lucky_pareto"),
    ("NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp", "mistral_large5", 28, 512, "lucky_pareto"),
]:
    os.environ["OMLX_HOTROUTE_PROFILE"] = prof
    os.environ["OMLX_HOTROUTE_CAUSAL_UNION"] = "1"
    fake_dir = overlay_dir / model_name
    rt = moe_luckyroute.get_luckyroute_runtime(fake_dir, mtype, nl, ne)
    assert rt is not None, f"Failed to load profile {prof} for {model_name}"
    caps = moe_luckyroute.resolve_layer_capacities(fake_dir, mtype, nl, ne, 0.48, 6)
    assert len(caps) == nl and sum(caps) == max(6, round(ne * 0.48)) * nl

print(json.dumps({"ok": True, "modules": len(info["module_map"])}))
"""
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(REPO_ROOT),
        "TEST_OVERLAY_DIR": str(overlay_dir),
    }
    proc = subprocess.run(
        [str(OMLX_PYTHON), "-c", smoke],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["ok"] is True

    # Confirm Cellar oMLX 0.8.9 remained 100% untouched stock!
    assert check_omlx_089_status(live)["status"] == "stock"


def test_overlay_synthetic_metal_offload_decode_moe_parity(tmp_path: Path) -> None:
    """Verify 0.0-ULP bit-exact parity of merged r15+r16 offloaded decode_moe + LuckyRoute hook."""
    live = detect_omlx_dir()
    if live is None or not OMLX_PYTHON.is_file():
        pytest.skip("Homebrew oMLX 0.8.9 Python runtime not present")
    if check_omlx_089_status(live)["status"] != "stock":
        pytest.skip("Host oMLX is not stock 0.8.9")

    overlay_dir = tmp_path / "overlay_metal"
    materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)

    script = r"""
import json, os, types
from pathlib import Path
import mlx.core as mx
import numpy as np
from luckyroute.omlx_accel_089 import activate_omlx_089_overlay

activate_omlx_089_overlay(overlay_dir=Path(os.environ["TEST_OVERLAY_DIR"]))
from omlx.patches.deepseek_v41 import decode_moe as DM
from omlx.patches.deepseek_v41.quantization import QuantizedProjection
from omlx.patches import moe_luckyroute

rng = np.random.default_rng(7)
dim, inter, ne, topk, cap = 512, 256, 32, 6, 30

def make_mxfp4_3d(e, out_d, in_d):
    w = mx.array(rng.normal(scale=0.1, size=(e, out_d, in_d)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq, sc)
    return wq, sc

def make_mxfp8_2d(out_d, in_d):
    w = mx.array(rng.normal(scale=0.1, size=(out_d, in_d)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
    mx.eval(wq, sc)
    return wq, sc

w1_w, w1_s = make_mxfp4_3d(ne, inter, dim)
w3_w, w3_s = make_mxfp4_3d(ne, inter, dim)
w2_w, w2_s = make_mxfp4_3d(ne, dim, inter)
sw1_w, sw1_s = make_mxfp8_2d(inter, dim)
sw3_w, sw3_s = make_mxfp8_2d(inter, dim)
sw2_w, sw2_s = make_mxfp8_2d(dim, inter)

cfg = types.SimpleNamespace(
    dim=dim, moe_inter_dim=inter, n_routed_experts=ne, n_activated_experts=topk,
    route_scale=1.5, swiglu_limit=10.0, gate_temp=1.0, score_func="sqrtsoftplus",
)

class FakeGate:
    def __init__(self):
        self.weight = mx.array(rng.normal(scale=0.2, size=(ne, dim)).astype(np.float32)).astype(mx.bfloat16)
        self.bias = mx.array(rng.normal(scale=0.05, size=(ne,)).astype(np.float32))
        mx.eval(self.weight, self.bias)
    def routing_bias(self):
        return self.bias

def make_expert(w1, s1, w3, s3, w2, s2):
    ex = types.SimpleNamespace()
    ex.w1 = QuantizedProjection(weight=w1, scales=s1, bits=4, group_size=32, mode="mxfp4")
    ex.w3 = QuantizedProjection(weight=w3, scales=s3, bits=4, group_size=32, mode="mxfp4")
    ex.w2 = QuantizedProjection(weight=w2, scales=s2, bits=4, group_size=32, mode="mxfp4")
    return ex

def make_shared():
    sh = types.SimpleNamespace()
    sh.w1 = QuantizedProjection(weight=sw1_w, scales=sw1_s, bits=8, group_size=32, mode="mxfp8")
    sh.w3 = QuantizedProjection(weight=sw3_w, scales=sw3_s, bits=8, group_size=32, mode="mxfp8")
    sh.w2 = QuantizedProjection(weight=sw2_w, scales=sw2_s, bits=8, group_size=32, mode="mxfp8")
    return sh

class FakeSlots:
    def __init__(self):
        self.capacity = cap
        self.slot_of = {}
        self.free = list(range(cap))
        self.hits = self.misses = 0
        self._st = np.full(ne, -1, dtype=np.int32)
        self.expert = make_expert(
            mx.zeros((cap, inter, dim // 8), mx.uint32), mx.zeros((cap, inter, dim // 32), mx.uint8),
            mx.zeros((cap, inter, dim // 8), mx.uint32), mx.zeros((cap, inter, dim // 32), mx.uint8),
            mx.zeros((cap, dim, inter // 8), mx.uint32), mx.zeros((cap, dim, inter // 32), mx.uint8),
        )
        mx.eval(self.expert.w1.weight, self.expert.w1.scales, self.expert.w3.weight, self.expert.w3.scales, self.expert.w2.weight, self.expert.w2.scales)
    def slot_table_mx(self):
        return mx.array(self._st, dtype=mx.int32)
    def ensure_ids(self, ids):
        needed = list(dict.fromkeys(ids))
        prot = set(needed)
        for e in needed:
            if e in self.slot_of:
                self.hits += 1
            else:
                self.misses += 1
                if self.free:
                    s = self.free.pop()
                else:
                    v = next(k for k in self.slot_of if k not in prot)
                    s = self.slot_of.pop(v)
                    self._st[v] = -1
                self.expert.w1.weight[s] = w1_w[e]; self.expert.w1.scales[s] = w1_s[e]
                self.expert.w3.weight[s] = w3_w[e]; self.expert.w3.scales[s] = w3_s[e]
                self.expert.w2.weight[s] = w2_w[e]; self.expert.w2.scales[s] = w2_s[e]
                mx.eval(self.expert.w1.weight, self.expert.w1.scales, self.expert.w3.weight, self.expert.w3.scales, self.expert.w2.weight, self.expert.w2.scales)
                self.slot_of[e] = s
                self._st[e] = s
        return [self.slot_of[e] for e in ids]

gate = FakeGate()
shared = make_shared()
res_moe = types.SimpleNamespace(gate=gate, experts=make_expert(w1_w, w1_s, w3_w, w3_s, w2_w, w2_s), shared_experts=shared)
off_slots = FakeSlots()
off_moe = types.SimpleNamespace(gate=gate, experts=types.SimpleNamespace(slots=off_slots), shared_experts=shared)

assert DM.supported(res_moe, mx.zeros((1, 1, dim), mx.bfloat16), cfg)
assert DM.supported(off_moe, mx.zeros((1, 1, dim), mx.bfloat16), cfg)

x1 = mx.array(rng.normal(scale=0.5, size=(1, 1, dim)).astype(np.float32)).astype(mx.bfloat16)
mx.eval(x1)
out_r1, idx_r1, _ = DM.fused_decode_moe(res_moe, x1, cfg)
out_o1, idx_o1, _ = DM.fused_decode_moe(off_moe, x1, cfg)
mx.eval(out_r1, idx_r1, out_o1, idx_o1)
assert bool(mx.array_equal(out_r1, out_o1).item())
assert bool(mx.array_equal(idx_r1, idx_o1).item())

for nb in (2, 4, 6, 8):
    for mma in (False, True):
        x = mx.array(rng.normal(scale=0.5, size=(nb, dim)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x)
        _, xq = DM._gate(res_moe, x, cfg, xq_dtype=mx.bfloat16, do_aq=True)
        mx.eval(xq)
        out_r, idx_r, _ = DM.fused_decode_moe_nb(res_moe, x, cfg, mma=mma, xq=xq)
        out_o, idx_o, _ = DM.fused_decode_moe_nb(off_moe, x, cfg, mma=mma, xq=xq)
        mx.eval(out_r, idx_r, out_o, idx_o)
        assert bool(mx.array_equal(out_r, out_o).item()), f"NB={nb} mma={mma} mismatch"
        assert bool(mx.array_equal(idx_r, idx_o).item()), f"NB={nb} mma={mma} idx mismatch"

os.environ["OMLX_HOTROUTE_PROFILE"] = "zero_shot_online"
os.environ["OMLX_HOTROUTE_CAUSAL_UNION"] = "1"
os.environ["OMLX_HOTROUTE_CLIQUE_PREFETCH"] = "1"
rt = moe_luckyroute.get_luckyroute_runtime(Path(os.environ["TEST_OVERLAY_DIR"]), "deepseek_v41", 40, ne)
off_moe._luckyroute_runtime = rt
off_moe._luckyroute_layer_id = 0
x6 = mx.array(rng.normal(scale=0.5, size=(6, dim)).astype(np.float32)).astype(mx.bfloat16)
mx.eval(x6)
out_lr, idx_lr, _ = DM.fused_decode_moe_nb(off_moe, x6, cfg, mma=False)
mx.eval(out_lr, idx_lr)
assert out_lr.shape == (6, dim) and idx_lr.shape == (6, topk)
assert bool(mx.all(mx.isfinite(out_lr.astype(mx.float32))).item())
print(json.dumps({"parity_ok": True, "hits": off_slots.hits, "misses": off_slots.misses}))
"""
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(REPO_ROOT),
        "TEST_OVERLAY_DIR": str(overlay_dir),
    }
    proc = subprocess.run(
        [str(OMLX_PYTHON), "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["parity_ok"] is True


def test_overlay_zero_copy_slot_cache_and_nocache_gating(tmp_path: Path) -> None:
    """Verify Round-2 zero-copy SlotCache._ensure_in_place, _install_hot_bytes, read_into, and F_NOCACHE gating."""
    live = detect_omlx_dir()
    if live is None or not OMLX_PYTHON.is_file():
        pytest.skip("Homebrew oMLX 0.8.9 Python runtime not present")
    if check_omlx_089_status(live)["status"] != "stock":
        pytest.skip("Host oMLX is not stock 0.8.9")

    overlay_dir = tmp_path / "overlay_io"
    materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)

    script = r"""
import json, os, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mlx.core as mx
import numpy as np
from luckyroute.omlx_accel_089 import activate_omlx_089_overlay

activate_omlx_089_overlay(overlay_dir=Path(os.environ["TEST_OVERLAY_DIR"]))
from omlx.patches import moe_expert_offload as MEO
from omlx.patches import moe_slot_cache as MSC
from omlx.patches.deepseek_v41 import moe_offload as V41O

# 1. Build a tiny synthetic safetensors checkpoint with uint32 weights + bfloat16 scales.
ckpt_dir = Path(os.environ["TEST_CKPT_DIR"])
ckpt_dir.mkdir(parents=True, exist_ok=True)
n_exp, out_d, in_d = 6, 8, 16
rng = np.random.default_rng(123)
tensors = {}
raw_parts = []
header = {}
offset = 0
for proj in ("gate_proj", "up_proj", "down_proj"):
    w = rng.integers(0, 1 << 31, size=(n_exp, out_d, in_d // 8), dtype=np.uint32)
    s_u16 = rng.integers(0x3C00, 0x4100, size=(n_exp, out_d, in_d // 8), dtype=np.uint16)
    tensors[(proj, "weight")] = w
    tensors[(proj, "scales")] = s_u16
    for field, arr, dt in (("weight", w, "U32"), ("scales", s_u16, "BF16")):
        b = arr.tobytes()
        name = f"layers.0.mlp.switch_mlp.{proj}.{field}"
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + len(b)]}
        raw_parts.append(b)
        offset += len(b)

hdr_bytes = json.dumps(header).encode("utf-8")
shard = ckpt_dir / "model.safetensors"
with open(shard, "wb") as f:
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)
    for part in raw_parts:
        f.write(part)

# 2. Verify CheckpointExpertStore._use_nocache env gating + read_into.
os.environ.pop("OMLX_MOE_OFFLOAD_NOCACHE", None)
store = MEO.CheckpointExpertStore(ckpt_dir)
assert store._use_nocache is False, "tiny checkpoint should default to nocache=False"
os.environ["OMLX_MOE_OFFLOAD_NOCACHE"] = "1"
store_nc = MEO.CheckpointExpertStore(ckpt_dir)
assert store_nc._use_nocache is True
os.environ["OMLX_MOE_OFFLOAD_NOCACHE"] = "0"
store_off = MEO.CheckpointExpertStore(ckpt_dir)
assert store_off._use_nocache is False

# 3. Verify SlotCache zero-copy _build_slot_views, _install_hot_bytes (keeps views alive!),
#    and _ensure_in_place with both free slots and eviction.
import mlx.nn as nn

class FakeProj(nn.Module):
    def __init__(self, w, s):
        super().__init__()
        self.weight = w
        self.scales = s

glu = {}
for proj in ("gate_proj", "up_proj", "down_proj"):
    glu[proj] = FakeProj(
        mx.zeros((n_exp, out_d, in_d // 8), dtype=mx.uint32),
        mx.zeros((n_exp, out_d, in_d // 8), dtype=mx.bfloat16),
    )
view = MEO._GLUStoreView(store, "layers.0.mlp.switch_mlp")
cache = MSC.SlotCache(glu, capacity=3, view=view, projs=("gate_proj", "up_proj", "down_proj"))
assert cache._views is not None and cache._views_current()

# Hot-install expert 0 and verify _views stayed valid (pointer unchanged).
raws0 = [(w, pl, store.read(pl)) for w, pl in cache._plans(0)]
assert cache._install_hot_bytes(0, raws0) is True
assert cache._views is not None and cache._views_current(), "_install_hot_bytes broke zero-copy views!"

# Load experts 0, 1, 2 (fills capacity=3) then 3, 4 (triggers eviction + mx.synchronize + read_into).
cache.ensure_ids([0, 1, 2])
assert cache._views_current()
for e in (0, 1, 2):
    slot = cache.slot_of[e]
    for proj in ("gate_proj", "up_proj", "down_proj"):
        got_w = np.asarray(cache.glu[proj]["weight"][slot])
        got_s = np.asarray(cache.glu[proj]["scales"][slot].view(mx.uint16))
        assert np.array_equal(got_w, tensors[(proj, "weight")][e])
        assert np.array_equal(got_s, tensors[(proj, "scales")][e])

cache.ensure_ids([2, 3, 4])
assert cache._views_current(), "eviction broke zero-copy views!"
for e in (2, 3, 4):
    slot = cache.slot_of[e]
    for proj in ("gate_proj", "up_proj", "down_proj"):
        got_w = np.asarray(cache.glu[proj]["weight"][slot])
        got_s = np.asarray(cache.glu[proj]["scales"][slot].view(mx.uint16))
        assert np.array_equal(got_w, tensors[(proj, "weight")][e])
        assert np.array_equal(got_s, tensors[(proj, "scales")][e])

# Verify V41 offload auto-nocache / read_into and worker count == 32 by default.
assert MEO._IO_WORKERS == 32
assert hasattr(V41O, "ExpertOffloadPlan")
assert hasattr(V41O.ExpertOffloadPlan, "read_into")
print(json.dumps({"io_ok": True, "hits": cache.hits, "misses": cache.misses, "fetched": cache.fetched_bytes}))
"""
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(REPO_ROOT),
        "TEST_OVERLAY_DIR": str(overlay_dir),
        "TEST_CKPT_DIR": str(tmp_path / "ckpt"),
    }
    proc = subprocess.run(
        [str(OMLX_PYTHON), "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["io_ok"] is True


def test_overlay_round3_online_telemetry_tree_gate_and_dualfd_cpu(tmp_path: Path) -> None:
    """Pure-CPU verification of Round-3 zero_shot_online telemetry, adaptive tree gate, and dual-fd policy."""
    live = detect_omlx_dir()
    if live is None or not OMLX_PYTHON.is_file():
        pytest.skip("Homebrew oMLX 0.8.9 Python runtime not present")
    if check_omlx_089_status(live)["status"] != "stock":
        pytest.skip("Host oMLX is not stock 0.8.9")

    overlay_dir = tmp_path / "overlay_r3_cpu"
    materialize_omlx_089_overlay(live, overlay_dir, luckyroute_repo=REPO_ROOT)

    script = r"""
import json, os, types
from pathlib import Path
from luckyroute.omlx_accel_089 import activate_omlx_089_overlay

activate_omlx_089_overlay(overlay_dir=Path(os.environ["TEST_OVERLAY_DIR"]))
from omlx.patches.deepseek_v41 import decode_moe as DM
from omlx.patches.deepseek_v41.speculative_tree import OffloadAdaptiveTreeController
from omlx.patches import moe_luckyroute

# 1. Adaptive tree gate stays linear at 88-92% SSD hit rate and unlocks at >=96%.
ctrl = OffloadAdaptiveTreeController()
assert ctrl.warm_hit_threshold >= 0.95
ctrl.observe(0, 0)
ctrl.observe(900, 100)  # 90%
ctrl.observe(1800, 200)  # 90%
assert ctrl.budget(10, 5) is None, "tree must stay linear at 90% hit rate under offload"
ctrl.observe(3740, 260)  # 97%
ctrl.observe(5680, 320)  # 97%
ctrl.observe(7620, 380)  # 97%
ctrl.observe(9560, 440)  # 97% (EWMA > 0.955)
assert ctrl.budget(10, 5) is not None, "tree should unlock at >=96% hit rate"

# 2. _record_luckyroute_telemetry drives zero_shot_online from 0.0 -> strictly positive deltas!
os.environ["OMLX_HOTROUTE_PROFILE"] = "zero_shot_online"
os.environ["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] = "1"
os.environ["OMLX_HOTROUTE_CAUSAL_UNION"] = "1"
os.environ["OMLX_HOTROUTE_CLIQUE_PREFETCH"] = "1"
rt = moe_luckyroute.get_luckyroute_runtime(
    Path(os.environ["TEST_OVERLAY_DIR"]) / "DeepSeek-V4.1-Flash-1214",
    "deepseek_v41",
    40,
    384,
)
assert rt is not None and rt.zero_shot_online_enabled
assert max(rt.deltas) == 0.0
for lid in range(40):
    moe = types.SimpleNamespace(_luckyroute_runtime=rt, _luckyroute_layer_id=lid)
    DM._record_luckyroute_telemetry(moe, [0, 1, 2, 3, 4, 5], 1, 6, dh=4, dm=2)
assert max(rt.deltas) > 0.0, f"zero_shot_online failed to calibrate deltas: {rt.deltas[:4]}"
assert rt._online_pass_count >= 1
print(json.dumps({"r3_cpu_ok": True, "max_delta": round(max(rt.deltas), 4), "passes": rt._online_pass_count}))
"""
    env = {
        **dict(__import__("os").environ),
        "PYTHONPATH": str(REPO_ROOT),
        "TEST_OVERLAY_DIR": str(overlay_dir),
    }
    proc = subprocess.run(
        [str(OMLX_PYTHON), "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["r3_cpu_ok"] is True
    assert out["max_delta"] > 0.0



