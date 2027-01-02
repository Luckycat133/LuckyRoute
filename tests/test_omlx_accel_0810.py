"""Unit tests for luckyroute.omlx_accel_0810."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import types
from pathlib import Path

import pytest

from luckyroute import omlx_accel_0810 as accel


def test_is_routing_enabled_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    for off_val in ("", "off", "OFF", "none", "exact", "0", "false"):
        monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", off_val)
        assert accel.is_routing_enabled() is False

    for on_val in ("lucky_pareto_v4", "zero_shot_online", "lucky_speed_v3"):
        monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", on_val)
        assert accel.is_routing_enabled() is True


def test_safe_async_eval_ignores_graph_transform_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    called = []

    def _boom(*arrays):
        called.append(arrays)
        raise ValueError("Cannot evaluate inside compile/grad")

    fake_mx = types.SimpleNamespace(async_eval=_boom)
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    accel.safe_async_eval("arr1")
    assert called == [("arr1",)]


def test_hot_expert_seed_from_json(tmp_path: Path) -> None:
    p = tmp_path / "hot.json"
    p.write_text(
        json.dumps({
            "layers": {
                "0": [5, 1, 5],
                "language_model.layers.1.ffn.experts": [7, 8],
                "bad": [9],
            }
        }),
        encoding="utf-8",
    )
    seed = accel.HotExpertSeed.from_json(p)
    assert seed is not None
    assert seed.layers == {0: [5, 1, 5], 1: [7, 8]}


def test_install_v41_mtp_draft_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    mtp_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    mtp_mod._DRAFT_CUT = 0.6
    mtp_mod._TENSOR_UNIT_DRAFT_CUT = 0.5
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", mtp_mod)

    monkeypatch.delenv("OMLX_LR_DRAFT_CUT", raising=False)
    assert accel._install_v41_mtp_draft_cut() == 0.12
    assert mtp_mod._DRAFT_CUT == 0.12
    assert mtp_mod._TENSOR_UNIT_DRAFT_CUT == 0.5

    monkeypatch.setenv("OMLX_LR_DRAFT_CUT", "0.25")
    assert accel._install_v41_mtp_draft_cut() == 0.25
    assert mtp_mod._DRAFT_CUT == 0.25
    assert mtp_mod._TENSOR_UNIT_DRAFT_CUT == 0.25

    monkeypatch.setenv("OMLX_LR_DRAFT_CUT", "off")
    assert accel._install_v41_mtp_draft_cut() is None


def test_coalesced_preadv_empty_and_single(tmp_path: Path) -> None:
    p = tmp_path / "blob.bin"
    p.write_bytes(b"0123456789abcdef")
    assert accel.coalesced_preadv(0, []) == b""
    fd = os.open(p, os.O_RDONLY)
    try:
        assert accel.coalesced_preadv(fd, [(4, 6)]) == b"456789"
    finally:
        os.close(fd)


def test_check_hooks_cli_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(accel, "check_hooks", lambda: {"installed": True, "modules": {}})
    rc = accel.main(["--check-hooks"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["installed"] is True


def test_checkpoint_expert_store_preadv_patch(tmp_path: Path) -> None:
    blob = tmp_path / "shard.bin"
    blob.write_bytes(b"0123456789ABCDEF")
    fd = os.open(blob, os.O_RDONLY)

    class _Store:
        def __init__(self, path):
            self._fds = {Path(path): fd}

        @staticmethod
        def read(plan):
            return b""

    try:
        accel._patch_checkpoint_expert_store(_Store)
        store = _Store(blob)
        plan = types.SimpleNamespace(fd=fd, offset=4, nbytes=8)
        assert _Store.read(plan) == b"456789AB"
        assert store.read(plan) == b"456789AB"
        assert store._fds[blob] == fd
    finally:
        os.close(fd)


def test_glm5_decode_fusion_kda_512_toggle_and_transform(monkeypatch: pytest.MonkeyPatch) -> None:
    dk_mod = types.ModuleType("omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels")
    dk_mod.fused_decode_supported = lambda: False
    dk_mod.kda_decode_step = lambda *args, **kwargs: ("orig",)
    monkeypatch.setitem(sys.modules, "omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels", dk_mod)

    vendor_lang = types.ModuleType(
        "omlx.patches.mlx_vlm_glm5_next_compat.vendor.mlx_vlm.models.glm5_next.language"
    )
    vendor_lang._DECODE_FUSION = False
    monkeypatch.setitem(sys.modules, vendor_lang.__name__, vendor_lang)

    monkeypatch.setenv("OMLX_LR_GLM5_DECODE_FUSION", "1")
    monkeypatch.setenv("OMLX_LR_GLM5_KDA_512", "0")
    assert accel._install_glm5_decode_fusion() is True
    assert dk_mod.hc_defer_supported() is False
    assert dk_mod.hc_pre_fused() is None
    assert dk_mod.dsa_select_topk() is None
    assert dk_mod.kda_decode_step() is None
    assert vendor_lang._DECODE_FUSION is True

    sample_src = (
        "e += 1024\n"
        "for (int sg = 0; sg < (2 * DK) / 32; sg++) { int o = sg * 32; }\n"
        "    const int quad = int(tid) / 4;\n"
        "    const int ql = int(tid) % 4;\n"
        "    const int which = quad / DK;\n"
        "    const int i = quad % DK;\n"
        "    }\n"
        "  }\n"
        "#endif\n"
        "  if (tid < uint(TOK * DK)) {\n"
        "    const int t = int(tid) / DK;\n"
        "    const int i = int(tid) % DK;\n"
        "  }\n"
        "  for (int j = 0; j < DK / 32; j++) {\n"
        "    const int dv_idx = int(sg) + 32 * j;\n"
        "    constexpr int n_per_t = DK / 32;\n"
        "  }\n"
    )
    transformed = accel._transform_kda_source_512(sample_src)
    assert transformed is not None
    assert "e += 512" in transformed
    assert "(2 * DK) / 16" in transformed
    assert "for (int which = 0; which < 2; ++which) {" in transformed
    assert "for (int e = int(tid); e < TOK * DK; e += 512) {" in transformed
    assert "for (int j = 0; j < DK / 16; j++) {\n    const int dv_idx = int(sg) + 16 * j;" in transformed
    assert "constexpr int n_per_t = DK / 32;" in transformed
    assert accel._transform_kda_source_512("missing anchor") is None


def test_build_slot_up_source_replaces_routing() -> None:
    src = (
        "    threadgroup int chosen[8];\n"
        "    const device float* sc_b = scores + b * NE;\n"
        "    // old routing\n"
        "    const uint e = uint(chosen[slot]);\n"
    )
    out = accel._build_slot_up_source(src)
    assert "chosen[8]" not in out
    assert "in_slots[b * TOPK + slot]" in out
    assert "in_w[b * TOPK + slot]" in out


def test_glm5_lazy_compat_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    called = []

    class _MoE:
        pass

    glm_mod = types.ModuleType("mlx_vlm.models.glm5_next.language")
    glm_mod.Glm5NextMoE = _MoE
    compat_mod = types.ModuleType("omlx.patches.mlx_vlm_glm5_next_compat")

    def _apply():
        called.append(True)

    compat_mod.apply_mlx_vlm_glm5_next_compat_patch = _apply
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.glm5_next.language", glm_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.mlx_vlm_glm5_next_compat", compat_mod)

    hook = accel._install_glm5_routing("zero_shot_online", 0.15)
    assert hook == "glm5_next"
    compat_mod.apply_mlx_vlm_glm5_next_compat_patch()
    assert called == [True]
    assert getattr(_MoE, "_lr_0810_routed", False) is True


def test_attach_luckyroute_and_record_layer_miss(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    monkeypatch.setenv("OMLX_HOTROUTE_ONLINE_TARGET_MISS", "0.03")
    monkeypatch.setenv("OMLX_HOTROUTE_ONLINE_LAM_INIT", "0.60")

    recorded = []

    @dataclasses.dataclass(frozen=True)
    class _FrozenCtrlCfg:
        target_miss_rate: float = 0.1

    @dataclasses.dataclass(frozen=True)
    class _FrozenRtCfg:
        online_target_miss_rate: float = 0.1
        online_lam_miss_init: float = 0.5

    class _FakeCtrl:
        def __init__(self):
            self.cfg = _FrozenCtrlCfg(target_miss_rate=0.1)
            self.mode = "zero_shot_online"
            self.lam_miss = 0.5

    class _FakeRT:
        def __init__(self):
            self.cfg = _FrozenRtCfg()
            self.online_controller = _FakeCtrl()

        def route_speculative_batch_union(self, lid, scores, biases, mask, top_k, scale, cache_ver=0, slot_table=None):
            return [[0] * top_k], [[1.0 / top_k] * top_k]

        def record_layer_miss(self, lid, misses, total):
            recorded.append((lid, misses, total))

    fake_rt = _FakeRT()
    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (lambda *a, **kw: fake_rt, None))

    class _Cache:
        def __init__(self, num_experts=8):
            self.num_experts = num_experts
            self.hits = 2
            self.misses = 1

    class MistralLatentMoE:
        def __init__(self, cache):
            self.switch_mlp = types.SimpleNamespace(cache=cache)
            self.num_experts = 8
            self.top_k = 2
            self.routed_scaling_factor = 1.0
            self.router_biases = None

        def _route(self, router_input):
            return [[0, 1]], [[0.5, 0.5]]

        def __call__(self, router_input):
            self.switch_mlp.cache.hits += 2
            self.switch_mlp.cache.misses += 1
            return self._route(router_input)

    class _Model:
        def __init__(self, mods):
            self._mods = mods

        def named_modules(self):
            return self._mods

    c0, c1 = _Cache(8), _Cache(8)
    m0, m1 = MistralLatentMoE(c0), MistralLatentMoE(c1)
    model = _Model([("l0", m0), ("l1", m1)])

    n = accel._attach_luckyroute_to_offloaded_model(model, tmp_path)
    assert n == 2
    assert fake_rt.online_controller.cfg.target_miss_rate == 0.03
    assert fake_rt.cfg.online_target_miss_rate == 0.03
    assert fake_rt._online_lam_miss == 0.60
    assert fake_rt.online_controller.lam_miss == 0.60
    assert m0._luckyroute_layer_id == 0
    assert m1._luckyroute_layer_id == 1
    assert m0._luckyroute_next_cache is c1
    assert m1._luckyroute_next_cache is None
    assert c0._luckyroute_runtime is fake_rt

    m_mod = types.ModuleType("omlx.patches.mistral_large5.moe")
    m_mod.MistralLatentMoE = MistralLatentMoE
    monkeypatch.setitem(sys.modules, "omlx.patches.mistral_large5.moe", m_mod)
    accel._install_mistral5_routing("zero_shot_online", 0.22)

    m0([0.1, 0.2])
    assert recorded == [(0, 1, 3)]

    glm_recorded = []


def test_get_cache_slot_table_prefers_slot_cache_map(monkeypatch: pytest.MonkeyPatch) -> None:
    assert accel._get_cache_slot_table(None) is None

    slot_map = types.SimpleNamespace(shape=(64,))
    cache = types.SimpleNamespace(map=slot_map)
    assert accel._get_cache_slot_table(cache) is slot_map

    fallback_arr = types.SimpleNamespace(shape=(64,))
    cache_fn = types.SimpleNamespace(_lr_slot_table=lambda: fallback_arr)
    assert accel._get_cache_slot_table(cache_fn) is fallback_arr

    mx_arr = types.SimpleNamespace(shape=(64,))
    cache_mx = types.SimpleNamespace(_slot_table_mx=mx_arr)
    assert accel._get_cache_slot_table(cache_mx) is mx_arr


def test_glm5_exec_routed_fused_decode_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    decode_calls = []
    glu_calls = []

    class _FakeArray:
        def __init__(self, shape, dtype="float32"):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

        def __mul__(self, other):
            return self

        def sum(self, axis=-2):
            return self

        def astype(self, dtype):
            return self

    fake_mx = types.SimpleNamespace(
        take=lambda table, idx: _FakeArray(tuple(idx.shape)),
    )
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    class _Glu:
        def __call__(self, x, indices, scores=None, weighted_sum=True):
            glu_calls.append((x, indices, scores))
            return _FakeArray(x.shape, dtype=x.dtype)

    class _SwitchMLP:
        def __init__(self):
            self.calls = []

        def __call__(self, x, indices, scores=None, weighted_sum=True):
            self.calls.append((x, indices, scores))
            return _FakeArray(x.shape, dtype=x.dtype)

    class _MoE:
        def __init__(self):
            self.switch_mlp = _SwitchMLP()
            self.shared_experts = None
            self._luckyroute_layer_id = 0

        def _decode_experts(self, x, slots_idx, scores):
            decode_calls.append((x, slots_idx, scores))
            return _FakeArray(x.shape, dtype=x.dtype)

    cache = types.SimpleNamespace(
        map=_FakeArray((8,)),
        glu=_Glu(),
        hits=0,
        ensure=lambda idx: None,
    )
    x = _FakeArray((1, 2, 16), dtype="float16")
    indices = _FakeArray((1, 2, 2))
    scores = _FakeArray((1, 2, 2))

    # OMLX_LR_GLM5_DECODE_FUSION=1 with OMLX_LR_GLM5_FUSED_DECODE unset must NOT invoke _decode_experts.
    monkeypatch.setenv("OMLX_LR_GLM5_DECODE_FUSION", "1")
    monkeypatch.delenv("OMLX_LR_GLM5_FUSED_DECODE", raising=False)
    moe = _MoE()
    accel._glm5_exec_routed(moe, x, indices, scores, cache, zero_sync=False, nb=2, top_k=2)
    assert decode_calls == []
    assert len(moe.switch_mlp.calls) == 1

    # Explicit OMLX_LR_GLM5_FUSED_DECODE=1 must invoke _decode_experts.
    monkeypatch.setenv("OMLX_LR_GLM5_FUSED_DECODE", "1")
    moe2 = _MoE()
    accel._glm5_exec_routed(moe2, x, indices, scores, cache, zero_sync=False, nb=2, top_k=2)
    assert len(decode_calls) == 1
    assert moe2.switch_mlp.calls == []

    glm_recorded = []

    class _FakeArray:
        def __init__(self, shape, ndim=2, dtype="float32"):
            self.shape = shape
            self.ndim = ndim
            self.dtype = dtype

        @property
        def T(self):
            return self

        def astype(self, _dt):
            return self

        def __matmul__(self, _other):
            return self

        def reshape(self, *s):
            return _FakeArray(s, ndim=len(s), dtype=self.dtype)

        def __getitem__(self, _idx):
            return self

        def __mul__(self, _other):
            return self

        def sum(self, axis=-1):
            return self

        def __add__(self, _other):
            return self


def test_glm5_exec_routed_zero_sync_fused_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMLX_LR_GLM5_FUSED_DECODE", "1")
    ensure_calls = []
    decode_calls = []
    swapped_during_decode = []

    class _Glu:
        pass

    class _SwitchMLP:
        pass

    glu = _Glu()
    orig_sw = _SwitchMLP()
    slot_table = types.SimpleNamespace(shape=(8,))

    class _Cache:
        def __init__(self):
            self.map = slot_table
            self.glu = glu
            self.hits = 10
            self.misses = 0

        def ensure(self, indices):
            ensure_calls.append(indices)

    class _Moe:
        def __init__(self):
            self.switch_mlp = orig_sw
            self._luckyroute_layer_id = 12

        def _decode_experts(self, x, slots_idx, scores):
            decode_calls.append((x, slots_idx, scores))
            swapped_during_decode.append(self.switch_mlp is glu)
            return "fused_out"

    fake_mx = types.SimpleNamespace(
        take=lambda tbl, idx: ("taken", tbl, idx),
    )
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    moe = _Moe()
    cache = _Cache()
    x = types.SimpleNamespace(shape=(1, 4, 16), ndim=3, dtype="bfloat16")
    indices = [0, 1]
    scores = [0.5, 0.5]

    out = accel._glm5_exec_routed(moe, x, indices, scores, cache, zero_sync=True, nb=4, top_k=2)
    assert out == "fused_out"
    assert ensure_calls == []
    assert len(decode_calls) == 1
    assert swapped_during_decode == [True]
    assert moe.switch_mlp is orig_sw
    assert cache.hits == 18


def test_zero_sync_from_layer_env_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_ZERO_SYNC_FROM_LAYER", raising=False)
    assert accel._env_int("OMLX_LR_ZERO_SYNC_FROM_LAYER", -1) == -1
    monkeypatch.delenv("OMLX_LR_GLM5_FUSED_DECODE", raising=False)
    assert accel._env_bool("OMLX_LR_GLM5_FUSED_DECODE", False) is False


def test_slot_table_o1_cache_and_mistral_skip_orig_route(monkeypatch):
    class _Slots:
        def __init__(self):
            self.plan = types.SimpleNamespace(count=4)
            self.slot_of = {0: 0, 1: 1}
            self.misses = 0
            self.capacity = 4

    calls = []

    class _FakeMX:
        int32 = "int32"
        float32 = "float32"

        @staticmethod
        def array(arr, dtype=None):
            calls.append(tuple(arr))
            return ("mx", tuple(arr))

        @staticmethod
        def sigmoid(x):
            return x

    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=_FakeMX))
    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMX)
    slots = _Slots()
    accel._refresh_slot_table(slots)
    first = slots._slot_table_mx
    accel._refresh_slot_table(slots)
    assert slots._slot_table_mx is first
    assert len(calls) == 1
    slots.misses = 1
    accel._refresh_slot_table(slots)
    assert len(calls) == 2

    orig_route_called = []

    class _FakeArr:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)

        def astype(self, _dt):
            return self

        def reshape(self, *s):
            return _FakeArr(s)

    class MistralLatentMoE:
        top_k = 2
        num_experts = 4
        routed_scaling_factor = 1.0
        router_biases = None
        gate = staticmethod(lambda x: _FakeArr((1, 4)))

        def __init__(self, cache):
            self.switch_mlp = types.SimpleNamespace(cache=cache)

        def _route(self, router_input):
            orig_route_called.append(True)
            return router_input, router_input

        def __call__(self, x):
            return self._route(x)

    class _RT:
        def route_speculative_batch_union(self, lid, scores, biases, mask, top_k, scale, cache_ver=0, slot_table=None):
            return _FakeArr((1, top_k)), _FakeArr((1, top_k))

        def record_layer_miss(self, lid, misses, total):
            pass

    class _Model:
        def __init__(self, moe):
            self._moe = moe

        def named_modules(self):
            return [("layers.0.mlp", self._moe)]

    cache = types.SimpleNamespace(hits=0, misses=0, capacity=4, num_experts=4, _lr_slot_table=lambda: None)
    moe = MistralLatentMoE(cache)
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    monkeypatch.setenv("OMLX_HOTROUTE_ENABLE", "1")
    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (lambda *a: _RT(), None))
    monkeypatch.setattr(accel, "safe_async_eval", lambda *a, **kw: None)
    accel._attach_luckyroute_to_offloaded_model(_Model(moe), "/tmp/model")
    inds, weights = moe(_FakeArr((1, 4)))
    assert orig_route_called == []
    assert inds.shape == (1, 2)
    assert weights.shape == (1, 2)


def test_lr_slot_table_and_observe_online_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Cache:
        def __init__(self):
            self.map = None
            self.slot_of = {0: 2, 1: 0}
            self.misses = 0
            self.capacity = 4
            self._lr_num_experts = 4

    cache_cls = _Cache
    orig_init = _Cache.__init__
    accel._patch_generic_expert_cache(cache_cls)
    cache_cls.__init__ = orig_init

    c = _Cache()
    direct_map = types.SimpleNamespace(shape=(4,))
    c.map = direct_map
    assert c._lr_slot_table() is direct_map

    c.map = None
    fallback = c._lr_slot_table()
    assert fallback is not None

    observed = []
    recorded = []

    class _RTWithCpu:
        def _observe_cache_counters_cpu(self, lid, cache, nb, top_k):
            observed.append((lid, cache, nb, top_k))

        def record_layer_miss(self, lid, misses, total):
            recorded.append((lid, misses, total))

    rt_cpu = _RTWithCpu()
    accel._observe_online_cache(rt_cpu, 1, c, 2, 8, dh=5, dm=3)
    assert observed == [(1, c, 2, 8)]
    assert recorded == []

    class _RTFallback:
        def record_layer_miss(self, lid, misses, total):
            recorded.append((lid, misses, total))

    accel._observe_online_cache(_RTFallback(), 2, c, 1, 8, dh=5, dm=3)
    assert recorded == [(2, 3, 8)]


def test_build_zero_sync_up_source_indexes_st_mx() -> None:
    src = (
        "    out_idx[b * TOPK + j] = chosen[j];\n"
        "    const uint e = uint(chosen[slot]);\n"
    )
    out = accel._build_zero_sync_up_source(src)
    assert "out_idx[b * TOPK + j] = st_mx[chosen[j]];" in out
    assert "const uint e = uint(st_mx[chosen[slot]]);" in out


def test_fused_sigmoid_zero_sync_route_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    class _Arr:
        def __init__(self, data):
            self._np = np.asarray(data, dtype=np.float32)

        @property
        def shape(self):
            return self._np.shape

        @property
        def ndim(self):
            return self._np.ndim

        @property
        def size(self):
            return self._np.size

        def astype(self, _dt):
            return self

        def reshape(self, *s):
            if len(s) == 1 and isinstance(s[0], (tuple, list)):
                s = tuple(s[0])
            return _Arr(self._np.reshape(s))

        def __add__(self, other):
            o = other._np if isinstance(other, _Arr) else other
            return _Arr(self._np + o)

        def __sub__(self, other):
            o = other._np if isinstance(other, _Arr) else other
            return _Arr(self._np - o)

        def __mul__(self, other):
            o = other._np if isinstance(other, _Arr) else other
            return _Arr(self._np * o)

        def __truediv__(self, other):
            o = other._np if isinstance(other, _Arr) else other
            return _Arr(self._np / o)

        def __ge__(self, other):
            return _Arr(self._np >= other)

        def __neg__(self):
            return _Arr(-self._np)

        def __getitem__(self, idx):
            return _Arr(self._np[idx])

    def _sigmoid(x):
        return _Arr(1.0 / (1.0 + np.exp(-x._np)))

    def _where(cond, a, b):
        return _Arr(np.where(cond._np, a._np, b._np))

    def _argpartition(x, kth, axis=-1):
        return _Arr(np.argpartition(x._np, kth, axis=axis))

    def _take_along_axis(x, idx, axis=-1):
        return _Arr(np.take_along_axis(x._np, idx._np.astype(np.intp), axis=axis))

    def _sum(x, axis=-1, keepdims=False):
        return _Arr(np.sum(x._np, axis=axis, keepdims=keepdims))

    def _take(tbl, idx):
        return _Arr(np.take(tbl._np.astype(np.int32), idx._np.astype(np.intp)))

    fake_mx = types.SimpleNamespace(
        float32="float32",
        int32="int32",
        sigmoid=_sigmoid,
        array=lambda v, dtype=None: _Arr(v),
        where=_where,
        argpartition=_argpartition,
        take_along_axis=_take_along_axis,
        sum=_sum,
        take=_take,
    )
    monkeypatch.setitem(sys.modules, "mlx", types.SimpleNamespace(core=fake_mx))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    logits = _Arr([[2.0, 1.0, -1.0, 0.5]])
    bias = _Arr([0.0, 0.0, 0.0, 0.0])
    slot_table = _Arr([3, -1, 1, 7])
    inds, slots_idx, weights = accel._fused_sigmoid_zero_sync_route(logits, bias, slot_table, top_k=2, scale=2.0)
    assert inds.shape == (1, 2)
    assert slots_idx.shape == (1, 2)
    assert np.all(slots_idx._np >= 0)
    assert np.allclose(np.sum(weights._np, axis=-1), 2.0)


def test_glm5_mtp_marginal_and_depth_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "9")
    monkeypatch.setenv("OMLX_LR_MTP_DEPTH_FIXED", "1")
    monkeypatch.delenv("OMLX_LR_MTP_MARGINAL_MS", raising=False)

    class _FakeRT:
        pass

    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (lambda *a: _FakeRT(), None))

    class Glm5NextMoE:
        def __init__(self):
            self.switch_mlp = types.SimpleNamespace(cache=types.SimpleNamespace(count=8))
            self.gate = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(8, 16)))

    class _Model:
        def __init__(self):
            self.language_model = types.SimpleNamespace()

        def named_modules(self):
            return [("layers.0.mlp", Glm5NextMoE())]

    model = _Model()
    n = accel._attach_luckyroute_to_offloaded_model(model, tmp_path)
    assert n == 1
    assert getattr(model, "_omlx_mtp_marginal_ms") == 8.0
    assert getattr(model, "_omlx_mtp_depth") == 7
    assert getattr(model, "_omlx_mtp_depth_fixed") is True
    assert getattr(model.language_model, "_omlx_mtp_marginal_ms") == 8.0
    assert getattr(model.language_model, "_omlx_mtp_depth") == 7
    assert getattr(model.language_model, "_omlx_mtp_depth_fixed") is True


def test_mistral5_zero_sync_prepare_routes_skips_schedule_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    scheduled = []

    class _OffSwitch:
        def __init__(self, cache):
            self.cache = cache

        def prepare_routes(self, indices, scores, expert_reads=None):
            scheduled.append(indices)
            return indices, scores, None

        def __call__(self, x, indices, scores=None, weighted_sum=False):
            return x

        def _gather_slots(self, x, slots_idx):
            return ("gathered", slots_idx)

        def _weighted_sum(self, x, indices, scores, gathered):
            return ("weighted", gathered)

    cache = types.SimpleNamespace(hits=0, misses=0, capacity=4, num_experts=4, _lr_slot_table=lambda: None)
    sw = _OffSwitch(cache)

    class MistralLatentMoE:
        top_k = 2
        num_experts = 4
        routed_scaling_factor = 1.0
        router_biases = None
        gate = staticmethod(lambda x: types.SimpleNamespace(shape=(1, 4), ndim=2, astype=lambda _d: None))

        def __init__(self):
            self.switch_mlp = sw

        def _route(self, x):
            return x, x

    m_mod = types.ModuleType("omlx.patches.mistral_large5.moe")
    m_mod.MistralLatentMoE = MistralLatentMoE
    off_mod = types.ModuleType("omlx.patches.moe_expert_offload")
    off_mod.OffloadedSwitchClampedReLU2MLP = _OffSwitch
    monkeypatch.setitem(sys.modules, "omlx.patches.mistral_large5.moe", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.moe_expert_offload", off_mod)

    accel._install_mistral5_routing("zero_shot_online", None)

    inds = types.SimpleNamespace(size=4)
    slots_idx = types.SimpleNamespace(shape=(1, 2))
    sw._lr_zs_pending = (inds, slots_idx)
    out_inds, out_scores, out_slots = sw.prepare_routes(inds, "scores", None)
    assert out_inds is inds
    assert out_slots is slots_idx
    assert scheduled == []
    assert cache.hits == 4


def test_cache_ready_for_zero_sync() -> None:
    empty_cache = types.SimpleNamespace(slot_of={}, capacity=4)
    assert accel._cache_ready_for_zero_sync(empty_cache, 2) is False
    full_cache = types.SimpleNamespace(slot_of={0: 0, 1: 1, 2: 2, 3: 3}, capacity=4)
    assert accel._cache_ready_for_zero_sync(full_cache, 2) is True
    free_list_cache = types.SimpleNamespace(free=[0], slot_of={1: 0, 2: 1, 3: 2}, capacity=4)
    assert accel._cache_ready_for_zero_sync(free_list_cache, 2) is False
    assert accel._cache_ready_for_zero_sync(None, 2) is False


def test_attach_propagates_target_miss_and_lam_init(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMLX_HOTROUTE_PROFILE", "zero_shot_online")
    monkeypatch.setenv("OMLX_HOTROUTE_ONLINE_TARGET_MISS", "0.18")
    monkeypatch.setenv("OMLX_HOTROUTE_ONLINE_LAM_INIT", "1.25")

    class _FakeRT:
        def __init__(self):
            self.cfg = types.SimpleNamespace(online_target_miss_rate=0.1, online_lam_miss_init=0.0)
            self.online_controller = types.SimpleNamespace(
                cfg=types.SimpleNamespace(target_miss_rate=0.1),
                mode="zero_shot_online",
                lam_miss=0.0,
            )

    fake_rt = _FakeRT()
    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (lambda *a, **kw: fake_rt, None))

    class _Model:
        def named_modules(self):
            cache = types.SimpleNamespace(num_experts=8, hits=0, misses=0)
            mlp = types.SimpleNamespace(switch_mlp=types.SimpleNamespace(cache=cache), gate=None)
            return [("l0", mlp)]

    n = accel._attach_luckyroute_to_offloaded_model(_Model(), tmp_path)
    assert n == 1
    assert fake_rt.online_controller.cfg.target_miss_rate == 0.18
    assert fake_rt.cfg.online_target_miss_rate == 0.18
    assert fake_rt._online_lam_miss == 1.25
    assert fake_rt.cfg.online_lam_miss_init == 1.25
    assert fake_rt.online_controller.lam_miss == 1.25


def test_glm5_decode_fusion_opt_in_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    cache_cleared = []

    def _supported():
        return False

    _supported.cache_clear = lambda: cache_cleared.append(True)  # type: ignore[attr-defined]

    dk_mod = types.ModuleType("omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels")
    dk_mod.fused_decode_supported = _supported
    monkeypatch.setitem(sys.modules, "omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels", dk_mod)

    glm_mod = types.ModuleType("mlx_vlm.models.glm5_next.language")
    glm_mod._DECODE_FUSION = False
    monkeypatch.setitem(sys.modules, "mlx_vlm.models.glm5_next.language", glm_mod)

    monkeypatch.delenv("OMLX_LR_GLM5_DECODE_FUSION", raising=False)
    assert accel._install_glm5_decode_fusion() is False
    assert glm_mod._DECODE_FUSION is False
    assert cache_cleared == []

    monkeypatch.setenv("OMLX_LR_GLM5_DECODE_FUSION", "1")
    monkeypatch.delenv("OMLX_LR_GLM5_FUSED_DECODE", raising=False)
    assert accel._install_glm5_decode_fusion() is True
    assert cache_cleared == [True]
    assert sys.modules["omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels"].fused_decode_supported() is True
    assert glm_mod._DECODE_FUSION is True
    assert accel._APPLIED_STATE["glm5_decode_fusion"] is True

    decode_calls = []

    glu_calls = []

    class _Cache:
        def __init__(self):
            self.map = types.SimpleNamespace(shape=(8,))
            self.glu = lambda *a, **kw: (glu_calls.append((a, kw)), "glu_fallback")[1]
            self.hits = 0
            self.misses = 0

    class _Moe:
        def __init__(self):
            self.switch_mlp = object()
            self._luckyroute_layer_id = 4

        def _decode_experts(self, x, slots_idx, scores):
            decode_calls.append((x, slots_idx, scores))
            return "fused_from_opt_in"

    fake_mx = types.SimpleNamespace(take=lambda tbl, idx: ("taken", tbl, idx))
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    x = types.SimpleNamespace(shape=(1, 2, 8), ndim=3, dtype="bfloat16")
    out = accel._glm5_exec_routed(_Moe(), x, [0, 1], [0.5, 0.5], _Cache(), zero_sync=True, nb=2, top_k=2)
    assert out == "glu_fallback"
    assert decode_calls == []
    assert len(glu_calls) == 1

    monkeypatch.setenv("OMLX_LR_GLM5_FUSED_DECODE", "1")
    out_opt_in = accel._glm5_exec_routed(_Moe(), x, [0, 1], [0.5, 0.5], _Cache(), zero_sync=True, nb=2, top_k=2)
    assert out_opt_in == "fused_from_opt_in"
    assert len(decode_calls) == 1


def test_glm5_decode_fusion_gen14_guard_and_mlx_cache_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    dk_mod = types.ModuleType("omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels")
    dk_mod.fused_decode_supported = lambda: False
    dk_mod.hc_defer_supported = lambda *a, **kw: True
    dk_mod.hc_pre_fused = lambda *a, **kw: (1, 2, 3)
    dk_mod.dsa_select_topk = lambda *a, **kw: (4, 5)
    monkeypatch.setitem(sys.modules, "omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels", dk_mod)

    monkeypatch.setenv("OMLX_LR_GLM5_DECODE_FUSION", "1")
    assert accel._install_glm5_decode_fusion() is True
    assert dk_mod.fused_decode_supported() is True
    assert dk_mod.hc_defer_supported() is False
    assert dk_mod.hc_pre_fused() is None
    assert dk_mod.dsa_select_topk() is None

    recorded_limits: list[int] = []
    fake_mx = types.SimpleNamespace(set_cache_limit=lambda n: recorded_limits.append(n))
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setattr(accel, "_install_v41_fused_decode_moe", lambda: False)
    monkeypatch.setattr(accel, "_install_v41_mtp_draft_cut", lambda: None)

    monkeypatch.setenv("OMLX_LR_MLX_CACHE_LIMIT_MB", "1024")
    state = accel.install_patches(profile="off")
    assert recorded_limits == [1024 * 1024 * 1024]
    assert state["mlx_cache_limit_mb"] == 1024


def test_wrapped_bind_passes_resident_fraction_from_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_calls: list[tuple] = []

    def _fake_resolve_caps(model_path, arch, n_layers, n_experts, rf, floor):
        captured_calls.append((model_path, arch, n_layers, n_experts, rf, floor))
        return [172] * n_layers

    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (None, _fake_resolve_caps))
    monkeypatch.setattr(accel, "is_routing_enabled", lambda: True)
    monkeypatch.setattr(accel, "_refresh_slot_table", lambda slots: None)

    class _Plan:
        def __init__(self):
            self.layers = {0: object(), 1: object()}
            self.count = 384
            self.floor = 16
            self.capacity = 172
            self.path = "/tmp/v41"
            self._lr_0810_resolved = False
            self._layer_capacities = {}

        def bind(self, expert, prefix, capacity=None):
            return expert, types.SimpleNamespace()

    moe_offload_mod = types.SimpleNamespace(
        ExpertOffloadPlan=_Plan,
        _ExpertSlots=type("_ExpertSlots", (), {}),
    )
    assert accel._install_v41_moe_offload(moe_offload_mod) is True

    plan = _Plan()
    plan.bind(object(), "language_model.layers.0.ffn.experts")

    assert len(captured_calls) == 1
    _, _, n_layers, n_experts, rf, floor = captured_calls[0]
    assert (n_layers, n_experts, floor) == (2, 384, 16)
    assert rf == pytest.approx(172 / 384)
    assert plan._layer_capacities == {
        "language_model.layers.0.ffn.experts": 172,
        "language_model.layers.1.ffn.experts": 172,
    }


def test_v41_hot_init_deferred_load_and_forward_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMLX_LR_HOT_INIT", "1")
    monkeypatch.setenv("OMLX_LR_HOT_INIT_DEFERRED", "1")
    monkeypatch.setenv("OMLX_LR_HOT_INIT_SYNC_K", "64")
    monkeypatch.setenv("OMLX_LR_HOT_INIT_CHUNK_SIZE", "16")

    from luckyroute import omlx_accel_0810_v41 as v41_mod

    seed_calls: list[tuple[str, int, object]] = []
    monkeypatch.setattr(
        v41_mod,
        "seed_slots_v41_0810",
        lambda plan, slots, prefix, hot_ids, *, sync_k=64, async_enabled=False, executor=None, chunk_size=None: (
            seed_calls.append((prefix, sync_k, chunk_size)) or len(hot_ids)
        ),
    )

    class _Slots:
        def __init__(self, plan=None) -> None:
            self.plan = plan
            self.capacity = 64
            self.misses = 0
            self.slot_of = {}
            self.free = list(range(64))
            self._lr_hot_init_pending = False
            self._lr_0810_seeded = False

    class _Expert:
        def __init__(self, slots) -> None:
            self.slots = slots

        def __call__(self, x):
            return ("fwd", x)

    class _Plan:
        def __init__(self) -> None:
            self.layers = {0: object()}
            self.count = 128
            self.floor = 8
            self.capacity = 64
            self.path = "/tmp/v41"
            self._lr_0810_resolved = True
            self._layer_capacities = {}

        def bind(self, expert, prefix, capacity=None):
            slots = _Slots(self)
            expert.slots = slots
            return expert, slots

    loading_mod = types.ModuleType("omlx.patches.deepseek_v41.loading")
    loading_mod.load = lambda *args, **kwargs: (types.SimpleNamespace(_moe_offload_plan=args[0]), None)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.loading", loading_mod)

    moe_offload_mod = types.SimpleNamespace(
        ExpertOffloadPlan=_Plan,
        _ExpertSlots=_Slots,
        OffloadedExpert=_Expert,
    )
    monkeypatch.setattr(accel, "_load_plugin_helpers", lambda: (None, None))
    monkeypatch.setattr(accel, "is_routing_enabled", lambda: False)
    monkeypatch.setattr(accel, "_refresh_slot_table", lambda slots: None)
    monkeypatch.setattr(
        accel.HotExpertSeed,
        "from_json",
        classmethod(lambda cls, _p: accel.HotExpertSeed(layers={0: list(range(40))})),
    )

    assert accel._install_v41_moe_offload(moe_offload_mod) is True

    plan = _Plan()
    expert = _Expert(None)
    _, slots = plan.bind(expert, "language_model.layers.0.ffn.experts")
    assert seed_calls == []
    assert slots._lr_hot_init_pending is True
    assert len(plan._lr_deferred_hot_init) == 1

    # loading.load wrapper flushes deferred entries.
    model, _ = loading_mod.load(plan)
    assert model is not None
    assert seed_calls == [("language_model.layers.0.ffn.experts", 64, 16)]
    assert slots._lr_hot_init_pending is False
    assert slots._lr_0810_seeded is True

    # OffloadedExpert.__call__ fallback flushes if still pending.
    slots2 = _Slots(plan)
    slots2._lr_hot_init_pending = True
    expert2 = _Expert(slots2)
    plan._lr_deferred_hot_init = [(slots2, "language_model.layers.0.ffn.experts", [1, 2], 2)]
    out = expert2("tok")
    assert out == ("fwd", "tok")
    assert slots2._lr_hot_init_pending is False
    assert slots2._lr_0810_seeded is True


def test_mistral_offload_zero_sync_wrappers_binds_offload_switch_relu2(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_prepare_calls = []
    orig_call_calls = []

    class _OffloadSwitchReLU2:
        def __init__(self, cache) -> None:
            self.cache = cache

        def prepare_routes(self, indices, scores, expert_reads=None):
            orig_prepare_calls.append(indices)
            return indices, scores, None

        def __call__(self, x, indices, scores=None, weighted_sum=False):
            orig_call_calls.append(indices)
            return ("orig", x)

        def _gather_slots(self, x, slots_idx):
            return ("gathered", slots_idx)

        def _weighted_sum(self, x, indices, scores, gathered):
            return ("weighted", gathered)

    offload_mod = types.ModuleType("omlx.patches.moe_expert_offload")
    offload_mod.OffloadSwitchReLU2 = _OffloadSwitchReLU2
    monkeypatch.setitem(sys.modules, "omlx.patches.moe_expert_offload", offload_mod)

    accel._install_mistral_offload_zero_sync_wrappers()

    cache = types.SimpleNamespace(hits=0)
    sw = _OffloadSwitchReLU2(cache)
    inds = types.SimpleNamespace(size=4)
    slots_idx = types.SimpleNamespace(shape=(1, 2))
    sw._lr_zs_pending = (inds, slots_idx)
    out_inds, _, out_slots = sw.prepare_routes(inds, "scores", None)
    assert out_inds is inds
    assert out_slots is slots_idx
    assert orig_prepare_calls == []
    assert cache.hits == 4

    sw._lr_zs_pending = (inds, slots_idx)
    out_call = sw("x", inds, scores="scores", weighted_sum=True)
    assert out_call == ("weighted", ("gathered", slots_idx))
    assert orig_call_calls == []
    assert cache.hits == 8




