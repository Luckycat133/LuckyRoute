"""Unit tests for luckyroute.omlx_accel_0810_v41."""

from __future__ import annotations

import logging
import sys
import threading
import types
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from luckyroute import omlx_accel_0810_v41 as accel


class _FakeSlots:
    def __init__(self, capacity: int = 4, misses: int = 0) -> None:
        self.capacity = capacity
        self.misses = misses
        self.slot_of: dict[int, int] = {}
        self.free: list[int] = list(range(capacity))
        self._clock = 1
        self._uses: dict[int, tuple[float, int]] = {}
        self._slot_lock = threading.Lock()
        self.projs = ("w1",)
        self._views = {
            "w1": {
                "weight": (None, None, [np.zeros((2, 2), dtype=np.uint8) for _ in range(capacity)]),
            }
        }
        self._views_called = 0
        self.ensured_calls: list[list[int]] = []

    def _views_current(self) -> bool:
        self._views_called += 1
        return True

    def ensure_ids(self, ids: list[int]) -> None:
        self.ensured_calls.append(list(ids))
        for eid in ids:
            if eid in self.slot_of:
                continue
            if self.free:
                self.slot_of[eid] = self.free.pop()


class _FakeSlab:
    def __init__(self, key: str, nbytes: int = 4) -> None:
        self.key = key
        self.nbytes = nbytes


class _FakePlan:
    def __init__(self) -> None:
        self._fds = {"model.safetensors": -1}
        self.reads: list[tuple[str, int]] = []

    def slabs(self, prefix: str, proj: str, eid: int):
        return [_FakeSlab(f"{prefix}.{eid}.{proj}.weight", nbytes=4)]

    def read_into(self, slab: _FakeSlab, dst: np.ndarray) -> int:
        dst.reshape(-1)[:] = 7
        self.reads.append((slab.key, slab.nbytes))
        return slab.nbytes


def test_cached_slot_table_caches_and_invalidates() -> None:
    slots = _FakeSlots(capacity=4, misses=0)
    slots.slot_of = {2: 1, 0: 3}

    t1 = accel.cached_slot_table(slots)
    assert t1 is not None
    assert t1.tolist() == [3, -1, 1, -1]

    # Same key returns exact cached object.
    t2 = accel.cached_slot_table(slots)
    assert t2 is t1

    # Mutating misses invalidates cache.
    slots.misses = 1
    t3 = accel.cached_slot_table(slots)
    assert t3 is not t1
    assert t3.tolist() == [3, -1, 1, -1]


def test_seed_slots_v41_0810(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=accel.logger.name)

    plan = _FakePlan()
    slots0 = _FakeSlots(capacity=4, misses=0)
    seeded0 = accel.seed_slots_v41_0810(
        plan,
        slots0,
        "model.layers.0",
        [10, 11, 10, 12, 13, 14],
        sync_k=2,
        async_enabled=True,
        executor=object(),
    )
    assert seeded0 == 2
    assert slots0.ensured_calls == [[10, 11]]
    assert len(slots0.slot_of) == 2
    assert getattr(slots0, "_slot_table_mx", None) is not None
    assert any("HOT_INIT_0810 model.layers.0:" in rec.message for rec in caplog.records)

    slots39 = _FakeSlots(capacity=2, misses=0)
    seeded39 = accel.seed_slots_v41_0810(
        plan,
        slots39,
        "model.layers.39",
        [1, 2],
        sync_k=2,
        async_enabled=False,
    )
    assert seeded39 == 2
    assert slots39.ensured_calls == [[1, 2]]
    assert len(slots39.slot_of) == 2
    assert any("HOT_INIT_0810 model.layers.39:" in rec.message for rec in caplog.records)


def test_install_v41_warm_depth_patch_respects_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_MTP_DEPTH", raising=False)
    assert accel.install_v41_warm_depth_patch() is None

    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "4")
    assert accel.install_v41_warm_depth_patch() is None

    # Inject fake v41 modules.
    calls: list[int] = []

    class _FakeMixin:
        def configure_mtp(self, enabled: bool, depth: int, verify_only: bool = False):
            self._omlx_mtp_depth = depth
            self.mtp = [SimpleNamespace(confidence_head=SimpleNamespace(weight=mx.zeros((4, 4))), markov_head=SimpleNamespace(weight=mx.zeros((4, 4))))]

    class _FakeDSparkBlock:
        def queue_block(self, model, main_hidden, row, anchor, cache, depth):
            calls.append(depth)
            return (depth, model._config.dspark_block_size)

    def _proposal_hidden(model, input_ids, cache, draft_length=None):
        return (draft_length, model._config.dspark_block_size)

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    d_mod.DSparkBlock = _FakeDSparkBlock
    d_mod.proposal_hidden = _proposal_hidden

    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    m_mod.DSparkMixin = _FakeMixin

    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    f_mod.MAX_BATCH = 8

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "7")
    assert accel.install_v41_warm_depth_patch() == 7

    cfg = SimpleNamespace(dspark_block_size=5)
    model = _FakeMixin()
    model._config = cfg
    model.mtp = [SimpleNamespace(confidence_head=SimpleNamespace(weight=mx.zeros((4, 4))), markov_head=SimpleNamespace(weight=mx.zeros((4, 4))))]
    model.configure_mtp(True, 5)
    assert cfg.dspark_block_size == 7
    model.configure_mtp(False, 5)
    assert cfg.dspark_block_size == 5

    blk = _FakeDSparkBlock()
    out_depth, out_cfg_size = blk.queue_block(model, None, None, None, None, 5)
    assert out_depth == 7
    assert out_cfg_size == 7
    assert cfg.dspark_block_size == 5

    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "8")
    assert accel.install_v41_warm_depth_patch() == 7


def test_install_v41_verify_mma_patch_and_v2_bundle(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=accel.logger.name)
    monkeypatch.setenv("OMLX_LR_VERIFY_MMA", "0")
    assert accel.install_v41_verify_mma_patch() is False

    seen_calls: list[tuple[str, object, object]] = []

    def _fake_q_kv(blk, x, xq, h, cos, sin, c, mma, exact=False):
        seen_calls.append(("q_kv", mma, exact))
        return (x, xq)

    def _fake_attn_out(blk, oq, h, coef, c, tiles, mma, exact=False):
        seen_calls.append(("attn_out", tiles, mma))
        return oq

    def _fake_ffn_half(blk, normed, h, c, tiles, shape, shared):
        seen_calls.append(("ffn_half", tiles, shape))
        return (h, tiles)

    def _fake_verify_nb(blk, h, pre, caches, shareds, starts, c):
        decode_fused_mod._q_kv_mixes(blk, h, h, h, None, None, c, False, False)
        decode_fused_mod._attn_out(blk, h, h, None, c, False, False, False)
        return decode_fused_mod._ffn_half(blk, h, h, c, False, None, shareds)

    decode_fused_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    decode_fused_mod.MAX_BATCH = 8
    decode_fused_mod.DM = SimpleNamespace(MMA_MIN_BATCH=4)
    decode_fused_mod._q_kv_mixes = _fake_q_kv
    decode_fused_mod._attn_out = _fake_attn_out
    decode_fused_mod._ffn_half = _fake_ffn_half
    decode_fused_mod.decode_block_verify_nb = _fake_verify_nb

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", decode_fused_mod)

    monkeypatch.setenv("OMLX_LR_VERIFY_MMA", "1")
    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "6")
    status = accel.install_v41_v2_patches()
    assert status == {
        "warm_depth": 6,
        "verify_mma": True,
        "dspark_short_window": False,
        "dspark_gpu_sample": False,
        "dspark_expect_l0": False,
        "dspark_head_qbits": None,
    }

    blk = SimpleNamespace(_layer=0)
    h_mma = mx.zeros((1, 4, 2, 8))
    decode_fused_mod.decode_block_verify_nb(blk, h_mma, None, None, {}, 0, None)
    assert seen_calls == [
        ("q_kv", True, False),
        ("attn_out", True, True),
        ("ffn_half", True, None),
    ]
    assert any("V41_DISPATCH_CHECK: layer=0 b_n=1 r_n=4" in rec.message for rec in caplog.records)

    seen_calls.clear()
    h_scalar = mx.zeros((1, 2, 2, 8))
    decode_fused_mod.decode_block_verify_nb(blk, h_scalar, None, None, {}, 0, None)
    assert seen_calls == [
        ("q_kv", False, False),
        ("attn_out", False, False),
        ("ffn_half", False, None),
    ]

    # Permanent wrappers are installed once and not mutated per verify call.
    q_kv_wrapper = decode_fused_mod._q_kv_mixes
    attn_out_wrapper = decode_fused_mod._attn_out
    ffn_half_wrapper = decode_fused_mod._ffn_half
    assert getattr(q_kv_wrapper, "_lr_verify_mma_wrapped", False) is True
    assert getattr(attn_out_wrapper, "_lr_verify_mma_wrapped", False) is True
    assert getattr(ffn_half_wrapper, "_lr_verify_mma_wrapped", False) is True

    seen_calls.clear()
    decode_fused_mod.decode_block_verify_nb(blk, h_mma, None, None, {}, 0, None)
    assert decode_fused_mod._q_kv_mixes is q_kv_wrapper
    assert decode_fused_mod._attn_out is attn_out_wrapper
    assert decode_fused_mod._ffn_half is ffn_half_wrapper
    assert seen_calls == [
        ("q_kv", True, False),
        ("attn_out", True, True),
        ("ffn_half", True, None),
    ]

    # decode_block with _omlx_verify_exact=True also activates MMA.
    decode_block_calls: list[dict[str, object]] = []

    def _fake_decode_block(b, *args, **kwargs):
        decode_block_calls.append(kwargs)
        decode_fused_mod._q_kv_mixes(b, h_scalar, h_scalar, h_scalar, None, None, None, False, False)
        decode_fused_mod._attn_out(b, h_scalar, h_scalar, None, None, False, False, False)
        return decode_fused_mod._ffn_half(b, h_scalar, h_scalar, None, False, None, {})

    decode_fused_mod.decode_block = _fake_decode_block
    monkeypatch.delenv("OMLX_LR_VERIFY_MMA", raising=False)
    accel._V41_PATCH_STATE["verify_mma"] = False
    # Re-install on fresh mock by clearing wrapper flag on verify_nb.
    delattr(decode_fused_mod.decode_block_verify_nb, "_lr_verify_mma_wrapped")
    monkeypatch.setenv("OMLX_LR_VERIFY_MMA", "1")
    assert accel.install_v41_verify_mma_patch() is True

    seen_calls.clear()
    decode_fused_mod.decode_block(blk, _omlx_verify_exact=True)
    assert seen_calls == [
        ("q_kv", True, False),
        ("attn_out", True, True),
        ("ffn_half", True, None),
    ]


def test_v41_dspark_short_window_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_DSPARK_SHORT_WINDOW", raising=False)
    assert accel.install_v41_dspark_short_window_patch() is False

    pack_calls: list[int] = []
    nb_calls: list[tuple[int, int]] = []

    class _FakeBlock:
        def __init__(self) -> None:
            self._config = SimpleNamespace(window_size=8)

        def __call__(self, h, pre, cache):
            return ("fallback", h, pre, cache)

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    d_mod.DSparkBlock = _FakeBlock
    d_mod.pack_activation = lambda x: (pack_calls.append(1) or mx.zeros((2, 2)))

    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    f_mod.MAX_BATCH = 8
    f_mod.supported = lambda blk, cfg: True
    f_mod.draft_trig = lambda cfg, offsets, rows: ("cos", "sin")
    f_mod.draft_block_nb = lambda blk, h, pre, rings, cos, sin, cfg, shared: (
        nb_calls.append((cfg.window_size, len(rings))) or ("nb", cfg.window_size, rings)
    )

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    monkeypatch.setenv("OMLX_LR_DSPARK_SHORT_WINDOW", "1")
    assert accel.install_v41_dspark_short_window_patch() is True
    wrapped = _FakeBlock.__call__
    assert accel.install_v41_dspark_short_window_patch() is True
    assert _FakeBlock.__call__ is wrapped

    blk = _FakeBlock()
    h = mx.zeros((1, 2, 4))
    cache_item = SimpleNamespace(keys=mx.zeros((1, 1, 4, 4)), offset=3)
    res1 = blk(h, None, cache_item)
    assert res1[0] == "nb" and res1[1] == 4
    assert pack_calls == [1]

    # Cache hit on same keys/offset/length.
    res2 = blk(h, None, [cache_item])
    assert res2[0] == "nb" and res2[1] == 4
    assert pack_calls == [1]
    assert nb_calls == [(4, 1), (4, 1)]


def test_v41_dspark_gpu_sampling_and_expect_l0(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_DSPARK_GPU_SAMPLE", raising=False)
    monkeypatch.delenv("OMLX_LR_DSPARK_EXPECT_L0", raising=False)
    assert accel.install_v41_dspark_gpu_sampling_patch() is False
    assert accel.install_v41_dspark_expect_l0_patch() is False

    class _FakeMixin:
        def dspark_sample_block(self, logits, anchor, temperature, top_p, cut):
            return None

        def dspark_settle_block(self, logits, drafts, densities, temperature, top_p):
            return None

        def _start_first_layer(self, item, token, drafts):
            return None

        def _stages_decode_fused(self):
            return True

        def _first_layer_rows(self, ids, item, start):
            return ("h", "pre", "win")

    sampling_mod = types.ModuleType("omlx.patches.deepseek_v41.draft_sampling")
    sampling_mod.sample_block = lambda head, c1, c2, logits, anchor, temp, top_p, cut: ("gpu_sample", anchor)
    sampling_mod.settle_block = lambda logits, drafts, densities, temp, top_p: ("gpu_settle", drafts)

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    m_mod.DSparkMixin = _FakeMixin
    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    f_mod.MAX_BATCH = 8

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.draft_sampling", sampling_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    monkeypatch.setenv("OMLX_LR_DSPARK_GPU_SAMPLE", "1")
    monkeypatch.setenv("OMLX_LR_DSPARK_EXPECT_L0", "1")
    assert accel.install_v41_dspark_gpu_sampling_patch() is True
    assert accel.install_v41_dspark_expect_l0_patch() is True

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    inst = _FakeMixin()
    inst._config = SimpleNamespace(compress_ratios=[0])
    inst._dspark_confidence = (0.1, 0.2)
    inst.mtp = [SimpleNamespace(markov_head="mh")]

    assert inst.dspark_sample_block([mx.zeros((2,))], 7, 1.0, 0.9, 0.5) == ("gpu_sample", 7)
    assert inst.dspark_settle_block(None, [1, 2], None, 1.0, 0.9) == ("gpu_settle", [1, 2])

    class _Item:
        def __getitem__(self, idx):
            return [None, "held_kv"][idx]

        def size(self):
            return 4

    inst._start_first_layer(_Item(), 5, mx.array([6, 7]))
    started = getattr(inst, "_first_layer", None)
    assert started is not None and started[0] == "held_kv" and started[1] == 5


def test_v41_dspark_qhead_patch_draft_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_DSPARK_HEAD_QBITS", raising=False)
    assert accel.install_v41_dspark_qhead_patch() is None

    class _PackedHead:
        pass

    orig_calls: list[bool] = []

    def _orig_head_logits(head_obj, x, draft=False):
        orig_calls.append(draft)
        return mx.ones((x.shape[0], 4), dtype=mx.float32)

    head_mod = types.ModuleType("omlx.patches.deepseek_v41.head")
    head_mod.PackedHead = _PackedHead
    head_mod.head_logits = _orig_head_logits

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    d_mod.head_logits = _orig_head_logits
    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    m_mod.head_logits = _orig_head_logits
    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.head", head_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    monkeypatch.setenv("OMLX_LR_DSPARK_HEAD_QBITS", "4")
    assert accel.install_v41_dspark_qhead_patch() == 4
    assert d_mod.head_logits is head_mod.head_logits
    assert m_mod.head_logits is head_mod.head_logits

    head_obj = SimpleNamespace(weight=mx.ones((4, 64), dtype=mx.bfloat16))
    x = mx.ones((1, 64), dtype=mx.bfloat16)

    # draft=False must bypass quantized path and call orig_head_logits.
    out_exact = head_mod.head_logits(head_obj, x, draft=False)
    assert orig_calls == [False]
    assert out_exact.shape == (1, 4)

    # draft=True uses quantized path and caches on head_obj.
    out_draft = head_mod.head_logits(head_obj, x, draft=True)
    assert orig_calls == [False]
    assert out_draft.dtype == mx.float32
    assert out_draft.shape == (1, 4)
    assert hasattr(head_obj, "_lr_qhead_cache")


