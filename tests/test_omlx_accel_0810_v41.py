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

    # Plan count expands table to (384,) and invalidates cache on change.
    slots.plan = SimpleNamespace(count=384)
    t4 = accel.cached_slot_table(slots)
    assert t4 is not None
    assert t4.shape == (384,)
    assert t4[0].item() == 3
    assert t4[2].item() == 1
    assert t4[1].item() == -1
    assert t4[3].item() == -1
    assert t4[383].item() == -1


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
        "dspark_short_queue": False,
        "dspark_copies_follow": False,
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


def test_v41_dspark_copies_follow_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_LR_DSPARK_COPIES_FOLLOW", raising=False)
    assert accel.install_v41_dspark_copies_follow_patch() is False

    class _FakeMixin:
        @property
        def _omlx_mtp_copies_follow_block(self) -> bool:
            return False

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    m_mod.DSparkMixin = _FakeMixin
    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    monkeypatch.setenv("OMLX_LR_DSPARK_COPIES_FOLLOW", "1")
    assert accel.install_v41_dspark_copies_follow_patch() is True
    prop_before = _FakeMixin._omlx_mtp_copies_follow_block
    assert accel.install_v41_dspark_copies_follow_patch() is True
    assert _FakeMixin._omlx_mtp_copies_follow_block is prop_before

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    assert _FakeMixin()._omlx_mtp_copies_follow_block is True
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert _FakeMixin()._omlx_mtp_copies_follow_block is False


def test_v41_dspark_short_queue_gpu_bit_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-NAX 3-stage Metal kernel parity, zero host sync, and commit ring."""
    monkeypatch.setenv("OMLX_LR_DSPARK_SHORT_QUEUE", "1")

    captured_meta: list[mx.array] = []
    captured_wi: list[mx.array] = []
    captured_cos_sin: list[tuple[mx.array, mx.array]] = []
    orig_queue_calls: list[tuple[int, int]] = []
    pack_calls: list[int] = []
    commit_calls: list[int] = []

    mx.random.seed(123)

    n_heads = 8
    head_dim = 32
    rope_head_dim = 8
    pack_width = head_dim

    class _GuardedRow:
        def __init__(self, val: int) -> None:
            self._val = int(val)
            self.shape = ()

        def reshape(self, _shape):
            return self

        def astype(self, _dtype):
            return mx.array(self._val, dtype=mx.int32)

        def item(self):
            raise AssertionError("host sync!")

        def tolist(self):
            raise AssertionError("host sync!")

        def __int__(self):
            raise AssertionError("host sync!")

    class _FakeStage:
        def __init__(self) -> None:
            self._config = SimpleNamespace(
                window_size=512,
                n_heads=n_heads,
                head_dim=head_dim,
                rope_head_dim=rope_head_dim,
            )
            self.norm = object()
            self.attn_norm = object()
            self.confidence_head = SimpleNamespace(split=lambda h: (h, h))
            self.attn = SimpleNamespace(
                attn_sink=mx.random.normal((n_heads,), dtype=mx.float32),
                context_rows=lambda proj, start: mx.random.normal(
                    (1, int(proj.shape[1]), pack_width), dtype=mx.float32
                ),
            )

    class _FakeDSparkBlock:
        def __init__(self) -> None:
            self.main_proj = lambda h: h
            self.main_norm = lambda h: h

        def queue_block(self, model, main_hidden, row, anchor, cache, depth):
            orig_queue_calls.append((int(main_hidden.shape[1]), int(depth)))
            return ("fallback", None, None)

    class _FakeMixin:
        def dspark_commit_block(self, draft_cache, count):
            commit_calls.append(int(count))
            for item in draft_cache:
                item.offset += int(count)
                extra = mx.random.normal((1, 1, int(count), pack_width), dtype=mx.float32)
                item.keys = mx.concatenate([item.keys, extra], axis=2)

    attn_scores_bq = mx.fast.metal_kernel(
        name="lr_v12_attn_scores_bq",
        input_names=["q", "win", "pooled", "wi", "ci", "meta", "scalep"],
        output_names=["scores", "bmax"],
        source=r"""
            uint tid = thread_position_in_threadgroup.x;
            uint b = threadgroup_position_in_grid.y;
            uint REQ = threadgroup_position_in_grid.z;
            uint nbmax = uint(meta[REQ * 9 + 7]);
            uint NB = uint(meta[REQ * 9 + 4]);
            if (b >= NB) return;
            uint w_eff = uint(meta[REQ * 9 + 0]);
            uint span_max = uint(wi_shape[0]);
            uint win_rows = uint(win_shape[0]);
            uint head = tid / 64;
            uint lane = tid % 64;
            if (head >= H) return;
            uint pos = b * 64 + lane;
            float sc = -1e9f;
            if (pos < w_eff && pos < span_max) {
                int ridx = wi[pos];
                if (ridx >= 0 && uint(ridx) < win_rows) {
                    float acc = 0.0f;
                    for (uint d = 0; d < D; ++d) {
                        acc += q[(REQ * H + head) * D + d] * win[uint(ridx) * D + d];
                    }
                    sc = acc * scalep[0];
                }
            }
            uint out_idx = (REQ * H + head) * nbmax * 64 + b * 64 + lane;
            scores[out_idx] = sc;
            if (lane == 0) {
                float m = sc;
                for (uint j = 1; j < 64; ++j) {
                    uint pos_j = b * 64 + j;
                    float v = -1e9f;
                    if (pos_j < w_eff && pos_j < span_max) {
                        int ridx_j = wi[pos_j];
                        if (ridx_j >= 0 && uint(ridx_j) < win_rows) {
                            float acc_j = 0.0f;
                            for (uint d = 0; d < D; ++d) {
                                acc_j += q[(REQ * H + head) * D + d] * win[uint(ridx_j) * D + d];
                            }
                            v = acc_j * scalep[0];
                        }
                    }
                    if (v > m) m = v;
                }
                bmax[REQ * H * nbmax + head * NB + b] = m;
            }
        """,
    )

    attn_pv_bq = mx.fast.metal_kernel(
        name="lr_v12_attn_pv_bq",
        input_names=["win", "pooled", "wi", "ci", "meta", "scores", "bmax"],
        output_names=["pv", "den"],
        source=r"""
            uint tid = thread_position_in_threadgroup.x;
            uint b = threadgroup_position_in_grid.y;
            uint REQ = threadgroup_position_in_grid.z;
            uint nbmax = uint(meta[REQ * 9 + 7]);
            uint NB = uint(meta[REQ * 9 + 4]);
            if (b >= NB) return;
            uint w_eff = uint(meta[REQ * 9 + 0]);
            uint span_max = uint(wi_shape[0]);
            uint win_rows = uint(win_shape[0]);
            uint head = tid / D;
            uint d = tid % D;
            if (head >= H) return;
            float m = bmax[REQ * H * nbmax + head * NB + b];
            float acc = 0.0f;
            float den_acc = 0.0f;
            for (uint j = 0; j < 64; ++j) {
                uint pos = b * 64 + j;
                if (pos < w_eff && pos < span_max) {
                    int ridx = wi[pos];
                    if (ridx >= 0 && uint(ridx) < win_rows) {
                        float sc = scores[(REQ * H + head) * nbmax * 64 + b * 64 + j];
                        float w = exp(sc - m);
                        acc += w * win[uint(ridx) * D + d];
                        if (d == 0) den_acc += w;
                    }
                }
            }
            pv[(REQ * H + head) * nbmax * D + b * D + d] = acc;
            if (d == 0) {
                den[REQ * H * nbmax + head * NB + b] = den_acc;
            }
        """,
    )

    o_merge_bq = mx.fast.metal_kernel(
        name="lr_v12_o_merge_bq",
        input_names=["pv", "den", "bmax", "attn_sink", "meta", "cos", "sin"],
        output_names=["out"],
        source=r"""
            uint tid = thread_position_in_threadgroup.x;
            uint REQ = threadgroup_position_in_grid.y;
            if (tid >= NH * HD) return;
            uint head = tid / HD;
            uint d = tid % HD;
            uint nb = uint(meta[REQ * 9 + 4]);
            uint nbmax = uint(meta[REQ * 9 + 7]);
            float gmax = attn_sink[head];
            for (uint b = 0; b < nb && b < nbmax; ++b) {
                float bm = bmax[REQ * NH * nbmax + head * nb + b];
                if (bm > gmax) gmax = bm;
            }
            float total_den = exp(attn_sink[head] - gmax);
            float total_num = 0.0f;
            for (uint b = 0; b < nb && b < nbmax; ++b) {
                float bm = bmax[REQ * NH * nbmax + head * nb + b];
                float scale = exp(bm - gmax);
                total_num += pv[(REQ * NH + head) * nbmax * HD + b * HD + d] * scale;
                total_den += den[REQ * NH * nbmax + head * nb + b] * scale;
            }
            float denom = (total_den > 0.0f) ? total_den : 1.0f;
            out[REQ * NH * HD + head * HD + d] = total_num / denom;
        """,
    )

    def _dl_kernel(name: str):
        if name == "attn_scores_bq":
            def _run_scores(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
                captured_meta.append(inputs[5])
                captured_wi.append(inputs[3])
                return attn_scores_bq(
                    inputs=inputs,
                    template=template,
                    grid=grid,
                    threadgroup=threadgroup,
                    output_shapes=output_shapes,
                    output_dtypes=output_dtypes,
                )
            return _run_scores
        if name == "attn_pv_bq":
            def _run_pv(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
                return attn_pv_bq(
                    inputs=inputs,
                    template=template,
                    grid=grid,
                    threadgroup=threadgroup,
                    output_shapes=output_shapes,
                    output_dtypes=output_dtypes,
                )
            return _run_pv
        if name == "o_merge_bq":
            def _run_merge(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
                captured_cos_sin.clear()
                captured_cos_sin.append((inputs[5], inputs[6]))
                return o_merge_bq(
                    inputs=inputs,
                    template=template,
                    grid=grid,
                    threadgroup=threadgroup,
                    output_shapes=output_shapes,
                    output_dtypes=output_dtypes,
                )
            return _run_merge
        raise AssertionError(f"unexpected kernel {name}")

    def _ref_dspark_forward(q, win, wi, meta, attn_sink, cos, sin, nbmax_host):
        b_n, h_n, d_n = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        scalep = mx.array([d_n**-0.5], dtype=mx.float32)
        pooled = mx.zeros((1,), dtype=mx.uint8)
        ci = mx.zeros((1,), dtype=mx.int32)
        tmpl = [("D", d_n), ("H", h_n), ("WIS", 0)]
        grid = (h_n // 8 * 1024, nbmax_host, b_n)
        s, bmax = attn_scores_bq(
            inputs=[q, win, pooled, wi, ci, meta, scalep],
            template=tmpl,
            grid=grid,
            threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h_n * nbmax_host * 64,), (b_n * h_n * nbmax_host,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        pv, den = attn_pv_bq(
            inputs=[win, pooled, wi, ci, meta, s, bmax],
            template=tmpl,
            grid=grid,
            threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h_n * nbmax_host * d_n,), (b_n * h_n * nbmax_host,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return o_merge_bq(
            inputs=[pv, den, bmax, attn_sink, meta, cos, sin],
            template=[("NH", h_n), ("HD", d_n), ("RD", rope_head_dim), ("TPG", 1024)],
            grid=((h_n * d_n // 32 + 31) // 32 * 1024, b_n, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h_n * d_n,)],
            output_dtypes=[mx.float32],
        )[0].reshape(b_n, h_n * d_n)

    current_q_holder: list[mx.array] = []
    current_packed_holder: list[tuple[mx.array, mx.array]] = []
    current_block_holder: list[mx.array] = []

    def _pack_activation(x):
        pack_calls.append(1)
        rows_n = int(x.shape[0])
        out = mx.random.normal((rows_n, pack_width), dtype=mx.float32)
        current_packed_holder.append((x, out))
        return out

    d_mod = types.ModuleType("omlx.patches.deepseek_v41.dspark")
    d_mod.DSparkBlock = _FakeDSparkBlock
    d_mod.pack_activation = _pack_activation
    d_mod._block_input = lambda model, anchor, depth: (
        mx.random.normal((1, depth, n_heads * head_dim), dtype=mx.float32),
        mx.random.normal((1, depth, n_heads * head_dim), dtype=mx.float32),
    )
    d_mod.head_logits = lambda head, x, draft=True: x

    m_mod = types.ModuleType("omlx.patches.deepseek_v41.mtp")
    m_mod.DSparkMixin = _FakeMixin

    def _q_kv_mixes(stage, x, xq, h1, cos, sin, c, mma, exact):
        depth_n = int(h1.shape[1])
        q = mx.random.normal((depth_n, n_heads, head_dim), dtype=mx.float32)
        current_q_holder.clear()
        current_q_holder.append(q)
        packed_blk = mx.random.normal((depth_n, pack_width), dtype=mx.float32)
        current_block_holder.clear()
        current_block_holder.append(packed_blk)
        return (
            q,
            None,
            packed_blk,
            None,
        )

    f_mod = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    f_mod.MAX_BATCH = 8
    f_mod.supported = lambda stage, cfg: True
    f_mod.tensor_unit_rows = lambda proj, h: h
    f_mod.draft_trig = lambda cfg, offsets, rows: (
        mx.random.normal((rows + 8, rope_head_dim), dtype=mx.float32),
        mx.random.normal((rows + 8, rope_head_dim), dtype=mx.float32),
    )
    f_mod._arange_i32 = lambda n: mx.arange(n, dtype=mx.int32)
    f_mod._dummy = lambda dt: mx.zeros((1,), dtype=dt)
    f_mod._const = lambda vals: mx.array(vals, dtype=mx.float32)
    f_mod._aq_dtype = lambda: mx.float32
    f_mod._residual = lambda h, pre, shared: h
    f_mod._turn = lambda norm, h, c: (h, h, h)
    f_mod._q_kv_mixes = _q_kv_mixes
    f_mod._attn_out = lambda stage, oq, h1, coef, c, tiles, mma, exact: (oq, h1)
    f_mod._ffn_half = lambda stage, oq, h1, c, mma, shape, shared: (oq, None)
    f_mod.residual_of = lambda h, s: h
    f_mod._expand = lambda h, c: (h, h, None)
    f_mod._normed = lambda norm, h, s, c: (h,)
    f_mod._norm_quant = lambda x: (x,)
    f_mod.DM = SimpleNamespace(use_mma=lambda t_n: False)
    f_mod.DN = SimpleNamespace(
        nax_enabled=lambda: False,
        sparse_attention_supported=lambda nh, hd: False,
        ATTN_BLOCK_KEYS=64,
        sparse_attention_nax=None,
    )
    f_mod.DL = SimpleNamespace(kernel=_dl_kernel)

    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.dspark", d_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.mtp", m_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", f_mod)

    assert accel.install_v41_dspark_short_queue_patch() is True

    cfg = SimpleNamespace(
        window_size=512,
        dspark_block_size=8,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
    )
    model = _FakeMixin()
    model._config = cfg
    stage = _FakeStage()
    model.mtp = [stage]
    model.head = object()
    anchor = mx.array([7], dtype=mx.int32)

    blk = _FakeDSparkBlock()
    for win_len in (17, 64, 127, 300):
        for rows in (1, 4, 8):
            row_samples = list(range(rows)) if (win_len == 64 and rows == 4) else (0, rows // 2, rows - 1)
            for depth in (1, 3, 5, 7):
                for row_idx in row_samples:
                    cache_item = SimpleNamespace(
                        keys=mx.random.normal((1, 1, win_len, pack_width), dtype=mx.float32),
                        offset=win_len,
                    )
                    h = mx.random.normal((1, rows, n_heads * head_dim), dtype=mx.float32)
                    captured_meta.clear()
                    captured_wi.clear()
                    current_packed_holder.clear()
                    q_logits, q_conf, _ = blk.queue_block(
                        model, h, _GuardedRow(row_idx), anchor, [cache_item], depth
                    )
                    assert len(captured_meta) == 1
                    meta_np = np.array(captured_meta[0])
                    wi_np = np.array(captured_wi[0])
                    span_max = win_len + rows + depth
                    w_eff = win_len + 1 + row_idx + depth
                    nb_eff = (w_eff + 63) // 64
                    assert meta_np.shape == (depth, 9)
                    assert np.all(meta_np[:, 0] == w_eff)
                    assert np.all(meta_np[:, 4] == nb_eff)
                    assert wi_np.shape == (span_max,)
                    expected_wi = np.full((span_max,), -1, dtype=np.int32)
                    cut = win_len + row_idx
                    gap = (rows - 1) - row_idx
                    for j in range(w_eff):
                        expected_wi[j] = j if j <= cut else j + gap
                    assert np.array_equal(wi_np, expected_wi)

                    assert len(current_packed_holder) >= 2
                    p_old = current_packed_holder[0][1]
                    p_new = current_packed_holder[1][1]
                    packed_block = current_block_holder[0]
                    ref_win = mx.concatenate([p_old, p_new[: row_idx + 1], packed_block], axis=0)
                    ref_meta = mx.repeat(
                        mx.array([[w_eff, 0, w_eff, 0, nb_eff, 0, 1, nb_eff, 0]], dtype=mx.int32),
                        depth,
                        axis=0,
                    )
                    ref_wi = mx.arange(w_eff, dtype=mx.int32)
                    ref_q = current_q_holder[0]
                    ref_cos, ref_sin = captured_cos_sin[0] if captured_cos_sin else (
                        mx.zeros((depth, rope_head_dim), dtype=mx.float32),
                        mx.zeros((depth, rope_head_dim), dtype=mx.float32),
                    )
                    ref_oq = _ref_dspark_forward(
                        ref_q, ref_win, ref_wi, ref_meta, stage.attn.attn_sink, ref_cos, ref_sin, nb_eff
                    )
                    ref_logits = ref_oq[None]
                    ref_conf_0 = ref_oq
                    mx.eval(q_logits, q_conf[0], ref_logits, ref_conf_0)
                    if not bool(mx.array_equal(q_logits, ref_logits).item()):
                        max_diff = float(mx.max(mx.abs(q_logits - ref_logits)).item())
                        assert False, f"logits mismatch win={win_len} rows={rows} depth={depth} row={row_idx} max_diff={max_diff} q0={q_logits[0,0,:3].tolist()} r0={ref_logits[0,0,:3].tolist()}"
                    assert bool(mx.array_equal(q_conf[0], ref_conf_0).item())

    # Boundary crossing falls back to orig_queue_block.
    cache_cross = SimpleNamespace(
        keys=mx.random.normal((1, 1, 508, pack_width), dtype=mx.float32),
        offset=508,
    )
    fb_out = blk.queue_block(
        model, mx.random.normal((1, 8, n_heads * head_dim)), _GuardedRow(0), anchor, [cache_cross], 4
    )
    assert fb_out[0] == "fallback"
    assert orig_queue_calls[-1] == (8, 4)

    # Commit block incrementally updates _lr_packed_ring across 2 consecutive cycles.
    cache_inc = SimpleNamespace(
        keys=mx.random.normal((1, 1, 64, pack_width), dtype=mx.float32),
        offset=64,
    )
    pack_calls.clear()
    q_logits_1, q_conf_1, _ = blk.queue_block(
        model, mx.random.normal((1, 2, n_heads * head_dim)), _GuardedRow(0), anchor, [cache_inc], 2
    )
    assert len(pack_calls) == 2
    model.dspark_commit_block([cache_inc], 2)
    assert cache_inc.offset == 66
    assert int(cache_inc.keys.shape[2]) == 66
    ring_1 = cache_inc._lr_packed_ring
    assert ring_1[1] == 66
    assert ring_1[2] == 66
    assert int(ring_1[3].shape[0]) == 66

    pack_calls.clear()
    q_logits_2, q_conf_2, _ = blk.queue_block(
        model, mx.random.normal((1, 2, n_heads * head_dim)), _GuardedRow(0), anchor, [cache_inc], 2
    )
    assert len(pack_calls) == 1  # only p_new; p_old reused from _lr_packed_ring
    model.dspark_commit_block([cache_inc], 2)
    assert cache_inc.offset == 68
    assert int(cache_inc.keys.shape[2]) == 68
    ring_2 = cache_inc._lr_packed_ring
    assert ring_2[1] == 68
    assert ring_2[2] == 68
    assert int(ring_2[3].shape[0]) == 68
    assert bool(mx.array_equal(ring_2[3][:66], ring_1[3]).item())
    mx.eval(q_logits_1, q_conf_1[0], q_logits_2, q_conf_2[0])

    # Wrapper ordering check: warm_depth + short_queue via install_v41_v2_patches().
    monkeypatch.setenv("OMLX_LR_MTP_DEPTH", "7")
    status = accel.install_v41_v2_patches()
    assert status["warm_depth"] == 7
    assert status["dspark_short_queue"] is True
    assert getattr(_FakeDSparkBlock.queue_block, "_lr_warm_depth_wrapped", False) is True
    f1 = _FakeDSparkBlock.queue_block
    status2 = accel.install_v41_v2_patches()
    f2 = _FakeDSparkBlock.queue_block
    assert f2 is f1
    assert status2["dspark_short_queue"] is True and status2["warm_depth"] == 7


def test_seed_slots_chunked_and_flush_deferred_hot_init(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_calls: list[int] = []
    monkeypatch.setattr(accel, "_mx_clear_cache", lambda: clear_calls.append(1))

    plan = _FakePlan()
    slots = _FakeSlots(capacity=128, misses=0)
    slots.expert = SimpleNamespace(parameters=lambda: {"w": mx.zeros((2, 2))})
    slots._clock = 50
    slots._uses = {i: (1.0, i) for i in range(96)}

    seeded = accel.seed_slots_v41_0810(
        plan,
        slots,
        "model.layers.0",
        list(range(96)),
        sync_k=96,
        chunk_size=16,
    )
    assert seeded == 96
    assert len(slots.ensured_calls) == 6
    assert all(len(c) == 16 for c in slots.ensured_calls)
    assert len(clear_calls) == 6
    assert slots._uses[0] == (1.0, 50)

    slots_def = _FakeSlots(capacity=8, misses=0)
    setattr(slots_def, "_lr_hot_init_pending", True)
    plan_def = _FakePlan()
    plan_def._lr_deferred_hot_init = [(slots_def, "model.layers.1", [1, 2, 3], 3)]
    clear_calls.clear()
    total = accel.flush_deferred_hot_init(plan_def, chunk_size=2)
    assert total == 3
    assert plan_def._lr_deferred_hot_init == []
    assert getattr(slots_def, "_lr_0810_seeded", False) is True
    assert getattr(slots_def, "_lr_hot_init_pending", False) is False
    assert len(clear_calls) == 4  # 1 before + 2 chunks + 1 after


