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
    assert status == {"warm_depth": 6, "verify_mma": True}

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

