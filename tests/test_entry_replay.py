"""CPU-only unit tests for entry replay capture and ReplayAdapter."""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from test_entry_runtime import Sequence, worker

from scripts import bench_entry, bench_entry_replay
from scripts import entry_replay_worker as replay_worker
from scripts.entry_replay_worker import FRAME_BYTES, ReplayAdapter, read_frames

_ = worker


class _FakeMX:
    """Minimal CPU mlx.core stand-in forwarding numpy attributes and no-op eval."""

    int32 = np.int32
    uint8 = np.uint8
    float32 = np.float32

    def array(self, data, dtype=None):
        return np.array(data, dtype=dtype if dtype is not None else np.int32, copy=True)

    def eval(self, *arrays):
        return None

    def __getattr__(self, name: str):
        return getattr(np, name)


def _make_frames(num_requests: int, seed: int = 101, active_count: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = np.zeros((num_requests, replay_worker.LAYERS, replay_worker.EXPERTS), dtype=np.uint8)
    for r in range(num_requests):
        for lid in range(replay_worker.LAYERS):
            chosen = rng.choice(replay_worker.EXPERTS, size=active_count, replace=False)
            frames[r, lid, chosen] = 1
    return np.ascontiguousarray(frames, dtype=np.uint8)


def _make_slot_tables(layers: int, base_offset: int, active_count: int = 16) -> list[np.ndarray]:
    tables = []
    for lid in range(layers):
        slots = np.full(replay_worker.EXPERTS, -1, dtype=np.int32)
        start = (base_offset + lid * 7) % (replay_worker.EXPERTS - active_count)
        slots[start : start + active_count] = np.arange(active_count, dtype=np.int32)
        tables.append(slots)
    return tables


def _expected_digest(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest()


def test_read_frames_validation_errors():
    with pytest.raises(ValueError, match="invalid frame buffer length"):
        read_frames(b"")
    with pytest.raises(ValueError, match="invalid frame buffer length"):
        read_frames(b"\x00" * (FRAME_BYTES - 1))

    valid_two = _make_frames(2).tobytes()
    parsed = read_frames(valid_two, expected_requests=2)
    assert parsed.shape == (2, replay_worker.LAYERS, replay_worker.EXPERTS)
    assert parsed.dtype == np.uint8

    with pytest.raises(ValueError, match="expected 3 requests"):
        read_frames(valid_two, expected_requests=3)

    bad = bytearray(valid_two)
    bad[0] = 2
    with pytest.raises(ValueError, match="non-binary"):
        read_frames(bytes(bad), expected_requests=2)


def test_capture_two_requests_idempotent_steps_and_bytesio(worker):
    rt, bg, step, _, _ = worker
    bg.live_slot_table = _make_slot_tables(bg.layers, 11, active_count=16)
    stream = io.BytesIO()

    adapter = ReplayAdapter(rt, bg, _FakeMX(), mode="capture").start()
    adapter.set_capture_stream(stream)
    try:
        req1 = Sequence()
        step(4, 2, req1)
        digest_req1 = adapter.last_applied_digest
        assert digest_req1 is not None
        # Later steps of the same request are idempotent with respect to captured frame count.
        step(4, 2, req1)
        step(4, 2, req1)
        assert len(stream.getvalue()) == FRAME_BYTES

        bg.live_slot_table = _make_slot_tables(bg.layers, 73, active_count=20)
        req2 = Sequence()
        step(5, 2, req2)
        digest_req2 = adapter.last_applied_digest
        assert digest_req2 is not None
        assert digest_req2 != digest_req1
        step(5, 2, req2)
        raw = stream.getvalue()
        assert len(raw) == 2 * FRAME_BYTES

        frames = read_frames(raw, expected_requests=2)
        assert frames.shape == (2, replay_worker.LAYERS, replay_worker.EXPERTS)
        assert _expected_digest(frames[0]) == digest_req1
        assert _expected_digest(frames[1]) == digest_req2
    finally:
        adapter.close()


def test_capture_failed_initial_commit_writes_no_bytes_after_close(worker):
    rt, bg, step, _, _ = worker
    bg.live_slot_table = _make_slot_tables(bg.layers, 5, active_count=12)
    bg.advance_error = 1
    stream = io.BytesIO()

    adapter = ReplayAdapter(rt, bg, _FakeMX(), mode="capture").start()
    adapter.set_capture_stream(stream)
    try:
        with pytest.raises(RuntimeError, match="commit"):
            step(4, 2, Sequence())
    finally:
        adapter.close()

    assert stream.getvalue() == b""
    assert stream.closed is False


@pytest.mark.parametrize("mode", ["replay", "replay_short"])
def test_replay_modes_fix_signs_snapshot_distinct_and_digest(worker, mode):
    rt, bg, step, _, slot_calls = worker
    frames = _make_frames(2, seed=202, active_count=12)
    frames_snapshot = frames.copy()
    bg.live_slot_table = _make_slot_tables(bg.layers, 19, active_count=16)

    adapter = ReplayAdapter(rt, bg, _FakeMX(), mode=mode, frames=frames).start()
    try:
        # Mutate caller frame buffer after construction; adapter must retain distinct snapshot.
        frames[:] = 1
        assert not np.array_equal(adapter._frames, frames)
        np.testing.assert_array_equal(adapter._frames, frames_snapshot)

        req1 = Sequence()
        step(4, 1, req1)
        assert adapter.last_applied_digest == _expected_digest(frames_snapshot[0])
        # Mutate live slots between cycles of req1.
        bg.live_slot_table = _make_slot_tables(bg.layers, 311, active_count=24)
        step(4, 2, req1)

        req2 = Sequence()
        step(4, 1, req2)
        assert adapter.last_applied_digest == _expected_digest(frames_snapshot[1])
        step(4, 2, req2)

        expected_signs_req1 = np.where(frames_snapshot[0] == 1, 0, -1).astype(np.int32)
        expected_signs_req2 = np.where(frames_snapshot[1] == 1, 0, -1).astype(np.int32)

        # Verify every layer of every cycle in both requests.
        req1_calls = slot_calls[0 : 2 * bg.layers]
        for cycle in range(2):
            cycle_slots = req1_calls[cycle * bg.layers : (cycle + 1) * bg.layers]
            for lid, slots in enumerate(cycle_slots):
                signs = np.where(slots < 0, -1, 0).astype(np.int32)
                np.testing.assert_array_equal(signs, expected_signs_req1[lid])

        req2_calls = slot_calls[2 * bg.layers : 4 * bg.layers]
        for cycle in range(2):
            cycle_slots = req2_calls[cycle * bg.layers : (cycle + 1) * bg.layers]
            for lid, slots in enumerate(cycle_slots):
                signs = np.where(slots < 0, -1, 0).astype(np.int32)
                np.testing.assert_array_equal(signs, expected_signs_req2[lid])
    finally:
        adapter.close()


def test_replay_clipping_advances_frame_once_and_out_of_frames_fails_closed(worker, monkeypatch):
    rt, bg, step, _, slot_calls = worker
    frames = _make_frames(1, seed=303, active_count=10)
    bg.live_slot_table = _make_slot_tables(bg.layers, 3, active_count=16)

    def clip(s, n):
        s.drafts, s.width = s.drafts[:n], n + 1

    monkeypatch.setattr(bg, "_clip_block_drafts", clip)
    adapter = ReplayAdapter(rt, bg, _FakeMX(), mode="replay", frames=frames).start()
    try:
        req1 = Sequence()
        req1.drafts, req1.copy_drafts = np.arange(15), True
        assert step(16, 2, req1) == 8
        assert adapter._req_idx == 0
        assert adapter.last_applied_digest == _expected_digest(frames[0])

        # Subsequent step on same request does not advance frame index.
        step(4, 2, req1)
        assert adapter._req_idx == 0

        # New request attempts frame index 1 -> out of frames -> fail closed.
        slot_calls.clear()
        req2 = Sequence()
        req2.drafts, req2.copy_drafts = np.arange(15), True
        with pytest.raises(IndexError, match="out of range"):
            step(16, 2, req2)
    finally:
        adapter.close()


def test_disjoint_split_sizes_contract():
    replay_blocks, _, replay_pilot = bench_entry_replay.design()
    replay_indices = [idx for _, ids in replay_blocks for idx in ids] + list(replay_pilot)

    main_blocks, _, main_pilot = bench_entry.design()
    main_indices = [idx for _, ids in main_blocks for idx in ids] + list(main_pilot)

    pilot_indices = list(bench_entry.numeric.serving_pilot()[2]["indices"])

    assert len(replay_indices) == 48 + 2
    assert len(main_indices) == 216 + 2
    assert len(pilot_indices) == 24

    replay_set = set(replay_indices)
    main_set = set(main_indices)
    pilot_set = set(pilot_indices)

    assert len(replay_set) == len(replay_indices)
    assert len(main_set) == len(main_indices)
    assert len(pilot_set) == len(pilot_indices)

    assert replay_set.isdisjoint(main_set)
    assert replay_set.isdisjoint(pilot_set)
    assert main_set.isdisjoint(pilot_set)
    assert len(replay_set | main_set | pilot_set) == len(replay_set) + len(main_set) + len(pilot_set)
