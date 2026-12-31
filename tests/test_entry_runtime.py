"""CPU-only integration tests for luckyroute.entry_runtime.EntryAdapter."""
from __future__ import annotations

from types import SimpleNamespace as Bag

import numpy as np
import pytest

from luckyroute import epoch_metal as metal
from luckyroute.entry_runtime import EntryAdapter
from luckyroute.omlx_plugin import load_profile_runtime
from scripts import capture_epochs as trial


class Sequence:
    uid = 8
    live_depth = None

    def __init__(self):
        self.stats = Bag(cycles=0, accepts=0, copy_accepted=0, rejects=0)


def _sign_mask(slots: np.ndarray) -> np.ndarray:
    arr = np.asarray(slots, dtype=np.int32)
    return np.where(arr < 0, -1, 0).astype(np.int32)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    profile = tmp_path / "p.json"
    profile.write_bytes(trial.plan()[2])
    rt = load_profile_runtime(profile, trial.ARM)
    cache = Bag(end=0)
    cache.size = lambda: cache.end
    server = Bag(uids=[8], greedy=True, prompt_cache=[cache], layers=40, advance_error=0)
    history = []
    slot_calls = []

    def kernel(g, bias, slots, params, k, prior, *, uniform):
        assert g.shape[1] == 384 and k == 6 and uniform and np.sum(slots >= 0) >= k
        assert slots.dtype == np.int32 and params[1] == np.float32(0.41)
        history.append(None if prior is None else np.asarray(prior).copy())
        slot_calls.append(np.asarray(slots, dtype=np.int32).copy())
        indices = np.arange(k * len(g), dtype=np.uint32).reshape(len(g), k)
        return indices, np.ones(indices.shape, dtype=np.float32)

    monkeypatch.setattr(metal, "route_epoch", kernel)
    server._is_greedy = lambda batch: batch.greedy
    server._clip_block_drafts = lambda s, n: setattr(s, "width", min(s.width, n + 1))

    def backbone(model, inputs, cache, **kwargs):
        has_live_slots = hasattr(server, "live_slot_table")
        live_slots = getattr(server, "live_slot_table", None)
        for i in range(server.layers):
            shape = getattr(server, "gate_shape", (1, inputs.shape[1], 384))
            slots = (
                live_slots[i]
                if isinstance(live_slots, (list, tuple))
                else (
                    live_slots
                    if has_live_slots
                    else np.arange(384, dtype=np.int32)
                )
            )
            rt.route_speculative_batch_union(
                i, np.ones(shape), np.zeros(384), None, 6, 1.0, 0, slots
            )

    def verify(gen_batch, state, **kwargs):
        inputs = np.zeros((1, state.width))
        server._call_backbone_captured(None, inputs, cache, n_confirmed=1)
        cache.end += state.accepted + server.advance_error
        stats = state.stats
        stats.cycles += 1
        stats.accepts += state.accepted - 1
        stats.rejects += int(state.accepted < state.width)
        return state.width

    def step(width, kept, state):
        state.width, state.accepted = width, kept
        return server._run_verify_cycle_chain(server, state)

    server._run_verify_cycle_chain = verify
    server._call_backbone_captured = backbone
    return rt, server, step, history, slot_calls


def _make_slot_tables(layers: int, base_offset: int, flip_mod: int = 2) -> list[np.ndarray]:
    tables = []
    for lid in range(layers):
        slots = np.arange(base_offset, base_offset + 384, dtype=np.int32)
        if lid % flip_mod == 0:
            slots[:16] = -1
        tables.append(slots)
    return tables


@pytest.mark.parametrize("mode", ["live", "static", "entry"])
def test_entry_masks_snapshot_and_mutation_isolation(worker, mode):
    rt, bg, step, history, slot_calls = worker
    events = []
    tables_step0 = _make_slot_tables(bg.layers, 10, flip_mod=2)
    tables_step1 = _make_slot_tables(bg.layers, 500, flip_mod=3)
    bg.live_slot_table = tables_step0

    adapter = EntryAdapter(
        rt, bg, np, mode=mode, observe=lambda *a: events.append(a)
    ).start()
    try:
        state = Sequence()
        step(4, 2, state)
        assert events[0] == (0, 4, 2)
        assert adapter.entry_masks is not None
        assert len(adapter.entry_masks) == bg.layers

        captured_signs = [m.copy() for m in adapter.entry_masks]
        for lid, mask in enumerate(adapter.entry_masks):
            assert mask.dtype == np.int32
            assert set(np.unique(mask)).issubset({-1, 0})
            np.testing.assert_array_equal(mask, _sign_mask(tables_step0[lid]))

        for tbl in tables_step0:
            tbl[:] = -1
            tbl[-8:] = 42
        for lid, mask in enumerate(adapter.entry_masks):
            np.testing.assert_array_equal(mask, captured_signs[lid])

        bg.live_slot_table = tables_step1
        step(4, 3, state)
        assert events[1] == (1, 4, 3)

        if mode == "entry":
            for lid, mask in enumerate(adapter.entry_masks):
                np.testing.assert_array_equal(mask, captured_signs[lid])
            used_step1 = slot_calls[bg.layers : 2 * bg.layers]
            for lid, slots in enumerate(used_step1):
                np.testing.assert_array_equal(
                    _sign_mask(slots), captured_signs[lid]
                )
        elif mode == "static":
            used_step0 = slot_calls[: bg.layers]
            used_step1 = slot_calls[bg.layers : 2 * bg.layers]
            for s0, s1 in zip(used_step0, used_step1):
                np.testing.assert_array_equal(_sign_mask(s0), _sign_mask(s1))
        elif mode == "live":
            used_step1 = slot_calls[bg.layers : 2 * bg.layers]
            for lid, slots in enumerate(used_step1):
                np.testing.assert_array_equal(
                    _sign_mask(slots), _sign_mask(tables_step1[lid])
                )
    finally:
        adapter.close()


def test_different_requests_and_live_empty_history(worker):
    rt, bg, step, history, _ = worker
    bg.live_slot_table = _make_slot_tables(bg.layers, 100, flip_mod=2)

    adapter = EntryAdapter(rt, bg, np, mode="live").start()
    try:
        req1 = Sequence()
        step(6, 3, req1)
        step(6, 4, req1)
        assert len(history[: bg.layers]) == bg.layers
        assert all(p is None for p in history[: bg.layers])
        assert len(history[bg.layers : 2 * bg.layers]) == bg.layers
        assert all(p is None for p in history[bg.layers : 2 * bg.layers])

        req2 = Sequence()
        step(4, 2, req2)
        req2_history = history[2 * bg.layers : 3 * bg.layers]
        assert len(req2_history) == bg.layers
        assert all(p is None for p in req2_history)
    finally:
        adapter.close()


def test_rejection_leaves_only_committed_rows_in_history(worker):
    rt, bg, step, history, _ = worker
    bg.live_slot_table = _make_slot_tables(bg.layers, 50, flip_mod=2)

    adapter = EntryAdapter(rt, bg, np, mode="entry").start()
    try:
        state = Sequence()
        step(6, 2, state)
        step(6, 1, state)
        step(6, 3, state)
        step(4, 2, state)
        prior_step3 = history[3 * bg.layers : 4 * bg.layers]
        for lid, prior in enumerate(prior_step3):
            assert prior is not None
            assert np.asarray(prior).shape[0] == 6
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "bad_slots",
    [
        np.arange(383, dtype=np.int32),
        np.arange(384, dtype=np.float32),
        np.arange(384, dtype=np.int64),
        None,
    ],
)
def test_entry_rejects_wrong_shape_dtype_or_missing_slot_table(worker, bad_slots):
    rt, bg, step, _, _ = worker
    bg.live_slot_table = bad_slots

    adapter = EntryAdapter(rt, bg, np, mode="entry").start()
    try:
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            step(4, 2, Sequence())
    finally:
        adapter.close()


def test_restores_original_methods_outside_verifier(worker):
    rt, bg, step, _, _ = worker
    orig_cycle = bg._run_verify_cycle_chain
    orig_backbone = bg._call_backbone_captured
    orig_route_in_vars = "route_speculative_batch_union" in vars(rt)

    adapter = EntryAdapter(rt, bg, np, mode="entry").start()
    step(4, 2, Sequence())
    adapter.close()
    adapter.close()

    assert bg._run_verify_cycle_chain is orig_cycle
    assert bg._call_backbone_captured is orig_backbone
    assert ("route_speculative_batch_union" in vars(rt)) is orig_route_in_vars


@pytest.mark.parametrize(
    "short,limit,expected_width",
    [(False, 7, 8), (True, 1, 2)],
)
def test_draft_clipping_and_failed_commit_restart(
    worker, monkeypatch, short, limit, expected_width
):
    rt, bg, step, _, _ = worker
    clips, observed = [], []

    def clip(s, n):
        cap = min(n, len(s.drafts))
        clips.append(cap)
        s.drafts = s.drafts[:cap]
        s.width = len(s.drafts) + 1

    monkeypatch.setattr(bg, "_clip_block_drafts", clip)
    adapter = EntryAdapter(
        rt, bg, np, mode="entry", short=short, observe=lambda *a: observed.append(a)
    ).start()
    try:
        state = Sequence()
        state.drafts, state.copy_drafts = np.arange(15), True
        assert step(16, 2, state) == expected_width
        assert clips == [limit]
        assert observed[0] == (0, expected_width, 2)

        bg.advance_error = 1
        with pytest.raises(RuntimeError, match="commit"):
            step(8, 1, state)

        bg.advance_error = 0
        final_state = Sequence()
        final_state.drafts, final_state.copy_drafts = np.arange(2), True
        assert step(3, 1, final_state) == min(3, limit + 1)
        assert clips == ([7] if not short else [1, 1, 1])
    finally:
        adapter.close()


class _CountingNumpyFacade:
    def __init__(self, where_calls: list[int]):
        self._where_calls = where_calls
        self.uint32 = np.uint32

    def where(self, *args, **kwargs):
        self._where_calls.append(1)
        return np.where(*args, **kwargs)

    def concatenate(self, *args, **kwargs):
        return np.concatenate(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(np, name)


@pytest.mark.parametrize("mode", ["live", "static", "entry"])
def test_entry_masks_observe_and_counting_facade_per_request(worker, mode):
    rt, bg, step, _, _ = worker
    bg.live_slot_table = _make_slot_tables(bg.layers, 25, flip_mod=2)
    where_calls: list[int] = []
    facade = _CountingNumpyFacade(where_calls)
    observed_masks: list[tuple[int, object]] = []

    def on_observe(step_idx, width, accepted):
        observed_masks.append((step_idx, adapter.entry_masks))

    adapter = EntryAdapter(
        rt, bg, facade, mode=mode, observe=on_observe
    ).start()
    try:
        req1 = Sequence()
        step(4, 2, req1)
        assert observed_masks[0][0] == 0
        assert observed_masks[0][1] is not None
        assert len(observed_masks[0][1]) == bg.layers
        step0_signs = [_sign_mask(m) for m in observed_masks[0][1]]

        step(4, 3, req1)
        assert observed_masks[1][0] == 1
        assert observed_masks[1][1] is not None
        for lid, mask in enumerate(observed_masks[1][1]):
            np.testing.assert_array_equal(_sign_mask(mask), step0_signs[lid])

        assert len(where_calls) == bg.layers

        where_calls.clear()
        req2 = Sequence()
        step(4, 2, req2)
        assert observed_masks[2][0] == 0
        assert observed_masks[2][1] is not None
        assert len(where_calls) == bg.layers
    finally:
        adapter.close()
