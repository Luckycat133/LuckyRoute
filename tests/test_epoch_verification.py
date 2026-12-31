"""CPU tests of acceptance, log validation and independent epoch replay."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts import audit_epochs as audit, capture_epochs as live

cap = live.cap


def event(step, start, width, kept):
    return dict(calls=[width], position=start, step=step, kept=kept, reject=int(kept < width),
                advance=kept, sized=False, prefix=[f"{p:016x}" for p in range(start, start+kept)])


def logs():
    # Strong old cold request in the accepted prefix. A second cold expert
    # was requested only in a discarded input. A weak repeat of each comes
    # before the boundary. Only the former can benefit. A third request is
    # made just before the boundary and repeated after it.
    cycles = [event(0, 0, 8, 5), event(1, 5, 6, 5)]
    native = [0, 3, 3, 3, 3, 1, 3, 3, 0, 1, 2, 0, 2, 1]
    first = [0, 3, 3, 3, 3, 1, 3, 3, 3, 3, 2, 3, 3, 3]
    actual = [0, 3, 3, 3, 3, 1, 3, 3, 0, 3, 2, 3, 3, 3]
    rows = np.array([native, first, actual], np.uint16)[:, :, None, None]
    return cycles, rows, np.array([[False, False, False, True]])


def test_reconstruct_every_logged_row_and_counterfactual_loads():
    cycles, rows, hot = logs()
    stats, prefixes, kept = audit.replay(cycles, rows, "epoch", hot)
    assert stats["changed_before_boundary"] == stats["changed_after_boundary"] == 1
    assert stats["cold_per_call_epoch"] == 4 and stats["cold_per_call_local"] == 3
    assert len(prefixes) == stats["kept"] == 10 and stats["rejections"] == 2
    assert stats["checked_layer_rows"] == 14
    rows[2, 8, 0, 0] = 3
    rows[2, 12, 0, 0] = 2
    _, _, alt = audit.replay(cycles, rows, "call", hot)
    pair = audit.compare((prefixes, kept, "a"), (prefixes, alt, "b"))
    assert pair["decision_changes"] == pair["changed_with_matched_history"] == 2
    assert not pair["same_stream"]
    other = prefixes[:8] + ["different"]*2
    pair = audit.compare((prefixes, kept, "a"), (other, alt, "b"))
    assert pair["common_inputs"] == 8 and pair["decision_changes"] == 1
    assert pair["matched_epoch_histories"] == 8
    with pytest.raises(ValueError):
        audit.replay(cycles, rows, "epoch", hot)


@pytest.mark.parametrize("bad", ["suffix", "position", "advance", "short", "fingerprint", "leak"])
def test_reject_invalid_record_and_cancelled_history(bad):
    cycles, rows, hot = logs()
    if bad == "suffix":
        rows[2, 7] = 0
    elif bad == "fingerprint":
        cycles[1]["prefix"][0] = cycles[0]["prefix"][0]
    elif bad == "leak":
        rows[2, 9] = 1
    elif bad != "short":
        cycles[1][bad] += 1
    with pytest.raises(ValueError):
        audit.replay(cycles, rows, "epoch_short" if bad == "short" else "epoch", hot)


class State:
    def __init__(self, uid):
        self.uid = uid
        self.stats = NS(accepts=0, copy_accepted=0, cycles=0, rejects=0)
        self.live_depth = None


@pytest.mark.parametrize("mode", live.MODES)
def test_real_cycle_observer_with_fake_backbone(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(cap, "LAYERS", 2)
    monkeypatch.setattr(cap, "K", 1)
    monkeypatch.setattr(cap, "EXPERTS", 3)
    clipped, used = [], []
    bg = NS(_is_greedy=lambda batch: True, _clip_block_drafts=lambda s, limit: clipped.append(limit))
    ob = live.EpochObserver(tmp_path, mode, np, bg)
    batch = NS(uids=[1], tokens=0)
    batch.prompt_cache = [NS(size=lambda: batch.tokens)]
    hot = np.arange(3, dtype=np.int32)

    def choose(scores):
        return scores.argmax(axis=1).astype("u4")[:, None], np.ones((2, 1), dtype="f")

    def epoch(g, b, slots, params, k, prior, *, uniform):
        assert uniform and np.array_equal(slots, hot)
        used.append(None if prior is None else prior.copy())
        return choose(g)

    monkeypatch.setattr(live.ep, "route_epoch", epoch)
    rt = NS(route_speculative_batch_union=lambda lid, scores, *rest: choose(scores),
            _logical_mask=lambda lid, scores: hot)
    gate = ob.decisions(rt)

    @ob.backbone
    def backbone(model, inputs, cache, **kwargs):
        for lid in range(cap.LAYERS):
            gate(lid, np.array([[3, 2, 1], [1, 2, 4]], "f"), np.zeros(3, "f"), None, 1, 2.56)

    @ob.cycle
    def verify(batch, state, fail=False):
        backbone(None, np.array([[2, 1]]), None, n_confirmed=1)
        if fail:
            raise RuntimeError("cancelled")
        state.stats.cycles += 1
        state.stats.rejects += 1
        batch.tokens += 1

    state = State(1)
    verify(batch, state)
    verify(batch, state)
    assert clipped == ([1, 1] if mode.endswith("_short") else [])
    if mode.startswith("epoch"):
        assert len(used) == 4 and used[:2] == [None, None]
        np.testing.assert_array_equal(used[2], [[0]])  # Rejected row selected 2.
    else:
        assert not used
    snapshot = ob.snapshot
    with pytest.raises(RuntimeError, match="cancelled"):
        verify(batch, state, fail=True)
    assert ob.snapshot is snapshot and ob.pending is None and not ob.inside
    with pytest.raises(RuntimeError, match="stale"):
        verify(batch, state)
    batch.uids = [2]
    verify(batch, State(2))
    assert ob.snapshot.position == 1
    records, packed = cap.cycles(tmp_path)
    assert [r["position"] for r in records] == [0, 1, 0]
    audit.replay(records[:2], packed, mode, np.ones((cap.LAYERS, cap.EXPERTS), bool))
    assert "inputs" not in records[0] and records[0]["prefix"] == records[2]["prefix"]
