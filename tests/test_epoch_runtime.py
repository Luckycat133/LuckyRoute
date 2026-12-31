"""Use a real frozen runtime and a synchronous CPU stand-in for the private worker."""
from types import SimpleNamespace as Bag

import numpy as np
import pytest

from luckyroute import epoch_metal as metal
from luckyroute.epoch_runtime import VerifierAdapter
from luckyroute.omlx_plugin import load_profile_runtime
from scripts import capture_epochs as trial


class Sequence:
    uid = 8
    live_depth = None

    def __init__(self):
        self.stats = Bag(cycles=0, accepts=0, copy_accepted=0, rejects=0)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    profile = tmp_path/"p.json"
    profile.write_bytes(trial.plan()[2])
    rt = load_profile_runtime(profile, trial.ARM)
    cache = Bag(end=0)
    cache.size = lambda: cache.end
    server = Bag(uids=[8], greedy=True, prompt_cache=[cache], layers=40, advance_error=0)
    history = []

    def kernel(g, bias, slots, params, k, prior, *, uniform):
        assert g.shape[1] == 384 and k == 6 and uniform and np.sum(slots >= 0) >= k
        assert slots.dtype == np.int32 and params[1] == np.float32(.41)
        history.append(prior)
        indices = np.arange(k*len(g), dtype=np.uint32).reshape(len(g), k)
        return indices, np.ones(indices.shape, dtype=np.float32)

    monkeypatch.setattr(metal, "route_epoch", kernel)
    server._is_greedy = lambda batch: batch.greedy
    server._clip_block_drafts = lambda s, n: setattr(s, "width", min(s.width, n+1))

    def backbone(model, inputs, cache, **kwargs):
        for i in range(server.layers):
            shape = getattr(server, "gate_shape", (1, inputs.shape[1], 384))
            rt.route_speculative_batch_union(i, np.ones(shape),
                                              np.zeros(384), None, 6, 1.)

    def verify(gen_batch, state, **kwargs):
        inputs = np.zeros((1, state.width))
        server._call_backbone_captured(None, inputs, cache, n_confirmed=1)
        cache.end += state.accepted + server.advance_error
        stats = state.stats
        stats.cycles += 1
        stats.accepts += state.accepted-1
        stats.rejects += int(state.accepted < state.width)
        return state.width

    def step(width, kept, state):
        state.width, state.accepted = width, kept
        return server._run_verify_cycle_chain(server, state)

    server._run_verify_cycle_chain = verify
    server._call_backbone_captured = backbone
    return rt, server, step, history


@pytest.mark.parametrize("shape", [(768,), (2, 384), (1, 2, 384)])
def test_gate_layouts(worker, shape):
    rt, bg, step, history = worker
    bg.gate_shape = shape
    binding = VerifierAdapter(rt, bg, np).start()
    assert step(2, 2, Sequence()) == 2
    assert len(history) == 40
    binding.close()


@pytest.mark.parametrize("shape", [(769,), (2, 1, 384), (384, 2), (4, 192), ()])
def test_reject_wrong_sequence_or_packing(worker, shape):
    rt, bg, step, history = worker
    bg.gate_shape = shape
    binding = VerifierAdapter(rt, bg, np).start()
    with pytest.raises(RuntimeError, match="unexpected gate size"):
        step(2, 2, Sequence())
    assert not history
    binding.close()


@pytest.mark.parametrize("carry", [True, False])
def test_rejected_suffix_and_fresh_sequence(worker, carry):
    rt, bg, step, history = worker
    original = bg._run_verify_cycle_chain
    events = []
    binding = VerifierAdapter(rt, bg, np, carry=carry, observe=lambda *a: events.append(a)).start()
    with pytest.raises(RuntimeError, match="already"):
        VerifierAdapter(rt, bg, np).start()
    state = Sequence()
    step(6, 3, state)
    step(8, 6, state)
    step(2, 1, state)
    step(2, 1, Sequence())
    assert events == [(0, 6, 3), (1, 8, 6), (2, 2, 1), (0, 2, 1)]
    assert all(p is None for p in history[:40]+history[-40:])
    if carry:
        for previous in history[40:80]:
            np.testing.assert_array_equal(previous, np.arange(18).reshape(3, 6))
        for previous in history[80:120]:
            np.testing.assert_array_equal(previous, np.arange(30, 36).reshape(1, 6))
    else:
        assert all(p is None for p in history)
    binding.close()
    assert bg._run_verify_cycle_chain is original and "route_speculative_batch_union" not in vars(rt)
    binding.close()


def test_short_proposals_with_failed_commit(worker):
    rt, bg, step, _ = worker
    binding = VerifierAdapter(rt, bg, np, short=True).start()
    state = Sequence()
    assert step(6, 2, state) == 2
    bg.advance_error = 1
    with pytest.raises(RuntimeError, match="commit"):
        step(8, 1, state)
    assert binding._snapshot.position == 2
    with pytest.raises(RuntimeError, match="stale"):
        step(2, 1, state)
    bg.advance_error = 0
    assert step(3, 1, Sequence()) == 2
    binding.close()


def test_does_not_silently_fallback_or_overwrite_other_bindings(worker):
    rt, bg, step, history = worker
    binding = VerifierAdapter(rt, bg, np).start()
    for flag in ("verify_result", "defer_commit", "commit_cache"):
        with pytest.raises(RuntimeError, match="immediate"):
            bg._run_verify_cycle_chain(bg, Sequence(), **{flag: True})
    bg.greedy = False
    with pytest.raises(RuntimeError, match="greedy"):
        step(2, 1, Sequence())
    bg.greedy = True
    with pytest.raises(RuntimeError, match="geometry"):
        step(9, 2, Sequence())
    assert not history
    bg.layers = 39
    with pytest.raises(RuntimeError, match="commit"):
        step(2, 2, Sequence())
    other = object()
    bg._call_backbone_captured = other
    with pytest.raises(RuntimeError, match="replaced"):
        binding.close()
    assert bg._call_backbone_captured is other and "route_speculative_batch_union" not in vars(rt)


def test_optional_rolling_history_and_new_request(worker, monkeypatch):
    from luckyroute import rolling_reuse as rolling

    rt, bg, step, history = worker
    horizons = [7, 16]*20

    def kernel(*args, uniform):
        assert args[-1] == horizons[len(history) % 40]
        return metal.route_epoch(*args[:-1], uniform=uniform)

    monkeypatch.setattr(rolling, "route_rolling", kernel)
    with pytest.raises(ValueError):
        VerifierAdapter(rt, bg, np, carry=False, horizons=horizons)
    with pytest.raises(ValueError):
        VerifierAdapter(rt, bg, np, horizons=horizons[:2])
    binding = VerifierAdapter(rt, bg, np, horizons=horizons).start()
    state = Sequence()
    step(8, 6, state)
    step(6, 4, state)
    step(4, 1, state)
    assert len(history[80]) == 7 and len(history[81]) == 10
    assert history[81][-1].tolist() == list(range(18, 24))
    step(1, 1, Sequence())
    assert all(h is None for h in history[-40:])
    binding.close()


@pytest.mark.parametrize("short,limit", [(False, 7), (True, 1)])
def test_copied_proposal_clipping_and_observer(worker, monkeypatch, short, limit):
    rt, bg, step, history = worker
    clips, proposals, observed = [], [], []

    def clip(s, n):
        clips.append(n)
        s.drafts, s.width = s.drafts[:n], n + 1

    monkeypatch.setattr(bg, "_clip_block_drafts", clip)
    binding = VerifierAdapter(rt, bg, np, short=short, observe=lambda *a: observed.append(a)).start()
    binding.on_proposal = lambda step_idx, raw, copy: proposals.append((step_idx, raw, copy))
    state = Sequence()
    state.drafts, state.copy_drafts = np.arange(15), True
    assert step(16, 2, state) == limit + 1 and clips == [limit]
    assert proposals == [(0, 16, True)] and observed == [(0, limit + 1, 2)]
    assert binding._snapshot.position == 2 and state.drafts.shape == (limit,)
    binding.close()
    if not short:
        clips.clear()
        b2 = VerifierAdapter(rt, bg, np).start()
        s2 = Sequence()
        s2.drafts, s2.copy_drafts = np.arange(7), False
        assert step(8, 2, s2) == 8 and not clips
        b2.close()
