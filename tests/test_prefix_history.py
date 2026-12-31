"""CPU NumPy tests for prefix_history and mass_guard reference routing."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute import mass_guard as mg
from luckyroute.prefix_history import PrefixHistory, Schedule, select_epochs


def _independent_select_epochs(keys, scores, prior, cfg, history=None):
    n, e = keys.shape
    width = cfg.width
    hist = np.zeros((0, e), dtype=bool) if history is None else np.asarray(history, dtype=bool)
    out_ids = np.zeros((n, cfg.k), dtype=np.int64)
    out_hot = np.zeros((n // width, e), dtype=bool)
    out_touches = np.zeros((n // width, e), dtype=bool)
    prior_arr = np.asarray(prior, dtype=np.int64)
    for ep in range(n // width):
        sl = slice(ep * width, (ep + 1) * width)
        k_ep, s_ep = keys[sl], scores[sl]
        order = np.argsort(-k_ep, axis=-1, kind="stable")
        native = order[:, : cfg.k]
        touches = np.zeros(e, dtype=bool)
        for row in native:
            touches[row] = True
        win = np.concatenate([hist, touches[None, :]], axis=0)[-cfg.window :]
        counts = prior_arr + hist.sum(axis=0) * cfg.gain
        roster = np.argsort(np.arange(e) - counts * e, kind="stable")
        hot = np.zeros(e, dtype=bool)
        hot[roster[: cfg.capacity]] = True
        curve = mg.frontier(k_ep, s_ep, hot, cfg.k, xp=np)
        sel = mg.select(k_ep, curve, cfg.tau, width, xp=np)
        out_ids[sl] = sel
        out_hot[ep] = hot
        out_touches[ep] = touches
        hist = win
    return out_ids, out_hot, out_touches


def test_select_epochs_matches_independent_frontier_select_and_ties():
    rng = np.random.default_rng(7)
    cfg = Schedule(capacity=4, k=2, tau=0.5, width=4, window=3, gain=2)
    prior = np.array([10, 10, 5, 5, 2, 2, 1, 1], dtype=np.int32)
    keys = rng.normal(size=(12, 8)).astype(np.float32)
    scores = rng.uniform(0.0, 1.0, size=(12, 8)).astype(np.float32)
    keys[0, :3] = 5.0
    scores[0, :3] = [0.4, 0.4, 0.2]
    ids, hot, touches = select_epochs(keys, scores, prior, cfg)
    ref_ids, ref_hot, ref_touches = _independent_select_epochs(keys, scores, prior, cfg)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(hot, ref_hot)
    np.testing.assert_array_equal(touches, ref_touches)


def test_zero_gain_and_history_rolloff():
    prior = np.array([9, 8, 7, 6, 5, 4], dtype=np.int32)
    cfg0 = Schedule(capacity=3, k=2, tau=0.9, width=2, window=2, gain=0)
    ph0 = PrefixHistory(prior, cfg0)
    z = np.zeros((4, 6), dtype=np.float32)
    g = np.ones((4, 6), dtype=np.float32)
    z[0, [4, 5]] = 10.0
    p0 = ph0.preview(z, g)
    assert p0.resident.shape == (4, 6)
    assert np.all(p0.resident == p0.resident[0])
    cfg = Schedule(capacity=3, k=2, tau=0.9, width=2, window=2, gain=5)
    ph = PrefixHistory(prior, cfg)
    for ep in range(4):
        rows = np.zeros((2, 6), dtype=np.float32)
        rows[0, [4, 5]] = 10.0
        prev = ph.preview(rows, np.ones((2, 6), dtype=np.float32))
        ph.commit(prev, 2)
    after = ph.preview(np.ones((2, 6), dtype=np.float32), np.ones((2, 6), dtype=np.float32))
    assert after.resident[0, 4] or after.resident[0, 5]


def test_preview_suffix_rewrite_crossing_epochs_and_reject():
    rng = np.random.default_rng(13)
    cfg = Schedule(capacity=4, k=2, tau=0.75, width=4, window=4, gain=3)
    prior = np.arange(8, dtype=np.int32)
    ph = PrefixHistory(prior, cfg)
    z1 = rng.normal(size=(6, 8)).astype(np.float32)
    g1 = rng.uniform(0.1, 2.0, size=(6, 8)).astype(np.float32)
    p1 = ph.preview(z1, g1)
    assert p1.start == 0 and p1.ids.shape == (6, 2)
    ph.commit(p1, 2)
    assert ph.position == 2
    p_rej = ph.preview(z1[2:], g1[2:])
    ph.commit(p_rej, 0)
    assert ph.position == 2
    hist_before = ph._history.copy()
    partial_before = tuple(x.copy() for x in ph._partial)
    with pytest.raises(RuntimeError):
        ph.commit(p_rej, 0)
    for a, b in zip(ph._partial, partial_before):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ph._history, hist_before)
    assert ph._position == 2
    z_alt = rng.normal(size=(8, 8)).astype(np.float32)
    g_alt = rng.uniform(0.1, 2.0, size=(8, 8)).astype(np.float32)
    p2 = ph.preview(z_alt, g_alt)
    assert p2.start == 2
    ph.commit(p2, 8)
    assert ph.position == 10
    ref = PrefixHistory(prior, cfg)
    ref.commit(ref.preview(z1[:2], g1[:2]), 2)
    ref.commit(ref.preview(z_alt, g_alt), 8)
    np.testing.assert_array_equal(ph._history, ref._history)


def test_stale_and_foreign_previews_rejected():
    cfg = Schedule(capacity=3, k=2, tau=0.5, width=2, window=2, gain=1)
    prior = np.ones(6, dtype=np.int32)
    ph_a = PrefixHistory(prior, cfg)
    ph_b = PrefixHistory(prior, cfg)
    z = np.ones((2, 6), dtype=np.float32)
    p_a1 = ph_a.preview(z, z)
    p_a2 = ph_a.preview(z, z)
    p_b = ph_b.preview(z, z)
    with pytest.raises(RuntimeError):
        ph_a.commit(p_a1, 1)
    with pytest.raises(RuntimeError):
        ph_a.commit(p_b, 1)
    ph_a.commit(p_a2, 1)
    with pytest.raises(RuntimeError):
        ph_a.commit(p_a2, 0)


def test_mutations_oversized_prior_and_missing_partial():
    cfg = Schedule(capacity=3, k=2, tau=0.5, width=4, window=2, gain=2)
    prior = np.arange(6, dtype=np.int32)
    ph = PrefixHistory(prior, cfg)
    prior[:] = 999
    z = np.ones((2, 6), dtype=np.float32)
    g = np.ones((2, 6), dtype=np.float32)
    p = ph.preview(z, g)
    with pytest.raises((ValueError, AttributeError)):
        p.ids[0, 0] = 0
    z_mut, g_mut = z.copy(), g.copy()
    p_mut = ph.preview(z_mut, g_mut)
    z_mut[:] = -100.0
    g_mut[:] = 0.0
    ph.commit(p_mut, 2)
    np.testing.assert_array_equal(ph._partial[0], z)
    np.testing.assert_array_equal(ph._partial[1], g)
    assert p.resident[0, 5] and not p.resident[0, 0]
    with pytest.raises(ValueError):
        ph.preview(np.ones((2, 6), dtype=np.float16), np.ones((2, 6), dtype=np.float16))
    with pytest.raises(ValueError):
        PrefixHistory(np.full(6, np.iinfo(np.int32).max // 6, dtype=np.int64), cfg)
    cfg_no_partial = Schedule(capacity=3, k=2, tau=0.5, width=2, window=2, gain=1)
    ph_np = PrefixHistory(np.ones(6, dtype=np.int32), cfg_no_partial)
    p_np = ph_np.preview(np.ones((2, 6), dtype=np.float32), np.ones((2, 6), dtype=np.float32))
    ph_np.commit(p_np, 2)
    assert ph_np._partial is None
    p_np2 = ph_np.preview(np.ones((2, 6), dtype=np.float32), np.ones((2, 6), dtype=np.float32))
    assert p_np2.start == 2

@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("gain", [0, 1, 23])
def test_any_partition_including_rejected_suffix_matches_no_speculation(width, gain):
    rng = np.random.default_rng(width*111 + gain)
    e, n = 30, width * 14
    cfg = Schedule(12, 5, .39, width, window=3, gain=gain)
    counts = rng.integers(0, 30, size=e)
    z = rng.integers(0, 9, size=(n, e)).astype(np.float32)
    g = rng.uniform(.05, 1., size=(n, e)).astype(np.float32)
    ids, hot, _ = _independent_select_epochs(z, g, counts, cfg)
    expected_mask = np.repeat(hot, width, axis=0)
    ph = PrefixHistory(counts, cfg)
    while ph.position < n:
        i = ph.position
        take = int(rng.integers(1, min(16, n-i)+1))
        reject = int(rng.integers(0, 17-take))
        keys = np.vstack([z[i:i+take], rng.uniform(0, 9, (reject, e)).astype(np.float32)])
        scores = np.vstack([g[i:i+take], rng.uniform(0, 1, (reject, e)).astype(np.float32)])
        preview = ph.preview(keys, scores)
        np.testing.assert_array_equal(preview.ids[:take], ids[i:i+take])
        np.testing.assert_array_equal(preview.resident[:take], expected_mask[i:i+take])
        ph.commit(preview, take)
        assert ph.position == i + take
        assert len(ph._history) <= cfg.window


@pytest.mark.parametrize("bad", [
    dict(capacity=1), dict(k=0), dict(width=17), dict(window=0),
    dict(tau=1.), dict(tau=np.nan), dict(gain=-1), dict(gain=True),
])
def test_invalid_schedule(bad):
    with pytest.raises(ValueError):
        Schedule(**{**dict(capacity=4, k=3, tau=.2), **bad})
