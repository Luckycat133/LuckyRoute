"""Synthetic stress and property tests for screened placement transfer."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute.placement_transfer import DEFAULT_WEIGHTS, rank_mask, transfer
from luckyroute.tie_transfer import screened_pool, screened_transfer


def _assert_caps_and_unchanged(mask, caps, src_before, chunks_before, src, chunks):
    caps_arr = np.asarray(caps, dtype=np.int64)
    assert mask.dtype == bool
    assert mask.shape == src.shape
    assert np.array_equal(mask.sum(axis=1), caps_arr)
    assert np.array_equal(src, src_before)
    assert np.array_equal(chunks, chunks_before)


def test_screened_transfer_property_matches_local_or_transfer():
    rng = np.random.default_rng(20261229)
    for _ in range(40):
        layers = int(rng.integers(2, 6))
        experts = int(rng.integers(3, 9))
        n_chunks = int(rng.integers(2, 6))
        caps = rng.integers(1, experts, size=layers).tolist()
        source_blocks = int(rng.integers(1, 12))
        size = int(rng.integers(1, 12))
        local_blocks = size * n_chunks
        src = rng.integers(0, source_blocks + 1, size=(layers, experts))
        src[:, 0] = np.maximum(src[:, 0], 1)
        chunks = rng.integers(0, size + 1, size=(n_chunks, layers, experts))
        chunks[:, :, 0] = np.maximum(chunks[:, :, 0], 1)

        src_copy = src.copy()
        chunks_copy = chunks.copy()

        pooled_mask, pool_info = screened_pool(
            src, chunks, caps, source_blocks=source_blocks, local_blocks=local_blocks
        )
        _assert_caps_and_unchanged(pooled_mask, caps, src_copy, chunks_copy, src, chunks)

        mask, info = screened_transfer(
            src, chunks, caps, source_blocks=source_blocks, local_blocks=local_blocks
        )
        _assert_caps_and_unchanged(mask, caps, src_copy, chunks_copy, src, chunks)

        assert info["admitted"] is pool_info["admitted"]
        assert info["excess_fraction"] == pool_info["excess_fraction"]

        if not pool_info["admitted"]:
            local_mask = rank_mask(chunks.sum(axis=0), caps)
            assert np.array_equal(mask, local_mask)
            assert info["weight"] == 0.0
            assert info["fold_totals"] == {}
        else:
            exp_mask, exp_w, exp_totals = transfer(src, chunks, caps)
            assert np.array_equal(mask, exp_mask)
            assert info["weight"] == exp_w
            assert info["fold_totals"] == {str(k): v for k, v in exp_totals.items()}
            assert str(exp_w) in info["fold_totals"]


def test_zero_excess_flat_prior_and_local():
    src = np.ones((2, 4), dtype=np.int64)
    chunks = np.ones((3, 2, 4), dtype=np.int64)
    caps = [2, 2]

    pooled_mask, pool_info = screened_pool(src, chunks, caps, source_blocks=2, local_blocks=5)
    assert pool_info["admitted"] is False
    assert pool_info["excess_fraction"] is None
    assert pool_info["source_share"] == 0.0
    assert np.array_equal(pooled_mask, rank_mask(chunks.sum(axis=0), caps))

    mask, info = screened_transfer(src, chunks, caps, source_blocks=2, local_blocks=5)
    assert info["admitted"] is False
    assert info["excess_fraction"] is None
    assert info["weight"] == 0.0
    assert info["fold_totals"] == {}
    assert np.array_equal(mask, pooled_mask)


def test_invalid_bounds_and_single_chunk():
    src = np.array([[2, 1, 0], [1, 2, 0]], dtype=np.int64)
    single_chunk = np.array([[[2, 1, 0], [1, 2, 0]]], dtype=np.int64)
    caps = [1, 1]

    with pytest.raises(ValueError):
        screened_transfer(src, single_chunk, caps, source_blocks=2, local_blocks=2)

    chunks = np.array([
        [[2, 1, 0], [1, 2, 0]],
        [[1, 2, 0], [2, 1, 0]],
    ], dtype=np.int64)
    with pytest.raises(ValueError):
        screened_pool(src, chunks, caps, source_blocks=0, local_blocks=2)
    with pytest.raises(ValueError):
        screened_pool(src, chunks, caps, source_blocks=2, local_blocks=0)
    with pytest.raises(ValueError):
        screened_pool(src, chunks, caps, source_blocks=1, local_blocks=2)
    with pytest.raises(ValueError):
        screened_pool(src, chunks, caps, source_blocks=2, local_blocks=1)


def test_independent_heldout_cost_matches_cv_metrics():
    src = np.array([[9, 1, 1, 0], [1, 9, 1, 0]], dtype=np.int64)
    chunks = np.array([
        [[8, 2, 1, 0], [2, 8, 1, 0]],
        [[7, 3, 1, 0], [3, 7, 1, 0]],
        [[9, 1, 2, 0], [1, 9, 2, 0]],
    ], dtype=np.int64)
    caps = [1, 1]

    mask, info = screened_transfer(src, chunks, caps, source_blocks=10, local_blocks=30)
    assert info["admitted"] is True

    weights = [float(w) for w in DEFAULT_WEIGHTS]
    p_src = src / src.sum(axis=1, keepdims=True)
    total = chunks.sum(axis=0).astype(np.float64)

    manual_totals = {}
    for w in weights:
        fold_sum = 0
        for fold_idx in range(chunks.shape[0]):
            held = chunks[fold_idx]
            q = total - held
            q_train = q / q.sum(axis=1, keepdims=True)
            scores = w * p_src + (1-w) * q_train
            order = np.argsort(-scores, axis=1, kind="stable")
            chosen = np.zeros_like(held, dtype=bool)
            for layer_idx, cap in enumerate(caps):
                chosen[layer_idx, order[layer_idx, :cap]] = True
            fold_sum += int(held[~chosen].sum())
        manual_totals[str(w)] = fold_sum

    assert info["fold_totals"] == manual_totals
    best_w_str = min(weights, key=lambda w: (manual_totals[str(w)], w))
    assert str(best_w_str) == str(info["weight"])
    assert mask.shape == src.shape
