"""Tests for bounded cold-ID reuse and rank recovery."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute.pin_reuse import recover


def _serial_recover(native_layer, first_layer, hot_layer, cap, kept):
    rows, k = native_layer.shape
    pins = []
    out = np.zeros_like(native_layer)
    committed_pins = []
    for t in range(rows):
        x, p = list(native_layer[t]), list(first_layer[t])
        touched = [v for v in x if v in p or v in pins]
        selected = (touched + [v for v in p if v not in x])[:k]
        out[t] = np.asarray(selected, dtype=native_layer.dtype)
        cold = [i for i in touched if not hot_layer[i]]
        pins = (cold + [i for i in pins if i not in cold])[:cap]
        if t + 1 == kept:
            committed_pins = list(pins)
    return out, committed_pins


@pytest.mark.parametrize("cap", [0, 1, 2, 4])
def test_matches_literal_serial_per_layer(cap):
    native = np.array([[[0, 1], [1, 2]], [[1, 3], [2, 4]], [[3, 0], [4, 1]]], dtype=np.int64)
    first = np.array([[[0, 4], [1, 3]], [[1, 0], [2, 3]], [[3, 0], [4, 1]]], dtype=np.int64)
    hot = np.array([[True, False, False, False, True], [False, True, False, True, False]])
    caps = np.array([cap, min(hot.shape[1], cap + 1)], dtype=np.int64)
    out, committed = recover(native, first, hot, caps, kept=native.shape[0])
    assert out.shape == native.shape and out.dtype == native.dtype
    assert committed.shape == hot.shape and not committed.flags.writeable
    for layer in range(native.shape[1]):
        exp_out, exp_pins = _serial_recover(
            native[:, layer], first[:, layer], hot[layer], int(caps[layer]), native.shape[0]
        )
        np.testing.assert_array_equal(out[:, layer], exp_out)
        expected = np.zeros(hot.shape[1], dtype=np.int64)
        expected[exp_pins] = np.arange(1, len(exp_pins)+1)
        np.testing.assert_array_equal(committed[layer], expected)


def test_simultaneous_hits_and_discard_suffix():
    native = np.array([[[1, 2]], [[3, 2]], [[2, 1]]], dtype=np.int64)
    first = np.array([[[1, 2]], [[3, 0]], [[0, 4]]], dtype=np.int64)
    hot = np.array([[True, False, False, False, True]], dtype=np.bool_)
    out_full, ranks_full = recover(native, first, hot, 2, kept=3)
    out_prefix, ranks_prefix = recover(native, first, hot, 2, kept=1)
    out_zero, ranks_zero = recover(native, first, hot, 2, kept=0)
    assert out_full.shape == (3, 1, 2) and out_full.dtype == np.int64
    assert ranks_full.shape == (1, 5) and ranks_full.dtype == np.int64
    np.testing.assert_array_equal(ranks_prefix, np.array([[0, 1, 2, 0, 0]], dtype=np.int64))
    np.testing.assert_array_equal(ranks_full, np.array([[0, 0, 1, 2, 0]], dtype=np.int64))
    np.testing.assert_array_equal(ranks_zero, np.zeros((1, 5), dtype=np.int64))
    assert out_full[1, 0].tolist() == [3, 2]
    assert out_full[2, 0].tolist() == [2, 0]
    np.testing.assert_array_equal(out_prefix, out_full)
    np.testing.assert_array_equal(out_zero, out_full)


def test_no_mutation_and_partition_composition():
    native = np.array([[[1, 2]], [[3, 2]], [[2, 1]], [[1, 3]]], dtype=np.int64)
    first = np.array([[[1, 2]], [[3, 0]], [[0, 4]], [[1, 4]]], dtype=np.int64)
    hot = np.array([[True, False, False, False, True]], dtype=np.bool_)
    native_orig, first_orig, hot_orig = native.copy(), first.copy(), hot.copy()
    out_all, ranks_all = recover(native, first, hot, 2, kept=4)
    out_1, ranks_1 = recover(native[:2], first[:2], hot, 2, kept=2)
    out_2, ranks_2 = recover(native[2:], first[2:], hot, 2, kept=2, ranks=ranks_1)
    _, saved = recover(native[2:], first[2:], hot, 2, kept=0, ranks=ranks_1)
    np.testing.assert_array_equal(ranks_1, [[0, 0, 2, 1, 0]])
    np.testing.assert_array_equal(saved, ranks_1)
    np.testing.assert_array_equal(native, native_orig)
    np.testing.assert_array_equal(first, first_orig)
    np.testing.assert_array_equal(hot, hot_orig)
    np.testing.assert_array_equal(np.concatenate([out_1, out_2], axis=0), out_all)
    np.testing.assert_array_equal(ranks_2, ranks_all)


def test_invalid_masks_ranks_and_kept():
    native = np.array([[[0, 1]]], dtype=np.int64)
    first = np.array([[[0, 2]]], dtype=np.int64)
    all_cold = np.array([[False, False, False]], dtype=np.bool_)
    hot = np.array([[False, False, True]], dtype=np.bool_)
    with pytest.raises(ValueError):
        recover(native, first, all_cold, 1, kept=1)
    for bad_ranks in (
        np.array([[0, 0, 1]], dtype=np.int64),
        np.array([[1, 1, 0]], dtype=np.int64),
        np.array([[0, 2, 0]], dtype=np.int64),
        np.array([[1, 3, 0]], dtype=np.int64),
        np.array([[1.5, 0, 0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            recover(native, first, hot, 2, kept=1, ranks=bad_ranks)
    with pytest.raises(ValueError):
        recover(native, first, hot, 1, kept=2)
