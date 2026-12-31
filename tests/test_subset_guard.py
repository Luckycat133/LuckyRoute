"""CPU NumPy-only tests for both subset selectors."""
from __future__ import annotations

import numpy as np
import pytest

from luckyroute.subset_guard import select_subset, select_sorted


def _tv_actual(scores: np.ndarray, orig: np.ndarray, chosen: np.ndarray) -> float:
    experts = scores.shape[0]
    p = np.zeros(experts, dtype=np.float64)
    q = np.zeros(experts, dtype=np.float64)
    np.add.at(p, orig, scores[orig])
    np.add.at(q, chosen, scores[chosen])
    sp, sq = p.sum(), q.sum()
    if sp <= 0.0:
        return 0.0 if sq <= 0.0 else 1.0
    if sq <= 0.0:
        return 1.0
    return float(0.5 * np.abs(p / sp - q / sq).sum())


def _reference_select(keys, scores, resident, k, threshold, width, frequency, sorted_mode=False):
    n, experts = keys.shape
    res_set = set(np.flatnonzero(resident).tolist())
    out = np.empty((n, k), dtype=np.int64)
    for b in range(0, n, width):
        paid: set[int] = set()
        history = np.zeros(experts, dtype=np.int64)
        for r in range(b, b + width):
            orig = np.argsort(-keys[r], kind="stable")[:k]
            orig_list = [int(i) for i in orig]
            orig_set = set(orig_list)
            cold = [i for i in orig_list if i not in res_set and i not in paid]
            avail_hot = sorted(res_set - orig_set, key=lambda i: (-keys[r,i], i))
            # A recurrence-first prefix competes only at the best cardinality.
            preference = sorted(cold, key=lambda i: (history[i], scores[r, i], -orig_list.index(i)))
            best_key = None
            best_choice = None
            for mask in range(1 << len(cold)):
                dropped = {cold[j] for j in range(len(cold)) if (mask >> j) & 1}
                retained = [i for i in orig_list if i not in dropped]
                need = k - len(retained)
                if len(avail_hot) < need:
                    continue
                chosen = np.array(retained + avail_hot[:need], dtype=np.int64)
                tv = _tv_actual(scores[r], orig, chosen)
                if mask != 0 and (float(scores[r, orig].sum()) <= 0.0 or tv > threshold):
                    continue
                dropped_new = len(dropped)
                hist_sum = int(history[list(dropped)].sum()) if (frequency and dropped) else 0
                rank_pen = sum(1 << (k - 1 - rank) for rank, i in enumerate(orig_list) if i in dropped)
                cand_key = (-dropped_new, hist_sum if frequency else 0, rank_pen)
                if sorted_mode:
                    matches = frequency and dropped == set(preference[:dropped_new])
                    cand_key = (-dropped_new, not matches, float(scores[r, list(dropped)].sum()), rank_pen)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_choice = chosen
            assert best_choice is not None
            order = np.lexsort((best_choice, -keys[r, best_choice]))
            out[r] = best_choice[order]
            paid |= {i for i in out[r].tolist() if i not in res_set}
            for i in orig_list:
                history[i] += 1
    return out


@pytest.mark.parametrize("width", [1, 2, 8, 16])
@pytest.mark.parametrize("k", [1, 2, 4, 6])
@pytest.mark.parametrize("frequency", [False, True])
@pytest.mark.parametrize("select", [select_subset, select_sorted])
def test_exhaustive_matches_reference_random_blocks(width, k, frequency, select):
    rng = np.random.default_rng(100 + width * 31 + k * 7 + int(frequency))
    experts = max(k + 6, 12)
    n_blocks = 3
    for res_count in (0, 1, k // 2, k, experts):
        resident = np.zeros(experts, dtype=bool)
        resident[rng.choice(experts, size=res_count, replace=False)] = True
        keys = rng.uniform(-5.0, 5.0, size=(n_blocks * width, experts))
        scores = rng.uniform(0.05, 2.0, size=(n_blocks * width, experts))
        for threshold in (0.0, 0.2, 0.6, 0.99):
            got = select(keys, scores, resident, k, threshold, width, frequency=frequency)
            exp = _reference_select(keys, scores, resident, k, threshold, width, frequency, select is select_sorted)
            np.testing.assert_array_equal(got, exp)


@pytest.mark.parametrize("select", [select_subset, select_sorted])
def test_ties_frequency_and_rank_order(select):
    # Omitted ID 2 recurs in row two and competes with the higher-ranked ID 1.
    keys = np.array([[3., 0., 2., 1.], [0., 4., 3., 1.]])
    scores = np.ones_like(keys)
    hot = np.array([False, False, False, True])
    assert select(keys, scores, hot, 2, .51, 2, frequency=False).tolist() == [[0, 3], [1, 3]]
    assert select(keys, scores, hot, 2, .51, 2, frequency=True).tolist() == [[0, 3], [2, 3]]


@pytest.mark.parametrize("select", [select_subset, select_sorted])
def test_causality_and_isolated_zero_gate_fallback(select):
    rng = np.random.default_rng(42)
    experts, k, width = 10, 4, 2
    resident = np.array([True, True, True, True, False, False, False, False, False, False])
    keys = rng.uniform(-2.0, 2.0, size=(4 * width, experts))
    scores = rng.uniform(0.1, 1.0, size=(4 * width, experts))
    got_a = select(keys, scores, resident, k, 0.5, width, frequency=True)
    keys_mut = keys.copy()
    scores_mut = scores.copy()
    keys_mut[1:] = rng.uniform(-2.0, 2.0, size=(7, experts))
    scores_mut[1:] = rng.uniform(0.1, 1.0, size=(7, experts))
    got_b = select(keys_mut, scores_mut, resident, k, 0.5, width, frequency=True)
    np.testing.assert_array_equal(got_a[:1], got_b[:1])

    scores_zero = scores.copy()
    scores_zero[1] = 0.0
    got_z = select(keys, scores_zero, resident, k, 0.5, width, frequency=True)
    exp_z = _reference_select(keys, scores_zero, resident, k, 0.5, width, True, select is select_sorted)
    np.testing.assert_array_equal(got_z, exp_z)
