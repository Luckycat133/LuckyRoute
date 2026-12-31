"""Tests for the exact hindsight staging allocation oracle."""
from __future__ import annotations

import itertools
import random
import pytest
import numpy as np

from luckyroute import staging_oracle as oracle


def _replay_feasible(base, sizes, success, takes, rate):
    total_base = 0
    total_waste = 0
    total_cov = 0
    for t, (b, s, k) in enumerate(zip(base, sizes, takes)):
        assert 0 <= k <= s
        cap = (total_base * rate) // 100
        assert total_waste + k <= cap, f"reservation violated at t={t}: {total_waste}+{k} > {cap}"
        hits = sum(1 for j in range(k) if success[t, j])
        waste = k - hits
        total_cov += hits
        total_waste += waste
        total_base += b
    return total_cov, total_waste


def _brute_force_solve(base, sizes, success, rate):
    T = len(base)
    best = (-1, 10**18, (0,) * T)
    ranges = [range(s + 1) for s in sizes]
    for takes in itertools.product(*ranges):
        total_base = 0
        total_waste = 0
        total_cov = 0
        ok = True
        for t, (b, s, k) in enumerate(zip(base, sizes, takes)):
            cap = (total_base * rate) // 100
            if total_waste + k > cap:
                ok = False
                break
            hits = sum(1 for j in range(k) if success[t, j])
            total_cov += hits
            total_waste += (k - hits)
            total_base += b
        if not ok:
            continue
        cand = (total_cov, -total_waste, takes)
        best_key = (best[0], -best[1], best[2])
        if (total_cov > best[0]) or (total_cov == best[0] and total_waste < best[1]):
            best = (total_cov, total_waste, takes)
    if best[0] < 0:
        return 0, 0, (0,) * T
    return best


def test_empty_events():
    rec = oracle.solve([], [], np.empty((0, 3), dtype=bool), rate=5)
    assert rec.covered == 0
    assert rec.wasted == 0
    assert rec.takes == ()
    assert rec.feasible is True


def test_stale_vs_new_credit_counterexample():
    # At t=0, base=0 -> cap=0, so k=0.
    # At t=1, base=100 -> cap=0, so k=0.
    # At t=2, base=100 -> cap=5. If we spend 5 on misses at t=2, we can't use more later.
    # Compare spending early vs holding credit for a guaranteed hit later.
    base = [0, 100, 100, 100]
    sizes = [3, 3, 3, 3]
    success = np.array([
        [False, False, False],
        [False, False, False],
        [False, False, False],  # t=2 has only misses
        [True, True, True],     # t=3 has guaranteed hits, but cap at t=3 is floor(300*5/100)=15
    ], dtype=bool)
    rec = oracle.solve(base, sizes, success, rate=5)
    cov, wst = _replay_feasible(base, sizes, success, rec.takes, rate=5)
    assert (cov, wst) == (rec.covered, rec.wasted)
    bf_cov, bf_wst, _ = _brute_force_solve(base, sizes, success, rate=5)
    assert rec.covered == bf_cov
    assert rec.wasted == bf_wst


def test_reservation_enforced_even_for_certain_success():
    # Even when success[t, 0] is True (0 net waste), at t=0 cap=0 so k must be 0.
    # At t=1, prior base=100 -> cap=5, so k=1 is feasible.
    base = [100, 100]
    sizes = [1, 1]
    success = np.array([[True], [True]], dtype=bool)
    rec = oracle.solve(base, sizes, success, rate=5)
    assert rec.takes[0] == 0
    assert rec.takes[1] == 1
    assert rec.covered == 1
    assert rec.wasted == 0


def test_exhaustive_small_randomized_with_ties():
    rng = random.Random(42)
    positive_waste_seen = False
    for _ in range(180):
        T = 4
        B = 3
        base = [rng.choice([0, 1, 2, 20, 40, 100]) for _ in range(T)]
        sizes = [rng.randint(0, B) for _ in range(T)]
        success = np.zeros((T, B), dtype=bool)
        for t in range(T):
            max_hits = min(sizes[t], base[t])
            if sizes[t] > 0 and max_hits > 0:
                n_hits = rng.randint(0, max_hits)
                for j in rng.sample(range(sizes[t]), n_hits):
                    success[t, j] = True
        rate = rng.choice([0, 5, 10, 20, 50])
        rec = oracle.solve(base, sizes, success, rate=rate)
        cov, wst = _replay_feasible(base, sizes, success, rec.takes, rate=rate)
        assert (cov, wst) == (rec.covered, rec.wasted)
        bf_cov, bf_wst, _ = _brute_force_solve(base, sizes, success, rate=rate)
        assert rec.covered == bf_cov
        assert rec.wasted == bf_wst
        if rec.wasted > 0:
            positive_waste_seen = True

        # Deterministic reconstruction check
        rec2 = oracle.solve(base, sizes, success, rate=rate)
        assert rec2 == rec

        # Domination over random feasible choices
        for _ in range(25):
            takes = []
            w = 0
            b_sum = 0
            for t in range(T):
                cap = (b_sum * rate) // 100
                hi = min(sizes[t], max(0, cap - w))
                k = rng.randint(0, hi) if hi > 0 else 0
                takes.append(k)
                hits = sum(1 for j in range(k) if success[t, j])
                w += k - hits
                b_sum += base[t]
            c_cov, c_wst = _replay_feasible(base, sizes, success, takes, rate=rate)
            assert (rec.covered > c_cov) or (rec.covered == c_cov and rec.wasted <= c_wst)
    assert positive_waste_seen


def test_malformed_inputs():
    # Negative base
    with pytest.raises(ValueError):
        oracle.solve([-1], [1], np.array([[False]]), rate=5)
    # Bool in base
    with pytest.raises(ValueError):
        oracle.solve([True], [1], np.array([[False]]), rate=5)
    # Mismatched lengths
    with pytest.raises(ValueError):
        oracle.solve([1, 2], [1], np.array([[False], [False]]), rate=5)
    with pytest.raises(ValueError):
        oracle.solve([1], [1, 2], np.array([[False], [False]]), rate=5)
    # sizes > B
    with pytest.raises(ValueError):
        oracle.solve([10], [3], np.array([[False, False]]), rate=5)
    # success True after sizes[t]
    with pytest.raises(ValueError):
        oracle.solve([10], [1], np.array([[False, True]]), rate=5)
    # success count > base[t]
    with pytest.raises(ValueError):
        oracle.solve([1], [2], np.array([[True, True]]), rate=5)
    # Negative rate
    with pytest.raises(ValueError):
        oracle.solve([10], [1], np.array([[True]]), rate=-1)
    # 1D success
    with pytest.raises(ValueError):
        oracle.solve([10], [1], np.array([True], dtype=bool), rate=5)
    # Non-bool sequence in success
    with pytest.raises(ValueError):
        oracle.solve([10], [1], [[1]], rate=5)
    # Bool in sizes and rate
    with pytest.raises(ValueError):
        oracle.solve([10], [True], np.array([[False]]), rate=5)
    with pytest.raises(ValueError):
        oracle.solve([10], [1], np.array([[False]]), rate=True)


def test_huge_capacity_and_int64_safety():
    huge = (1 << 62) + 7
    base = [huge, huge]
    sizes = [0, 0]
    success = np.zeros((2, 1), dtype=bool)
    rec = oracle.solve(base, sizes, success, rate=5)
    assert rec.feasible is True
    assert rec.covered == 0
    assert rec.wasted == 0
    assert rec.cap_by_step[1] == (huge * 5) // 100


def test_backpointer_workspace_guard():
    base = [10**9] * 100_000
    sizes = [1] * 100_000
    success = np.ones((100_000, 1), dtype=bool)
    with pytest.raises(ValueError, match="MAX_BACKPOINTER_CELLS|workspace"):
        oracle.solve(base, sizes, success, rate=50)



def test_min_waste_tie_break_deterministic():
    base = [40, 1, 2]
    sizes = [0, 2, 2]
    success = np.array([
        [False, False],
        [False, True],
        [True, True],
    ], dtype=bool)
    rec = oracle.solve(base, sizes, success, rate=5)
    assert rec.feasible is True
    assert rec.covered == 2
    assert rec.wasted == 0
    assert rec.takes == (0, 0, 2)
    cov, wst = _replay_feasible(base, sizes, success, rec.takes, rate=5)
    assert (cov, wst) == (2, 0)


def test_paid_prefix_no_subsequent_event():
    base = [40, 1]
    sizes = [0, 2]
    success = np.array([
        [False, False],
        [False, True],
    ], dtype=bool)
    rec = oracle.solve(base, sizes, success, rate=5)
    assert rec.feasible is True
    assert rec.covered == 1
    assert rec.wasted == 1
    assert rec.takes == (0, 2)
    cov, wst = _replay_feasible(base, sizes, success, rec.takes, rate=5)
    assert (cov, wst) == (1, 1)
