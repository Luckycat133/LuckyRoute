"""Tests for the bounded diagnostic CPU exact oracle."""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
import pytest

from luckyroute.verification import required_cold, rerank_blocks
from luckyroute.verification_oracle import oracle


def _brute_force_oracle(keys: np.ndarray, first: np.ndarray, hot: np.ndarray) -> int:
    width, num_experts = keys.shape
    k = first.shape[1]
    hot_set = set(int(i) for i in np.flatnonzero(hot))
    cold_universe = sorted(set(int(i) for i in first.ravel()) - hot_set)

    prefix_sets: list[set[int]] = []
    running: set[int] = set()
    for t in range(width):
        running = running | set(int(i) for i in first[t])
        prefix_sets.append(running)

    best = len(cold_universe)
    for r in range(len(cold_universe) + 1):
        for sub in combinations(cold_universe, r):
            sub_set = set(sub)
            ok = True
            for t in range(width):
                allowed = hot_set | (prefix_sets[t] & sub_set)
                candidates = combinations(allowed, k)
                target = math.fsum(float(keys[t, i]) for i in first[t])
                if not any(math.fsum(float(keys[t, i]) for i in c) >= target for c in candidates):
                    ok = False
                    break
            if ok:
                return len(sub_set)
    return best


def test_all_mandatory_and_a_distinct_joint_gap():
    hot = np.array([True, True, False, False])
    first = np.array([[2, 3]])
    for scores, n_required, best in [
        ([0, 0, 3, 3], 2, 2), ([5, 0, 3, 3], 0, 1), ([3, 3, 3, 3], 0, 0)
    ]:
        x = np.array([scores], dtype=np.float32)
        req = required_cold(x[None], first[None], hot, prefix=True)[0]
        feas = rerank_blocks(x[None], first[None], hot, "minimum")[0]
        answer = oracle(x, first, hot, req, feas)
        assert req.sum() == n_required and answer["optional"] == 2 - n_required
        assert answer["lower"] == answer["upper"] == best


def test_later_requests_cannot_be_used_to_pay_an_earlier_floor():
    keys = np.array([[0., 5., 6.], [0., 1., 10.]])
    first = np.array([[1], [2]])
    hot = np.array([True, False, False])
    req = np.zeros(3, dtype=bool)
    assert oracle(keys, first, hot, req, first)["lower"] == 2
    with pytest.raises(ValueError, match="ineligible"):
        oracle(keys, first, hot, req, [[2], [2]])
    with pytest.raises(ValueError, match="floor"):
        oracle(keys, first, hot, req, [[0], [2]])


def test_oracle_max_subsets_cap_reports_unresolved_bounds():
    keys = np.array(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1],
            [1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    first = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    hot = np.zeros(8, dtype=bool)
    req = np.zeros(8, dtype=bool)
    feas = first.copy()

    res = oracle(keys, first, hot, req, feas, max_subsets=1)
    assert res["examined"] == 1
    assert res["lower"] < res["upper"]
    assert res["lower"] == 1


def test_oracle_validates_inputs_without_mutation():
    keys = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    keys_orig = keys.copy()
    first = np.array([[0, 1]], dtype=np.int64)
    first_orig = first.copy()
    hot = np.array([True, False, False], dtype=bool)
    hot_orig = hot.copy()
    req = np.array([False, False, False], dtype=bool)
    req_orig = req.copy()
    feas = first.copy()

    res = oracle(keys, first, hot, req, feas)
    assert set(res.keys()) == {"lower", "upper", "examined", "optional"}
    np.testing.assert_array_equal(keys, keys_orig)
    np.testing.assert_array_equal(first, first_orig)
    np.testing.assert_array_equal(hot, hot_orig)
    np.testing.assert_array_equal(req, req_orig)

    with pytest.raises(ValueError):
        oracle(np.array([[np.inf, 1.0]], dtype=np.float32), [[0]], [True, False], [False, False], [[0]])
    with pytest.raises(ValueError):
        oracle(keys, [[0, 0]], hot, req, feas)


def test_oracle_matches_exhaustive_tiny_randomized():
    rng = np.random.default_rng(2026)
    for _ in range(25):
        width = int(rng.integers(1, 4))
        num_experts = 5
        k = int(rng.integers(1, 3))
        keys = rng.integers(-2, 6, size=(width, num_experts)).astype(np.float32)
        first = np.array([rng.choice(num_experts, size=k, replace=False) for _ in range(width)], dtype=np.int64)
        hot = rng.random(num_experts) > 0.6
        req = required_cold(keys[None], first[None], hot, prefix=True)[0]
        feas = rerank_blocks(keys[None], first[None], hot, "minimum")[0]

        res = oracle(keys, first, hot, req, feas, max_subsets=50000)
        assert res["lower"] == res["upper"] == _brute_force_oracle(keys, first, hot)
        assert res["lower"] >= int(req.sum())
