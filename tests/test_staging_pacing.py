"""Tests for CPU causal feedback staging pacing reference."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np
import pytest

from luckyroute.prefetch_budget import StagingBudget
from luckyroute.staging_pacing import cutoff, replay, take
from scripts.replay_lookahead import simulate as lookahead_simulate


def test_cutoff_boundary_and_interior():
    assert cutoff(None, 10, 0) is None
    assert cutoff(0.0, 10, 5) == 0.0
    assert cutoff(1.0, 10, 5) == 1.0
    assert cutoff(0.5, 0, 0) == 0.5
    assert cutoff(0.5, 10, 10) == 0.5

    c_low = cutoff(0.5, 10, 20)
    c_high = cutoff(0.5, 10, 0)
    assert c_low is not None and c_high is not None
    assert c_low < 0.5 < c_high


def test_take_causal_prefix_and_validation():
    k, wh = take([0.9, 0.4, 0.1, -math.inf], 0.5, 10, 1)
    assert (k, wh) == (1, 0)
    k2, wh2 = take([0.9, 0.8, 0.7], None, 10, 1)
    assert (k2, wh2) == (1, 2)

    with pytest.raises(ValueError):
        take([0.5, float("nan")], 0.5, 10, 5)
    with pytest.raises(ValueError):
        take([-math.inf, 0.5], 0.5, 10, 5)
    with pytest.raises(ValueError):
        take([0.2, 0.8], 0.5, 10, 5)


def test_replay_matches_staging_budget_and_lookahead_at_target_zero():
    rng = np.random.default_rng(42)
    base = rng.integers(1, 5, size=(6, 4), dtype=np.int64)
    scores = np.sort(rng.uniform(0.0, 1.0, size=(6, 3, 3)), axis=2)[:, :, ::-1]
    success = rng.random((6, 3, 3)) < 0.5
    # Ensure per-layer hits <= base[:, 1:]
    for b in range(6):
        for l in range(3):
            cap = int(base[b, l + 1])
            idx = np.flatnonzero(success[b, l])
            if len(idx) > cap:
                success[b, l, idx[cap:]] = False

    res = replay(base, scores, success, tau=0.3, target=0)
    sim = lookahead_simulate(base, scores, success, rate=5, cutoff=0.3)
    assert res["demand"] == sim["demand"]
    assert res["covered"] == sim["covered"]
    assert res["wasted"] == sim["wasted"]
    assert res["withheld"] == sim["withheld"]

    budget = StagingBudget(slots=3, rate=Fraction(1, 20))
    for b in range(6):
        zero_ticket = budget.reserve(())
        budget.settle(zero_ticket, range(int(base[b, 0])))
        for l in range(3):
            credit = budget.available
            k, _ = take(scores[b, l], 0.3, 0, credit)
            offered = [i for i, v in enumerate(scores[b, l]) if v > 0.3]
            ticket = budget.reserve(offered)
            chosen = ticket.experts
            hits = [i for i in chosen if success[b, l, i]]
            need_count = int(base[b, l + 1])
            extra_ids = [100 + b * 1000 + l * 100 + j for j in range(max(0, need_count - len(hits)))]
            misses = hits + extra_ids
            budget.settle(ticket, misses)
    assert budget.settled.demand == res["demand"]
    assert budget.settled.covered == res["covered"]
    assert budget.settled.wasted == res["wasted"]
    assert budget.settled.total == res["demand"] + res["wasted"]


def test_label_independence_until_change_and_no_cross_window_credit():
    base = np.array([[40, 2, 2], [40, 2, 2]], dtype=np.int64)
    values = np.array([
        [[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]],
        [[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]],
    ], dtype=np.float64)
    s1 = np.array([
        [[True, False, False], [True, False, False]],
        [[True, False, False], [True, False, False]],
    ], dtype=bool)
    s2 = s1.copy()
    s2[-1, -1, 0] = False

    r1 = replay(base, values, s1, tau=0.5, target=5)
    r2 = replay(base, values, s2, tau=0.5, target=5)
    assert r1["withheld"] == r2["withheld"]
    assert r1["covered"] - r2["covered"] == 1
    assert r2["wasted"] - r1["wasted"] == 1

    # No cross-window credit: separate replay calls start from 0
    w1 = replay(base[:1], values[:1], s1[:1], tau=0.5, target=5)
    w2 = replay(base[1:], values[1:], s1[1:], tau=0.5, target=5)
    assert w1["demand"] == 44
    assert w2["demand"] == 44


def test_no_cross_window_credit_full_replay_vs_separate_replays():
    base = np.array([[20, 0], [0, 1]], dtype=np.int64)
    values = np.array([
        [[float("-inf")]],
        [[0.9]],
    ], dtype=np.float64)
    hits = np.array([
        [[False]],
        [[True]],
    ], dtype=bool)

    whole = replay(base, values, hits, tau=0.5, target=0)
    part1 = replay(base[:1], values[:1], hits[:1], tau=0.5, target=0)
    part2 = replay(base[1:], values[1:], hits[1:], tau=0.5, target=0)
    assert whole["covered"] == 1
    assert part1["covered"] + part2["covered"] == 0


def test_invalid_shapes_and_types():
    base = np.ones((2, 3), dtype=np.int64)
    values = np.full((2, 2, 2), 0.5, dtype=np.float64)
    success = np.zeros((2, 2, 2), dtype=bool)
    with pytest.raises(ValueError):
        replay(base, values, success, tau=0.5, target=1)
    with pytest.raises(ValueError):
        cutoff(np.bool_(True), 10, 5)
    with pytest.raises(ValueError):
        cutoff(float("nan"), 10, 5)


def test_invalid_hidden_excess_and_ties():
    base = np.array([[60, 1, 1]], dtype=np.int64)
    values = np.array([[[0.8, 0.8, 0.8], [0.8, 0.8, 0.8]]], dtype=np.float64)
    # Excess hits on layer 1 (2 hits > base[0, 1] == 1)
    bad_success = np.array([[[True, True, False], [False, False, False]]], dtype=bool)
    with pytest.raises(ValueError):
        replay(base, values, bad_success, tau=0.5, target=5)

    good_success = np.array([[[True, False, False], [False, False, False]]], dtype=bool)
    res = replay(base, values, good_success, tau=0.5, target=5)
    assert res["covered"] == 1


def test_causality_at_final_step_and_staging_budget_nonzero_target():
    base = np.array([[40, 2, 2]], dtype=np.int64)
    values = np.array([[[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]]], dtype=np.float64)
    s_a = np.array([[[True, False, False], [True, False, False]]], dtype=bool)
    s_b = np.array([[[True, False, False], [False, False, False]]], dtype=bool)
    r_a = replay(base, values, s_a, tau=0.5, target=5)
    r_b = replay(base, values, s_b, tau=0.5, target=5)
    assert r_a["withheld"] == r_b["withheld"]
    assert r_a["covered"] == r_b["covered"] + 1

    # Static parity with StagingBudget (tau=0.0, target=0)
    r_stat = replay(base, values, s_a, tau=0.0, target=0)
    budget = StagingBudget(slots=3, rate=Fraction(1, 20))
    zero_ticket = budget.reserve(())
    budget.settle(zero_ticket, range(int(base[0, 0])))
    for l in range(2):
        credit = budget.available
        k, _ = take(values[0, l], 0.0, 0, credit)
        offered = [i for i, v in enumerate(values[0, l]) if v > 0.0]
        ticket = budget.reserve(offered)
        hits = [i for i in ticket.experts if s_a[0, l, i]]
        need_count = int(base[0, l + 1])
        misses = hits + [100 + l * 100 + j for j in range(max(0, need_count - len(hits)))]
        budget.settle(ticket, misses)
    assert budget.settled.demand == r_stat["demand"]
    assert budget.settled.covered == r_stat["covered"]
    assert budget.settled.wasted == r_stat["wasted"]
    assert budget.settled.total == r_stat["demand"] + r_stat["wasted"]
