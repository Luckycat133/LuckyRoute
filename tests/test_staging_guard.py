from __future__ import annotations

import math
import numpy as np
import pytest

from luckyroute import staging_guard as sg
from luckyroute import staging_utility as su


def _make_thresholds(mid: float = 0.5) -> tuple[float, ...]:
    return (math.inf, mid, 0.85)


def test_boundary_example_stop_and_counters() -> None:
    base = np.array([[[60, 1, 1, 1]]], dtype=np.int64)
    values = np.full((1, 1, 3, 3), 0.9, dtype=np.float64)
    values[0, 0, :, 0] = 0.95
    values[0, 0, :, 1] = 0.90
    values[0, 0, :, 2] = 0.85
    success = np.zeros((1, 1, 3, 3), dtype=bool)
    thresholds = _make_thresholds(0.5)
    choices = (1, 1, 1)

    res = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=2)
    assert isinstance(res, list) and len(res) == 1
    row = res[0]
    for k in ("hits", "waste", "projections", "demand", "j100", "min_j100", "stopped", "clipped"):
        assert k in row
        assert type(row[k]) is int
    assert row["projections"] == 1
    assert row["hits"] == 0
    assert row["waste"] == 1
    assert row["clipped"] == 2
    assert row["stopped"] == 1
    assert row["demand"] == 63
    assert row["j100"] == -120
    assert row["min_j100"] == -120


def test_unlimited_matches_staging_utility_random_spans() -> None:
    rng = np.random.default_rng(42)
    s_cnt, t_cnt, l_cnt, b_cnt = 4, 6, 5, 3
    base = np.zeros((s_cnt, t_cnt, l_cnt + 1), dtype=np.int64)
    base[:, :, 0] = rng.integers(60, 140, size=(s_cnt, t_cnt))
    base[:, :, 1:] = rng.integers(3, 7, size=(s_cnt, t_cnt, l_cnt))

    raw = rng.uniform(0.1, 0.99, size=(s_cnt, t_cnt, l_cnt, b_cnt)).astype(np.float32)
    values = np.sort(raw, axis=3)[:, :, :, ::-1].copy()
    values[0, 1, 2, 2] = -math.inf
    finite_mask = np.isfinite(values)
    success = np.logical_and(rng.random(values.shape) < 0.5, finite_mask)
    thresholds = _make_thresholds(0.4)
    choices = (1, 2, 0, 2, 1)

    ref = su.measure(base, values, success, thresholds, choices)
    got_none = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=None)
    got_huge = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=10**9)

    assert len(got_none) == s_cnt
    assert len(got_huge) == s_cnt
    for i in range(s_cnt):
        assert got_none[i]["hits"] == int(ref[i]["hits"])
        assert got_none[i]["waste"] == int(ref[i]["waste"])
        assert got_none[i]["projections"] == int(ref[i]["projections"])
        assert got_none[i]["demand"] == int(ref[i]["demand"])
        assert got_huge[i]["hits"] == got_none[i]["hits"]
        assert got_huge[i]["waste"] == got_none[i]["waste"]
        assert got_huge[i]["projections"] == got_none[i]["projections"]

    for lim in (0, 2, 5, 10):
        got_lim = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=lim)
        assert len(got_lim) == s_cnt
        for i in range(s_cnt):
            row = got_lim[i]
            assert row["min_j100"] >= -100 * lim
            expected_j100 = 50 * row["hits"] - 20 * row["projections"] - 100 * row["waste"]
            assert row["j100"] == expected_j100
            assert row["demand"] == int(base[i].sum()) and row["waste"] <= row["demand"] // 20


def test_disabled_option_and_zero_headroom_still_projects() -> None:
    base = np.array([[[0, 1, 1]]], dtype=np.int64)
    values = np.full((1, 1, 2, 2), 0.9, dtype=np.float32)
    values[0, 0, :, 1] = 0.8
    success = np.zeros((1, 1, 2, 2), dtype=bool)
    thresholds = (math.inf, 0.5, 0.8)
    choices = (0, 1)

    res = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=10, limit=10)
    assert res[0]["projections"] == 1
    assert res[0]["stopped"] == 0


def test_equality_at_slack_c_plus_100_and_reset_per_span() -> None:
    base = np.array([[[100, 1]], [[100, 1]]], dtype=np.int64)
    values = np.full((2, 1, 1, 1), 0.9, dtype=np.float64)
    success = np.zeros((2, 1, 1, 1), dtype=bool)
    thresholds = (math.inf, 0.5)
    choices = (1,)

    res = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=0, limit=1)
    assert len(res) == 2
    assert res[0]["projections"] == 1
    assert res[0]["waste"] == 1
    assert res[0]["j100"] == -100
    assert res[1]["projections"] == 1
    assert res[1]["waste"] == 1
    assert res[1]["j100"] == -100

    blocked = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=1, limit=1)
    assert blocked[0]["projections"] == 0
    assert blocked[1]["projections"] == 0


def test_slot_hit_twice_initial_budget_and_net_j100() -> None:
    base = np.array([[[20, 1, 1]]], dtype=np.int64)
    values = np.full((1, 1, 2, 1), 0.9, dtype=np.float64)
    success = np.ones((1, 1, 2, 1), dtype=bool)
    thresholds = (math.inf, 0.5)
    choices = (1, 1)

    res = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=2)
    assert len(res) == 1
    row = res[0]
    assert row["projections"] == 2
    assert row["hits"] == 2
    assert row["j100"] == 60
    assert row["min_j100"] == -20


def test_rejects_bool_and_negatives() -> None:
    base = np.array([[[60, 1]]], dtype=np.int64)
    values = np.full((1, 1, 1, 1), 0.9, dtype=np.float64)
    success = np.zeros((1, 1, 1, 1), dtype=bool)
    thresholds = (math.inf, 0.5)
    choices = (1,)

    with pytest.raises((ValueError, TypeError)):
        sg.replay(base, values, success, thresholds, choices, benefit=True, cost=10, limit=1)  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        sg.replay(base, values, success, thresholds, choices, benefit=-1, cost=10, limit=1)
    with pytest.raises((ValueError, TypeError)):
        sg.replay(base, values, success, thresholds, choices, benefit=50, cost=10, limit=-1)
    with pytest.raises((ValueError, TypeError)):
        sg.replay(base, values, success, thresholds, choices, benefit=50, cost=10, limit=False)  # type: ignore[arg-type]
