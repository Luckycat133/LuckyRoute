"""Tests for luckyroute.staging_admission replay and validation."""

from __future__ import annotations

from typing import Any

import pytest
import numpy as np
from luckyroute import staging_admission as sa, staging_utility as su


def test_missing_prior_scores():
    base = np.array([[[0, 20], [0, 1], [0, 1]]], dtype=np.int64)
    values = np.array([[[[0.2]], [[0.2]], [[0.9]]]], dtype=np.float32)
    hits = np.array([[[[False]], [[False]], [[True]]]], dtype=bool)
    absent_values = np.array([[[[0.2]], [[0.9]], [[0.2]]]], dtype=np.float32)
    absent_hits = np.array([[[[False]], [[True]], [[False]]]], dtype=bool)
    records, (gross, volume) = sa.replay(
        base, values, hits, absent_values, absent_hits, (np.inf, 0.5), (1,), benefit=50, cost=0, training=((0,), (1,)), window=2
    )
    assert records == [dict(hits=2, waste=0, projections=2, demand=22, j100=100)]
    assert gross == (100,) and volume == (22,)
    records2, _ = sa.replay(
        base, values, hits, absent_values, absent_hits, (np.inf, 0.5), (1,), benefit=50, cost=0, training=None, window=2
    )
    assert records2[0]["projections"] == 3 and records2[0]["hits"] == 1 and records2[0]["j100"] == 50


def test_rolling_expiry_strict_equality_no_lookahead():
    base = np.array([[[100, 2], [0, 0], [0, 0], [0, 4], [0, 2]]], dtype=np.int64)
    values = np.zeros((1, 5, 1, 1), dtype=np.float32)
    hits = np.zeros((1, 5, 1, 1), dtype=bool)
    recs_w2, _ = sa.replay(base, values, hits, values, hits, (np.inf, 0.5), (1,), benefit=50, cost=10, training=((10,), (1,)), window=2)
    assert recs_w2[0]["projections"] == 3 and recs_w2[0]["j100"] == -30
    recs_w0, _ = sa.replay(base, values, hits, values, hits, (np.inf, 0.5), (1,), benefit=50, cost=10, training=((10,), (1,)), window=0)
    assert recs_w0[0]["projections"] == 5


def test_two_identical_spans_independent_zero_budget():
    base = np.array([[[0, 20], [0, 1], [0, 1]]], dtype=np.int64)
    values = np.array([[[[0.2]], [[0.2]], [[0.9]]]], dtype=np.float32)
    hits = np.array([[[[False]], [[False]], [[True]]]], dtype=bool)
    absent_values = np.array([[[[0.2]], [[0.9]], [[0.2]]]], dtype=np.float32)
    absent_hits = np.array([[[[False]], [[True]], [[False]]]], dtype=bool)
    r1, _ = sa.replay(*(np.repeat(x, 2, axis=0) for x in (base, values, hits, absent_values, absent_hits)), (np.inf, 0.5), (1,), benefit=50, cost=0, training=((0,), (1,)), window=2)
    r2, _ = sa.replay(base, values, hits, absent_values, absent_hits, (np.inf, 0.5), (1,), benefit=50, cost=0, training=((0,), (1,)), window=2)
    assert r1 == 2 * r2


def test_seeded_baseline_matches_utility_measure():
    rng = np.random.default_rng(0)
    base = rng.integers(3, 45, size=(3, 8, 4), dtype=np.int64)
    values = np.sort(rng.random((3, 8, 3, 3), dtype=np.float32), axis=-1)[..., ::-1].copy()
    hits = rng.integers(0, 2, size=(3, 8, 3, 3), dtype=bool)
    thresholds = (np.inf, 0.15, 0.5)
    choices = (2, 0, 1)
    records, _ = sa.replay(base, values, hits, values, hits, thresholds, choices, benefit=50, cost=2, training=None, window=0)
    measured = su.measure(base, values, hits, thresholds, choices)
    expected = [
        dict(hits=m["hits"], waste=m["waste"], projections=m["projections"], demand=m["demand"], j100=50*m["hits"] - 100*m["waste"] - 2*m["projections"])
        for m in measured
    ]
    assert records == expected


def test_score_floor_dtype_nextafter():
    base = np.array([[[20, 1]]], dtype=np.int64)
    hits = np.array([[[[True]]]], dtype=bool)
    v_floor = np.array([[[[0.5]]]], dtype=np.float32)
    r_floor, _ = sa.replay(base, v_floor, hits, v_floor, hits, (np.inf, 0.5), (1,), benefit=50, cost=0, training=None, window=0)
    assert r_floor[0]["projections"] == 1 and r_floor[0]["hits"] == 0
    v_up = np.nextafter(v_floor, np.float32(np.inf))
    r_up, _ = sa.replay(base, v_up, hits, v_up, hits, (np.inf, 0.5), (1,), benefit=50, cost=0, training=None, window=0)
    assert r_up[0]["hits"] == 1


def test_uint64_demand_above_int64_max() -> None:
    huge = np.uint64(np.iinfo(np.int64).max) + np.uint64(1)
    base = np.array([[[huge, 1]]], dtype=np.uint64)
    values = np.array([[[[0.9]]]], dtype=np.float32)
    hits = np.array([[[[True]]]], dtype=np.bool_)

    records, (_, volume) = sa.replay(
        base, values, hits, values, hits,
        (float("inf"), 0.5), (1,), benefit=100, cost=1, training=None, window=8,
    )
    assert records[0]["demand"] == int(huge) + 1 and records[0]["hits"] == 1
    assert volume == (1,)


@pytest.mark.parametrize(
    "training,cost,base_shape",
    [
        ((1,), 1, (1, 2, 2)),
        (((), ()), 1, (1, 2, 2)),
        (((1,), (1,)), -1, (1, 2, 2)),
        (((1,), (1,)), 1, (1, 2)),
    ],
)
def test_invalid_training_price_shape_raises_value_error(
    training: Any, cost: int, base_shape: tuple[int, ...]
) -> None:
    base = np.ones(base_shape, dtype=np.int64)
    values = np.full((1, 2, 1, 2), 0.8, dtype=np.float32)
    hits = np.zeros((1, 2, 1, 2), dtype=np.bool_)
    with pytest.raises(ValueError):
        sa.replay(
            base, values, hits, values, hits,
            (float("inf"), 0.5), (1,), benefit=100, cost=cost, training=training, window=4,
        )



@pytest.mark.parametrize("bad_reserve", [False, True, -1, 1.5, "1", ()])
def test_reserve_validation_and_training_requirement(bad_reserve: Any) -> None:
    base = np.ones((1, 1, 2), dtype=np.int64)
    values = np.full((1, 1, 1, 1), 0.9, dtype=np.float32)
    hits = np.ones((1, 1, 1, 1), dtype=np.bool_)
    with pytest.raises(ValueError):
        sa.replay(base, values, hits, values, hits, (np.inf, 0.5), (1,), benefit=100, cost=10, training=((10,), (1,)), reserve=bad_reserve)
    with pytest.raises(ValueError):
        sa.replay(base, values, hits, values, hits, (np.inf, 0.5), (1,), benefit=100, cost=10, training=None, reserve=1)

@pytest.mark.parametrize("bad_audit", [0, 1, "true", None])
def test_audit_must_be_bool(bad_audit: Any) -> None:
    base = np.ones((1, 1, 2), dtype=np.int64)
    values = np.zeros((1, 1, 1, 1), dtype=np.float32)
    hits = np.zeros((1, 1, 1, 1), dtype=np.bool_)
    with pytest.raises(ValueError):
        sa.replay(base, values, hits, values, hits, (np.inf, 0.5), (1,), benefit=100, cost=0, audit=bad_audit)


@pytest.fixture
def replay_inputs():
    base = np.array([[[60, 3]]], dtype=np.int64)
    values = np.array([[[[0.9, 0.8, 0.7]]]], dtype=np.float32)
    hits = np.array([[[[True, True, False]]]], dtype=bool)
    absent_values = values.copy()
    return base, values, hits, absent_values


@pytest.mark.parametrize(
    "reserve,expected_record,expected_totals",
    [
        (0, dict(hits=0, waste=0, projections=0, demand=63, j100=0, min_pending100=0, min_resolved100=0), ((0,), (3,))),
        (1, dict(hits=0, waste=0, projections=0, demand=63, j100=0, min_pending100=0, min_resolved100=0), ((0,), (3,))),
        (2, dict(hits=1, waste=0, projections=1, demand=63, j100=40, min_pending100=-110, min_resolved100=0), ((50,), (3,))),
        (3, dict(hits=2, waste=0, projections=1, demand=63, j100=90, min_pending100=-210, min_resolved100=0), ((100,), (3,))),
        (4, dict(hits=2, waste=1, projections=1, demand=63, j100=-10, min_pending100=-310, min_resolved100=-10), ((0,), (3,))),
        (None, dict(hits=2, waste=1, projections=1, demand=63, j100=-10, min_pending100=-310, min_resolved100=-10), ((0,), (3,))),
    ],
)
def test_replay_reserve_audit_exact(replay_inputs, reserve, expected_record, expected_totals):
    base, values, hits, absent = replay_inputs
    records, totals = sa.replay(
        base, values, hits, absent, hits.copy(), (np.inf, 0.5), (1,),
        training=((100,), (1,)), window=0, benefit=50, cost=10, reserve=reserve, audit=True,
    )
    assert records == [expected_record] and totals == expected_totals


def test_replay_low_scores_two_spans_audit(replay_inputs):
    _, values, hits, absent = replay_inputs
    base = np.array([[[60, 3]], [[60, 3]]], dtype=np.int64)
    low_v = np.full_like(values, 0.1)
    low_v = np.concatenate([low_v, low_v], axis=0)
    low_h = np.concatenate([hits, hits], axis=0)
    expected = dict(hits=0, waste=0, projections=1, demand=63, j100=-10, min_pending100=-10, min_resolved100=-10)
    records, totals = sa.replay(
        base, low_v, low_h, low_v.copy(), low_h.copy(), (np.inf, 0.5), (1,),
        training=((100,), (1,)), window=0, benefit=50, cost=10, reserve=2, audit=True,
    )
    assert records == [expected, expected] and totals == ((0,), (6,))


def test_replay_two_consecutive_transitions_credit_only_audit():
    base = np.array([[[60, 1], [0, 1]]], dtype=np.int64)
    values = np.array([[[[0.9]], [[0.9]]]], dtype=np.float32)
    hits = np.array([[[[False]], [[True]]]], dtype=bool)
    expected = dict(hits=0, waste=1, projections=1, demand=62, j100=-110, min_pending100=-110, min_resolved100=-110)
    records, totals = sa.replay(
        base, values, hits, values.copy(), hits.copy(), (np.inf, 0.5), (1,),
        training=((100,), (1,)), window=0, benefit=50, cost=10, reserve=2, audit=True,
    )
    assert records == [expected] and totals == ((-100,), (2,))
