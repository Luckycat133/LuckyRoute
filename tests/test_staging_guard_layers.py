from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from luckyroute import staging_guard as sg


def _scalar_reference_replay(
    base: np.ndarray,
    values: np.ndarray,
    success: np.ndarray,
    thresholds: tuple[float, ...] | list[float],
    choices: tuple[int, ...] | list[int],
    *,
    benefit: int,
    cost: int,
    limit: int | None,
    layer_limit: int | None = None,
) -> list[dict[str, int]]:
    """Independent compact scalar reference using event-order accumulation."""
    thresh_list = list(thresholds)
    choice_list = list(choices)
    n_spans, n_steps, n_layers, _ = values.shape

    global_floor = None if limit is None else -100 * limit
    layer_floor = None if layer_limit is None else -100 * layer_limit

    out: list[dict[str, int]] = []
    for s in range(n_spans):
        # Flatten span into chronological event stream: (step, layer, base_add)
        demand = 0
        hits = 0
        waste = 0
        projections = 0
        clipped = 0
        retired = 0
        score = 0
        min_score = 0
        min_layer_score = 0
        halted = False
        layer_scores = [0] * n_layers
        layer_dead = [False] * n_layers

        for step in range(n_steps):
            # Exogenous base demand before layer 0 is included in cumulative demand
            # before evaluating the next event.
            demand += int(base[s, step, 0])
            for layer in range(n_layers):
                choice = choice_list[layer]
                thr = math.inf if choice == 0 else float(thresh_list[choice])
                active = math.isfinite(thr)

                if active and not halted:
                    if layer_floor is not None and not layer_dead[layer]:
                        if layer_scores[layer] - cost - 100 < layer_floor:
                            layer_dead[layer] = True
                            retired += 1

                    can_run = (layer_floor is None) or (not layer_dead[layer])
                    if can_run:
                        if global_floor is not None and (score - cost - 100) < global_floor:
                            halted = True
                        else:
                            projections += 1
                            score -= cost
                            min_score = min(min_score, score)
                            if layer_floor is not None:
                                layer_scores[layer] -= cost
                                min_layer_score = min(min_layer_score, layer_scores[layer])

                            eligible = int(np.count_nonzero(values[s, step, layer] > thr))
                            demand_room = (demand // 20) - waste
                            requested = min(eligible, demand_room)
                            allowed = requested

                            if global_floor is not None:
                                allowed = min(allowed, (score - global_floor) // 100)
                            if layer_floor is not None:
                                allowed = min(allowed, (layer_scores[layer] - layer_floor) // 100)

                            clipped += max(0, requested - allowed)

                            step_hits = 0
                            step_waste = 0
                            for k in range(allowed):
                                if bool(success[s, step, layer, k]):
                                    step_hits += 1
                                else:
                                    step_waste += 1

                            hits += step_hits
                            waste += step_waste
                            delta = benefit * step_hits - 100 * step_waste
                            score += delta
                            min_score = min(min_score, score)
                            if layer_floor is not None:
                                layer_scores[layer] += delta
                                min_layer_score = min(min_layer_score, layer_scores[layer])

                # Exogenous layer base demand arrives after layer's event and only
                # affects subsequent demand caps (cannot pay for already-past events).
                demand += int(base[s, step, layer + 1])

        record: dict[str, int] = {
            "hits": hits,
            "waste": waste,
            "projections": projections,
            "demand": demand,
            "j100": score,
            "min_j100": min_score,
            "stopped": int(halted),
            "clipped": clipped,
        }
        if layer_floor is not None:
            record["retired"] = retired
            record["min_layer_j100"] = min_layer_score
        out.append(record)
    return out


def _assert_rows_equal_except_layer_fields(
    got: list[dict[str, int]],
    expected: list[dict[str, int]],
    *,
    expect_layer_fields: bool,
) -> None:
    assert len(got) == len(expected)
    base_keys = ("hits", "waste", "projections", "demand", "j100", "min_j100", "stopped", "clipped")
    for g, e in zip(got, expected):
        for k in base_keys:
            assert g[k] == e[k]
            assert type(g[k]) is int
        if expect_layer_fields:
            assert "retired" in g and "min_layer_j100" in g
            assert type(g["retired"]) is int
            assert type(g["min_layer_j100"]) is int
        else:
            assert "retired" not in g
            assert "min_layer_j100" not in g


def test_layer_limit_omitted_none_and_unreachable_exact_equality() -> None:
    rng = np.random.default_rng(101)
    base = rng.integers(40, 120, size=(3, 4, 4), dtype=np.int64)
    raw = rng.uniform(0.1, 0.99, size=(3, 4, 3, 3)).astype(np.float64)
    values = np.sort(raw, axis=3)[:, :, :, ::-1].copy()
    success = rng.random(values.shape) < 0.4
    thresholds = (math.inf, 0.45, 0.8)
    choices = (1, 2, 0)

    omitted = sg.replay(base, values, success, thresholds, choices, benefit=50, cost=20, limit=3)
    explicit_none = sg.replay(
        base, values, success, thresholds, choices, benefit=50, cost=20, limit=3, layer_limit=None
    )
    unreachable = sg.replay(
        base, values, success, thresholds, choices, benefit=50, cost=20, limit=3, layer_limit=10**9
    )

    _assert_rows_equal_except_layer_fields(explicit_none, omitted, expect_layer_fields=False)
    _assert_rows_equal_except_layer_fields(unreachable, omitted, expect_layer_fields=True)


def test_guard_replay_two_spans_mixed_outcomes():
    base = np.array(
        [
            [[80, 2, 2], [80, 2, 2], [80, 2, 2]],
            [[80, 2, 2], [80, 2, 2], [80, 2, 2]],
        ],
        dtype=np.int64,
    )
    values = np.full((2, 3, 2, 2), 0.9, dtype=np.float64)
    success = np.zeros((2, 3, 2, 2), dtype=bool)
    success[:, :, 1, :] = True

    out = sg.replay(
        base,
        values,
        success,
        (math.inf, 0.5),
        (1, 1),
        benefit=50,
        cost=10,
        limit=10,
        layer_limit=2,
    )
    expected = {
        "hits": 5,
        "waste": 1,
        "projections": 4,
        "demand": 252,
        "j100": 110,
        "min_j100": -120,
        "stopped": 0,
        "clipped": 2,
        "retired": 1,
        "min_layer_j100": -110,
    }
    assert out == [expected, expected]
    assert all(isinstance(v, int) for d in out for v in d.values())


def test_guard_replay_global_stop_before_local_retirements():
    base = np.array([[[80, 2, 2], [80, 2, 2]]], dtype=np.int64)
    values = np.full((1, 2, 2, 2), 0.9, dtype=np.float64)
    success = np.zeros((1, 2, 2, 2), dtype=bool)

    out = sg.replay(
        base,
        values,
        success,
        (math.inf, 0.5),
        (1, 1),
        benefit=50,
        cost=20,
        limit=2,
        layer_limit=4,
    )
    expected = {
        "hits": 0,
        "waste": 1,
        "projections": 1,
        "demand": 168,
        "j100": -120,
        "min_j100": -120,
        "stopped": 1,
        "clipped": 1,
        "retired": 0,
        "min_layer_j100": -120,
    }
    assert out == [expected]
    assert all(isinstance(v, int) for d in out for v in d.values())


def test_guard_replay_zero_budget_and_demand_clipping():
    base = np.array([[[0, 20], [0, 0]]], dtype=np.int64)
    values = np.full((1, 2, 1, 2), 0.9, dtype=np.float64)
    success = np.zeros((1, 2, 1, 2), dtype=bool)

    out = sg.replay(
        base,
        values,
        success,
        (math.inf, 0.5),
        (1,),
        benefit=50,
        cost=10,
        limit=10,
        layer_limit=10,
    )
    expected = {
        "hits": 0,
        "waste": 1,
        "projections": 2,
        "demand": 20,
        "j100": -120,
        "min_j100": -120,
        "stopped": 0,
        "clipped": 0,
        "retired": 0,
        "min_layer_j100": -120,
    }
    assert out == [expected]
    assert all(isinstance(v, int) for d in out for v in d.values())


def test_guard_replay_layer_limit_one_retires_without_charges():
    base = np.array([[[80, 2, 2]]], dtype=np.int64)
    values = np.full((1, 1, 2, 2), 0.9, dtype=np.float64)
    success = np.ones((1, 1, 2, 2), dtype=bool)

    out = sg.replay(
        base,
        values,
        success,
        (math.inf, 0.5),
        (1, 1),
        benefit=50,
        cost=5,
        limit=10,
        layer_limit=1,
    )
    expected = {
        "hits": 0,
        "waste": 0,
        "projections": 0,
        "demand": 84,
        "j100": 0,
        "min_j100": 0,
        "stopped": 0,
        "clipped": 0,
        "retired": 2,
        "min_layer_j100": 0,
    }
    assert out == [expected]
    assert all(isinstance(v, int) for d in out for v in d.values())


@pytest.mark.parametrize("bad_limit", [False, True, -1, -100, 1.5, "2", 1.0])
def test_layer_limit_rejects_bool_negative_and_noninteger(bad_limit: Any) -> None:
    base = np.array([[[60, 1]]], dtype=np.int64)
    values = np.full((1, 1, 1, 1), 0.9, dtype=np.float64)
    success = np.zeros((1, 1, 1, 1), dtype=bool)
    thresholds = (math.inf, 0.5)
    choices = (1,)

    with pytest.raises((ValueError, TypeError)):
        sg.replay(
            base,
            values,
            success,
            thresholds,
            choices,
            benefit=50,
            cost=10,
            limit=2,
            layer_limit=bad_limit,
        )


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("cost", [0, 15, 60])
@pytest.mark.parametrize("limit", [None, 0, 2, 5])
@pytest.mark.parametrize("layer_limit", [None, 0, 1, 4])
def test_matches_independent_scalar_reference_seeded_cases(
    seed: int,
    cost: int,
    limit: int | None,
    layer_limit: int | None,
) -> None:
    rng = np.random.default_rng(seed)
    n_spans, n_steps, n_layers, n_bins = 2, 3, 3, 3
    base = rng.integers(3, 120, size=(n_spans, n_steps, n_layers + 1), dtype=np.int64)
    raw = rng.uniform(0.05, 0.99, size=(n_spans, n_steps, n_layers, n_bins)).astype(np.float64)
    values = np.sort(raw, axis=3)[:, :, :, ::-1].copy()
    values[0, 0, 1, -1] = -math.inf
    success = (rng.random(values.shape) < 0.45) & np.isfinite(values)
    thresholds = (math.inf, 0.45, 0.82)
    choices = (0, 1, 2) if seed % 2 == 0 else (1, 2, 1)

    got = sg.replay(
        base,
        values,
        success,
        thresholds,
        choices,
        benefit=50,
        cost=cost,
        limit=limit,
        layer_limit=layer_limit,
    )
    ref = _scalar_reference_replay(
        base,
        values,
        success,
        thresholds,
        choices,
        benefit=50,
        cost=cost,
        limit=limit,
        layer_limit=layer_limit,
    )
    assert got == ref

    for span_idx, row in enumerate(got):
        assert row["demand"] == int(base[span_idx].sum())
        assert row["waste"] <= row["demand"] // 20
        assert row["j100"] == 50 * row["hits"] - cost * row["projections"] - 100 * row["waste"]
        if limit is not None:
            assert row["min_j100"] >= -100 * limit
        if layer_limit is not None:
            assert row["min_layer_j100"] >= -100 * layer_limit
