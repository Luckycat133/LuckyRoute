"""CPU-only pytest checks for online calibration and router diagnostics."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from luckyroute._online_calibration import OnlineLuckyRouteConfig
from luckyroute._online_router import OnlineSelfCalibratingLuckyRoute


def _make_config(**overrides: object) -> OnlineLuckyRouteConfig:
    params: dict[str, object] = {
        "n_layers": 3,
        "n_experts": 8,
        "topk": 2,
        "total_slots": 9,
        "cap_lo": 1,
        "cap_hi": 6,
        "target_miss_rate": 0.2,
        "rebalance_interval": 3,
        "frontier_half_width": 1,
    }
    params.update(overrides)
    return OnlineLuckyRouteConfig(**params)  # type: ignore[arg-type]


def _layer_scores_seq(steps: int = 12) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(20261231)
    seq: list[list[np.ndarray]] = []
    for t in range(steps):
        step_layers: list[np.ndarray] = []
        for layer_idx in range(3):
            base = rng.normal(loc=0.15 * (layer_idx - 1), scale=1.1, size=(3, 8))
            base[:, (t + layer_idx) % 8] += 1.4
            step_layers.append(np.exp(base).astype(np.float32))
        seq.append(step_layers)
    return seq


def test_grad_sum_regret_and_brute_force_optimum() -> None:
    cfg = _make_config()
    router = OnlineSelfCalibratingLuckyRoute(cfg)
    controller = router

    seq = _layer_scores_seq(12)
    played_loss = 0.0
    miss_rates: list[float] = []
    grad_increments: list[np.ndarray] = []

    for step_scores in seq:
        caps_before = np.asarray(controller.caps.copy(), dtype=np.float64)
        grad_before = np.asarray(controller._grad_sum, dtype=np.float64).copy()
        telemetry = router.step_update(step_scores)
        grad_after = np.asarray(controller._grad_sum, dtype=np.float64)
        inc = grad_after - grad_before
        grad_increments.append(inc)
        played_loss += float(np.dot(inc, caps_before)) / 9.0
        miss_rates.append(float(telemetry.mean_miss_rate))

    fixed_losses: list[float] = []
    for alloc in itertools.product(range(1, 7), repeat=3):
        if sum(alloc) != 9:
            continue
        alloc_arr = np.asarray(alloc, dtype=np.float64)
        total = sum(float(np.dot(inc, alloc_arr)) / 9.0 for inc in grad_increments)
        fixed_losses.append(total)
    best_fixed_loss = min(fixed_losses)

    cert = router.regret_bound_certificate(horizon_t=101)
    assert cert["observed_steps"] == 12
    assert cert["observed_regret"] == pytest.approx(played_loss - best_fixed_loss)
    expected_excess = max(0.0, float(np.mean(miss_rates)) - 0.2)
    assert cert["observed_miss_excess"] == pytest.approx(expected_excess)
    assert cert["kl_diameter"] == pytest.approx(math.log(6.0))
    assert cert["dual_budget_violation_bound"] == pytest.approx(0.8)


def test_fallback_avg_step_regret_bound_not_decaying() -> None:
    for overrides in ({"cap_lo": 0}, {"eta_cap": 0.0}):
        cfg = _make_config(**overrides)
        router = OnlineSelfCalibratingLuckyRoute(cfg)
        cert_4 = router.regret_bound_certificate(horizon_t=4)
        cert_400 = router.regret_bound_certificate(horizon_t=400)
        assert cert_4["avg_step_regret_bound"] == pytest.approx(cert_400["avg_step_regret_bound"])


def test_invalid_inputs_and_config() -> None:
    with pytest.raises((ValueError, TypeError)):
        OnlineSelfCalibratingLuckyRoute(_make_config(target_miss_rate=1.5))

    router = OnlineSelfCalibratingLuckyRoute(_make_config())

    with pytest.raises(ValueError):
        router.regret_bound_certificate(horizon_t=0)

    with pytest.raises(ValueError):
        router.regret_bound_certificate(grad_linf=float("nan"))


def test_prevalidation_last_layer_mutations_and_stacked_sequence() -> None:
    router = OnlineSelfCalibratingLuckyRoute(_make_config())
    base_scores = _layer_scores_seq(1)[0]

    stacked = np.stack(base_scores, axis=0)
    tel_stacked = router.step_update(stacked)
    assert tel_stacked is not None

    snapshot_steps = router.step_count
    snapshot_counts = np.asarray(router.online_counts).copy()
    snapshot_grad = np.asarray(router._grad_sum).copy()

    bad_score = [arr.copy() for arr in base_scores]
    bad_score[-1] = bad_score[-1].copy()
    bad_score[-1][0, 0] = np.nan
    with pytest.raises(ValueError):
        router.step_update(bad_score)

    bad_bias = [np.zeros(8, dtype=np.float32) for _ in range(3)]
    bad_bias[-1] = np.array([np.inf], dtype=np.float32)
    with pytest.raises(ValueError):
        router.step_update(base_scores, layer_biases=bad_bias)

    resident_masks = [np.ones(8, dtype=bool) for _ in range(3)]
    resident_with_none = list(resident_masks)
    resident_with_none[-1] = None  # type: ignore[list-item]
    with pytest.raises(ValueError):
        router.step_update(base_scores, layer_resident_masks=resident_with_none)

    with pytest.raises(ValueError):
        router.step_update(base_scores, layer_h_norms=[1.0, 1.0, float("nan")])

    assert router.step_count == snapshot_steps
    assert np.array_equal(np.asarray(router.online_counts), snapshot_counts)
    assert np.array_equal(np.asarray(router._grad_sum), snapshot_grad)


@pytest.mark.parametrize("period,threshold", [(1, 1), (3, 2)])
def test_integer_schedule(period, threshold):
    cfg = _make_config(eta_cap=0.2, rebalance_interval=period, min_slot_transfer=threshold)
    r = OnlineSelfCalibratingLuckyRoute(cfg)
    tracking = 0.0
    for scores in _layer_scores_seq(12):
        tracking += float(np.abs(r.caps - r.c_cont).sum()) / 9
        r.step_update(scores)
    T = 10**6
    g = math.sqrt(2)
    cert = r.regret_bound_certificate(horizon_t=T)
    expected = (math.log(6) / 0.2 + (2 * period - 1) * 0.2 * g * g) * math.sqrt(T) + T * g * (1.5 + 2 * (threshold - 1)) / 9
    assert cert["scheduled_integer_regret_bound"] == pytest.approx(expected)
    assert cert["observed_tracking_l1"] == pytest.approx(tracking)


@pytest.mark.parametrize("slots", [3, 18])
def test_integer_schedule_single_feasible_allocation(slots):
    cfg = _make_config(total_slots=slots)
    r = OnlineSelfCalibratingLuckyRoute(cfg)
    for scores in _layer_scores_seq(2):
        r.step_update(scores)
    cert = r.regret_bound_certificate(horizon_t=10**6)
    assert cert["scheduled_integer_regret_bound"] == 0


def test_integer_schedule_eta_zero_fallback():
    cfg = _make_config(eta_cap=0.0)
    r = OnlineSelfCalibratingLuckyRoute(cfg)
    g = math.sqrt(2)
    T = 10**6
    cert = r.regret_bound_certificate(horizon_t=T)
    assert cert["scheduled_integer_regret_bound"] == pytest.approx(2 * g * T)


def test_hamilton_grid():
    from luckyroute._online_calibration import hamilton_round_capacities
    for n in range(1, 6):
        worst = 0.0
        for f in itertools.product((0.0, 0.25, 0.5, 0.75), repeat=n):
            s = sum(f)
            if abs(s - round(s)) > 1e-12:
                continue
            q = int(round(s))
            v = np.array([1.0 + x for x in f])
            r = np.asarray(hamilton_round_capacities(v, int(round(v.sum())), 1, 2), dtype=float)
            assert abs(r.sum() - v.sum()) < 1e-12
            l1 = float(np.abs(r - v).sum())
            assert l1 <= 2 * q * (1 - q / n) + 1e-12 and l1 <= n / 2 + 1e-12
            worst = max(worst, l1)
        if n % 2 == 0:
            assert abs(worst - n / 2) < 1e-12


def test_feedback_exhaustive():
    choices = np.array([[1, 2], [2, 1]], dtype=np.int64)
    for bits in itertools.product([0, 1], repeat=8):
        caps = choices[list(bits)]
        gradients = np.where(caps == 2, 1, -1)
        loss = int(np.sum(gradients * caps))
        benchmarks = choices @ gradients.sum(axis=0)
        assert loss == 8
        assert min(benchmarks) <= 0
        assert loss - min(benchmarks) >= 8
