"""CPU pytest suite for box-constrained KL simplex projection precision."""

from __future__ import annotations

import math
import pytest

from luckyroute._online_calibration import project_box_simplex_kl


def _project(weights, lo, hi, total, *, tol=1e-14, max_iter=200):
    return project_box_simplex_kl(weights, total_slots=total, cap_lo=lo, cap_hi=hi, tol=tol, max_iter=max_iter)


def test_extreme_scale_ratio_three_elements():
    out = _project([1e-290, 3e-290, 1e290], 0.0, 8.0, 12.0, tol=1e-14)
    assert len(out) == 3
    assert out == pytest.approx([1.0, 3.0, 8.0], abs=1e-9)


def test_extreme_scale_ratio_downscaled_representable():
    out = _project([1e-305, 3e-305, 1e275], 0.0, 8.0, 12.0, tol=1e-14)
    assert len(out) == 3
    assert all(math.isfinite(x) and x >= 0.0 for x in out)
    assert sum(out) == pytest.approx(12.0, rel=1e-9, abs=1e-9)


def test_extreme_scale_ratio_bounded_pair():
    out = _project([1e300, 1e-300], 1.0, 100.0, 5.0, tol=1e-14)
    assert len(out) == 2
    assert out == pytest.approx([4.0, 1.0], abs=1e-9)


@pytest.mark.parametrize(
    ("weights", "lo", "hi", "total"),
    [
        ([], 0.0, 1.0, 0.0),
        ([1.0], 2.0, 2.0, 2.0),
        ([1.0, 2.0, 3.0], 1.0, 1.0, 3.0),
        ([1.0, 2.0, 3.0], 0.0, 5.0, 0.0),
        ([1.0, 2.0, 3.0], 0.0, 5.0, 15.0),
    ],
)
def test_empty_and_endpoints(weights, lo, hi, total):
    out = _project(weights, lo, hi, total, tol=1e-14)
    assert len(out) == len(weights)
    if weights:
        assert sum(out) == pytest.approx(total, rel=1e-9, abs=1e-9)
        assert all(lo - 1e-9 <= x <= hi + 1e-9 for x in out)


@pytest.mark.parametrize(
    ("weights", "lo", "hi", "total", "max_iter"),
    [
        ([float("nan"), 1.0], 0.0, 2.0, 1.0, 50),
        ([float("inf"), 1.0], 0.0, 2.0, 1.0, 50),
        ([-1.0, 1.0], 0.0, 2.0, 1.0, 50),
        ([[1.0, 2.0], [3.0, 4.0]], 0.0, 5.0, 3.0, 50),
        ([1.0, 2.0], 0.0, 5.0, 3.0, 0),
        ([1.0, 2.0], 0.0, 5.0, 3.0, -5),
        ([1.0, 2.0], float("nan"), 5.0, 3.0, 50),
        ([1.0, 2.0], 0.0, float("inf"), 3.0, 50),
        ([1.0, 2.0], 0.0, 5.0, float("nan"), 50),
        ([1.0, 2.0], 5.0, 1.0, 3.0, 50),
        ([1.0, 2.0], 2.0, 3.0, 1.0, 50),
        ([1.0, 2.0], 2.0, 3.0, 10.0, 50),
    ],
)
def test_invalid_and_infeasible_inputs(weights, lo, hi, total, max_iter):
    with pytest.raises(ValueError):
        _project(weights, lo, hi, total, tol=1e-14, max_iter=max_iter)


def test_max_iter_one_raises_runtime_error_on_hard_sample():
    weights = [1e-12, 1.0, 1e6, 3.7, 0.02, 42.0]
    with pytest.raises(RuntimeError):
        _project(weights, 0.1, 10.0, 15.0, tol=1e-14, max_iter=1)
