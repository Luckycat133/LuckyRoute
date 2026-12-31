import numpy as np
import pytest

from luckyroute._online_calibration import _mirror_capacity, project_box_simplex_kl


@pytest.mark.parametrize("eta", [0.0, 0.001, 0.5, 5.0, 20.0])
def test_mirror_capacity_matches_box_simplex_kl(eta: float) -> None:
    rng = np.random.default_rng(12345 + int(eta * 1000))
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(10):
            weights = rng.uniform(0.1, 10.0, size=10)
            current = project_box_simplex_kl(weights, 40.0, 1.0, 8.0)
            grad = rng.standard_normal(size=10)
            got = _mirror_capacity(current, grad, eta, 40.0, 1.0, 8.0)
            expected = project_box_simplex_kl(current * np.exp(-eta * grad), 40.0, 1.0, 8.0)
            assert got.dtype == np.float64
            assert np.allclose(got, expected, atol=2e-9, rtol=1e-10)


def test_mirror_capacity_extremes_and_ties() -> None:
    with np.errstate(over="raise", invalid="raise"):
        c = np.array([3.0, 3.0, 3.0], dtype=np.float64)
        g = np.array([0.0, -1.0, 1.0], dtype=np.float64)
        for eta in (1e4, 1e308):
            got = _mirror_capacity(c, g, eta, 9.0, 1.0, 6.0)
            assert np.allclose(got, np.array([2.0, 6.0, 1.0]), atol=1e-9, rtol=1e-10)
            got_shift = _mirror_capacity(c, g + 2.0, eta, 9.0, 1.0, 6.0)
            assert np.allclose(got_shift, got, atol=1e-9, rtol=1e-10)
        c4 = np.array([3.0, 3.0, 2.0, 4.0], dtype=np.float64)
        g4 = np.array([-1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        got4 = _mirror_capacity(c4, g4, 1e308, 12.0, 1.0, 6.0)
        assert np.allclose(got4, np.array([6.0, 3.0, 2.0, 1.0]), atol=1e-9, rtol=1e-10)
        got_underflow = _mirror_capacity(c, g, 1e308, 9.0, 0.0, 6.0)
        assert np.allclose(got_underflow, np.array([3.0, 6.0, 0.0]), atol=1e-9, rtol=1e-10)


def test_mirror_capacity_equal_bounds_and_mixed_violations() -> None:
    with np.errstate(over="raise", invalid="raise"):
        c_eq = np.array([2.0, 2.0, 2.0], dtype=np.float64)
        g_eq = np.array([5.0, -5.0, 0.0], dtype=np.float64)
        got_eq = _mirror_capacity(c_eq, g_eq, 10.0, 6.0, 2.0, 2.0)
        assert np.allclose(got_eq, c_eq, atol=1e-9, rtol=1e-10)
        c_mix = np.array([1.0, 4.0, 3.0, 2.0], dtype=np.float64)
        g_mix = np.array([-2.0, 2.0, 0.0, -1.0], dtype=np.float64)
        got_mix = _mirror_capacity(c_mix, g_mix, 1e4, 10.0, 1.0, 6.0)
        assert np.isfinite(got_mix).all()
        assert np.isclose(got_mix.sum(), 10.0, atol=1e-7)
        assert np.all((got_mix >= 1.0 - 1e-9) & (got_mix <= 6.0 + 1e-9))
