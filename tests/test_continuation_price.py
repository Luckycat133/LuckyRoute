import numpy as np
import pytest
from luckyroute import continuation_price as cp, priced_reuse as pr


def test_analytic_labels_and_fit():
    z = np.array([[10.0, 9.0, 1.0, 0.0], [10.0, 9.0, 0.5, 0.0]], dtype=np.float64)
    resident = np.array([False, False, True, True])
    code, target = cp.labels(z, resident, k=1, fee=2.0, width=2)
    assert code.shape == (2,) and target.shape == (2, 2)
    assert np.isclose(target[0, 0], 1.0) and np.isclose(target[0, 1], 1.0)
    assert not target[1].any()
    table = cp.fit([(code, target)], k=1, width=2, shrink=1)
    assert set(table) == {"position", "count", "rank", "value", "occurrence"}
    assert np.all((table["value"] >= 0.0) & (table["value"] <= 1.0))


def test_future_invariance_with_arbitrary_predictions():
    rng = np.random.default_rng(7)
    resident = np.array([False, False, False, True, True, True])
    z_base = rng.normal(size=(8, 6)).astype(np.float64)
    z_alt = z_base.copy()
    z_alt[1::4] = rng.normal(loc=5.0, size=(2, 6))
    size = 4 * cp.HISTORY * 2 * cp.STRIDES
    t1 = np.linspace(0.0, 1.0, size)
    r1 = cp.route(z_base, resident, k=2, price=1.5, width=4, table=t1, protect=False)
    r2 = cp.route(z_alt, resident, k=2, price=1.5, width=4, table=t1, protect=False)
    assert np.array_equal(r1.ids[::4], r2.ids[::4])
    assert np.array_equal(r1.native[::4], r2.native[::4])


def test_malformed_predictions_rejected():
    z = np.ones((4, 4), dtype=np.float64)
    resident = np.array([False, False, True, True])
    bad_shape = np.zeros((3,), dtype=np.float64)
    with pytest.raises(ValueError):
        cp.route(z, resident, k=1, price=1.0, width=2, table=bad_shape)
    bad_range = np.full(2 * cp.HISTORY * 1 * cp.STRIDES, 1.5, dtype=np.float64)
    with pytest.raises(ValueError):
        cp.route(z, resident, k=1, price=1.0, width=2, table=bad_range)
    with pytest.raises(ValueError):
        cp.route(z, resident, k=1, price=1.0, width=0, table=bad_range)


def test_protected_objective_bound():
    rng = np.random.default_rng(42)
    k, width, price = 2, 4, 2.0
    resident = np.array([False, False, False, False, True, True, True, True])
    size = width * cp.HISTORY * k * cp.STRIDES
    for _ in range(10):
        z = rng.uniform(0.0, 5.0, size=(16, 8)).astype(np.float64)
        table = rng.uniform(0.0, 1.0, size=size).astype(np.float64)
        dec = cp.route(z, resident, k=k, price=price, width=width, table=table, protect=True)
        cert = pr.certificate(z, resident, dec, price, width)
        lower = np.maximum(cert["lower"], 0.0)
        assert np.all(cert["objective"] <= (k + 1) * lower + 1e-6)


def test_partial_value_is_not_the_repeat_probability():
    z = np.array([[1., 0., 0.], [.25, 0., 0.], [.125, 0., 0.]])
    resident = np.array([False, True, True])
    code, targets = cp.labels(z, resident, 1, 1., 3)
    assert np.array_equal(targets, [[.375, 1.], [.125, 1.], [0., 0.]])
    assert np.array_equal(code//cp.STRIDES % cp.HISTORY, [0, 1, 2])


def test_repeated_low_gap_still_debits_remaining_price():
    z = np.tile([.4, 0.], (8, 1))
    resident = np.array([False, True])
    empty = np.zeros(8*cp.HISTORY*cp.STRIDES)
    guarded = cp.route(z, resident, 1, 1., 8, empty, protect=True)
    assert np.array_equal(guarded.ids.ravel(), [1, 1, 0, 0, 0, 0, 0, 0])
    assert np.allclose(guarded.charge.ravel(), [.4, .4, .2, 0., 0., 0., 0., 0.])
    assert np.all(cp.route(z, resident, 1, 1., 8, empty).ids == 1)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_adversarial_forecasts_ties_and_last_position(dtype):
    rng = np.random.default_rng(709)
    for k in (1, 2, 6):
        hot = np.arange(2*k+1) >= k+1
        for width in (1, 2, 8, 16):
            z = rng.integers(-1, 3, (96*width, len(hot))).astype(dtype)
            size = width*cp.HISTORY*k*cp.STRIDES
            for table in (np.zeros(size), np.ones(size), rng.random(size)):
                d = cp.route(z, hot, k, 1., width, table, protect=True)
                c = pr.certificate(z, hot, d, 1., width)
                assert np.all(c["objective"] <= (k+1)*c["lower"] + 2e-5)



@pytest.mark.parametrize("rule", ("value", "clipped", "half"))
def test_shortlist_sweep_matches_full_ranking(rule):
    from luckyroute import finite_price as fp
    from scripts import replay_continuation as r
    rng = np.random.default_rng(920)
    for k, width in ((1, 1), (2, 4), (4, 8), (6, 8)):
        hot = rng.permutation(2*k+1) < k
        for dtype in (np.float32, np.float64):
            z = rng.integers(-3, 6, (width*12, len(hot))).astype(dtype)
            table = rng.integers(0, 5, size=width*cp.HISTORY*k*cp.STRIDES).astype(dtype)/4
            native, code = cp.features(z, hot, k, .25, width)
            grid = [.1, .5, 1., 1.5, 2., 3.5, 10.]
            observed = r.sweep(z, hot, k, width, grid, native, table[code], rule)
            for fee, n in zip(grid, observed):
                if rule == "half":
                    d = fp.route(z, hot, k, fee, width, flat=True)
                else:
                    d = cp.route(z, hot, k, fee, width, table, scale=.25, protect=rule == "clipped")
                assert sum(len(set(b.ravel()) - set(np.flatnonzero(hot)))
                           for b in d.ids.reshape(-1, width, k)) == n

