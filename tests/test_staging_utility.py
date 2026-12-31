"""Standalone pytest tests for luckyroute.staging_utility certificate & measure API."""

import itertools
import math
import numpy as np
import pytest

from luckyroute import staging_utility as su


def _brute_choose(retained, errors, calls, full_waste, *, benefit, cost):
    retained = np.asarray(retained)
    errors = np.asarray(errors)
    calls = np.asarray(calls)
    full_waste = np.asarray(full_waste)
    S, L, A = retained.shape
    best_key = None
    best_choices = None
    for choices in itertools.product(range(A), repeat=L):
        q_total = 0
        for r in range(S):
            for j, a in enumerate(choices):
                q_total += int(calls[r, j, a])
        bound = sum(
            benefit * sum(int(retained[r, j, choices[j]]) for j in range(L))
            - cost * sum(int(calls[r, j, choices[j]]) for j in range(L))
            - 100 * min(int(full_waste[r]), sum(int(errors[r, j, choices[j]]) for j in range(L)))
            for r in range(S)
        )
        key = (bound, -q_total, tuple(-a for a in choices))
        if best_key is None or key > best_key:
            best_key = key
            best_choices = choices
    return best_choices


def _literal_measure_ref(base, values, success, thresholds):
    S, T, L_plus_1 = base.shape
    L = L_plus_1 - 1
    A = len(thresholds)
    retained = np.zeros((S, L, A), dtype=np.int64)
    errors = np.zeros((S, L, A), dtype=np.int64)
    calls = np.zeros((S, L, A), dtype=np.int64)
    full_waste = np.zeros(S, dtype=np.int64)
    t0 = float(thresholds[1])
    for r in range(S):
        U = 0
        W = 0
        for t in range(T):
            U += int(base[r, t, 0])
            for j in range(L):
                cap = U // 20
                scores = values[r, t, j]
                succ = success[r, t, j]
                eligible = [i for i, s in enumerate(scores) if math.isfinite(float(s)) and float(s) > t0]
                dispatched = []
                for i in eligible:
                    if W + len(dispatched) + 1 <= cap:
                        dispatched.append(i)
                for i in dispatched:
                    if not bool(succ[i]):
                        W += 1
                for a, thr in enumerate(thresholds):
                    if math.isinf(float(thr)) and float(thr) > 0:
                        continue
                    calls[r, j, a] += 1
                    opt_elig = [i for i, s in enumerate(scores) if math.isfinite(float(s)) and float(s) > float(thr)]
                    opt_set = set(opt_elig)
                    retained[r, j, a] += sum(1 for i in dispatched if bool(succ[i]) and i in opt_set)
                    errors[r, j, a] += sum(1 for i in opt_elig if not bool(succ[i]))
                U += int(base[r, t, j + 1])
        full_waste[r] = W
    return retained, errors, calls, full_waste


def test_menu_contract_and_dedup():
    m = su.menu(0.66)
    assert math.isinf(m[0]) and m[0] > 0
    assert m[1] == pytest.approx(0.66)
    assert list(m[1:]) == sorted(m[1:])
    assert len(set(m[1:])) == len(m[1:])
    assert all(0.66 <= x < 1.0 for x in m[1:])
    assert any(x == pytest.approx(2.0 / 3.0) for x in m[1:])
    assert any(x == pytest.approx(0.8) for x in m[1:])
    assert m[-1] == pytest.approx(0.99)


@pytest.mark.parametrize("S,L,A,seed", [
    (1, 1, 2, 10), (2, 2, 3, 11), (3, 3, 3, 12), (4, 4, 4, 13),
])
def test_choose_matches_bruteforce_and_ties(S, L, A, seed):
    rng = np.random.default_rng(seed)
    retained = rng.integers(0, 6, size=(S, L, A), dtype=np.int64)
    errors = rng.integers(0, 8, size=(S, L, A), dtype=np.int64)
    calls = rng.integers(0, 5, size=(S, L, A), dtype=np.int64)
    calls[:, :, 0] = 0
    retained[:, :, 0] = 0
    errors[:, :, 0] = 0
    full_waste = rng.integers(0, 20, size=(S,), dtype=np.int64)
    for benefit in (25, 50):
        for cost in (0, 1, 2, 5, 10, 20):
            got = su.choose(retained, errors, calls, full_waste, benefit=benefit, cost=cost)
            exp = _brute_choose(retained, errors, calls, full_waste, benefit=benefit, cost=cost)
            assert got == exp


def test_choose_requires_per_span_branch_not_sum_min():
    retained = np.array([
        [[0, 10], [0, 0]],
        [[0, 0], [0, 10]],
    ], dtype=np.int64)
    errors = np.array([
        [[0, 100], [0, 0]],
        [[0, 0], [0, 100]],
    ], dtype=np.int64)
    calls = np.zeros((2, 2, 2), dtype=np.int64)
    full_waste = np.array([1, 100], dtype=np.int64)
    got = su.choose(retained, errors, calls, full_waste, benefit=50, cost=0)
    exp = _brute_choose(retained, errors, calls, full_waste, benefit=50, cost=0)
    assert got == exp
    assert got == (1, 0)
    assert su.certified_value(retained, errors, calls, full_waste, choices=got, benefit=50, cost=0) == 400


def test_measure_literal_and_bound_invariant():
    rng = np.random.default_rng(42)
    S, T, L, b = 2, 3, 2, 3
    base = rng.integers(40, 80, size=(S, T, L + 1), dtype=np.int64)
    values = rng.random((S, T, L, b), dtype=np.float64)
    values = np.sort(values, axis=-1)[..., ::-1]
    values[0, 1, 0, -1] = -np.inf
    success = rng.random((S, T, L, b)) < 0.6
    success[0, 1, 0, -1] = False
    thresholds = (math.inf, 0.2, 0.65)
    ret, err, calls, fw = su.measure(base, values, success, thresholds)
    exp_ret, exp_err, exp_calls, exp_fw = _literal_measure_ref(base, values, success, thresholds)
    assert np.array_equal(ret, exp_ret) and ret.dtype == np.int64
    assert np.array_equal(err, exp_err) and err.dtype == np.int64
    assert np.array_equal(calls, exp_calls) and calls.dtype == np.int64
    assert np.array_equal(fw, exp_fw) and fw.dtype == np.int64
    assert np.all(ret[:, :, 0] == 0) and np.all(err[:, :, 0] == 0) and np.all(calls[:, :, 0] == 0)
    for choices in itertools.product(range(len(thresholds)), repeat=L):
        realized = su.measure(base, values, success, thresholds, choices=choices)
        assert len(realized) == S
        cert_v = su.certified_value(ret, err, calls, fw, choices, benefit=25, cost=5)
        assert isinstance(cert_v, int)
        assert cert_v <= sum(25 * d['hits'] - 100 * d['waste'] - 5 * d['projections'] for d in realized)
        for r in range(S):
            assert realized[r]["hits"] >= int(sum(ret[r, j, choices[j]] for j in range(L)))
            assert realized[r]["waste"] <= min(int(fw[r]), int(sum(err[r, j, choices[j]] for j in range(L))))


def test_counterexample_two_failed_events_prior_u_20():
    base = np.array([[[20, 0, 0]]], dtype=np.int64)
    values = np.array([[[[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]]]], dtype=np.float64)
    success = np.zeros((1, 1, 2, 3), dtype=bool)
    thresholds = (math.inf, 0.2, 0.65)
    ret, err, calls, fw = su.measure(base, values, success, thresholds)
    assert fw[0] == 1
    assert calls[0, 0, 0] == 0 and calls[0, 0, 1] == 1
    realized_first = su.measure(base, values, success, thresholds, (1, 0))
    realized_second = su.measure(base, values, success, thresholds, (0, 1))
    assert realized_first[0]["waste"] == 1
    assert realized_second[0]["waste"] == 1
    assert realized_first[0]["hits"] == 0 and realized_second[0]["hits"] == 0


def test_strict_validation_errors():
    with pytest.raises((ValueError, TypeError)):
        su.choose(np.zeros((13, 1, 2), dtype=np.int64), np.zeros((13, 1, 2), dtype=np.int64),
                  np.zeros((13, 1, 2), dtype=np.int64), np.zeros((13,), dtype=np.int64),
                  benefit=25, cost=0)
    with pytest.raises((ValueError, TypeError)):
        su.certified_value(np.zeros((1, 1, 2), dtype=bool), np.zeros((1, 1, 2), dtype=np.int64),
                           np.zeros((1, 1, 2), dtype=np.int64), np.zeros((1,), dtype=np.int64),
                           (0,), benefit=25, cost=0)
    with pytest.raises((ValueError, TypeError)):
        su.measure(np.array([[[-1, 0]]], dtype=np.int64),
                   np.zeros((1, 1, 1, 1), dtype=np.float64),
                   np.zeros((1, 1, 1, 1), dtype=bool),
                   (math.inf, 0.5))


def test_strict_validation_rejects_nonzero_disabled_option():
    base_ret = np.zeros((1, 1, 2), dtype=np.int64)
    base_err = np.zeros((1, 1, 2), dtype=np.int64)
    base_calls = np.zeros((1, 1, 2), dtype=np.int64)
    fw = np.zeros((1,), dtype=np.int64)

    ret_bad = base_ret.copy()
    ret_bad[0, 0, 0] = 1
    with pytest.raises((ValueError, TypeError)):
        su.choose(ret_bad, base_err, base_calls, fw, benefit=25, cost=0)
    with pytest.raises((ValueError, TypeError)):
        su.certified_value(ret_bad, base_err, base_calls, fw, (0,), benefit=25, cost=0)

    err_bad = base_err.copy()
    err_bad[0, 0, 0] = 1
    with pytest.raises((ValueError, TypeError)):
        su.choose(base_ret, err_bad, base_calls, fw, benefit=25, cost=0)
    with pytest.raises((ValueError, TypeError)):
        su.certified_value(base_ret, err_bad, base_calls, fw, (0,), benefit=25, cost=0)

    calls_bad = base_calls.copy()
    calls_bad[0, 0, 0] = 1
    with pytest.raises((ValueError, TypeError)):
        su.choose(base_ret, base_err, calls_bad, fw, benefit=25, cost=0)
    with pytest.raises((ValueError, TypeError)):
        su.certified_value(base_ret, base_err, calls_bad, fw, (0,), benefit=25, cost=0)


def test_binary64_exact_threshold_and_cutoff_credit():
    base = np.array([[[20, 1]]], dtype=np.int64)
    values = np.array([[[[0.75]]]], dtype=np.float64)
    success = np.array([[[[True]]]], dtype=bool)
    thresholds = (math.inf, 0.75)
    ret, err, calls, fw = su.measure(base, values, success, thresholds)
    assert int(ret[0, 0, 1]) == 0
    assert int(calls[0, 0, 1]) == 1
    assert int(fw[0]) == 0
    realized = su.measure(base, values, success, thresholds, choices=(1,))
    assert realized[0]["projections"] == 1
    assert realized[0]["hits"] == 0

    base_low = np.array([[[19, 1]]], dtype=np.int64)
    values_low = np.array([[[[0.75]]]], dtype=np.float64)
    success_low = np.array([[[[True]]]], dtype=bool)
    thresholds_low = (math.inf, 0.7)
    ret_low, err_low, calls_low, fw_low = su.measure(base_low, values_low, success_low, thresholds_low)
    assert int(ret_low[0, 0, 1]) == 0
    assert int(calls_low[0, 0, 1]) == 1

    base_ok = np.array([[[20, 1]]], dtype=np.int64)
    ret_ok, err_ok, calls_ok, fw_ok = su.measure(base_ok, values_low, success_low, thresholds_low)
    assert int(ret_ok[0, 0, 1]) == 1


def test_float32_native_comparison_tie_and_nextafter():
    score_f32 = np.float32(0.8)
    assert float(score_f32) > 0.8
    values = np.array([[[[score_f32]]]], dtype=np.float32)
    success = np.array([[[[True]]]], dtype=bool)
    base = np.array([[[20, 1]]], dtype=np.int64)
    thresholds = (math.inf, 0.8)
    ret, err, calls, fw = su.measure(base, values, success, thresholds)
    assert int(ret[0, 0, 1]) == 0
    assert int(calls[0, 0, 1]) == 1

    next_score = np.nextafter(score_f32, np.float32(1.0))
    values_next = np.array([[[[next_score]]]], dtype=np.float32)
    ret_next, err_next, calls_next, fw_next = su.measure(base, values_next, success, thresholds)
    assert int(ret_next[0, 0, 1]) == 1
    assert int(calls_next[0, 0, 1]) == 1


def test_uint64_large_retained_exact_objective():
    huge = np.uint64((1 << 63) + 1)
    retained = np.array([[[0, huge]]], dtype=np.uint64)
    errors = np.zeros((1, 1, 2), dtype=np.int64)
    calls = np.zeros((1, 1, 2), dtype=np.int64)
    full_waste = np.zeros((1,), dtype=np.int64)
    cert = su.certified_value(retained, errors, calls, full_waste, choices=(1,), benefit=25, cost=0)
    assert cert == 25 * int(huge)


@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 2, 3), (4, 3, 3), (16, 3, 4), (64, 2, 3)])

def test_choose_nested_random_matches_reference(shape):
    s, l_cnt, a_cnt = shape
    rng = np.random.default_rng(1000 + s * 37 + l_cnt * 11 + a_cnt)
    full_waste = rng.integers(0, 6, size=s, dtype=np.int64)
    for _ in range(10):
        ret = rng.integers(0, 5, size=(s, l_cnt, a_cnt), dtype=np.int64)
        err = rng.integers(0, 4, size=(s, l_cnt, a_cnt), dtype=np.int64)
        calls = rng.integers(0, 3, size=(s, l_cnt, a_cnt), dtype=np.int64)
        ret[:, :, 0] = 0
        err[:, :, 0] = 0
        calls[:, :, 0] = 0
        err[:, :, 1:] = np.sort(err[:, :, 1:], axis=-1)[:, :, ::-1]
        for ben in (0, 25, 75, 175):
            for cost in (0, 3, 35):
                got = su.choose_nested(ret, err, calls, full_waste, benefit=ben, cost=cost)
                exp = _brute_choose(ret, err, calls, full_waste, benefit=ben, cost=cost)
                assert got == exp
                if s <= 6:
                    assert got == su.choose(ret, err, calls, full_waste, benefit=ben, cost=cost)


def test_choose_nested_ties_and_large_uint64():
    full_waste = np.array([10], dtype=np.int64)
    ret = np.array([[[0, 2, 2]]], dtype=np.int64)
    err = np.array([[[0, 1, 1]]], dtype=np.int64)
    calls_tie = np.array([[[0, 1, 1]]], dtype=np.int64)
    assert su.choose_nested(ret, err, calls_tie, full_waste, benefit=75, cost=0) == (1,)
    calls_fewer = np.array([[[0, 2, 1]]], dtype=np.int64)
    assert su.choose_nested(ret, err, calls_fewer, full_waste, benefit=75, cost=0) == (2,)
    big_ret = np.array([[[0, np.uint64((1 << 63) + 5)]]], dtype=np.uint64)
    big_err = np.array([[[0, 0]]], dtype=np.int64)
    big_calls = np.array([[[0, 1]]], dtype=np.int64)
    assert su.choose_nested(big_ret, big_err, big_calls, np.array([1], dtype=np.int64), benefit=2, cost=1) == (1,)


def test_choose_nested_rejects_non_nested_and_zero_benefit():
    full_waste = np.array([5], dtype=np.int64)
    ret = np.array([[[0, 1, 1]]], dtype=np.int64)
    calls = np.array([[[0, 1, 1]]], dtype=np.int64)
    bad_err = np.array([[[0, 1, 2]]], dtype=np.int64)
    with pytest.raises(ValueError):
        su.choose_nested(ret, bad_err, calls, full_waste, benefit=75, cost=0)
    zero_err = np.array([[[0, 0, 0]]], dtype=np.int64)
    assert su.choose_nested(ret, zero_err, calls, full_waste, benefit=0, cost=1) == (0,)


def test_choose_precision_large_ints_and_ties():
    rng = np.random.default_rng(20261231)
    big = (1 << 105) + 123456789
    for dtype in (np.int64, np.uint64):
        r = rng.integers(0, 50, size=(2, 3, 4), dtype=dtype)
        e = rng.integers(0, 20, size=(2, 3, 4), dtype=dtype)
        c = rng.integers(0, 10, size=(2, 3, 4), dtype=dtype)
        w = rng.integers(0, 30, size=(2,), dtype=dtype)
        if dtype is np.uint64:
            r = r + np.uint64((1 << 64) - 200)
        r[..., 0] = e[..., 0] = c[..., 0] = 0
        want = _brute_choose(r, e, c, w, benefit=big, cost=big)
        assert tuple(su.choose(r, e, c, w, benefit=big, cost=big)) == want
    z_r = np.zeros((12, 3, 12), dtype=np.uint64)
    z_e = np.zeros((12, 3, 12), dtype=np.uint64)
    z_c = np.zeros((12, 3, 12), dtype=np.uint64)
    z_w = np.zeros((12,), dtype=np.uint64)
    assert tuple(su.choose(z_r, z_e, z_c, z_w, benefit=0, cost=0)) == (0, 0, 0)
