import numpy as np
import pytest

from luckyroute import block_cache, epoch_cache as cache
from scripts.replay_epoch_cache import aggregate


def rows(*ids):
    return np.array(ids, dtype=np.uint16)[:, None, None]


@pytest.mark.parametrize("rule", ["lru", "lfu"])
def test_deferring_a_load_preserves_the_prefix_but_not_each_step(rule):
    hot = np.array([[True, True, True, False]])
    demands = cache.calls([rows(3), rows(0), rows(0)], [rows(3), rows(3), rows(0)], hot, [1]*3, 2)
    counts = cache.replay(hot, *demands, rule=rule)
    assert counts["shadow"].ravel().tolist() == [1, 1, 0]
    assert counts["real"].ravel().tolist() == [1, 0, 1]
    assert counts["extra_hits"].ravel().tolist() == [0, 1, 0]
    assert counts["owed"].ravel().tolist() == [0, 1, 0]


def test_spare_slot_can_skip_two_loads():
    hot = np.array([[True, True, True, False]])
    demands = cache.calls([rows(3), rows(0), rows(1)], [rows(3), rows(3), rows(1)], hot, [1]*3, 2)
    counts = cache.replay(hot, *demands)
    assert counts["shadow"].sum() == 3 and counts["real"].sum() == 1


def test_discarded_path_still_costs_but_cannot_grant_reuse():
    hot = np.array([[True, True, True, True, False, False]])
    first = [rows(4, 5), rows(0, 5), rows(0)]
    cold, pins, actual = cache.calls(first, [rows(4, 5), rows(4, 5), rows(5)], hot, [1, 2, 1], 2)
    assert cold[0, 0].sum() == 2
    assert np.where(pins[1, 0])[0].tolist() == [4]
    assert np.where(pins[2, 0])[0].tolist() == [5]
    assert cache.replay(hot, cold, pins, actual)["real"][0, 0] == 2
    for bad in ([rows(4, 5), rows(5, 5), rows(5)], [rows(4, 5), rows(4, 5), rows(4)]):
        with pytest.raises(ValueError, match="unavailable"):
            cache.calls(first, bad, hot, [1, 2, 1], 2)


@pytest.mark.parametrize("rule", ["lru", "lfu"])
def test_random_stream_prefix_bound_and_shadow_reference(rule):
    rng = np.random.default_rng(404)
    hot = rng.random((4, 17)).argsort(1) < 7
    first = rng.random((500, 4, 17)).argsort(2) < 6
    final = first & (rng.random(first.shape) < .8)
    result = cache.replay(hot, first, np.zeros_like(first), final, rule=rule)
    unmodified = block_cache.replay(first, hot)[rule]
    assert np.array_equal(result["shadow"], unmodified)
    slack = np.cumsum(unmodified-result["real"], axis=0)
    assert np.all(slack >= result["owed"])
    assert result["real"].sum() < unmodified.sum()


def test_invalid_geometry_and_capacity():
    hot = np.array([[True, True, False, False]])
    first = [rows(2), rows(0, 3)]
    demands = cache.calls(first, first, hot, [1, 2], 2)
    with pytest.raises(ValueError, match="insufficient"):
        cache.replay(hot, *demands)
    cold, pins, actual = (v.copy() for v in demands)
    pins[:] = False
    pins[0, 0, 3] = True
    with pytest.raises(ValueError, match="not resident"):
        cache.replay(hot, cold, pins, actual)
    with pytest.raises(ValueError, match="unavailable"):
        cache.calls([rows(2)], [rows(1)], hot, [1], 2)
    with pytest.raises(ValueError):
        cache.calls(first, first, hot, [1, 3], 2)


def test_aggregate_retains_worst_case():
    assert aggregate(dict(a=dict(peak_slots=5, calls=8), b=dict(peak_slots=2, calls=6))) == {
        "peak_slots": 5, "calls": 14}


@pytest.mark.parametrize("rule", ["lru", "lfu"])
def test_debt_limit_matches_unbounded_when_high_and_shadow_when_zero(rule):
    rng = np.random.default_rng(101)
    hot = rng.random((3, 12)).argsort(1) < 5
    first = rng.random((40, 3, 12)).argsort(2) < 4
    final = first & (rng.random(first.shape) < 0.7)
    unbounded = cache.replay(hot, first, np.zeros_like(first), final, rule=rule)
    high = cache.replay(hot, first, np.zeros_like(first), final, rule=rule, debt_limit=10**9)
    assert np.array_equal(high["real"], unbounded["real"])
    assert np.array_equal(high["shadow"], unbounded["shadow"])
    assert np.array_equal(high["owed"], unbounded["owed"])
    assert np.all(high["topup"] == 0)

    zero = cache.replay(hot, first, np.zeros_like(first), final, rule=rule, debt_limit=0)
    assert zero["topup"].shape == first.shape[:2]
    assert np.array_equal(zero["real"], zero["shadow"])
    assert np.all(zero["owed"] == 0)
    assert np.all(zero["topup"] <= zero["real"]) and zero["topup"].sum() > 0


@pytest.mark.parametrize("rule", ["lru", "lfu"])
def test_debt_limit_cross_layer_cap_and_interval_bounds(rule):
    rng = np.random.default_rng(202)
    hot = rng.random((4, 16)).argsort(1) < 6
    first = rng.random((80, 4, 16)).argsort(2) < 5
    final = first & (rng.random(first.shape) < 0.6)
    limit = 3
    res = cache.replay(hot, first, np.zeros_like(first), final, rule=rule, debt_limit=limit)
    assert res["topup"].shape == (80, 4)
    assert np.all(res["topup"] >= 0)
    assert np.all(res["owed"] >= 0)
    assert np.all(res["owed"].sum(axis=1) <= limit)
    # Flatten in serving order. The running minimum prices the worst
    # interval ending at each visit, even across a call boundary.
    excess = np.cumsum((res["real"]-res["shadow"]).ravel())
    assert np.all(excess <= 0)
    assert np.all(excess-np.minimum.accumulate(excess.clip(max=0)) <= limit)
    old = np.vstack([np.zeros_like(res["owed"][:1]), res["owed"][:-1]])
    debt = np.cumsum((res["owed"]-old).ravel())
    assert np.all((0 <= debt) & (debt <= limit))
    assert np.all(np.diff(debt, prepend=0) <= (res["shadow"]-res["real"]).ravel())
    assert np.all(res["topup"] <= res["shadow"]) and np.any(res["topup"])


def test_later_release_cannot_pay_for_earlier_repayment():
    old, new = np.array([0, 2, 0]), np.array([2, 0, 2])
    assert cache._repayments(old, new, 2).tolist() == [2, 0, 0]


def test_debt_limit_future_independence():
    rng = np.random.default_rng(303)
    hot = rng.random((3, 14)).argsort(1) < 5
    first_a = rng.random((30, 3, 14)).argsort(2) < 4
    final_a = first_a & (rng.random(first_a.shape) < 0.6)
    first_b = first_a.copy()
    final_b = final_a.copy()
    first_b[15:] = rng.random((15, 3, 14)).argsort(2) < 4
    final_b[15:] = first_b[15:] & (rng.random((15, 3, 14)) < 0.2)

    res_a = cache.replay(hot, first_a, np.zeros_like(first_a), final_a, debt_limit=2)
    res_b = cache.replay(hot, first_b, np.zeros_like(first_b), final_b, debt_limit=2)
    for key in ("shadow", "real", "owed", "topup"):
        assert np.array_equal(res_a[key][:15], res_b[key][:15])


def test_debt_limit_validation():
    hot = np.array([[True, True, False, False]])
    first = np.zeros((2, 1, 4), dtype=bool)
    first[:, 0, 2] = True
    actual = first.copy()
    pins = np.zeros_like(first)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            cache.replay(hot, first, pins, actual, debt_limit=bad)


@pytest.mark.parametrize("trace, expected", [
    ([[-3, -5], [-2, -2]], 0), ([[3, -4], [1, 4]], 5), ([[-8, 2], [3, -8]], 5),
])
def test_peak_interval_includes_partial_calls(trace, expected):
    from scripts.replay_epoch_cache import peak_interval

    assert peak_interval(np.array(trace)) == expected


@pytest.mark.parametrize("rule", ["lru", "lfu"])
@pytest.mark.parametrize("limit", [0, 1, 3, 7])
def test_interval_bound_attained_with_only_three_verifier_calls(rule, limit):
    # All layers load cold 3, reuse it instead of buying hot 0, then
    # request 0 after an epoch boundary. Demand and k stay fixed.
    hot = np.tile([[True, True, True, False]], (7, 1))
    def block(i):
        return np.full((1, len(hot), 1), i, dtype=np.uint16)

    masks = cache.calls([block(3), block(0), block(0)], [block(3), block(3), block(0)],
                        hot, [1]*3, 2)
    seen = cache.replay(hot, *masks, debt_limit=limit, rule=rule)
    assert seen["real"].sum(1).tolist() == [7, 7-limit, limit]
    assert seen["shadow"].sum(1).tolist() == [7, 7, 0]
    assert seen["topup"].sum(1).tolist() == [0, 7-limit, 0]
    assert seen["owed"][1].tolist() == [1]*limit + [0]*(7-limit)


def test_repayment_scan_against_sequential_decision():
    rng = np.random.default_rng(4801)
    for _ in range(200):
        old = rng.integers(0, 6, size=40)
        provisional = rng.integers(0, 8, size=40)
        debt = old.sum()
        limit = debt+rng.integers(0, 7)
        expected = []
        for prior, current in zip(old, provisional):
            debt += current-prior
            expected.append(max(0, debt-limit))
            debt -= expected[-1]
        assert cache._repayments(old, provisional, limit).tolist() == expected
