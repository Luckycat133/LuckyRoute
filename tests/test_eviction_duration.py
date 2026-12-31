import numpy as np
import pytest

from luckyroute import eviction_duration as duration, eviction_forecast as forecast
from luckyroute.eviction_duration import labels


def _scalar_ref(demand, victims, horizon):
    T, L, E = demand.shape
    reuse = np.zeros_like(demand, dtype=bool)
    adverse = np.zeros_like(demand, dtype=bool)
    life = np.zeros_like(demand, dtype=np.int64)
    for t in range(T):
        end = min(T, t + horizon + 1)
        for layer in range(L):
            for e in range(E):
                reuse[t, layer, e] = bool(np.any(demand[t + 1 : end, layer, e]))
                first_kind = None
                first_dt = None
                for k in range(t + 1, end):
                    d = bool(demand[k, layer, e])
                    v = bool(victims[k, layer, e])
                    if d or v:
                        first_kind = "d" if d else "v"
                        first_dt = k - t
                        break
                adverse[t, layer, e] = first_kind == "d"
                if t == T - 1:
                    life[t, layer, e] = 1
                elif first_dt is None:
                    life[t, layer, e] = min(horizon, T - t)
                else:
                    life[t, layer, e] = min(horizon, T - t, first_dt)
    return reuse, adverse, life


def test_randomized_scalar_reference():
    rng = np.random.default_rng(42)
    for T, L, E, H in [(1, 1, 1, 1), (5, 2, 3, 2), (12, 2, 4, 8), (6, 3, 2, 20)]:
        demand = np.zeros((T, L, E), dtype=bool)
        victims = np.zeros((T, L, E), dtype=bool)
        mask = rng.random((T, L, E))
        demand[mask < 0.25] = True
        victims[mask > 0.75] = True
        r, a, life = labels(demand, victims, horizon=H)
        er, ea, el = _scalar_ref(demand, victims, H)
        assert r.shape == el.shape == (T, L, E)
        assert np.array_equal(r, er) and np.array_equal(a, ea) and np.array_equal(life, el)
        assert np.all(life[-1] == 1)


def test_edges_and_cutoff():
    demand = np.zeros((6, 1, 1), dtype=bool)
    victims = np.zeros((6, 1, 1), dtype=bool)
    demand[3, 0, 0] = True
    victims[2, 0, 0] = True
    demand[5, 0, 0] = True
    r, a, life = labels(demand, victims, horizon=2)
    assert not r[0, 0, 0] and not a[0, 0, 0] and life[0, 0, 0] == 2
    assert r[1, 0, 0] and not a[1, 0, 0] and life[1, 0, 0] == 1
    assert r[2, 0, 0] and a[2, 0, 0] and life[2, 0, 0] == 1
    assert r[3, 0, 0] and a[3, 0, 0] and life[3, 0, 0] == 2
    assert life[-1, 0, 0] == 1


@pytest.mark.parametrize("bad_h", [0, -1, True, False, 1.5, "2", np.int64(2)])
def test_invalid_horizon(bad_h):
    d = np.zeros((2, 1, 1), dtype=bool)
    v = np.zeros((2, 1, 1), dtype=bool)
    with pytest.raises(ValueError):
        labels(d, v, horizon=bad_h)


def test_invalid_arrays():
    d = np.zeros((2, 1, 1), dtype=bool)
    v = np.zeros((2, 1, 1), dtype=bool)
    with pytest.raises(ValueError):
        labels(d.astype(np.uint8), v)
    with pytest.raises(ValueError):
        labels(np.zeros((0, 1, 1), dtype=bool), np.zeros((0, 1, 1), dtype=bool))
    with pytest.raises(ValueError):
        labels(np.zeros((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        labels(d, np.zeros((2, 2, 1), dtype=bool))
    d_ov = np.ones((2, 1, 1), dtype=bool)
    v_ov = np.ones((2, 1, 1), dtype=bool)
    with pytest.raises(ValueError):
        labels(d_ov, v_ov)


def test_training_pools_to_the_reference_forecast_and_orders_risks():
    blocks = np.array([[9, 3, 1, 0, 0]])
    hot = blocks > 1
    start = hot.copy()
    demands = np.eye(5, dtype=bool)[[2, 1, 3, 0, 2], None, :]
    victims = np.eye(5, dtype=bool)[[0, 0, 2, 1, 3], None, :]
    victims[1] = False
    expected = forecast.fit(blocks, hot, [demands])[0]
    estimate = duration.fit(blocks, hot, [(start, demands, victims)])
    assert np.array_equal(estimate.plain, expected)
    assert np.all(estimate.adverse <= estimate.reuse)
    assert np.all(estimate.duration <= forecast.SCALE)
    prices = estimate.prices()
    assert np.all(prices["duration"] <= prices["competing"])
    assert np.all(prices["competing"] <= prices["status"])
    assert np.all(prices["free"] <= prices["duration"])
    assert np.array_equal(prices["status"][:1120], prices["free"][:1120])
    assert np.array_equal(start, hot)
    with pytest.raises(ValueError, match="transition"):
        duration.fit(blocks, hot, [(np.zeros_like(start), demands, victims)])
    with pytest.raises(ValueError, match="no training"):
        duration.fit(blocks, hot, [])


def test_adverse_and_terminal_holes_on_identical_demands():
    from luckyroute.pin_runtime import Event
    from scripts.replay_eviction_duration import replay

    # Reference keeps y and ejects x, then x returns. Holding x means
    # displacing y through the last call, unless the reference demands it.
    def row(e, victim=(), initial=()):
        return 1, 1, [Event((e,), (1, len(victim)), initial, victim)]
    calls = [row(2, (0,), (0, 1)), row(0, (2,))]
    hot = np.array([[True, False, False]])
    cfg = dict(caps=[2], hot=hot)
    values = np.tile(np.repeat([800, 10], 280)[::-1], 3)
    est = duration.Estimates(values[:560], values, values, np.zeros_like(values))
    a = replay(calls, cfg, hot.astype(int), est.prices(), est.plain, limit=1)
    for name in est.prices():
        assert a[name]["saved"] == a[name]["favorable"] == 1
        assert a[name]["unfavorable"] == 0
        assert a[name]["area"] == 2
    b = replay(calls+[row(1)], cfg, hot.astype(int), est.prices(), est.plain, limit=1)
    assert b["duration"]["unfavorable"] == 1
    assert b["duration"]["area"] == 2
    assert b["duration"]["saved"] == 0
    zero = replay(calls, cfg, hot.astype(int), est.prices(), est.plain, limit=0)
    assert not any(zero[k]["area"] for k in est.prices())


def test_fates_match_direct_counts_on_random_layer_visits():
    from luckyroute.pin_runtime import Event
    from scripts.replay_eviction_duration import replay

    rng = np.random.default_rng(606)
    hot = rng.random((3, 11)) < .5
    cfg = dict(caps=[5]*3, hot=hot)
    blocks = rng.integers(5, size=hot.shape)
    for _ in range(16):
        calls = []
        cache = [set(range(5)) for _ in range(3)]
        for t in range(10):
            group = []
            for bank in cache:
                ids = tuple(rng.choice(11, size=4, replace=False).tolist())
                misses = len(set(ids)-bank)
                victims = tuple(rng.choice(sorted(bank-set(ids)), size=misses, replace=False).tolist())
                group.append(Event(ids, (4, misses), tuple(sorted(bank)) if t == 0 else (), victims))
                bank.difference_update(victims)
                bank.update(ids)
            calls.append((2, 1, group))
        estimate = duration.fit(blocks, hot, [duration.events(calls, blocks.shape)])
        rows = replay(calls, cfg, blocks, estimate.prices(), estimate.plain, limit=3)
        for name in estimate.prices():
            assert rows[name]["area"] <= 3*len(calls)
            assert rows[name]["peak"] <= 3
            assert rows[name]["saved"] >= -3



def test_bad_tables_fail_closed():
    values = np.zeros(1680, dtype=int)
    with pytest.raises(ValueError, match="adverse"):
        duration.Estimates(values[:560], values, values+1, values)
    for bad in (values[1:], values+1025, values-1, values.astype(float)):
        with pytest.raises(ValueError, match="invalid duration"):
            duration.Estimates(values[:560], values, values, bad)
