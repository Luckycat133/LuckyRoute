import numpy as np
import pytest
from luckyroute import filler_exchange


def _rank_ids(row_keys, ids):
    return sorted(ids, key=lambda i: (-float(row_keys[i]), i))


def _norm_tv(row_scores, set_a, set_b):
    sa = sum(float(row_scores[i]) for i in set_a)
    sb = sum(float(row_scores[i]) for i in set_b)
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    tv = 0.0
    for i in range(len(row_scores)):
        pa = float(row_scores[i]) / sa if i in set_a else 0.0
        pb = float(row_scores[i]) / sb if i in set_b else 0.0
        tv += abs(pa - pb)
    return 0.5 * tv


def _ref_route(keys, scores, hot, k, delta, width):
    n, e = keys.shape
    hot_set = {i for i in range(e) if hot[i]}
    native, proposal, restricted, full, exchange = [], [], [], [], []
    paid_union = set(hot_set)
    prior_cold = set()
    for r in range(n):
        if width > 0 and r % width == 0:
            paid_union = set(hot_set)
            prior_cold = set()
        rk, rs = keys[r], scores[r]
        x_ids = _rank_ids(rk, range(e))[:k]
        x_set = set(x_ids)
        adj = [float(rk[i]) - (0.0 if i in hot_set else delta) for i in range(e)]
        a_ids = sorted(range(e), key=lambda i: (-adj[i], i))[:k]
        a_set = set(a_ids)
        paid_union |= a_set
        p_set = paid_union
        r_pool = a_set | (x_set & p_set)
        r_ids = _rank_ids(rk, r_pool)[:k]
        ceiling = _norm_tv(rs, set(r_ids), x_set)
        f_ids = _rank_ids(rk, p_set)[:k]
        c_set = x_set & p_set
        m = k - len(c_set)
        hot_nn = _rank_ids(rk, hot_set - x_set)
        cold_nn = _rank_ids(rk, prior_cold - x_set)
        best = None
        for j in range(min(m, len(cold_nn)) + 1):
            cand = c_set | set(hot_nn[: m - j]) | set(cold_nn[:j])
            tv = _norm_tv(rs, cand, x_set)
            key_sum = sum(float(rk[i]) for i in cand)
            score = (tv <= ceiling + 1e-12, key_sum, -j)
            if best is None or score > best[0]:
                best = (score, _rank_ids(rk, cand))
        ex_ids = best[1]
        native.append(x_ids)
        proposal.append(_rank_ids(rk, a_set))
        restricted.append(r_ids)
        full.append(f_ids)
        exchange.append(ex_ids)
        prior_cold |= (paid_union - hot_set)
    return tuple(np.asarray(x, dtype=np.int64) for x in (native, proposal, restricted, full, exchange))


def test_random_rows_ties_bias_and_bounds():
    rng = np.random.default_rng(42)
    for _ in range(50):
        e = int(rng.integers(6, 11))
        k = int(rng.integers(1, min(7, e+1)))
        width = int(rng.integers(2, 7))
        delta = float(rng.integers(0, 5))
        n = width * 7
        hot_count = int(rng.integers(e+1))
        hot = np.zeros(e, dtype=bool)
        hot[rng.choice(e, size=hot_count, replace=False)] = True
        bias = float(rng.integers(-50, 51))
        keys = rng.integers(-5, 8, size=(n, e)).astype(np.float64) + bias
        scores = rng.integers(1, 20, size=(n, e)).astype(np.float64)
        res = filler_exchange.route(keys, scores, hot, k, delta, width, xp=np)
        ref = _ref_route(keys, scores, hot, k, delta, width)
        for arm, exp_arm in zip(res, ref):
            assert arm.shape == (n, k)
            assert np.array_equal(arm, exp_arm)
        for r in range(n):
            x, r_ids, chosen = (set(arm[r]) for arm in (res.native, res.restricted, res.exchange))
            assert _norm_tv(scores[r], x, chosen) <= _norm_tv(scores[r], x, r_ids) + 1e-12
            assert keys[r, list(chosen)].sum() >= keys[r, list(r_ids)].sum()
            def union(arm):
                return {i for row in arm[r-r%width:r+1] for i in row if not hot[i]}
            assert union(res.proposal) == union(res.restricted) == union(res.full) == union(res.exchange)


@pytest.mark.parametrize("spare_mass,expected", [(7., 1), (2., 3)])
def test_reject_higher_key_if_gate_tv_worsens(spare_mass, expected):
    hot = np.array([True, True, False, False])
    keys = np.array([[9., 3., 0., 8.], [10., 1., 3., 2.]])
    scores = np.array([[1., 1., 1., 1.], [5., 1., 2., spare_mass]])
    choices = filler_exchange.route(keys, scores, hot, k=2, delta=3., width=2)
    assert choices.native[1].tolist() == [0, 2]
    assert choices.full[1].tolist() == [0, 3]
    assert choices.restricted[1].tolist() == [0, 1]
    assert choices.exchange[1].tolist() == [0, expected]


def test_block_reset_and_no_cross_block_influence():
    hot = np.array([True, False, False, False, False], dtype=bool)
    scores = np.full((6, 5), 5.0, dtype=np.float64)
    k_a = np.array([[1, 2, 3, 4, 5]]*3 + [[5, 4, 3, 2, 1]]*3, dtype=np.float64)
    k_b = k_a.copy()
    k_b[:3] = np.array([[9, 9, 9, 9, 9], [8, 8, 8, 8, 8], [7, 7, 7, 7, 7]], dtype=np.float64)
    ra = filler_exchange.route(k_a, scores, hot, k=2, delta=3.0, width=3, xp=np)
    rb = filler_exchange.route(k_b, scores, hot, k=2, delta=3.0, width=3, xp=np)
    assert np.array_equal(ra.proposal[3:], rb.proposal[3:])
    assert np.array_equal(ra.exchange[3:], rb.exchange[3:])
