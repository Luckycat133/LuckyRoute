import numpy as np
import pytest
from luckyroute._dynamic_gates import _batch_topk_numpy, compute_normalized_entropy
from luckyroute._online_router import OnlineLuckyRouteConfig, OnlineSelfCalibratingLuckyRoute


def _scalar_router_stats(ctrl, scores_or_logits, bias=None):
    arr = np.asarray(scores_or_logits, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    z = (
        arr
        if (bias is None or ctrl.cfg.router_space == "softmax")
        else (arr + np.asarray(bias, dtype=np.float32)[None, :])
    )
    inv_t = ctrl.gate_cfg.inv_temp
    h_norm, _, _ = compute_normalized_entropy(z, inv_temp=inv_t)
    k_eff = min(ctrl.topk, ctrl.n_experts - 1)
    part = np.partition(z, -(k_eff + 1), axis=-1)[:, -(k_eff + 1) :]
    part.sort(axis=-1)
    margin = np.maximum(np.mean(part[:, 1:], axis=-1) - part[:, 0], np.float32(0.0))
    exact_top = np.argpartition(-z, ctrl.topk - 1, axis=-1)[:, : ctrl.topk]
    return float(np.mean(h_norm)), float(np.mean(margin)), exact_top


def _baseline_obs(ctrl, scores_seq, biases_seq, masks_seq, use_gate):
    out = []
    for l in range(ctrl.n_layers):
        arr = np.asarray(scores_seq[l], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        b_l = None if biases_seq is None else biases_seq[l]
        h_m, m_m, exact = _scalar_router_stats(ctrl, arr, b_l)
        ram = (
            ctrl.get_hot_mask(l)
            if masks_seq is None
            else (
                np.asarray(masks_seq[l])
                if np.asarray(masks_seq[l]).dtype == np.bool_
                else (np.asarray(masks_seq[l]) >= 0)
            )
        )
        base_mr = float(np.mean(~ram[exact]))
        d_l = np.float32(ctrl.deltas[l])
        if float(d_l) <= 0.0:
            mr = base_mr
        elif use_gate:
            sel, _ = ctrl.route_layer(layer_idx=l, scores_or_logits=arr, slot_table=ram, bias=b_l)
            mr = float(np.mean(~ram[sel]))
        else:
            z = (
                arr
                if (b_l is None or ctrl.cfg.router_space == "softmax")
                else (arr + np.asarray(b_l, dtype=np.float32)[None, :])
            )
            pen = np.where(ram, np.float32(0.0), d_l)[None, :]
            sel = np.argpartition(-(z - pen), ctrl.topk - 1, axis=-1)[:, : ctrl.topk]
            mr = float(np.mean(~ram[sel]))
        out.append((l, h_m, m_m, exact, base_mr, mr))
    return out


def test_batch_topk_3d_matches_2d_and_no_mutation():
    rng = np.random.default_rng(7)
    L, B, E, K = 4, 5, 12, 3
    z3 = rng.standard_normal((L, B, E), dtype=np.float32)
    z3[:, 1, :4] = z3[0, 1, 0]
    pen3 = np.abs(rng.standard_normal((L, B, E), dtype=np.float32)) * 0.4
    pen3[2] = 0.0
    ram3 = rng.random((L, E)) < 0.5
    ram3[3] = True
    pen3 *= ~ram3[:, None, :]
    ranks = np.stack([np.linspace(1.0, 0.4, K, dtype=np.float32) for _ in range(L)], axis=0)
    z_v, pen_v, ram_v = z3[..., ::2], pen3[..., ::2], ram3[..., ::2]
    for causal in (False, True):
        for union in (False, True):
            z_bak, p_bak, r_bak = z_v.copy(), pen_v.copy(), ram_v.copy()
            got = _batch_topk_numpy(z_v, pen_v, ram_v, ranks, K, union, causal)
            assert np.array_equal(z_v, z_bak)
            assert np.array_equal(pen_v, p_bak)
            assert np.array_equal(ram_v, r_bak)
            exp = np.stack(
                [_batch_topk_numpy(z_v[i], pen_v[i], ram_v[i], ranks[i], K, union, causal) for i in range(L)]
            )
            assert np.array_equal(got, exp)


@pytest.mark.parametrize("space", ["score", "softmax"])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("bs,E", [([1, 3, 3, 3, 1, 4, 4, 3, 2], 16), ([16] * 9, 512)])
def test_observations_per_layer_matches_baseline(space, use_gate, bs, E):
    rng = np.random.default_rng(42)
    L, K = 9, 4
    cfg = OnlineLuckyRouteConfig(L, E, K, L * 8, 4, 12, router_space=space, batch_union=True)
    ctrl = OnlineSelfCalibratingLuckyRoute(cfg)
    ctrl.deltas[:] = np.array([0.0, 0.0, 0.3, 0.5, 0.2, 0.8, 0.1, 0.4, 0.6], dtype=np.float32)
    scores = [rng.standard_normal((b, E)).astype(np.float32) for b in bs]
    if bs[0] == 1:
        scores[0] = np.ones(E, dtype=np.float32)
    biases = (
        None
        if space == "softmax"
        else [None if i % 2 == 0 else rng.standard_normal(E).astype(np.float32) for i in range(L)]
    )
    masks = [
        rng.random(E) < 0.5 if i % 2 == 0 else np.where(rng.random(E) < 0.5, 0, -1).astype(np.int32)
        for i in range(L)
    ]
    obs = list(ctrl._observations(scores, biases, masks, use_gate))
    ref = _baseline_obs(ctrl, scores, biases, masks, use_gate)
    assert len(obs) == len(ref) == L
    for (li, h, m, ex, bmr, mr), (rl, rh, rm, rex, rbmr, rmr) in zip(obs, ref):
        assert li == rl
        assert np.array_equal(ex, rex)
        assert h == rh
        assert m == rm
        assert bmr == rbmr
        assert mr == rmr


def test_e1_step_update_finite():
    cfg1 = OnlineLuckyRouteConfig(3, 1, 1, 3, 1, 1, router_space="score", batch_union=True)
    ctrl1 = OnlineSelfCalibratingLuckyRoute(cfg1)
    ctrl1.deltas[:] = np.float32(0.5)
    with np.errstate(invalid="raise"):
        obs1 = list(ctrl1._observations([np.zeros((2, 1), dtype=np.float32)] * 3, None, [np.array([True])] * 3, True))
        assert len(obs1) == 3
        assert all(m == 0.0 and np.all(ex == 0) for _, _, m, ex, _, _ in obs1)
        ctrl1.step_update([np.zeros((2, 1), dtype=np.float32)] * 3, use_entropy_gate=True)
        assert np.all(np.isfinite(ctrl1.deltas))
        assert np.all(np.isfinite(ctrl1.caps))
