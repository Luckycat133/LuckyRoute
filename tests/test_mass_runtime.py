from __future__ import annotations

import numpy as np
import pytest

from luckyroute import mass_guard
from luckyroute._omlx_config import HotRouteConfig
from luckyroute.mass_runtime import MassGuardRuntime


def _cfg(**overrides) -> HotRouteConfig:
    base = dict(
        mode="calibrated",
        model_type="deepseek_v41",
        penalty_space="score",
        score_func="sqrtsoftplus",
        n_experts=3,
        topk=2,
        batch_union=True,
        causal_batch_union=True,
        prefill_bypass_threshold=16,
        use_head2=False,
    )
    base.update(overrides)
    return HotRouteConfig(**base)


def _oracle(scores, bias, resident, topk, tau):
    z = np.asarray(scores, dtype=np.float32) + np.asarray(bias, dtype=np.float32)
    g = np.asarray(scores, dtype=np.float32)
    curve = mass_guard.frontier(z, g, np.asarray(resident, dtype=bool), topk, xp=np)
    return mass_guard.select(z, curve, tau, z.shape[0], xp=np)


def test_reusable_example_tv_and_stream_independence():
    rt = MassGuardRuntime(_cfg(), n_layers=1, threshold=0.25)
    scores = np.array([[6.0, 4.0, 0.1], [1.0, 4.0, 1.0]], dtype=np.float32)
    bias = np.zeros(3, dtype=np.float32)
    resident = np.array([False, True, True])
    ids, weights = rt.route_speculative_batch_union(0, scores, bias, resident, 2, 1.0)
    assert ids.tolist() == [[0, 1], [1, 0]]
    expected_w = scores[np.arange(2)[:, None], ids]
    expected_w = expected_w / (expected_w.sum(axis=-1, keepdims=True) + 1e-20)
    assert np.allclose(weights, expected_w)
    oracle_ids = _oracle(scores, bias, resident, 2, 0.25)
    assert ids.tolist() == oracle_ids.tolist()
    iso_ids, _ = rt.route_speculative_batch_union(
        0, np.array([[1.0, 4.0, 1.0], [1.0, 4.0, 1.0]], dtype=np.float32), bias, resident, 2, 1.0
    )
    assert iso_ids.tolist() != ids.tolist()
    assert 0 not in iso_ids[0].tolist()
    batch, _ = rt.route_speculative_batch_union(
        0, np.stack([scores, scores[[1, 1]]]), bias, resident, 2, 1.0)
    np.testing.assert_array_equal(batch, np.vstack([ids, iso_ids]))


def test_per_layer_thresholds_mask_vs_slots_and_oracle():
    rt = MassGuardRuntime(_cfg(n_experts=4, topk=2), n_layers=2, threshold=[0.0, 0.9])
    scores = np.array([[5.0, 3.0, 2.0, 1.0], [2.0, 4.0, 3.0, 1.0]], dtype=np.float32)
    bias = np.zeros(4, dtype=np.float32)
    mask = np.array([False, True, False, True])
    slots = np.array([-1, 0, -1, 1], dtype=np.int32)
    ids_m, w_m = rt.route_speculative_batch_union(0, scores, bias, mask, 2, 2.0)
    ids_s, w_s = rt.route_speculative_batch_union(0, scores, bias, mask, 2, 2.0, slot_table=slots)
    assert ids_m.tolist() == ids_s.tolist() == _oracle(scores, bias, mask, 2, 0.0).tolist()
    assert np.allclose(w_m, w_s)
    ids_l1, _ = rt.route_speculative_batch_union(1, scores, bias, mask, 2, 2.0, slot_table=slots)
    assert ids_l1.tolist() == _oracle(scores, bias, mask, 2, 0.9).tolist()


def test_independent_batches_and_prefill_bypass():
    rt = MassGuardRuntime(_cfg(n_experts=4, topk=2, prefill_bypass_threshold=16), n_layers=1, threshold=0.1)
    rng = np.random.default_rng(0)
    batch = rng.uniform(.01, 1., size=(2, 3, 4)).astype(np.float32)
    bias = np.zeros(4, dtype=np.float32)
    mask = np.array([True, False, True, False])
    ids_b, w_b = rt.route_speculative_batch_union(0, batch, bias, mask, 2, 1.0)
    assert ids_b.shape == w_b.shape == (6, 2)
    ids_b, w_b = (a.reshape(2, 3, 2) for a in (ids_b, w_b))
    for b in range(2):
        ids_1, w_1 = rt.route_speculative_batch_union(0, batch[b], bias, mask, 2, 1.0)
        assert ids_b[b].tolist() == ids_1.tolist()
        assert np.allclose(w_b[b], w_1)
    wide_scores = rng.uniform(.01, 1., size=(17, 4)).astype(np.float32)
    ids_wide, _ = rt.route_speculative_batch_union(0, wide_scores, bias, None, 2, 1.0)
    assert ids_wide.shape == (17, 2)


def test_validation_errors():
    with pytest.raises(ValueError):
        MassGuardRuntime(_cfg(), n_layers=1, threshold=1.0)
    with pytest.raises(ValueError):
        MassGuardRuntime(_cfg(), n_layers=2, threshold=[0.5])
    with pytest.raises(ValueError):
        MassGuardRuntime(_cfg(mode="off"), n_layers=1, threshold=0.5)
    with pytest.raises(ValueError):
        MassGuardRuntime(_cfg(redundancy_alpha=0.1), n_layers=1, threshold=0.5)
    with pytest.raises(ValueError):
        MassGuardRuntime(_cfg(prefill_bypass_threshold=17), n_layers=1, threshold=0.5)


def test_earlier_payments_change_admission_but_keep_the_mass_limit():
    # Bias is fixed, so use actual one-swap scores that leave enough overlap.
    cfg = _cfg(n_experts=5, topk=2)
    paid = MassGuardRuntime(cfg, n_layers=1, threshold=.55, paid=True)
    basic = MassGuardRuntime(cfg, n_layers=1, threshold=.55)
    scores = np.array([[1., .9, 1.2, 1.1, .2], [1., .9, 1.1, .1, 1.2]], np.float32)
    mask = np.array([True, True, False, False, False])
    args = (0, scores, np.zeros(5, dtype=np.float32), mask, 2, 1.)
    np.testing.assert_array_equal(paid.route_speculative_batch_union(*args)[0], [[2, 0], [2, 0]])
    np.testing.assert_array_equal(basic.route_speculative_batch_union(*args)[0], [[2, 0], [4, 2]])
    with pytest.raises(ValueError):
        MassGuardRuntime(cfg, n_layers=1, threshold=.55, paid="false")
