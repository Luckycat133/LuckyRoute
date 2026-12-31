"""Tests for opt-in frozen logical routing masks in load_profile_runtime."""

from __future__ import annotations

import json

import numpy as np
import pytest

from luckyroute._omlx_loader import load_profile_runtime
from luckyroute.logical_routing import FROZEN_LOGICAL_RESIDENTS_BANNER


def _write_profile(tmp_path, profile_overrides: dict, top_overrides: dict | None = None):
    doc = {
        "model_type": "deepseek_v41",
        "n_layers": 2,
        "n_experts": 4,
        "topk": 2,
        "score_func": "sqrtsoftplus",
        "penalty_space": "score",
        "profiles": {
            "causal_ds": {
                "mode": "calibrated",
                "caps": [2, 2],
                "deltas": [0.0, 0.0],
                "batch_union": True,
                "causal_batch_union": True,
                "prefill_bypass_threshold": 4,
                "head2_enabled": False,
                **profile_overrides,
            }
        },
    }
    if top_overrides:
        doc.update(top_overrides)
    p = tmp_path / "profile.json"
    p.write_text(json.dumps(doc))
    return p


@pytest.mark.parametrize("extra", [
    {"deltas": [2., 2.]},
    {"deltas": [2., 2.], "rank0_scales": [1., 1.], "batch_union": False},
    {"max_gate_tv": .55},
])
def test_mutation_invariance_contradictory_masks(tmp_path, capsys, extra):
    profile = _write_profile(tmp_path, {"logical_residents": [[0, 2], [0, 1]], **extra})
    rt = load_profile_runtime(profile, "causal_ds")
    scores = np.array([[5., 4., 3., .1], [5., 4.5, 3.5, .1]], dtype=np.float32)
    bias = np.zeros(4, dtype=np.float32)
    physical = np.array([0, 1, -1, -1], dtype=np.int32)
    expected = np.array([[0, 2], [0, 2]])
    for v, slots in enumerate([physical, physical[::-1].copy()]):
        original = slots.copy()
        ids, weights = rt.route_speculative_batch_union(
            0, scores, bias, slots >= 0, 2, 1., cache_ver=v, slot_table=slots
        )
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(slots, original)
        assert rt._logical_slots[0].flags.writeable is False
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        if "max_gate_tv" not in extra:
            np.testing.assert_array_equal(rt.effective_bias(0, bias, slots), [0, -2, 0, -2])
        other, _ = rt.route_speculative_batch_union(1, scores, bias, slots, 2, 1.)
        np.testing.assert_array_equal(other, [[0, 1], [0, 1]])
        if rt.cfg.batch_union:
            paired = np.stack([scores] * 3)
            batched, _ = rt.route_speculative_batch_union(0, paired, bias, slots, 2, 1.)
            np.testing.assert_array_equal(batched.reshape(-1, 2), np.tile(expected, (3, 1)))
    assert capsys.readouterr().out.count(FROZEN_LOGICAL_RESIDENTS_BANNER) == 1


def test_bypass_prefill_and_omitted_unchanged(tmp_path, monkeypatch):
    p_omitted = _write_profile(tmp_path, {})
    rt_omitted = load_profile_runtime(p_omitted, "causal_ds")
    assert not hasattr(rt_omitted, "_logical_slots")

    p_frozen = _write_profile(tmp_path, {"logical_residents": [[0, 1], [2, 3]]})
    rt_frozen = load_profile_runtime(p_frozen, "causal_ds")
    monkeypatch.setattr(rt_frozen, "_logical_mask", lambda *_: pytest.fail("mask access in prefill"))
    wide_scores = np.ones((5, 4), dtype=np.float32)
    bias = np.zeros(4, dtype=np.float32)
    mask = np.array([0, 1, -1, -1], dtype=np.int32)
    ids, weights = rt_frozen.route_speculative_batch_union(0, wide_scores, bias, mask, 2, 1.0, slot_table=mask)
    assert ids.shape == (5, 2)
    assert weights.shape == (5, 2)


def test_invalid_configs_rejected(tmp_path):
    # Strict JSON types.
    for value in [False, 0., "0", -1]:
        path = _write_profile(tmp_path, {"logical_residents": [[value, 1], [2, 3]]})
        with pytest.raises(ValueError, match="expert ID"):
            load_profile_runtime(path, "causal_ds")
    # Wrong capacity length
    p_len = _write_profile(tmp_path, {"logical_residents": [[0], [2, 3]]})
    with pytest.raises(ValueError, match="logical_residents"):
        load_profile_runtime(p_len, "causal_ds")

    # Duplicate ID
    p_dup = _write_profile(tmp_path, {"logical_residents": [[0, 0], [2, 3]]})
    with pytest.raises(ValueError, match="duplicate"):
        load_profile_runtime(p_dup, "causal_ds")

    # Out of range ID
    p_oor = _write_profile(tmp_path, {"logical_residents": [[0, 99], [2, 3]]})
    with pytest.raises(ValueError, match="out of range"):
        load_profile_runtime(p_oor, "causal_ds")

    # Disallowed dynamic/adaptive/elastic flag
    p_dyn = _write_profile(tmp_path, {"logical_residents": [[0, 1], [2, 3]], "adaptive_shift_boost": True})
    with pytest.raises(ValueError, match="dynamic, adaptive, or elastic"):
        load_profile_runtime(p_dyn, "causal_ds")


def test_absent_fast_path_import_safe(tmp_path, monkeypatch):
    p = _write_profile(tmp_path, {"logical_residents": [[0, 1], [2, 3]]})
    rt = load_profile_runtime(p, "causal_ds")
    import luckyroute.logical_routing as cfg_mod

    monkeypatch.setattr(cfg_mod, "_get_mx", lambda: (_ for _ in ()).throw(ImportError("no mlx")))
    scores = np.array([[3.0, 2.0, 1.0, 0.5]], dtype=np.float32)
    bias = np.zeros(4, dtype=np.float32)
    mask = np.array([0, 1, -1, -1], dtype=np.int32)
    ids, weights = rt.route_speculative_batch_union(0, scores, bias, mask, 2, 1.0, slot_table=mask)
    assert ids.shape == (1, 2)
    assert weights.shape == (1, 2)
