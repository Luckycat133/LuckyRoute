"""Adversarial routing checks. Metal tests use only tiny local arrays."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from luckyroute.omlx_plugin import (
    ENV_CAUSAL_UNION,
    ENV_PREFILL_BYPASS_NB,
    HotRouteConfig,
    HotRouteRuntime,
    build_zero_shot_online_runtime,
    load_profile_runtime,
)
from luckyroute.solve_profiles import DEFAULT_KL_GAMMA


def test_default_kl_gamma() -> None:
    assert DEFAULT_KL_GAMMA == 2.361


def _runtime(**overrides):
    params = dict(
        mode="calibrated",
        deltas=[1.0],
        use_head2=False,
        batch_union=True,
        causal_batch_union=True,
        spec_anchor_scale=1.0,
        spec_pos_slope=0.0,
        zero_shot_online=False,
        entropy_gate=False,
        elastic_k=False,
    )
    params.update(overrides)
    return HotRouteRuntime(HotRouteConfig(**params), n_layers=1)


def _route(rt, backend, kind, rows, slots, k=2, bias=None):
    convert = np.asarray
    if backend != "numpy":
        mx = pytest.importorskip("mlx.core")
        if backend == "metal" and mx.default_device() != mx.gpu:
            pytest.skip("Metal is unavailable")
        convert = mx.array
    # Boolean masks force the pure-MLX fallback. An int32 map enables Metal.
    st = convert(slots >= 0 if backend == "mlx" else slots)
    if kind == "softmax":
        idx, w = rt.route_softmax(0, convert(rows), st, topk=k)
    else:
        if bias is None:
            bias = np.zeros(slots.size, dtype=np.float32)
        idx, w = rt.route_speculative_batch_union(
            0, convert(rows), convert(bias), None, topk=k, route_scale=2.5, slot_table=st
        )
    return np.asarray(idx), np.asarray(w)


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
@pytest.mark.parametrize("kind", ["score", "softmax"])
@pytest.mark.parametrize("entropy", [False, True])
def test_suffix_can_help_full_union_but_never_a_prefix(backend, kind, entropy):
    # Expert 2 only clears its penalty at b=1. It must help b=2, never b=0.
    rows = np.array([[1.5, 1, 1.08, 0.1], [1.5, 1, 4, 0.1], [1.5, 1, 1.08, 0.1]], np.float32)
    slots = np.array([0, 1, -1, -1], np.int32)
    causal = _runtime(entropy_gate=entropy)
    idx, weights = _route(causal, backend, kind, rows, slots)
    assert idx.tolist() == [[0, 1], [2, 0], [0, 2]]
    for end in (1, 2):
        i, w = _route(causal, backend, kind, rows[:end], slots)
        np.testing.assert_array_equal(i, idx[:end])
        np.testing.assert_array_equal(w, weights[:end])
    full = _runtime(causal_batch_union=False, entropy_gate=entropy)
    full_idx, _ = _route(full, backend, kind, rows, slots)
    assert full_idx.tolist() == [[0, 2], [2, 0], [0, 2]]
    stage1 = _runtime(batch_union=False, entropy_gate=entropy)
    stage1_idx, _ = _route(stage1, backend, kind, rows, slots)
    assert stage1_idx.tolist() == [[0, 1], [2, 0], [0, 1]]


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
@pytest.mark.parametrize("kind", ["score", "softmax"])
def test_rank_schedule_cannot_admit_an_uncommitted_expert(backend, kind):
    # A finite Stage-2 penalty would pick 0 then 1, creating a second cold fetch.
    rows = np.array([[10, 9, 7], [10, 9, 7]], np.float32)
    slots = np.array([-1, -1, 0], np.int32)
    params = dict(rank_scales=[1.0, 0.0], deltas=[10.0])
    stage1, _ = _route(_runtime(**params, batch_union=False), backend, kind, rows, slots)
    assert stage1.tolist() == [[2, 0], [2, 0]]
    for causal in (False, True):
        ids, _ = _route(_runtime(**params, causal_batch_union=causal), backend, kind, rows, slots)
        assert ids.tolist() == [[0, 2], [0, 2]]


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
@pytest.mark.parametrize("kind", ["score", "softmax"])
def test_prefix_anchor_scale_and_duplicate_cold_commits(backend, kind):
    # A singleton prefix needs the same anchor schedule as a longer draft.
    rows = np.array([[1, 0.8, 1.7], [1, 0.8, 3], [1, 0.8, 3]], np.float32)
    slots = np.array([0, 1, -1], np.int32)
    rt = _runtime(spec_anchor_scale=0.5, spec_pos_slope=0.2)
    for nb in (1, 3):
        ids, _ = _route(rt, backend, kind, rows[:nb], slots, k=1)
        assert ids.tolist() == [[2]] * nb


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
@pytest.mark.parametrize("kind", ["score", "softmax"])
@pytest.mark.parametrize("threshold", [2, 16])
def test_prefill_exact_ids_and_weights_without_cache_access(backend, kind, threshold):
    slots = np.array([0, 1, -1, -1], np.int32)
    rows = np.tile(np.array([1.0, 0.9, 1.2, 1.1], np.float32), (threshold + 1, 1))
    bypass = _runtime(prefill_bypass_threshold=threshold)
    exact = _runtime(mode="off")
    active, _ = _route(bypass, backend, kind, rows[:-1], slots)
    assert (active < 2).all(), "the threshold itself must still use biased selection"
    with pytest.MonkeyPatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("prefill should bypass telemetry and penalty work")

        patch.setattr(bypass, "_observe_cache_counters_cpu", unexpected)
        patch.setattr(bypass, "cold_penalty_vec", unexpected)
        idx, w = _route(bypass, backend, kind, rows, slots)
    exact_i, exact_w = _route(exact, backend, kind, rows, slots)
    np.testing.assert_array_equal(idx, exact_i)
    np.testing.assert_array_equal(w, exact_w)
    assert (idx >= 2).all()
    disabled = _runtime(prefill_bypass_threshold=0)
    active, _ = _route(disabled, backend, kind, rows, slots)
    assert (active < 2).all()


@pytest.mark.parametrize("kind", ["score", "softmax"])
@pytest.mark.parametrize("entropy", [False, True])
def test_prefix_optimality_and_backend_parity(kind, entropy):
    # Compare each row against the exact optimum on its *observed* feasible set.
    # Non-SIMD widths exercise the final partial group of experts.
    rng = np.random.default_rng(27)
    ne, k = 37, 4
    slots = np.where(np.arange(ne) < 10, np.arange(ne), -1).astype(np.int32)
    rows = rng.uniform(0.3, 3, size=(16, ne)).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, size=ne).astype(np.float32) if kind == "score" else None
    base = rows + bias if bias is not None else rows
    cfg = dict(rank_scales=[0.4, 1, 0.5, 0.7], spec_pos_slope=0.03, entropy_gate=entropy)
    first, _ = _route(_runtime(**cfg, batch_union=False), "numpy", kind, rows, slots, k, bias)
    causal = _runtime(**cfg)
    idx, w = _route(causal, "numpy", kind, rows, slots, k, bias)
    allowed = set(np.flatnonzero(slots >= 0))
    for b, chosen in enumerate(first):
        allowed.update(chosen)
        expected = sorted(allowed, key=lambda e: (-base[b, e], e))[:k]
        assert idx[b].tolist() == expected
        assert base[b, idx[b]].sum() >= base[b, chosen].sum() - 2e-6
    for backend in ("mlx", "metal"):
        other_i, other_w = _route(causal, backend, kind, rows, slots, k, bias)
        np.testing.assert_array_equal(other_i, idx)
        np.testing.assert_allclose(other_w, w, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
def test_elastic_prefix_honors_real_normalized_tail_weight(backend):
    # Rank zero is always protected. Expert zero being resident must not mask
    # another SIMD lane's cold commitment. The final tail has >14% mass.
    slots = np.array([0, 1, -1, -1], np.int32)
    rows = np.array([[2, 1, 1.1, 0.1], [4, 1, 3, 0.1], [2, 1, 1.1, 0.1]], np.float32)
    rt = HotRouteRuntime(HotRouteConfig(
        mode="calibrated", deltas=[1, 1], spec_anchor_scale=1, spec_pos_slope=0,
        batch_union=True, causal_batch_union=True, elastic_k=True, elastic_k_min_deep=1,
        elastic_shallow_protected_layers=0, elastic_lam_ram=1.0, elastic_lam_ssd=1.0,
    ), n_layers=2)
    cv = np.asarray
    if backend != "numpy":
        mx = pytest.importorskip("mlx.core")
        if backend == "metal" and mx.default_device() != mx.gpu:
            pytest.skip("Metal is unavailable")
        cv = mx.array
    st = cv(slots >= 0 if backend == "mlx" else slots)
    idx, w = rt.route_speculative_batch_union(
        1, cv(rows), cv(np.zeros(4, np.float32)), None, 2, 1.0, slot_table=st,
    )
    assert np.asarray(idx).tolist() == [[0, 1], [0, 2], [0, 2]]
    np.testing.assert_allclose(np.asarray(w)[:, 1], [1 / 3, 3 / 7, 1.1 / 3.1], rtol=1e-6)


def test_loader_profile_overrides_environment_and_reports_effective_flags(tmp_path, monkeypatch):
    profile = tmp_path / "profile.json"
    defaults = dict(batch_union=True, deltas=[1.0], use_head2=False)
    specific = dict(defaults, causal_batch_union=False, prefill_bypass_threshold=0)
    profile.write_text(json.dumps({"profiles": {"defaults": defaults, "specific": specific}}))
    monkeypatch.setenv(ENV_CAUSAL_UNION, "1")
    monkeypatch.setenv(ENV_PREFILL_BYPASS_NB, "7")
    for rt in (load_profile_runtime(profile, "defaults"), build_zero_shot_online_runtime(1, 8, 2)):
        assert rt.vnext_status()["causal_batch_union"] is True
        assert rt.cfg.prefill_bypass_threshold == 7
    monkeypatch.setenv(ENV_PREFILL_BYPASS_NB, "invalid")
    explicit = load_profile_runtime(profile, "specific")
    assert explicit.cfg.causal_batch_union is False
    assert explicit.cfg.prefill_bypass_threshold == 0
    with pytest.raises(ValueError, match=ENV_PREFILL_BYPASS_NB):
        load_profile_runtime(profile, "defaults")


def test_invalid_shapes_rejected_before_kernel_dispatch():
    rows = np.ones((2, 4), np.float32)
    rt = _runtime()
    with pytest.raises(ValueError, match="topk"):
        rt.route_softmax(0, rows, np.arange(4), topk=5)
    with pytest.raises(ValueError, match="slot entries"):
        rt.route_softmax(0, rows, SimpleNamespace(map=np.arange(3)), topk=2)


def test_non_decreasing_rank_schedule_matches_finite_penalty_reselection():
    """Check the historical schedule, including score ties, against explicit eligibility."""
    from itertools import combinations_with_replacement, product

    from luckyroute._dynamic_gates import _batch_topk_numpy

    # Small integer and half-integer values make every comparison exact in float32.
    rows = np.asarray(list(product(range(3), repeat=4)), dtype=np.float32)
    for penalties in product((0, 1), repeat=4):
        penalty = np.asarray(penalties, dtype=np.float32)
        resident = penalty == 0
        for schedule in combinations_with_replacement((0, 0.5, 1), 3):
            rank = np.asarray(schedule, dtype=np.float32)
            stage1 = _batch_topk_numpy(rows, penalty, resident, rank, 3, False, False)
            picked = np.zeros_like(rows, dtype=bool)
            np.put_along_axis(picked, stage1, True, axis=1)
            for causal in (False, True):
                union = np.logical_or.accumulate(picked, axis=0) if causal else picked.any(axis=0)
                old_penalty = np.where(union, 0, penalty)
                old = _batch_topk_numpy(rows, old_penalty, resident, rank, 3, False, False)
                new = _batch_topk_numpy(rows, penalty, resident, rank, 3, True, causal)
                np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("backend", ["numpy", "mlx", "metal"])
@pytest.mark.parametrize("kind", ["score", "softmax"])
@pytest.mark.parametrize("threshold", [3, 16])
def test_causal_sequences_have_independent_prefixes_and_keep_callers_shape(
    backend, kind, threshold, monkeypatch
):
    # Only the first stream has a strong commitment to expert 2. Flattening
    # would either lend it to the second stream or trigger the prefill bypass.
    rows = np.tile(np.array([1.5, 1, 1.08, 0.1], np.float32), (2, 3, 1))
    rows[0, 0, 2] = 4
    slots = np.array([0, 1, -1, -1], np.int32)
    rt = _runtime(prefill_bypass_threshold=threshold, spec_pos_slope=0.1, entropy_gate=True)
    seen = []
    original = rt._routing_penalty

    def observe(lid, cache, nb, ne, topk, version):
        seen.append((nb, ne))
        return original(lid, cache, nb, ne, topk, version)

    monkeypatch.setattr(rt, "_routing_penalty", observe)
    idx, weights = _route(rt, backend, kind, rows, slots)
    assert seen == [(3, 4), (3, 4)]
    assert idx.shape == weights.shape == ((2, 3, 2) if kind == "softmax" else (6, 2))
    streams = [_route(rt, backend, kind, seq, slots) for seq in rows]
    np.testing.assert_array_equal(idx.reshape(2, 3, 2), np.stack([pair[0] for pair in streams]))
    np.testing.assert_array_equal(weights.reshape(2, 3, 2), np.stack([pair[1] for pair in streams]))
    assert idx.reshape(2, 3, 2)[1].tolist() == [[0, 1]] * 3
    # Legacy full union deliberately shares across the flattened batch.
    full = _runtime(causal_batch_union=False, entropy_gate=True)
    full_ids, _ = _route(full, backend, kind, rows, slots)
    assert full_ids.reshape(2, 3, 2)[1].tolist() == [[0, 2]] * 3
