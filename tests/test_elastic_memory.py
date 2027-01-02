"""Unit and simulation tests for LuckyRoute v2 Pillar B (Elastic Unified-Memory Partitioner)."""

from __future__ import annotations

import numpy as np
import pytest

from luckyroute.elastic_memory import (
    ELASTIC_MEMORY_PROFILES,
    ElasticMemoryPartitioner,
    HysteresisConfig,
    simulate_all_elastic_profiles,
    simulate_elastic_context_scaling,
)


def test_calibrated_profiles_exist_and_match_hardware_specs() -> None:
    expected = {
        "m2u_192g_dsv41",
        "m2u_192g_glm53",
        "m5pro_64g_qwen4_35b",
        "m5pro_64g_nano95",
    }
    assert expected.issubset(set(ELASTIC_MEMORY_PROFILES.keys()))
    assert ELASTIC_MEMORY_PROFILES["m2u_192g_dsv41"].wired_budget_gib == pytest.approx(172.0)
    assert ELASTIC_MEMORY_PROFILES["m2u_192g_glm53"].wired_budget_gib == pytest.approx(172.0)
    assert ELASTIC_MEMORY_PROFILES["m5pro_64g_qwen4_35b"].wired_budget_gib == pytest.approx(48.0)
    assert ELASTIC_MEMORY_PROFILES["m5pro_64g_nano95"].wired_budget_gib == pytest.approx(48.0)


@pytest.mark.parametrize("profile_key", sorted(ELASTIC_MEMORY_PROFILES.keys()))
def test_conservation_floor_protection_and_sensitivity_order(profile_key: str) -> None:
    prof = ELASTIC_MEMORY_PROFILES[profile_key]
    part = ElasticMemoryPartitioner(prof, hysteresis=HysteresisConfig(4096, 8192))

    static_max = part.static_max_context_tokens()
    elastic_max = part.elastic_max_context_tokens()
    assert elastic_max > static_max

    # Sweep from 0 to elastic_max: conservation and per-layer floor C_L >= C_min(L) ALWAYS hold
    for ctx in range(0, elastic_max + 1, 8192):
        snap = part.update(ctx)
        assert snap.conservation_satisfied is True
        assert snap.total_used_gib <= prof.wired_budget_gib + 1e-9
        assert np.all(part.caps >= part.min_caps)
        assert np.all(part.caps <= part.base_caps)

    # At mid-elastic context, deep layers must sacrifice a strictly higher fraction of slots than shallow layers
    part_mid = ElasticMemoryPartitioner(prof)
    mid_ctx = (static_max + elastic_max) // 2
    snap_mid = part_mid.update(mid_ctx)
    assert snap_mid.reclaimed_slots > 0
    q = max(1, prof.n_layers // 4)
    shallow_reclaim_frac = float(np.sum(part_mid.base_caps[:q] - part_mid.caps[:q])) / float(np.sum(part_mid.base_caps[:q]))
    deep_reclaim_frac = float(np.sum(part_mid.base_caps[-q:] - part_mid.caps[-q:])) / float(np.sum(part_mid.base_caps[-q:]))
    assert deep_reclaim_frac > shallow_reclaim_frac


def test_hysteresis_bands_prevent_thrashing_and_allow_clean_restore() -> None:
    prof = ELASTIC_MEMORY_PROFILES["m2u_192g_dsv41"]
    hyst = HysteresisConfig(reclaim_band_tokens=4096, restore_band_tokens=8192)
    part = ElasticMemoryPartitioner(prof, hysteresis=hyst)

    static_max = part.static_max_context_tokens()
    target_ctx = static_max + 40_000
    snap1 = part.update(target_ctx)
    assert snap1.action == "reclaim"
    assert snap1.reclaimed_slots > 0
    rebalances_after_initial = part.rebalance_count

    # Oscillate within +/- 2k tokens (< 4k reclaim band and < 8k restore band): ZERO thrashing!
    for _ in range(15):
        s_lo = part.update(target_ctx - 2048)
        s_hi = part.update(target_ctx + 2048)
        assert s_lo.action == "noop"
        assert s_hi.action == "noop"
        assert s_lo.conservation_satisfied is True
        assert s_hi.conservation_satisfied is True
    assert part.rebalance_count == rebalances_after_initial

    # Drop context well past the 8k restore hysteresis band -> slots cleanly restored!
    snap_restore = part.update(max(0, static_max - 16_384))
    assert snap_restore.action == "restore"
    assert snap_restore.reclaimed_slots < snap1.reclaimed_slots
    assert part.restore_events >= 1


def test_floor_saturation_reported_when_context_exceeds_physical_limit() -> None:
    prof = ELASTIC_MEMORY_PROFILES["m5pro_64g_nano95"]
    part = ElasticMemoryPartitioner(prof)
    elastic_max = part.elastic_max_context_tokens()
    snap = part.update(elastic_max + 200_000)
    assert snap.action == "floor_saturated"
    assert snap.conservation_satisfied is False
    assert np.array_equal(part.caps, part.min_caps)


def test_simulate_all_elastic_profiles_beats_uniform_reclamation() -> None:
    results = simulate_all_elastic_profiles()
    assert len(results) == 4
    for key, res in results.items():
        assert res["all_steps_conserved"] is True, f"{key} violated conservation"
        assert res["context_extension_factor"] > 1.35, f"{key} extension too small"
        assert res["reclaimed_gib"] > 5.0, f"{key} reclaimed too little"
        assert res["kl_reduction_vs_uniform_pct"] > 50.0, f"{key} should beat uniform KL sharply"
        assert res["deep_quarter_reclaimed_pct"] > res["shallow_quarter_reclaimed_pct"]
        assert res["oscillation_rebalances"] == 0


def test_simulate_unknown_profile_raises() -> None:
    with pytest.raises(KeyError):
        simulate_elastic_context_scaling("nonexistent_profile")
