"""Tests for LuckyRoute v1/v2 one-knob champion runtime preset loader."""

from __future__ import annotations

import pytest

from luckyroute.presets import (
    PRESET_REGISTRY,
    apply_preset_env,
    build_preset_env,
    list_presets,
    resolve_preset,
)


def test_all_verified_champion_presets_registered() -> None:
    names = list_presets()
    for required in (
        "v11_dsv41_m2u",
        "v12_dsv41_m2u_lossless",
        "v10_glm53_m2u",
        "v9_nano95_m2u",
        "v9_nano95_m2u_zs12",
        "lossless_safe",
    ):
        assert required in names
        assert required in PRESET_REGISTRY


def test_v11_and_v12_dsv41_champion_env_flags() -> None:
    v11 = resolve_preset("v11_dsv41_m2u")
    env11 = v11.env_dict()
    assert v11.resident_fraction == pytest.approx(0.43)
    assert env11["OMLX_LR_ZERO_SYNC_FROM_LAYER"] == "0"
    assert env11["OMLX_LR_VERIFY_MMA"] == "1"
    assert env11["OMLX_LR_DSPARK_SHORT_WINDOW"] == "1"
    assert env11["OMLX_LR_DSPARK_GPU_SAMPLE"] == "1"
    assert env11["OMLX_LR_DSPARK_EXPECT_L0"] == "1"
    assert env11["OMLX_LR_MTP_DEPTH"] == "7"
    assert env11["OMLX_LR_MLX_CACHE_LIMIT_MB"] == "512"
    assert env11["OMLX_LR_DRAFT_CUT"] == "0.06"
    assert "OMLX_LR_DSPARK_SHORT_QUEUE" not in env11
    metrics = v11.metrics_dict()
    assert metrics["peak_tok_s"] == pytest.approx(74.0)
    assert metrics["cold_mean_tok_s"] == pytest.approx(42.1)

    v12 = resolve_preset("v12_dsv41_m2u_lossless")
    env12 = v12.env_dict()
    assert env12["OMLX_LR_DSPARK_SHORT_QUEUE"] == "1"
    for k, val in env11.items():
        assert env12[k] == val
    # Unbenchmarked v12 must not inherit v11c numbers as verified_metrics
    assert v12.metrics_dict() == {}


def test_v10_glm53_v9_nano95_and_lossless_safe_env_flags() -> None:
    glm = resolve_preset("v10_glm53_m2u")
    eg = glm.env_dict()
    assert glm.resident_fraction == pytest.approx(0.48)
    assert eg["OMLX_LR_ZERO_SYNC_FROM_LAYER"] == "4"
    assert eg["OMLX_LR_GLM5_DECODE_FUSION"] == "1"
    assert eg["OMLX_LR_GLM5_KDA_512"] == "1"
    assert "OMLX_LR_ONLINE_TIGHT" not in eg  # No dead phantom env var
    assert eg["OMLX_HOTROUTE_ONLINE_TARGET_MISS"] == "0.08"
    assert eg["OMLX_HOTROUTE_ONLINE_LAM_INIT"] == "0.35"
    # Single-JSON v10g consistency (cold=35.425, warm=34.8, peak=38.6)
    gm = glm.metrics_dict()
    assert gm["cold_mean_tok_s"] == pytest.approx(35.425)
    assert gm["warm_mean_tok_s"] == pytest.approx(34.8)
    assert gm["peak_tok_s"] == pytest.approx(38.6)

    nano = resolve_preset("v9_nano95_m2u")
    en = nano.env_dict()
    assert nano.resident_fraction == pytest.approx(0.48)
    assert en["OMLX_LR_ZERO_SYNC_FROM_LAYER"] == "6"

    nano12 = resolve_preset("v9_nano95_m2u_zs12")
    en12 = nano12.env_dict()
    assert nano12.resident_fraction == pytest.approx(0.48)
    assert en12["OMLX_LR_ZERO_SYNC_FROM_LAYER"] == "12"
    assert nano12.metrics_dict()["cold_mean_tok_s"] == pytest.approx(76.5)

    safe = resolve_preset("lossless_safe")
    es = safe.env_dict()
    assert safe.is_lossless_routing is True
    assert es["OMLX_HOTROUTE_PROFILE"] == "off"
    assert es["OMLX_LR_ZERO_SYNC_FROM_LAYER"] == "-1"
    assert es["OMLX_LR_NOCACHE"] == "1"


def test_resolve_preset_aliases_case_insensitive_and_invalid() -> None:
    assert resolve_preset("  V11_DSV41_M2U ").name == "v11_dsv41_m2u"
    assert resolve_preset("dsv41_v12").name == "v12_dsv41_m2u_lossless"
    assert resolve_preset("lossless").name == "lossless_safe"

    with pytest.raises(ValueError):
        resolve_preset("   ")
    with pytest.raises(KeyError):
        resolve_preset("unknown_preset_xyz")


def test_apply_preset_env_respects_user_overrides_when_override_false() -> None:
    env = {
        "OMLX_LR_MTP_DEPTH": "5",
        "OMLX_LR_DRAFT_CUT": "0.10",
        "OMLX_LR_VERIFY_MMA": "0",  # Explicit falsy-looking override must be preserved!
        "OMLX_LR_MLX_CACHE_LIMIT_MB": "",  # Blank string treated as unset
        "UNRELATED_VAR": "keep",
    }
    written = apply_preset_env("v11_dsv41_m2u", environ=env, override=False)

    # Explicit user overrides preserved verbatim!
    assert env["OMLX_LR_MTP_DEPTH"] == "5"
    assert env["OMLX_LR_DRAFT_CUT"] == "0.10"
    assert env["OMLX_LR_VERIFY_MMA"] == "0"
    assert "OMLX_LR_MTP_DEPTH" not in written
    assert "OMLX_LR_DRAFT_CUT" not in written
    assert "OMLX_LR_VERIFY_MMA" not in written
    # Blank/missing keys populated from preset
    assert env["OMLX_LR_MLX_CACHE_LIMIT_MB"] == "512"
    assert env["OMLX_LR_DSPARK_SHORT_WINDOW"] == "1"
    assert written["OMLX_LR_DSPARK_SHORT_WINDOW"] == "1"
    assert env["UNRELATED_VAR"] == "keep"

    # With override=True, preset explicitly overwrites existing values
    written_force = apply_preset_env("v11_dsv41_m2u", environ=env, override=True)
    assert env["OMLX_LR_MTP_DEPTH"] == "7"
    assert env["OMLX_LR_DRAFT_CUT"] == "0.06"
    assert written_force["OMLX_LR_MTP_DEPTH"] == "7"


def test_build_preset_env_does_not_mutate_base_env() -> None:
    base = {"OMLX_LR_MTP_DEPTH": "4"}
    built = build_preset_env("v11_dsv41_m2u", base_env=base, override=False)
    assert base == {"OMLX_LR_MTP_DEPTH": "4"}
    assert built["OMLX_LR_MTP_DEPTH"] == "4"
    assert built["OMLX_LR_DSPARK_SHORT_WINDOW"] == "1"
