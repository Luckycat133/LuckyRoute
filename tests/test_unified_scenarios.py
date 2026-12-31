import pytest
from scripts import eval_unified_vnext as e

SCENARIOS = ("archived", "linear", "no_suffix", "equal_cache", "width_only")


@pytest.fixture
def anchors():
    return e.load_real_model_anchors(e.REPO_ROOT)["DeepSeek-V4.1"]


def evaluate(anchor, scenario, reg="cold_start"):
    return e.evaluate_cell("DeepSeek-V4.1", reg, anchor, n_steps=5, seed=42, scenario=scenario)["strategies"]


def test_controls(anchors):
    cold = {s: evaluate(anchors, s) for s in SCENARIOS}
    assert cold["no_suffix"] == cold["linear"]
    warm = {s: evaluate(anchors, s, "warm_coding") for s in SCENARIOS}
    assert warm["width_only"] == warm["equal_cache"]
    for case in (cold, warm):
        per_s = list(case.values())
        for key in ("exact_baseline", "static_calibrated_luckyroute"):
            assert all(d[key] == per_s[0][key] for d in per_s[1:])
    w = cold["width_only"]
    assert w["zero_shot_online_clique"]["throughput_tps"] == w["static_calibrated_luckyroute"]["throughput_tps"]
    default_out = e.evaluate_cell("DeepSeek-V4.1", "cold_start", anchors, n_steps=5, seed=42)["strategies"]
    assert default_out == evaluate(anchors, "archived")
    with pytest.raises(ValueError):
        evaluate(anchors, "invalid_scenario")
