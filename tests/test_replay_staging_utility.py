import numpy as np
import pytest
from scripts import replay_staging_utility as driver


def _make_fixture():
    base = np.zeros((16, 1, 40), dtype=np.int64)
    base[:, 0, 0] = 20
    base[:, 0, 1] = 1
    values = np.full((16, 1, 39, 3), -np.inf, dtype=np.float32)
    values[:, 0, 0, 0] = 0.9
    success = np.isfinite(values)
    rows = [
        {
            "cutoff_rule": rule,
            "cutoff": 0.75,
            "per_span": [{"covered": 1, "wasted": 0, "demand": 21} for _ in range(12)],
        }
        for rule in ("a_audit", "c_max_net_f050", "d_max_net_f025")
    ]
    return base, values, success, rows


def test_utility_driver_records():
    base, values, success, rows = _make_fixture()
    result = driver.compare(base, values, success, 0.75, rows)
    assert len(result["records"]) == 12
    for r in result["records"]:
        assert r["global_actual"] == 12 * r["benefit"] - 468 * r["cost"]
        assert r["global_or_off"] == max(0, r["global_actual"])
        assert r["totals"]["projections"] == 12
        assert r["test_actual"] == 12 * (r["benefit"] - r["cost"])
        assert r["test_bound"] == r["test_actual"]


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_global_per_span_mismatch(idx):
    base, values, success, rows = _make_fixture()
    rows[idx]["per_span"][0]["demand"] += 1
    rows[idx]["per_span"][1]["demand"] -= 1
    with pytest.raises(ValueError, match="Global per_span mismatch"):
        driver.compare(base, values, success, 0.75, rows)
