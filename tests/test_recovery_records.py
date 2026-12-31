from __future__ import annotations

import copy
import hashlib
import json
import pytest

from scripts import check_recovery_records as rec

ROOT = rec.ROOT


def _hashes_for(names: tuple[str, ...]) -> dict[str, str]:
    out = {}
    for name in names:
        p = ROOT / "scripts" / name if name.startswith("check_") else ROOT / "luckyroute" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _sample_pin_record() -> dict:
    # 22 fixtures at ten widths covering 101 layer/capacity pairs.
    row = dict(cases=1010, positions=5252, strided=404, prefix_checks=1364, layer_rank_vectors=6262,
               peak_mlx_bytes=1024, ordered_ids_match_numpy=True,
               weights_bitwise_match_serving_kernel=True, ranks_match_numpy=True,
               changed_vs_zero=10, positive_cap_vs_unbounded=5)
    return {
        "device": "Apple M2 Ultra",
        "seed": 4603,
        "checks": [{"uniform": True, **row}, {"uniform": False, **row}],
        "sha256": _hashes_for(rec.SOURCES["pin"]),
    }


def test_epoch_and_rolling_archived_records() -> None:
    results_dir = ROOT / "benchmarks" / "results"
    for mode in ("epoch", "rolling"):
        data = json.loads((results_dir / f"{mode}_metal.json").read_text(encoding="utf-8"))
        summary = rec.validate_record(mode, copy.deepcopy(data))
        assert summary["status"] == "ok"


def test_pin_validation_with_fresh_record_even_if_missing_on_disk() -> None:
    pin_path = ROOT / "benchmarks" / "results" / "pin_metal.json"
    if not pin_path.exists():
        with pytest.raises(ValueError, match="missing record"):
            rec.run_modes(["pin"])
    sample = _sample_pin_record()
    summary = rec.validate_record("pin", copy.deepcopy(sample))
    assert summary["status"] == "ok"


def test_rejects_int_as_bool_and_mutations() -> None:
    results_dir = ROOT / "benchmarks" / "results"
    epoch = json.loads((results_dir / "epoch_metal.json").read_text(encoding="utf-8"))
    bad_bool = copy.deepcopy(epoch)
    bad_bool["checks"][0]["ordered_ids_match_numpy"] = 1
    with pytest.raises(ValueError, match="exact bool"):
        rec.validate_record("epoch", bad_bool)

    bad_hash = copy.deepcopy(epoch)
    bad_hash["sha256"]["epoch_metal.py"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        rec.validate_record("epoch", bad_hash)

    bad_peak = copy.deepcopy(epoch)
    bad_peak["checks"][0]["peak_mlx_bytes"] = 0
    with pytest.raises(ValueError, match="peak_mlx_bytes"):
        rec.validate_record("epoch", bad_peak)

    bad_pin = copy.deepcopy(_sample_pin_record())
    bad_pin["checks"][1]["changed_vs_zero"] = 0
    with pytest.raises(ValueError, match="coverage"):
        rec.validate_record("pin", bad_pin)

    bad_pin = _sample_pin_record()
    bad_pin["checks"][1]["prefix_checks"] -= 1
    with pytest.raises(ValueError, match="geometry"):
        rec.validate_record("pin", bad_pin)
    bad_pin = _sample_pin_record()
    bad_pin["checks"][0]["uniform"] = 1
    with pytest.raises(ValueError, match="proposal"):
        rec.validate_record("pin", bad_pin)


def test_range_prior_record_validates_history_and_order():
    path = ROOT/"benchmarks"/"results"/"prior_metal.json"
    record = json.loads(path.read_bytes())
    assert rec.validate_record("prior", record)["positions"] == 62208
    for mutation in [dict(proposals_match_numpy=1), dict(commits=0), dict(different_from_reset=0),
                     dict(weights_bitwise_match_serving_kernel=False)]:
        with pytest.raises(ValueError):
            rec.validate_record("prior", dict(record, **mutation))
