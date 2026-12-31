"""Pure CPU unit tests for entry-serving benchmark design, guards, and summaries."""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] if False else __import__("pathlib").Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import bench_entry, summarize_entry, summarize_numeric
from scripts.summarize_counterbalanced import _rows as cb_rows


def test_design_reproducibility_and_pilot_disjointness():
    blocks_a, pilot_order_a, pilot_ids_a = bench_entry.design()
    blocks_b, pilot_order_b, pilot_ids_b = bench_entry.design()

    assert blocks_a == blocks_b
    assert pilot_order_a == pilot_order_b == list(bench_entry.ARMS)
    assert pilot_ids_a == pilot_ids_b
    assert len(blocks_a) == bench_entry.BLOCKS
    assert len(pilot_ids_a) == 2

    _, _, pilot_meta = bench_entry.numeric.serving_pilot()
    excluded = set(pilot_meta["indices"])
    seen = set(pilot_ids_a)
    assert seen.isdisjoint(excluded)

    for _, ids in blocks_a:
        assert len(ids) == bench_entry.SIZE
        block_set = set(ids)
        assert len(block_set) == len(ids)
        assert block_set.isdisjoint(excluded)
        assert block_set.isdisjoint(seen)
        seen.update(block_set)


def test_make_plan_rejects_overlapping_prompt_hash(monkeypatch):
    suffix = bench_entry.numeric.SUFFIX
    overlap_hash = bench_entry.numeric.digest(("constant" + suffix).encode())
    pilot_meta = {
        "indices": [0],
        "prompt_sha256": {overlap_hash},
    }
    monkeypatch.setattr(
        bench_entry.numeric,
        "serving_pilot",
        lambda: ([], [], pilot_meta),
    )
    rows = [{"question": "constant", "answer": "#### 1"}] * 7473
    with pytest.raises(ValueError, match="overlapping prompt hash"):
        bench_entry.make_plan(rows)


def test_read_plan_strict_digest(tmp_path):
    plan_file = tmp_path / "entry_plan.json"
    plan_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected entry serving plan"):
        bench_entry.read_plan(plan_file)


def test_check_half_and_rows_enforce_train_label_strictly():
    ids = [1, 2]
    order = list(bench_entry.ARMS)
    base_manifest = {
        "phase": 0,
        "order": order,
        "model": "DeepSeek-V4.1",
        "dataset": "GSM8K main test",
        "temperature": 0,
        "seed": 42,
        "max_tokens": summarize_numeric.CAP,
        "hot_init": summarize_numeric.HOT_INIT,
        "guard_tier": summarize_numeric.GUARD,
        "resident_slots": 7040,
        "prefetch": "off",
        "profiles_sha256": "0" * 64,
        "versions": {},
        "sha256": {},
        "hardware": {},
        "hot_start_sha256": summarize_numeric.digest(summarize_numeric.experiment.bench.hot_start_payload()),
        "items": [
            {"index": i, "prompt_sha256": "a" * 64, "answer_sha256": "b" * 64}
            for i in ids
        ],
    }
    runs = [{"mode": m} for m in order]
    doc = {"complete": True, "manifest": base_manifest, "runs": runs}

    with pytest.raises(ValueError, match="unexpected dataset"):
        summarize_numeric._check_half(doc, 0, ids, expected_order=order, expected_dataset="GSM8K dev")

    with pytest.raises(ValueError, match="unexpected controls"):
        summarize_numeric._check_half(doc, 0, ids, expected_order=order, expected_dataset="GSM8K main train")

    with pytest.raises(ValueError, match="not verified"):
        summarize_numeric._check_half(doc, 0, ids, expected_order=order, expected_dataset="GSM8K main test")

    plan = {
        "blocks": [
            {"order": order, "items": base_manifest["items"]}
        ]
    }

    # Default expected_dataset ("GSM8K main test") rejects manifest with "GSM8K main train".
    train_data = {"manifest": dict(base_manifest, dataset="GSM8K main train"), "runs": runs}
    with pytest.raises(ValueError, match="unexpected controls"):
        cb_rows(train_data, plan)

    # Explicit expected_dataset="GSM8K main train" rejects manifest with "GSM8K main test".
    test_data = {"manifest": dict(base_manifest, dataset="GSM8K main test"), "runs": runs}
    with pytest.raises(ValueError, match="unexpected controls"):
        cb_rows(test_data, plan, expected_dataset="GSM8K main train")

    # Matching explicit train dataset passes the guard and fails later on tiny stub runs.
    with pytest.raises(ValueError, match="not verified"):
        cb_rows(train_data, plan, expected_dataset="GSM8K main train")


def test_summarize_entry_masks_real_geometry_and_invalid_inputs():
    layers, experts = bench_entry.LAYERS, bench_entry.EXPERTS
    static_mask = np.zeros((layers, experts), dtype=np.uint8)
    static_mask[:, :4] = 1

    masks = []
    for lid in range(layers):
        arr = np.full((experts,), -1, dtype=np.int32)
        arr[:8] = 0
        if lid == 0:
            arr[0] = -1  # 7 occupied in layer 0, 3 overlap with static_mask[0]
        masks.append(arr)

    summary = bench_entry._summarize_entry_masks(tuple(masks), static_mask)
    assert len(summary["occupied"]) == layers
    assert len(summary["overlap"]) == layers
    assert summary["occupied"][0] == 7
    assert summary["overlap"][0] == 3
    assert summary["occupied"][1] == 8
    assert summary["overlap"][1] == 4
    assert len(summary["sha256"]) == 64

    bad_dtype = [np.zeros((experts,), dtype=np.int64) for _ in range(layers)]
    with pytest.raises(ValueError, match="shape/dtype"):
        bench_entry._summarize_entry_masks(bad_dtype, static_mask)

    bad_val = [np.zeros((experts,), dtype=np.int32) for _ in range(layers)]
    bad_val[0][0] = 1
    with pytest.raises(ValueError, match="invalid entry mask values"):
        bench_entry._summarize_entry_masks(bad_val, static_mask)


def test_validate_entry_row_occupancy_and_overlap_bounds():
    caps = [4] * summarize_entry.LAYERS
    valid_row = {
        "entry": {
            "sha256": hashlib.sha256(b"ok").hexdigest(),
            "occupied": [4] * summarize_entry.LAYERS,
            "overlap": [2] * summarize_entry.LAYERS,
        }
    }
    summarize_entry._validate_entry_row(valid_row, caps=caps)

    # Lower bound violation: occ=384, cap=4, experts=384 => lo=4, ov=0 fails
    lo_row = {
        "entry": {
            "sha256": "1" * 64,
            "occupied": [summarize_entry.EXPERTS] * summarize_entry.LAYERS,
            "overlap": [0] * summarize_entry.LAYERS,
        }
    }
    with pytest.raises(ValueError, match="outside set-intersection bounds"):
        summarize_entry._validate_entry_row(lo_row, caps=caps)

    # Upper bound violation: ov > min(cap, occ)
    hi_row = {
        "entry": {
            "sha256": "2" * 64,
            "occupied": [4] * summarize_entry.LAYERS,
            "overlap": [5] * summarize_entry.LAYERS,
        }
    }
    with pytest.raises(ValueError, match="outside set-intersection bounds"):
        summarize_entry._validate_entry_row(hi_row, caps=caps)

    # Invalid type in occupied
    bad_type_row = {
        "entry": {
            "sha256": "3" * 64,
            "occupied": ["4"] * summarize_entry.LAYERS,
            "overlap": [2] * summarize_entry.LAYERS,
        }
    }
    with pytest.raises(ValueError, match="invalid entry occupied counts"):
        summarize_entry._validate_entry_row(bad_type_row, caps=caps)


def test_aggregate_traffic_and_pairwise_entry_counts():
    data = {
        "runs": [
            {
                "mode": "live",
                "prompts": {
                    "10": {"moe_misses": 2, "ssd_mb_read": 37.6, "ttft_ms": 250.0},
                    "11": {"moe_misses": 0, "ssd_mb_read": 0.0, "ttft_ms": 750.0},
                },
            },
            {
                "mode": "entry",
                "prompts": {
                    "10": {"moe_misses": 1, "ssd_mb_read": 18.8, "ttft_ms": 500.0},
                    "11": {"moe_misses": 0, "ssd_mb_read": 0.0, "ttft_ms": 500.0},
                },
            },
        ]
    }
    agg = summarize_entry._aggregate_traffic(data)
    assert agg["live"] == {
        "requests": 2,
        "moe_misses": 2,
        "logical_decimal_mb": pytest.approx(37.6),
        "ttft_s_sum": pytest.approx(1.0),
    }
    assert agg["entry"] == {
        "requests": 2,
        "moe_misses": 1,
        "logical_decimal_mb": pytest.approx(18.8),
        "ttft_s_sum": pytest.approx(1.0),
    }

    plan = {"blocks": [{"items": [{"index": 10}, {"index": 11}]}]}
    entry_rows = {
        "live": {
            "10": {"sha256": "a" * 64, "occupied": [1] * 40, "overlap": [1] * 40},
            "11": {"sha256": "b" * 64, "occupied": [1] * 40, "overlap": [1] * 40},
        },
        "static": {},
        "entry": {
            "10": {"sha256": "a" * 64, "occupied": [1] * 40, "overlap": [1] * 40},
            "11": {"sha256": "c" * 64, "occupied": [1] * 40, "overlap": [1] * 40},
        },
    }
    stats = summarize_entry._entry_stats(entry_rows, [], plan, caps=None)
    assert set(stats) == {"occupancy_vs_static", "pairwise_identical_entry"}
    pair = stats["pairwise_identical_entry"]["entry_vs_live"]
    assert pair == {"first_request_identical": 1, "all_request_identical": 1}
    # Also verify raw json round-trip compatibility for fixtures.
    assert json.loads(json.dumps(agg))["live"]["moe_misses"] == 2
