"""Synthetic CPU unit tests for scripts/audit_rank_positions.py."""
from __future__ import annotations

from unittest.mock import patch
import pytest

from scripts import audit_rank_positions as audit, bench_ranked_serving as study


def _row(total_ms: int, ttft_hundredths: int, v_miss: int, e_miss: int) -> dict:
    return {
        "total_s": total_ms / 1000.0,
        "ttft_ms": ttft_hundredths / 100.0,
        "verifier_misses": v_miss,
        "moe_misses": e_miss,
    }


def _sample(num_groups: int = 3, size: int = 18):
    blocks_plan, blocks = [], []
    idx = 0
    for g in range(num_groups):
        items = []
        grp = {"plain": {}, "forecast": {}, "roster": {}}
        for pos in range(size):
            idx += 1
            items.append({"index": idx})
            k = str(idx)
            bonus = (100 * (g + 1)) if pos < 2 else (10 * (g + 1))
            grp["plain"][k] = _row(1000 + pos, 100 + pos, 5, 10)
            grp["forecast"][k] = _row(1000 + pos - bonus, 100 + pos - (2 if pos < 2 else 1), 3, 8)
            grp["roster"][k] = _row(1000 + pos - bonus // 2, 100 + pos, 4, 9)
        blocks_plan.append({"items": items})
        blocks.append(grp)
    return {"blocks": blocks_plan}, blocks


def test_signs_accuracy_and_conservation():
    plan, blocks = _sample(num_groups=3)
    out = audit.by_position(blocks, plan)
    assert out["early"]["n"] == 6 and out["later"]["n"] == 48 and out["full"]["n"] == 54
    req = out["full"]["metrics"]["request_ms"]
    assert req["delta"] == out["early"]["metrics"]["request_ms"]["delta"] + out["later"]["metrics"]["request_ms"]["delta"]
    assert req["delta"] == -2160 and req["mean"] == req["delta"] / 54
    ttft = out["early"]["metrics"]["ttft_hundredths_ms"]
    assert isinstance(ttft["arms"]["plain"], int) and ttft["delta"] == -12


def test_map_order_ignored_but_plan_order_matters():
    plan, blocks = _sample(num_groups=2)
    base = audit.by_position(blocks, plan)
    rev_map_blocks = [
        {arm: dict(reversed(list(grp[arm].items()))) for arm in audit.ARMS}
        for grp in blocks
    ]
    assert audit.by_position(rev_map_blocks, plan) == base
    rev_plan = {"blocks": [{"items": list(reversed(b["items"]))} for b in plan["blocks"]]}
    assert audit.by_position(blocks, rev_plan) != base


def test_leave_one_group_out_and_invalid_inputs():
    plan, blocks = _sample(num_groups=3)
    logo = audit.by_position(blocks, plan)["full"]["metrics"]["request_ms"]["leave_one_group_out"]
    assert logo == {"min": -1800, "max": -1080}
    dup_plan = {"blocks": [{"items": [{"index": 1}] * 18}, plan["blocks"][1]]}
    with pytest.raises(ValueError):
        audit.by_position(blocks[:2], dup_plan)
    with pytest.raises(ValueError):
        audit.by_position(blocks[:1], {"blocks": plan["blocks"][:1]})
    short_plan = {"blocks": [{"items": plan["blocks"][0]["items"][:17]}, plan["blocks"][1]]}
    with pytest.raises(ValueError):
        audit.by_position(blocks[:2], short_plan)
    bad_keys = [dict(blocks[0]), dict(blocks[1])]
    bad_keys[0]["roster"] = {"999": _row(1, 1, 0, 0)}
    with pytest.raises(ValueError):
        audit.by_position(bad_keys, {"blocks": plan["blocks"][:2]})


def test_build_report_uses_frozen_sha():
    plan, blocks = _sample(num_groups=2)
    runs = [
        {"block": b_idx, "mode": arm, "prompts": grp[arm]}
        for b_idx, grp in enumerate(blocks)
        for arm in audit.ARMS
    ]
    stripped_blocks = [
        {arm: {k: {} for k in grp[arm]} for arm in audit.ARMS}
        for grp in blocks
    ]
    expected = audit.by_position(blocks, plan)
    with patch.object(audit, "validate", return_value=(stripped_blocks, {})), patch.object(study, "FROZEN", "deadbeef"):
        report = audit.build_report({"runs": runs}, plan)
    assert report["plan_sha256"] == "deadbeef"
    assert report["segments"] == expected


def test_subsecond_precision_and_no_prompt_reuse():
    plan, blocks = _sample(2)
    result = audit.by_position(blocks, plan)
    for segment in result.values():
        for m in ("verifier_misses", "moe_misses"):
            assert segment["metrics"][m]["mean"] == -2
    row = blocks[0]["plain"]["1"]
    row["ttft_ms"] = 9596.731
    with pytest.raises(ValueError, match="hundredths"):
        audit.by_position(blocks, plan)
    row["ttft_ms"] = 9596.73
    assert audit.by_position(blocks, plan)["early"]["metrics"]["ttft_hundredths_ms"]["delta"] == -959581
    with pytest.raises(ValueError, match="duplicate"):
        audit.by_position(blocks[:1]*2, {"blocks": plan["blocks"][:1]*2})
