"""CPU-only unit tests for scripts/audit_ranked_identity.py."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_ranked_identity as audit
from scripts import bench_ranked_serving as study


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _text_sha16(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()[:16]


def _pack_steps(pairs: list[tuple[int, int]]) -> str:
    return bytes((w << 4) | kept for w, kept in pairs).hex()


def _make_row(
    *,
    block: int,
    route_tag: str,
    steps: list[tuple[int, int]],
    proposals_hex: str,
    lookups: int,
    misses: int,
    victims: int,
    moe_misses: int,
    moe_hits: int,
    wall_ms: int,
    visible_tag: str,
    prediction: str | None = "42",
    correct: bool = True,
    truncated: bool = False,
    completion_tokens: int = 16,
) -> dict:
    partition = _pack_steps(steps)
    return {
        "block": block,
        "route_sha256": _digest(route_tag),
        "partition": partition,
        "mtp_cycles": len(steps),
        "verifier_lookups": lookups,
        "verifier_misses": misses,
        "victims": victims,
        "moe_misses": moe_misses,
        "moe_hits": moe_hits,
        "total_s": wall_ms / 1000.0,
        "completion_tokens": completion_tokens,
        "text_sha16": _text_sha16(visible_tag),
        "proposal_log": proposals_hex,
        "score": {
            "visible_sha256": _digest(visible_tag),
            "prediction": prediction,
            "correct": correct,
            "truncated": truncated,
        },
    }


def _synthetic_plan() -> dict:
    return {
        "pilot": {"unused": True},
        "blocks": [
            {
                "items": [
                    {"index": 100},
                    {"index": 20},
                    {"index": 3},
                ]
            }
        ],
    }


def _synthetic_data() -> dict:
    keys = ["100", "20", "3"]
    steps_base = [(2, 2), (2, 1), (3, 2), (2, 2)]
    steps_alt = [(2, 2), (3, 1), (3, 2), (2, 2)]
    prop_base = bytes([0x30, 0x30, 0x40, 0x30]).hex()
    prop_alt = bytes([0x30, 0x40, 0x40, 0x30]).hex()
    prop_same_digest_diff = bytes([0x80, 0x30, 0x40, 0x30]).hex()

    runs = []
    for arm in study.ARMS:
        prompts = {}
        for k in keys:
            if k == "100":
                row = _make_row(
                    block=0,
                    route_tag="same-100",
                    steps=steps_base,
                    proposals_hex=prop_same_digest_diff if arm == "forecast" else prop_base,
                    lookups=240,
                    misses=14 if arm == "forecast" else 10,
                    victims=2,
                    moe_misses=20,
                    moe_hits=220,
                    wall_ms=1050 if arm == "forecast" else 1000,
                    visible_tag="ans-100",
                )
            elif k == "20":
                is_fc = arm == "forecast"
                row = _make_row(
                    block=0,
                    route_tag="part-20-fc" if is_fc else "part-20-base",
                    steps=steps_alt if is_fc else steps_base,
                    proposals_hex=prop_alt if is_fc else prop_base,
                    lookups=240,
                    misses=15 if is_fc else 12,
                    victims=3,
                    moe_misses=25,
                    moe_hits=215,
                    wall_ms=1080 if is_fc else 1100,
                    visible_tag="ans-20",
                )
            else:
                is_fc = arm == "forecast"
                row = _make_row(
                    block=0,
                    route_tag="diff-route-same-part-3" if is_fc else "same-part-3",
                    steps=steps_base,
                    proposals_hex=prop_base,
                    lookups=240,
                    misses=11 if is_fc else 8,
                    victims=1,
                    moe_misses=18,
                    moe_hits=222,
                    wall_ms=930 if is_fc else 900,
                    visible_tag="ans-3-alt" if is_fc else "ans-3",
                    prediction="99" if is_fc else "42",
                    correct=not is_fc,
                )
            prompts[k] = row
        runs.append({"mode": arm, "block": 0, "prompts": prompts})
    return {"manifest": {}, "runs": runs}


def test_first_change_lengths() -> None:
    assert audit.first_change("aabbcc", "aabbcc") is None
    assert audit.first_change("aabbcc", "aaeecc") == 2
    assert audit.first_change("aabb", "aabbcc") == 3
    assert audit.first_change("aabbcc", "aabb") == 3
    assert audit.first_change("", "aa") == 1


def test_audit_categories_positions_deltas_and_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan = _synthetic_plan()
    data = _synthetic_data()
    monkeypatch.setattr(audit, "validate", lambda *a, **kw: ({}, {}))

    report = audit.audit_data(data, plan)
    assert report["audit_type"] == "post_hoc_diagnostic"
    assert report["prespecified"] is False
    assert report["causal_subsetting"] is False
    assert report["p_values_computed"] is False
    assert report["new_hypotheses"] is False
    assert report["route_digest_invariant_verified"] is True

    pair = report["pairs"]["forecast_vs_plain"]
    assert pair["total_items"] == 3

    cats = pair["categories"]
    assert cats["same_route_digest"]["count"] == 1
    assert cats["differing_partition"]["count"] == 1
    assert cats["different_digest_same_partition"]["count"] == 1

    # Same digest allows different miss counts and proposal logs.
    assert cats["same_route_digest"]["same_raw_proposals"] == 0
    assert cats["same_route_digest"]["verifier_misses_delta_sum"] == 4
    assert cats["same_route_digest"]["wall_ms_delta_sum"] == 50

    assert cats["differing_partition"]["verifier_misses_delta_sum"] == 3
    assert cats["differing_partition"]["wall_ms_delta_sum"] == -20
    assert cats["different_digest_same_partition"]["equal_text_matches"] == 0
    assert cats["different_digest_same_partition"]["verifier_misses_delta_sum"] == 3

    by_pos = pair["by_planned_position"]
    assert by_pos["first"]["same_route_digest"] == 1
    assert by_pos["second"]["differing_partition"] == 1
    assert by_pos["later"]["different_digest_same_partition"] == 1

    diff_items = pair["differing_items"]
    assert len(diff_items) == 2
    assert diff_items[0]["item_key"] == "20"
    assert diff_items[0]["group"] == 1
    assert diff_items[0]["position"] == 2
    assert diff_items[0]["position_bucket"] == "second"
    assert diff_items[0]["category"] == "differing_partition"
    assert diff_items[0]["proposal_stream_equal"] is False
    assert diff_items[0]["proposal_first_change"] == 2
    assert diff_items[0]["partition_first_change"] == 2
    assert diff_items[0]["mtp_cycles_delta"] == 0
    assert diff_items[0]["differing_verification_calls"] == {
        "verifier_lookups_delta": 0,
        "verifier_misses_delta": 3,
        "victims_delta": 0,
    }

    assert diff_items[1]["item_key"] == "3"
    assert diff_items[1]["position"] == 3
    assert diff_items[1]["position_bucket"] == "later"
    assert diff_items[1]["category"] == "different_digest_same_partition"
    assert diff_items[1]["proposal_first_change"] is None
    assert diff_items[1]["partition_first_change"] is None

    out_path = tmp_path / "audit.json"
    in_path = tmp_path / "in.json"
    in_path.write_text(json.dumps(data))
    monkeypatch.setattr(study, "read_plan", lambda pilot=False: plan)
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit_ranked_identity.py", "--input", str(in_path), "--out", str(out_path)],
    )
    audit.main()
    assert json.loads(out_path.read_text()) == report


def test_reject_equal_digest_with_unequal_partition_or_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _synthetic_plan()
    data = _synthetic_data()
    monkeypatch.setattr(audit, "validate", lambda *a, **kw: ({}, {}))

    broken_part = copy.deepcopy(data)
    broken_part["runs"][2]["prompts"]["100"]["partition"] = _pack_steps([(4, 2), (2, 1), (3, 2), (2, 2)])
    with pytest.raises(ValueError, match="route_sha256 invariant violated"):
        audit.audit_data(broken_part, plan)

    broken_lookups = copy.deepcopy(data)
    broken_lookups["runs"][2]["prompts"]["100"]["verifier_lookups"] = 480
    with pytest.raises(ValueError, match="route_sha256 invariant violated"):
        audit.audit_data(broken_lookups, plan)
