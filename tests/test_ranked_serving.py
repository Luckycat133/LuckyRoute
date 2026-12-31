"""CPU tests for ranked replacement serving benchmark and summary."""
from __future__ import annotations

import json
from collections import Counter
from itertools import permutations

import pytest

from scripts import bench_ranked_serving as brs, summarize_ranked_serving as srs
from test_summarize_numeric import _startup


def _row(total_s: float, ttft_ms: float = 125.0) -> dict:
    return {
        "measured": True, "completion_tokens": 4, "prompt_tokens": 80, "total_s": total_s,
        "server_tok_s": 40.0, "ttft_ms": ttft_ms, "ssd_mb_read": 752., "moe_misses": 40,
        "moe_hits": 360, "moe_hit_pct": 90., "server_tokens": 4, "mtp_tokens": 5,
        "mtp_cycles": 1, "mtp_tok_per_cycle": 5., "mtp_accept_pct": 75., "server_sec": 0.4,
        "partition": "44", "proposal_log": "04", "verifier_lookups": 320,
        "verifier_misses": 40, "victims": 40,
        "text_sha16": "a" * 16, "route_sha256": "f" * 64,
        "score": {"prediction": None, "correct": False, "truncated": False, "visible_sha256": "c" * 64},
    }


def _make_study(plan):
    from scripts.bench_vnext_e2e import aggregate_mode_metrics, parse_macos_swap_usage

    swap = parse_macos_swap_usage("total = 2048.00M used = 256.00M free = 1792.00M")
    rise = parse_macos_swap_usage("total = 2048.00M used = 1280.00M free = 768.00M")
    manifest, _ = brs.controls(plan, False)
    ref = json.loads(brs.physical.partition.OUTPUT.read_bytes())["manifest"]
    manifest.update(hardware=ref["hardware"], versions=ref["versions"])
    for field in ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
                  "tokenizer.json", "config.json", "model.safetensors.index.json"):
        manifest["sha256"][field] = ref["sha256"][field]
    runs = []
    for i, block in enumerate(plan["blocks"]):
        for slot, mode in enumerate(block["order"]):
            spike = i == 1 and mode == "roster"
            duration = 1.5 if mode == "plain" else 1.0
            prompts = {str(it["index"]): _row(duration, 100.+slot) for it in block["items"]}
            runs.append(dict(block=i, mode=mode, profile_verified=True, guard_tier=brs.numeric.GUARD,
                             prompts=prompts, summary=aggregate_mode_metrics(prompts), swap_before=swap,
                             swap_after=rise if spike else swap, swap_delta_mb=1024. if spike else 0.,
                             **_startup()))
    return dict(manifest=manifest, runs=runs, complete=True)


def test_design_order_and_decode():
    groups, pilot = brs.design()
    assert len(groups) == 12 and all(len(ids) == 18 for _, ids in groups)
    used = [i for _, ids in groups for i in ids] + pilot
    assert len(used) == len(set(used)) == 218 and not set(used) & brs.excluded()
    assert Counter(tuple(order) for order, _ in groups) == Counter(list(permutations(brs.ARMS))*2)
    frame = brs.CYCLE.pack(0, 2, 2, 480, 40, 40, b"c"*32)
    second = brs.CYCLE.pack(1, 2, 1, 480, 40, 40, b"d"*32)
    one, two = brs.decode(frame+second+frame, [2, 1])
    assert one["verifier_lookups"] == 960 and two["victims"] == 40
    assert one["route_sha256"] != two["route_sha256"] and one["partition"] == "2221"
    with pytest.raises(ValueError, match="corrupt"):
        brs.decode(second, [1])
    with pytest.raises(ValueError, match="wrong number"):
        brs.decode(b"bad", [1])


def test_summarize_synthetic_and_tamper():
    plan = brs.read_plan()
    data = _make_study(plan)
    report = srs.summarize(data, plan)
    test = report["conditional_randomization"]
    assert (test["observed"], test["as_or_more_extreme"], test["assignments"]) == (-108000, 2, 216)
    assert report["secondary_rate_randomization"]["p_two_sided"] == 1
    assert [v["mean_ms"] for v in report["ttft"]["forecast"]["by_slot"]] == [100., 101., 102.]
    assert report["filtered_forecast_to_plain_ms_ratio"] == pytest.approx(2/3)
    assert report["omitted_group_ids"] == [2]
    assert report["matched"]["forecast_vs_plain"]["route_sha256"] == 216
    assert report["miss_diagnostics"]["plain"]["verifier_misses"] == 216*40
    partial = dict(data, runs=data["runs"][:5], complete=False)
    assert srs.summarize(partial, plan, partial=True)["validated_runs"] == 5
    with pytest.raises(ValueError, match="incomplete"):
        srs.summarize(partial, plan)
    row = next(iter(data["runs"][0]["prompts"].values()))
    for patch in (dict(route_sha256="bad"), dict(verifier_misses=41), dict(victims=True),
                  dict(verifier_lookups=200), dict(partition="15")):
        with pytest.raises(ValueError):
            srs._check_row(dict(row, **patch), brs.numeric.CAP)
    row["ttft_ms"] = -1
    with pytest.raises(ValueError, match="measurement"):
        srs.summarize(data, plan)
