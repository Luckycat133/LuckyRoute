"""Exercise the full offline schedule, including repeated empty reasoning streams."""
import copy
import json

import pytest

from test_summarize_numeric import _startup

from scripts import bench_routing_state as exp, summarize_routing_state as srs


@pytest.fixture(scope="module")
def complete():
    header, prompts, _ = exp.build_plan()
    for key in ("config.json", "model.safetensors.index.json", "tokenizer.json", "moe_offload.py", "decode_moe.py"):
        header["sha256"][key] = "a" * 64
    runs = []
    for rnd, arm in exp.SCHEDULE:
        rows = {}
        for i, p in enumerate(p for p in prompts if p.measured):
            # 6 nonempty pairs, of which 5 are identical. One asymmetric empty.
            text = "" if i == 0 or (i == 1 and rnd == 1) else ("ok" if i != 2 else str(rnd))
            rows[p.name] = {
                "measured": True, "prompt_tokens": 48 + i,
                "completion_tokens": 10, "mtp_tokens": 10, "server_tokens": 10,
                "mtp_cycles": 5, "mtp_tok_per_cycle": 2., "mtp_accept_pct": 80.,
                "moe_hits": 180, "moe_misses": 2, "ssd_mb_read": 37.6,
                "ttft_ms": 120., "total_s": 2., "server_tok_s": 12. + rnd,
                "text_sha16": exp.numeric.digest(f"trace:{i}".encode())[:16],
                "score": exp.score_visible_content(p, text, "stop" if text else "length"),
            }
        runs.append({**_startup(), "mode": arm, "round": rnd, "profile_verified": True, "guard_tier": exp.numeric.GUARD,
                     "swap_delta_mb": 0., "prompts": rows})
    return {"manifest": header, "runs": runs, "complete": True}


def test_schedule_and_empty_responses(complete, monkeypatch):
    monkeypatch.setattr(srs.stats, "BOOTSTRAP_SAMPLES", 100)
    d = srs.summarize(complete)
    assert set(d["arms"]) == set(exp.MODES)
    assert d["pairs"]["paid_vs_mass"]["paired_geom_tps_ratio"] == 1.
    for arm in d["arms"].values():
        assert arm["visible_pairs"] == 6 and arm["identical_visible_pairs"] == 5
        assert arm["length_limited"] == arm["empty_visible_responses"] == 3
        assert arm["rounds_identical_text"] == 8
    assert json.loads(json.dumps(d, allow_nan=False))["quality_inference"] == "none"


def test_resume_boundary(complete):
    partial = dict(complete, complete=False, runs=complete["runs"][:-1])
    srs.validate(partial, partial=True)
    with pytest.raises(ValueError):
        srs.validate(partial)
    with pytest.raises(ValueError):
        srs.validate(dict(partial, complete=True), partial=True)


@pytest.mark.parametrize("field", ["empty", "hash", "order", "ssd", "tokens", "stale"])
def test_reject_corrupt(complete, field):
    data = copy.deepcopy(complete)
    first = next(iter(data["runs"][0]["prompts"].values()))
    if field == "empty":
        first["score"]["content_sha256"] = "d" * 64
    elif field == "hash":
        data["manifest"]["sha256"]["config.json"] = "x" * 64
    elif field == "order":
        data["runs"].reverse()
    elif field == "ssd":
        first["ssd_mb_read"] += .1
    elif field == "tokens":
        first["mtp_tokens"] += 1
    elif field == "stale":
        data["manifest"]["sha256"]["bench_numeric.py"] = "a" * 64
    with pytest.raises(ValueError):
        srs.summarize(data)
