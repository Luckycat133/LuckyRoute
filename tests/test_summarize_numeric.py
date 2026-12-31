"""CPU tests for paired GSM8K numeric half-report summarization."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.bench_numeric import ARMS, CAP, HALF, digest, indices
from scripts import bench_numeric as experiment
from scripts.summarize_numeric import main, summarize


def _startup():
    return dict(hot_start_sha256=digest(experiment.bench.hot_start_payload()),
                warmup_counts=[dict(prompt_tokens=16, completion_tokens=3, moe_hits=9, moe_misses=2,
                                    mtp_tokens=4, mtp_cycles=2, text_sha16="b"*16)])


def _engine_counters(run):
    run.update(_startup())
    from scripts.bench_vnext_e2e import aggregate_mode_metrics, parse_macos_swap_usage
    for row in run["prompts"].values():
        count = row["completion_tokens"] + int(not row["score"]["truncated"])
        row.update(server_tokens=row["completion_tokens"], mtp_tokens=count, mtp_cycles=count,
                   mtp_tok_per_cycle=1., mtp_accept_pct=75., server_sec=.4, moe_hit_pct=90.,
                   moe_hits=9*row["moe_misses"])
    swap = parse_macos_swap_usage("total = 1024.00M used = 256.00M free = 768.00M")
    run.update(swap_before=swap, swap_after=swap.copy(), swap_delta_mb=0.,
               summary=aggregate_mode_metrics(run["prompts"]))
    return run


def _make_half(phase: int, *, flip_arm: str | None = None) -> dict:
    all_ids = indices()
    ids = all_ids[phase * HALF:(phase + 1) * HALF]
    order = list(ARMS if phase == 0 else reversed(ARMS))
    items = []
    answers = {}
    for idx, qid in enumerate(ids):
        ans = str(10 + idx + phase * 100)
        answers[str(qid)] = ans
        items.append({
            "index": qid,
            "prompt_sha256": digest(f"q-{qid}".encode()),
            "answer_sha256": digest(ans.encode()),
        })
    manifest = {
        "model": "DeepSeek-V4.1",
        "dataset": "GSM8K main test",
        "phase": phase,
        "items": items,
        "order": order,
        "temperature": 0.0, "hardware": {"cpu_brand":"test"},
        "seed": 42,
        "max_tokens": CAP,
        "hot_init": 168, "guard_tier": "aggressive",
        "resident_slots": 7040,
        "prefetch": "off",
        "versions": {"omlx": "0.1.0", "mlx": "0.20.0", "datasets": "3.0.0"},
    }
    blocks, tokens, _ = experiment.serving_pilot()
    profiles = (json.dumps(experiment.profiles(blocks, tokens), indent=2, allow_nan=False) + "\n").encode()
    manifest.update(experiment.runtime_manifest(profiles))
    for key in ("config.json", "tokenizer.json", "model.safetensors.index.json", "decode_moe.py", "moe_offload.py"):
        manifest["sha256"][key] = digest(key.encode())
    runs = []
    for arm in order:
        prompts = {}
        for i, qid in enumerate(ids):
            key = str(qid)
            gold = answers[key]
            ok = (i % 2 == 0)
            if arm == flip_arm and i == 0:
                ok = not ok
            pred = gold if ok else (None if i % 7 == 0 else "999")
            trunc = (i % 11 == 10)
            correct = (not trunc) and (pred is not None) and (digest(pred.encode()) == digest(gold.encode()))
            prompts[key] = {
                "measured": True,
                "completion_tokens": 50 + i,
                "total_s": 1.0 + 0.01 * i,
                "server_tok_s": 40.0, "ttft_ms": 125.0, "prompt_tokens": 80 + i,
                "ssd_mb_read": 1880.1, "moe_misses": 100,
                "text_sha16": digest(f"{arm}-{qid}".encode())[:16],
                "score": {"correct": correct, "truncated": trunc, "prediction": pred},
            }
        runs.append(_engine_counters(dict(mode=arm, profile_verified=True, guard_tier="aggressive", prompts=prompts)))
    return {"manifest": manifest, "runs": runs, "complete": True}


def test_summarize_success_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first = _make_half(0)
    second = _make_half(1, flip_arm="mass")
    out = summarize(first, second)
    assert out["n_items"] == 2 * HALF == 128
    assert out["item_indices"] == indices()
    assert set(out["arms"]) == set(ARMS)
    assert "mass_vs_unpenalized" in out["paired_comparisons"]
    assert "mass_vs_uniform" in out["paired_comparisons"]
    assert "prefix_vs_single" in out["paired_comparisons"]
    assert "Bonferroni" in out["statistical_note"] and "McNemar" in out["statistical_note"]
    mass_vs_unp = out["paired_comparisons"]["mass_vs_unpenalized"]
    assert mass_vs_unp["n"] == 128
    assert out["item_indices"][HALF] in (
        mass_vs_unp["candidate_only_ids"] + mass_vs_unp["baseline_only_ids"]
    )

    p0 = tmp_path / "h0.json"
    p1 = tmp_path / "h1.json"
    p0.write_text(json.dumps(first))
    p1.write_text(json.dumps(second))
    assert main(["--first", str(p0), "--second", str(p1)]) == 0
    captured = capsys.readouterr().out
    assert json.loads(captured) == out
    assert captured == json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + "\n"


def test_summarize_rejects_malformed_halves() -> None:
    first = _make_half(0)
    second = _make_half(1)

    incomplete = copy.deepcopy(second)
    incomplete["complete"] = False
    with pytest.raises(ValueError, match="complete"):
        summarize(first, incomplete)

    bad_order = copy.deepcopy(second)
    bad_order["runs"][0]["mode"] = "uniform"
    with pytest.raises(ValueError, match="order"):
        summarize(first, bad_order)

    bad_profile = copy.deepcopy(second)
    bad_profile["manifest"]["profiles_sha256"] = "deadbeef"
    with pytest.raises(ValueError, match="profiles_sha256"):
        summarize(first, bad_profile)

    bad_score = copy.deepcopy(first)
    qid = str(indices()[0])
    bad_score["runs"][0]["prompts"][qid]["score"]["correct"] = True
    bad_score["runs"][0]["prompts"][qid]["score"]["truncated"] = True
    with pytest.raises(ValueError, match="correctness"):
        summarize(bad_score, second)

def test_paired_duration_ratios_and_counters():
    a, b = _make_half(0), _make_half(1)
    for half in (a, b):
        for run in half["runs"]:
            if run["mode"] == "uniform_recover":
                for row in run["prompts"].values():
                    row["total_s"] *= .5
    report = summarize(a, b)
    pair = report["paired_comparisons"]["uniform_recover_vs_uniform"]
    assert pair["wall_s_ratio"] == .5
    assert pair["bootstrap_95_ci"]["aggregate_tok_per_s_ratio_95_ci"] == [2., 2.]
    base = report["arms"]["uniform"]
    assert pair["correct_per_minute_diff"] == pytest.approx(60 * base["correct"] / base["total_s"])
    assert pair["bootstrap_95_ci"]["correct_per_minute_diff_95_ci"][0] > 0.
    assert report["arms"]["mass"]["by_half"]["1"]["mean_ttft_s"] == .125
    for k, v in (("ttft_ms", -1), ("moe_misses", 200), ("prompt_tokens", 280)):
        broken = copy.deepcopy(a)
        next(iter(broken["runs"][0]["prompts"].values()))[k] = v
        with pytest.raises(ValueError):
            summarize(broken, b)


def test_matching_but_wrong_code_or_contaminated_sample():
    a, b = _make_half(0), _make_half(1)
    for half in (a, b):
        half["manifest"]["sha256"]["bench_numeric.py"] = "f" * 64
    with pytest.raises(ValueError, match="runtime"):
        summarize(a, b)
    a["manifest"]["items"][0]["prompt_sha256"] = experiment.serving_pilot()[2]["prompt_sha256"][0]
    with pytest.raises(ValueError, match="overlaps"):
        summarize(a, b)


def test_stop_count_swap_and_server_cross_checks():
    from scripts.summarize_numeric import _check_counters
    run = _make_half(0)["runs"][0]
    for key in ("mtp_tokens", "server_tokens", "moe_hit_pct", "server_sec", "mtp_accept_pct"):
        bad = copy.deepcopy(run)
        next(iter(bad["prompts"].values()))[key] += 50
        with pytest.raises(ValueError):
            _check_counters(bad)
    with pytest.raises(ValueError, match="swap"):
        _check_counters(dict(run, swap_delta_mb=33.))
    with pytest.raises(ValueError, match="aggregate"):
        _check_counters(dict(run, summary={}))
