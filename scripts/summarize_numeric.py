#!/usr/bin/env python3
"""Paired summary for GSM8K half reports across all arms (CPU-only)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_numeric as experiment
from scripts.audit_paper_results import paired_counts
from scripts.bench_numeric import ARMS, CAP, HALF, GUARD, HOT_INIT, digest, indices
from scripts.score_numeric import extract_answer

SSD_MB_PER_MISS = 18.80064
SSD_CROSSCHECK_TOL = 0.05001
BOOTSTRAP_SEED = 314159
BOOTSTRAP_DRAWS = 10000

NOTE = (
    "Descriptive 95% Bonferroni bounds use separate Clopper-Pearson intervals on wins and losses. "
    "Exact two-sided McNemar tests are paired. No correction across contrasts or claim of equivalence. "
    "Correct/min includes all measured request time, including time on errors. "
    "Timing and throughput ratios are descriptive. Items within halves may be dependent, "
    "with no causal speed or independence claim."
)


def check_start(run):
    """Require a frozen expert seed and one separately accounted warm-up."""
    if run.get("hot_start_sha256") != digest(experiment.bench.hot_start_payload()):
        raise ValueError("missing or changed hot expert initialization")
    warm = run.get("warmup_counts")
    if not isinstance(warm, list) or len(warm) != 1 or not isinstance(warm[0], dict):
        raise ValueError("expected one warm-up")
    row = warm[0]
    names = ("prompt_tokens", "completion_tokens", "moe_hits", "moe_misses", "mtp_tokens", "mtp_cycles")
    if (any(type(row.get(k)) is not int or row[k] < 0 for k in names)
            or not re.fullmatch("[0-9a-f]{16}", row.get("text_sha16", ""))
            or not 1 <= row["mtp_cycles"] <= row["mtp_tokens"] or not row["prompt_tokens"]
            or row["mtp_tokens"] - row["completion_tokens"] not in (0, 1)
            or not row["moe_hits"]+row["moe_misses"]):
        raise ValueError("invalid warm-up counters")
    return row


def _check_counters(run: dict) -> None:
    """Check independent client, decoder and loader counters, including EOS accounting."""
    from scripts.bench_vnext_e2e import aggregate_mode_metrics, parse_macos_swap_usage

    check_start(run)
    before, after = (run.get(k) for k in ("swap_before", "swap_after"))
    for s in before, after:
        if (not isinstance(s, dict) or parse_macos_swap_usage(s.get("raw", "")) != s
                or None in s.values() or abs(s["used_mb"]+s["free_mb"]-s["total_mb"]) > .021):
            raise ValueError("invalid swap snapshot")
    if run.get("swap_delta_mb") != round(after["used_mb"] - before["used_mb"], 2):
        raise ValueError("inconsistent endpoint swap change")
    for row in run["prompts"].values():
        for field in ("mtp_tokens", "mtp_cycles", "server_tokens", "moe_hits", "moe_misses"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError("missing or invalid integral counter")
        for field in ("mtp_tok_per_cycle", "moe_hit_pct", "mtp_accept_pct", "server_sec"):
            value = row.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("missing or invalid engine measurement")
        lookups = row["moe_hits"]+row["moe_misses"]
        if (row["mtp_cycles"] <= 0 or row["server_tokens"] != row["completion_tokens"]
                or row["mtp_tokens"] != row["completion_tokens"] + int(not row["score"]["truncated"])
                or abs(row["mtp_tokens"]/row["mtp_cycles"] - row["mtp_tok_per_cycle"]) > .00501
                or not lookups or abs(100*row["moe_hits"]/lookups - row["moe_hit_pct"]) > .05001
                or row["mtp_accept_pct"] > 100 or not 0 < row["server_sec"] <= row["total_s"]+.006):
            raise ValueError("inconsistent usage, cycle, hit rate or time counters")
    if aggregate_mode_metrics(run["prompts"]) != run.get("summary"):
        raise ValueError("arm aggregate differs from measured requests")


def check_measurement(row, k, arm, cap):
    """Validate the client and loader fields shared across scored tasks."""
    score = row.get("score") if isinstance(row, dict) else None
    if not isinstance(score, dict):
        raise ValueError(f"missing score for item {k} in arm {arm}")
    for f in ("completion_tokens", "prompt_tokens", "total_s", "server_tok_s", "text_sha16",
              "ttft_ms", "ssd_mb_read", "moe_misses"):
        if f not in row:
            raise ValueError(f"missing {f} for item {k} in arm {arm}")
    if (row.get("measured") is not True or type(row["completion_tokens"]) is not int
            or type(row["prompt_tokens"]) is not int or row["prompt_tokens"] <= 0
            or type(row["moe_misses"]) is not int or row["moe_misses"] < 0
            or type(row["ssd_mb_read"]) not in (int, float) or not math.isfinite(row["ssd_mb_read"])
            or row["ssd_mb_read"] < 0
            or abs(row["ssd_mb_read"] - SSD_MB_PER_MISS * row["moe_misses"]) > SSD_CROSSCHECK_TOL
            or not 0 < row["completion_tokens"] <= cap
            or not isinstance(row["text_sha16"], str)
            or not re.fullmatch(r"[0-9a-f]{16}", row["text_sha16"])
            or any(type(row[f]) not in (int, float) or not math.isfinite(row[f]) or row[f] <= 0
                   for f in ("total_s", "server_tok_s", "ttft_ms"))
            or row["ttft_ms"] > row["total_s"] * 1000 + 1):
        raise ValueError(f"invalid measurement for item {k} in arm {arm}")
    return score


def _check_half(doc: dict, phase: int, expected_ids: list[int], *,
                expected_order: list[str] | None = None,
                expected_cap: int = CAP,
                expected_dataset: str = "GSM8K main test") -> dict[str, dict[str, dict]]:
    if not isinstance(doc, dict) or doc.get("complete") is not True:
        raise ValueError(f"phase {phase} must be complete")
    manifest = doc.get("manifest")
    runs = doc.get("runs")
    if not isinstance(manifest, dict) or not isinstance(runs, list):
        raise ValueError(f"phase {phase} missing manifest or runs")
    if manifest.get("phase") != phase:
        raise ValueError(f"unexpected phase {manifest.get('phase')!r}")
    if expected_order is None:
        if phase not in (0, 1) or len(expected_ids) != HALF:
            raise ValueError("expected a full numeric study half")
        expected_order = list(ARMS if phase == 0 else reversed(ARMS))
    if manifest.get("order") != expected_order or [r.get("mode") for r in runs] != expected_order:
        raise ValueError(f"phase {phase} arm order mismatch")
    for key in ("model", "dataset", "temperature", "seed", "max_tokens", "hot_init",
                "resident_slots", "prefetch", "profiles_sha256", "versions", "sha256", "hardware"):
        if key not in manifest:
            raise ValueError(f"phase {phase} manifest missing {key}")
    if expected_dataset not in ("GSM8K main train", "GSM8K main test"):
        raise ValueError(f"unexpected dataset {expected_dataset!r}")
    if (manifest.get("hot_start_sha256") != digest(experiment.bench.hot_start_payload())
            or manifest.get("hot_init") != HOT_INIT or manifest.get("guard_tier") != GUARD
            or manifest.get("temperature") != 0 or manifest.get("seed") != 42
            or manifest.get("resident_slots") != 7040 or manifest.get("prefetch") != "off"
            or manifest.get("model") != "DeepSeek-V4.1" or manifest.get("dataset") != expected_dataset):
        raise ValueError("unexpected controls")
    if type(expected_cap) is not int or expected_cap <= 0 or manifest.get("max_tokens") != expected_cap:
        raise ValueError(f"phase {phase} max_tokens mismatch")
    items = manifest.get("items")
    if not isinstance(items, list) or len(items) != len(expected_ids):
        raise ValueError(f"phase {phase} items count mismatch")
    if [x.get("index") for x in items] != expected_ids:
        raise ValueError(f"phase {phase} item IDs/order mismatch")
    for item in items:
        if any(not re.fullmatch(r"[0-9a-f]{64}", item[k]) for k in ("prompt_sha256", "answer_sha256")):
            raise ValueError("invalid item hashes")
    item_map = {str(x["index"]): x for x in items}
    expected_keys = [str(i) for i in expected_ids]
    by_arm: dict[str, dict[str, dict]] = {}
    for run in runs:
        arm = run.get("mode")
        if run.get("profile_verified") is not True or run.get("guard_tier") != GUARD:
            raise ValueError(f"arm {arm} in phase {phase} not verified")
        prompts = run.get("prompts")
        if not isinstance(prompts, dict) or list(prompts.keys()) != expected_keys:
            raise ValueError(f"arm {arm} in phase {phase} prompts mismatch")
        rows: dict[str, dict] = {}
        for k in expected_keys:
            row = prompts[k]
            score = check_measurement(row, k, arm, expected_cap)
            if "prediction" not in score:
                raise ValueError(f"invalid measurement for item {k} in arm {arm}")
            pred = score.get("prediction")
            if pred is not None and extract_answer(f"#### {pred}") != pred:
                raise ValueError("noncanonical prediction")
            trunc = score.get("truncated")
            if not isinstance(trunc, bool) or (pred is not None and not isinstance(pred, str)):
                raise ValueError(f"invalid score fields for item {k} in arm {arm}")
            expected_hash = item_map[k]["answer_sha256"]
            recomputed = (not trunc and pred is not None and digest(pred.encode()) == expected_hash)
            if score.get("correct") is not recomputed:
                raise ValueError(f"correctness mismatch for item {k} in arm {arm}")
            rows[k] = {"correct": recomputed, "truncated": trunc, "missing": pred is None,
                       "tokens": row["completion_tokens"], "total_s": row["total_s"],
                       "server_tok_s": row["server_tok_s"], "ttft_s": row["ttft_ms"] / 1000,
                       "prompt_tokens": row["prompt_tokens"], "ssd_mb_read": row["ssd_mb_read"]}
        _check_counters(run)
        by_arm[arm] = rows
    return by_arm


def _pair(merged: dict[str, dict[str, bool]], ids: list[str], base: str, cand: str) -> dict:
    b_ok = [merged[base][k] for k in ids]
    c_ok = [merged[cand][k] for k in ids]
    wins = [int(k) for k, b, c in zip(ids, b_ok, c_ok) if (not b) and c]
    losses = [int(k) for k, b, c in zip(ids, b_ok, c_ok) if b and (not c)]
    stats = paired_counts(len(ids), sum(b_ok), sum(c_ok), len(wins), len(losses))
    return {**stats, "candidate_only_ids": wins, "baseline_only_ids": losses}


def _half_metrics(rows: list[dict]) -> dict:
    total_s = sum(r["total_s"] for r in rows)
    total_tok = sum(r["tokens"] for r in rows)
    total_ssd = sum(r["ssd_mb_read"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    return {
        "correct": correct,
        "correct_per_minute": 60. * correct / total_s,
        "truncated": sum(1 for r in rows if r["truncated"]),
        "missing_answer": sum(1 for r in rows if r["missing"]),
        "total_s": total_s,
        "total_output_tokens": total_tok,
        "mean_ttft_s": statistics.fmean(r["ttft_s"] for r in rows),
        "p95_ttft_s": float(np.percentile([r["ttft_s"] for r in rows], 95)),
        "p95_request_s": float(np.percentile([r["total_s"] for r in rows], 95)),
        "logical_decimal_mb_per_request": total_ssd / len(rows),
        "logical_decimal_mb_per_output": total_ssd / total_tok,
        "mean_server_tok_s": statistics.fmean(r["server_tok_s"] for r in rows),
        "aggregate_tok_per_s": total_tok / total_s,
        "mean_completion_tokens": total_tok / len(rows),
    }


def _bootstrap_totals(merged, keys):
    """Resample each half separately. Use the same draws for every policy."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(HALF, size=(BOOTSTRAP_DRAWS, 2*HALF), dtype=np.int32)
    idx[:, HALF:] += HALF
    def total(rows, field):
        return np.array([rows[k][field] for k in keys], dtype=np.float64)[idx].sum(axis=1)
    return {arm: (total(rows, "total_s"), total(rows, "tokens"), total(rows, "correct"))
            for arm, rows in merged.items()}


def _interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def summarize(first: dict, second: dict) -> dict:
    all_ids = indices()
    if len(set(all_ids)) != 2 * HALF:
        raise ValueError("expected distinct indices")
    h0, h1 = all_ids[:HALF], all_ids[HALF:]
    m0, m1 = _check_half(first, 0, h0), _check_half(second, 1, h1)
    for field in ("profiles_sha256", "versions", "sha256", "model", "dataset", "guard_tier",
                  "temperature", "seed", "max_tokens", "hot_init", "resident_slots", "prefetch", "hardware"):
        if first["manifest"][field] != second["manifest"][field]:
            raise ValueError(f"manifest mismatch on {field}")
    if len({r["prompt_sha256"] for d in (first, second) for r in d["manifest"]["items"]}) != len(all_ids):
        raise ValueError("duplicate prompt")
    blocks, tokens, pilot = experiment.serving_pilot()
    if any(r["prompt_sha256"] in pilot["prompt_sha256"] for d in (first, second) for r in d["manifest"]["items"]):
        raise ValueError("pilot overlaps test questions")
    profiles = (json.dumps(experiment.profiles(blocks, tokens), indent=2, allow_nan=False) + "\n").encode()
    manifest = experiment.runtime_manifest(profiles)
    observed = first["manifest"]
    if observed["profiles_sha256"] != manifest["profiles_sha256"]:
        raise ValueError("profiles_sha256 does not match the pilot")
    if any(observed["sha256"].get(k) != v for k, v in manifest["sha256"].items()):
        raise ValueError("different runtime or calibration files")
    for key in ("config.json", "tokenizer.json", "model.safetensors.index.json", "decode_moe.py", "moe_offload.py"):
        if not re.fullmatch("[0-9a-f]{64}", observed["sha256"].get(key, "")):
            raise ValueError("missing model or engine fingerprints")
    ordered_keys = [str(i) for i in all_ids]
    merged_rows = {arm: {**m0[arm], **m1[arm]} for arm in ARMS}
    for k in ordered_keys:
        if len({merged_rows[arm][k]["prompt_tokens"] for arm in ARMS}) != 1:
            raise ValueError(f"prompt_tokens mismatch across arms for item {k}")
    merged_ok = {arm: {k: merged_rows[arm][k]["correct"] for k in ordered_keys} for arm in ARMS}
    arms_out = {}
    for arm in ARMS:
        rows = [merged_rows[arm][k] for k in ordered_keys]
        arms_out[arm] = dict(_half_metrics(rows), by_half={
            "0": _half_metrics(rows[:HALF]), "1": _half_metrics(rows[HALF:])})
    totals = _bootstrap_totals(merged_rows, ordered_keys)
    pairs = {}
    contrast_pairs = [("unpenalized", a) for a in ARMS if a != "unpenalized"] + [
        ("single", "prefix"),
        ("uniform", "prefix"),
        ("uniform_recover", "prefix"),
        ("uniform", "mass"),
        ("uniform", "uniform_recover"),
        ("uniform_recover", "mass"),
        ("mass", "paid"),
        ("uniform", "paid"),
        ("mass", "fixed_mass"),
        ("uniform", "fixed_uniform"),
        ("fixed_uniform", "fixed_mass"),
        ("mass", "fixed_token_mass"),
        ("fixed_token_mass", "fixed_mass"),
    ]
    for base, cand in contrast_pairs:
        pair_stats = _pair(merged_ok, ordered_keys, base, cand)
        base_s = arms_out[base]["total_s"]
        cand_s = arms_out[cand]["total_s"]
        base_tps = arms_out[base]["aggregate_tok_per_s"]
        cand_tps = arms_out[cand]["aggregate_tok_per_s"]
        bs, bt, bh = totals[base]
        cs, ct, ch = totals[cand]
        pairs[f"{cand}_vs_{base}"] = {
            **pair_stats,
            "wall_s_ratio": cand_s / base_s,
            "aggregate_tok_per_s_ratio": cand_tps / base_tps,
            "correct_per_minute_diff": arms_out[cand]["correct_per_minute"] - arms_out[base]["correct_per_minute"],
            "bootstrap_95_ci": {
                "wall_s_ratio_95_ci": _interval(cs / bs),
                "aggregate_tok_per_s_ratio_95_ci": _interval((ct/cs) / (bt/bs)),
                "correct_per_minute_diff_95_ci": _interval(60. * (ch/cs - bh/bs)),
            },
        }
    return {"n_items": len(all_ids), "item_indices": all_ids, "arms": arms_out,
            "paired_comparisons": pairs, "statistical_note": NOTE,
            "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "unit": "item within half"}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=Path, default=ROOT / "benchmarks/results/numeric_half_0.json")
    ap.add_argument("--second", type=Path, default=ROOT / "benchmarks/results/numeric_half_1.json")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    payload = json.dumps(summarize(json.loads(args.first.read_text()), json.loads(args.second.read_text())),
                         sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        atomic_write_text(args.out, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
