#!/usr/bin/env python3
"""Descriptive summary and paired prompt-cluster bootstrap for verification runs."""
from __future__ import annotations

import argparse
import hashlib
import re
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ARMS: Tuple[str, ...] = ("unpenalized", "uniform", "single", "prefix", "full")
COUNTER_KEYS: Tuple[str, ...] = (
    "prompt_tokens", "completion_tokens", "mtp_tokens", "mtp_cycles",
    "moe_hits", "moe_misses", "server_tokens",
)
FLOAT_KEYS: Tuple[str, ...] = (
    "ttft_ms", "total_s", "mtp_tok_per_cycle", "mtp_accept_pct", "ssd_mb_read", "server_tok_s",
)
PAIRS: Tuple[Tuple[str, str], ...] = (
    ("prefix", "unpenalized"), ("prefix", "uniform"), ("prefix", "single"),
    ("prefix", "full"), ("single", "unpenalized"), ("uniform", "unpenalized"),
)
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261229


class VerificationError(ValueError):
    """Raised when a verification report fails strict schema or integrity checks."""


def _num(val: Any, name: str, *, integer: bool = False, min_pos: bool = False, non_neg: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise VerificationError(f"bad type {name}")
    if integer and not isinstance(val, int):
        raise VerificationError(f"non-int {name}")
    out = float(val)
    if not math.isfinite(out) or (min_pos and out <= 0.0) or (non_neg and out < 0.0):
        raise VerificationError(f"bad value {name}")
    return int(val) if integer else out


def _validate_runs(report: Dict[str, Any], arms=ARMS) -> Dict[Tuple[int, str], Dict[str, Any]]:
    if not isinstance(report, dict):
        raise VerificationError("report must be a dict")
    manifest, runs = report.get("manifest"), report.get("runs")
    if not isinstance(manifest, dict) or not isinstance(runs, list):
        raise VerificationError("missing manifest or runs")
    if manifest.get("rounds") != 2 or tuple(manifest.get("arms") or ()) != arms:
        raise VerificationError("expected two rounds of the requested policies")
    if (manifest.get("common_env") or {}).get("OMLX_V41_PREFETCH_MODE") != "off":
        raise VerificationError("prefetch must be off")
    if len(runs) != 2 * len(arms):
        raise VerificationError(f"expected {2*len(arms)} runs, got {len(runs)}")

    by_key: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for run in runs:
        if not isinstance(run, dict) or run.get("profile_verified") is not True:
            raise VerificationError("run missing or activation not verified")
        rnd, arm = run.get("round"), run.get("mode")
        if type(rnd) is not int or rnd not in (1, 2) or arm not in arms:
            raise VerificationError("invalid round or arm")
        key = (rnd, arm)
        if key in by_key:
            raise VerificationError(f"duplicate run {key}")
        prompts = run.get("prompts")
        if not isinstance(prompts, dict):
            raise VerificationError("missing prompts")
        measured = {k: v for k, v in prompts.items() if isinstance(v, dict) and v.get("measured") is True}
        if len(measured) != 8:
            raise VerificationError(f"expected 8 measured prompts in {key}")
        for name, row in measured.items():
            for k in COUNTER_KEYS:
                if k not in row:
                    raise VerificationError(f"missing {k} in {key}:{name}")
                _num(row[k], f"{key}:{name}:{k}", integer=True, min_pos=True)
            for k in FLOAT_KEYS:
                if k not in row:
                    raise VerificationError(f"missing {k} in {key}:{name}")
                _num(row[k], f"{key}:{name}:{k}", min_pos=(k != "ssd_mb_read"), non_neg=(k == "ssd_mb_read"))
            if not row.get("text_sha16") or not isinstance(row["text_sha16"], str):
                raise VerificationError("missing response hash")
            if not (row["completion_tokens"] == row["server_tokens"] == row["mtp_tokens"]):
                raise VerificationError("server and decode token counts disagree")
            if abs(row["mtp_tokens"] / row["mtp_cycles"] - row["mtp_tok_per_cycle"]) > .00501:
                raise VerificationError("inconsistent tokens per cycle")
            if row["mtp_accept_pct"] > 100 or row["ttft_ms"] > 1000 * row["total_s"] + 1:
                raise VerificationError("invalid acceptance or time")
        swap_d = _num(run.get("swap_delta_mb"), f"{key}:swap_delta_mb")
        by_key[key] = {"measured": measured, "swap_delta_mb": swap_d}

    expected_order = [(1, a) for a in arms] + [(2, a) for a in reversed(arms)]
    if [((r.get("round")), r.get("mode")) for r in runs] != expected_order:
        raise VerificationError("rounds must be exact 2 reversed rounds")
    prompt_sets = [set(v["measured"].keys()) for v in by_key.values()]
    if any(s != prompt_sets[0] for s in prompt_sets[1:]):
        raise VerificationError("prompt key mismatch across runs")
    for prompt in prompt_sets[0]:
        seen = {v["measured"][prompt]["prompt_tokens"] for v in by_key.values()}
        if len(seen) != 1:
            raise VerificationError(f"unmatched input token counts for {prompt}")
    return by_key


def verify_schedule(report):
    """Bind the archived comparison to the public prompts and slot settings."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_verification import SLOTS, prompt_set
    manifest = report["manifest"]
    prompts = prompt_set()
    lengths = {p.name: p.max_tokens for p in prompts}
    digests = {p.name: hashlib.sha256(p.content.encode()).hexdigest() for p in prompts}
    if (manifest.get("resident_slots") != SLOTS or manifest.get("max_tokens") != lengths
            or manifest.get("prompt_sha256") != digests or manifest.get("temperature") != 0.
            or manifest.get("seed") != 42):
        raise VerificationError("archived schedule differs from the comparison")
    for run in report["runs"]:
        if list(run["prompts"]) != list(lengths):
            raise VerificationError("unexpected order")
        for p in prompts:
            row = run["prompts"][p.name]
            if (row.get("measured") is not p.measured or not re.fullmatch("[a-f0-9]{16}", row["text_sha16"])
                    or not 0 < row["completion_tokens"] <= p.max_tokens):
                raise VerificationError("wrong measurement marker, hash or length")
            if p.measured and abs(row["ssd_mb_read"] - 18.80064 * row["moe_misses"]) > .05001:
                raise VerificationError("fetched bytes disagree with miss counts")


def _bootstrap_prompt_geo_ci(logs_by_prompt: Sequence[float]) -> List[float]:
    n, rng = len(logs_by_prompt), random.Random(BOOTSTRAP_SEED)
    draws = sorted(
        math.exp(sum(logs_by_prompt[rng.randrange(n)] for _ in range(n)) / n)
        for _ in range(BOOTSTRAP_SAMPLES)
    )
    return [draws[int(0.025 * (BOOTSTRAP_SAMPLES - 1))], draws[int(0.975 * (BOOTSTRAP_SAMPLES - 1))]]


def summarize(report: Dict[str, Any], *, arms=ARMS, pairs=PAIRS) -> Dict[str, Any]:
    """Compute descriptive arm metrics, paired ratios, and paired text-hash counts."""
    by_key = _validate_runs(report, arms)
    prompt_names = sorted(by_key[(1, arms[0])]["measured"].keys())
    arms_out: Dict[str, Any] = {}
    tps_map: Dict[Tuple[str, str, int], float] = {}
    hash_map: Dict[Tuple[str, int, str], str] = {}

    for arm in arms:
        rows_by_round = {r: by_key[(r, arm)]["measured"] for r in (1, 2)}
        all_rows = [rows_by_round[r][p] for r in (1, 2) for p in prompt_names]
        total_comp = sum(int(row["completion_tokens"]) for row in all_rows)
        total_s = sum(float(row["total_s"]) for row in all_rows)
        total_ssd = sum(float(row["ssd_mb_read"]) for row in all_rows)
        total_hits = sum(int(row["moe_hits"]) for row in all_rows)
        total_misses = sum(int(row["moe_misses"]) for row in all_rows)
        swaps = [by_key[(r, arm)]["swap_delta_mb"] for r in (1, 2)]
        for r in (1, 2):
            for p in prompt_names:
                tps_map[(arm, p, r)] = float(rows_by_round[r][p]["server_tok_s"])
                hash_map[(arm, r, p)] = str(rows_by_round[r][p].get("text_sha16") or "")
        arms_out[arm] = {
            "mean_server_tok_s": statistics.fmean(float(r["server_tok_s"]) for r in all_rows),
            "client_e2e_tok_s": total_comp / total_s,
            "mean_ttft_ms": statistics.fmean(float(r["ttft_ms"]) for r in all_rows),
            "mean_tok_per_cycle": statistics.fmean(float(r["mtp_tok_per_cycle"]) for r in all_rows),
            "mean_accept_pct": statistics.fmean(float(r["mtp_accept_pct"]) for r in all_rows),
            "mean_hit_pct": 100.0 * total_hits / (total_hits + total_misses),
            "total_output_tokens": total_comp,
            "total_mtp_cycles": sum(r["mtp_cycles"] for r in all_rows),
            "rounds_identical_text": sum(hash_map[(arm, 1, p)] == hash_map[(arm, 2, p)]
                                         for p in prompt_names),
            "total_wall_s": total_s,
            "logical_decimal_mb_per_token": total_ssd / total_comp,
            "swap_delta_sum_mb": sum(swaps),
            "swap_delta_max_mb": max(swaps),
            "by_round_server_tok_s": {
                str(r): statistics.fmean(float(rows_by_round[r][p]["server_tok_s"]) for p in prompt_names)
                for r in (1, 2)
            },
        }

    pairs_out: Dict[str, Any] = {}
    for num_arm, den_arm in pairs:
        num_rows = [by_key[(r, num_arm)]["measured"][p] for r in (1, 2) for p in prompt_names]
        den_rows = [by_key[(r, den_arm)]["measured"][p] for r in (1, 2) for p in prompt_names]
        prompt_logs = [
            statistics.fmean(math.log(tps_map[(num_arm, p, r)] / tps_map[(den_arm, p, r)]) for r in (1, 2))
            for p in prompt_names
        ]
        geo_ratio = math.exp(statistics.fmean(prompt_logs))
        pairs_out[f"{num_arm}_vs_{den_arm}"] = {
            "arith_mean_tps_ratio": statistics.fmean(float(r["server_tok_s"]) for r in num_rows)
            / statistics.fmean(float(r["server_tok_s"]) for r in den_rows),
            "summed_wall_s_ratio": sum(float(r["total_s"]) for r in num_rows) / sum(float(r["total_s"]) for r in den_rows),
            "paired_geom_tps_ratio": geo_ratio,
            "prompt_cluster_bootstrap_95_ci": _bootstrap_prompt_geo_ci(prompt_logs),
        }

    shared_hashes = {
        f"{a}__{b}": sum(
            1 for r in (1, 2) for p in prompt_names
            if hash_map[(a, r, p)] and hash_map[(a, r, p)] == hash_map[(b, r, p)]
        )
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    }
    return {
        "analysis_type": "descriptive_only",
        "quality_inference": "none",
        "assumptions": "no independent-token assumption; paired prompt-cluster bootstrap",
        "model": report["manifest"].get("model"),
        "measured_prompts_per_arm_total": len(prompt_names) * 2,
        "arms": arms_out,
        "pairs": pairs_out,
        "shared_text_hash_counts": shared_hashes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("benchmarks/results/verification_live.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    verify_schedule(source)
    payload = json.dumps(summarize(source), indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
