#!/usr/bin/env python3
"""Audit the independent price study and recompute paired span contrasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import priced_quality as exp, verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import replay_priced as replay, summarize_quality as stats

PRIMARY = ROOT / "benchmarks/results/verification_quality.json"
PAIRS = (("strong_ordered", "strong_adjusted"), ("strong_recover", "strong_ordered"),
         ("strong_recover", "strong_adjusted"), ("mixture", "uniform_recover"), ("mixture", "parallel"),
         ("mixture", "cache_prior"), ("mixture", "cache_recover"),
         ("mixture_residual", "mixture"), ("residual", "purchases"),
         ("residual", "uniform_recover"), ("mixture_residual", "residual"),
         ("purchases", "uniform_recover"), ("mass", "single_mass"),
         ("square", "mass"), ("square", "parallel"), ("single_mass", "parallel"),
         ("mass", "parallel"), ("uniform_recover", "uniform"),
         ("cache_recover", "cache_prior"), ("parallel", "cache_prior"))


def summarize(report):
    primary = json.loads(PRIMARY.read_text())
    for key in ("model", "dataset", "text_sha256", "versions", "hardware", "mask_sha256_u8"):
        if report.get(key) != primary[key]:
            raise ValueError(f"reference mismatch for {key}")
    expected = {k: primary["files"][k] for k in ("config.json", "tokenizer.json",
                                                   "model.safetensors.index.json")}
    for path in (quality.GRID, quality.PROFILE, quality.HEAD, quality.THRESHOLDS, Path(quality.__file__),
                 Path(quality.mass_guard.__file__), ROOT / "scripts/replay_verification.py", *exp.inputs()):
        if path.name in expected:
            raise ValueError("ambiguous file identity")
        expected[path.name] = quality.digest(path.read_bytes())
    if report.get("files") != expected:
        raise ValueError("different source, checkpoint or calibration")
    hashes = report.get("span_sha256_le_i64", [])
    if (len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes)):
        raise ValueError("invalid span identities")
    # Previous DeepSeek-V4.1 schedules use the same stride, length and tokenizer.
    for offset in (8192, 10240, 11264, 12288, 14336):
        delta = (exp.START-offset) % exp.STRIDE
        if min(delta, exp.STRIDE-delta) <= replay.LENGTH:
            raise ValueError("passages overlap earlier studies")
    plan, (mask, _) = exp.setup()
    mask_hash = quality.digest(mask.tobytes())
    if (report.get("fixed_key_matching") != plan or report.get("layout_for") != exp.LAYOUT
            or report.get("extra_masks_sha256_u8") != {"boost": mask_hash}):
        raise ValueError("incorrect comparison plan")
    tau = quality.mass_threshold()
    spans, length = stats.validate_report(report, exp.MODES, exp.START, exp.STRIDE, tau,
                                          mask_hash, int(mask.sum()), n_spans=exp.SPANS)
    if any(row["parallel"]["max_gate_tv"] > tau+2.e-6 for row in spans):
        raise ValueError("parallel reference exceeded its TV ceiling")
    return dict(evidence="GPU teacher forcing on new inputs with fixed simulated residency",
                positions=len(spans)*length, model=report["model"], hardware=report["hardware"],
                native_checks=report["native_consistency_checks"], calibration=plan,
                bootstrap=report["bootstrap"], scores=stats.checked_summary(spans, length, report["summary"]),
                comparisons={f"{a}_vs_{b}": stats.paired_bootstrap(spans, a, b) for a, b in PAIRS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=exp.REPORT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    raw = json.dumps(summarize(json.loads(args.input.read_text())), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")
