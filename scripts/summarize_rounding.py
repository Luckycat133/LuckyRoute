#!/usr/bin/env python3
"""Teacher-forcing comparisons. Average repeated runs *within* each passage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import rounding_quality as exp, suffix_quality as suffix
from luckyroute._safety import atomic_write_text
from scripts import summarize_quality as stats, summarize_transfer_quality as transfer

PAIRS = (
    ("learned", "mass"), ("learned", "deterministic"), ("learned", "single_mass"),
    ("learned", "cache_recover"), ("learned", "parallel"), ("learned_square", "square"),
    ("learned_square", "learned"), ("deterministic", "mass"),
    ("protected", "learned"), ("protected", "independent"), ("protected", "mass"),
    ("protected", "cache_recover"), ("protected", "parallel"),
    ("protected_square", "learned_square"), ("protected_square", "protected"),
    ("protected_square", "square"),
)


def check_schedule():
    # Include the context token, plus each suffix study's paired donor.
    last_previous = 15360+15*8192+512
    for i in range(exp.SPANS):
        first = exp.START+i*exp.STRIDE
        if first <= last_previous or any(
                first <= donor+2*suffix.LENGTH-1 and first+exp.T >= donor
                for donor in range(suffix.START, suffix.START+suffix.SPANS*suffix.STRIDE, suffix.STRIDE)):
            raise ValueError("overlap with earlier primary-checkpoint inputs")


def pooled(spans):
    """NLL means give a geometric mean of perplexities. Never pool token probabilities."""
    rows = []
    for row in spans:
        combined = {k: row[k] for k in (*exp.CONTROL, *exp.FIXED)}
        for label in exp.RANDOM:
            sample = [row[f"{label}_{i}"] for i in range(len(exp.SEEDS))]
            avg = {k: float(np.mean([m[k] for m in sample]))
                   for k in ("nll", "kl", "gate_tv", "top1", "cold_union")}
            avg["max_gate_tv"] = max(m["max_gate_tv"] for m in sample)
            combined[label] = avg
        rows.append(combined)
    if not rows:
        raise ValueError("no paired spans")
    metrics = {}
    for label in rows[0]:
        parts = [row[label] for row in rows]
        metrics[label] = {
            "ppl": float(np.exp(np.mean([v["nll"] for v in parts]))),
            "kl": float(np.mean([v["kl"] for v in parts])),
            "gate_tv": float(np.mean([v["gate_tv"] for v in parts])),
            "max_gate_tv": max(v["max_gate_tv"] for v in parts),
            "top1_agreement": float(np.mean([v["top1"] for v in parts]))/exp.T,
            "cold_union": float(sum(v["cold_union"] for v in parts)),
        }
    return metrics, {f"{a}_vs_{b}": stats.paired_bootstrap(rows, a, b) for a, b in PAIRS}


def summarize(record, path=exp.PLAN):
    plan = exp.read_plan(path)
    primary = json.loads(transfer.PRIMARY.read_text())
    transfer._fingerprints(record, primary, exp.sources(path))
    check_schedule()
    control, (mask, _) = exp.control.setup()
    mask_hash = exp.quality.digest(mask.tobytes())
    if (record["fixed_key_matching"] != exp.header(plan, control)
            or record["layout_for"] != exp.LAYOUT
            or record["extra_masks_sha256_u8"] != {"boost": mask_hash}):
        raise ValueError("changed policy settings")
    hashes = record["span_sha256_le_i64"]
    if (len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes)):
        raise ValueError("missing span identities")
    tau = exp.quality.mass_threshold()
    spans, length = stats.validate_report(record, exp.MODES, exp.START, exp.STRIDE, tau,
                                          mask_hash, int(mask.sum()), n_spans=exp.SPANS)
    if any(row["parallel"]["max_gate_tv"] > tau+2.e-6 for row in spans):
        raise ValueError("mixture ceiling exceeded")
    summary, pairs = pooled(spans)
    return dict(model=record["model"], hardware=record["hardware"], positions=len(spans)*length,
                schedule=record["span_schedule"], seed_list=list(exp.SEEDS),
                native_checks=record["native_consistency_checks"], plan_sha256=exp.FROZEN,
                evidence="GPU teacher forcing with a fixed simulated roster. NumPy policy branches "
                         "synchronize on gate inputs. No latency results. The same three random seeds "
                         "are used across the randomized policies. Bootstrap paired passages after "
                         "averaging losses and counts over draws. Peak TV is a maximum over all draws.",
                bootstrap=record["bootstrap"], metrics=summary, comparisons=pairs,
                by_seed={k: v for k, v in record["summary"].items() if k not in summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=exp.REPORT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    payload = json.dumps(summarize(json.loads(args.input.read_text())), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
