#!/usr/bin/env python3
"""Check the frozen plan and teacher-forced projection study, resampling whole spans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import projection_quality as exp, rounding_quality as previous, suffix_quality as suffix
from luckyroute._safety import atomic_write_text
from scripts import summarize_quality as stats, summarize_transfer_quality as transfer

plan = exp.replay
PAIRS = (plan.PRIMARY,
         *((m, m.rsplit("_", 1)[0]+"_gate") for m in plan.MODES if m != "exact"
           and not m.endswith("_gate") and m != plan.PRIMARY[0]),
         *(("bounded_uniform", m) for m in ("parallel_gate", "parallel_uniform", "cache_recover_gate",
                                            "cache_recover_uniform", "tight_uniform", "free_uniform")),
         ("free_uniform", "parallel_gate"), ("tight_uniform", "parallel_gate"))


def disjoint():
    """Check entire input intervals, including context tokens."""
    old = [(previous.START+i*previous.STRIDE, previous.T) for i in range(previous.SPANS)]
    old += [(suffix.START+i*suffix.STRIDE, 2*suffix.LENGTH-1) for i in range(suffix.SPANS)]
    for i in range(plan.SPANS):
        first = plan.START + plan.STRIDE*i
        if first <= 15360+15*8192+512 or any(
                first <= s+n and first+plan.T >= s for s, n in old):
            raise ValueError("overlap with previously evaluated positions")
        old.append((first, plan.T))


def summarize(record):
    disjoint()
    cfg = plan.read_plan()
    settings, (extra, _) = exp.control.setup()
    mask = exp.quality.masks_and_penalties()[0]
    primary = json.loads(transfer.PRIMARY.read_text())
    transfer._fingerprints(record, primary, exp.sources())
    if (record["fixed_key_matching"] != exp.header(cfg, settings) or record["layout_for"] != exp.LAYOUT
            or record["extra_masks_sha256_u8"] != {"boost": exp.quality.digest(extra.tobytes())}):
        raise ValueError("different masks or parameters")
    hashes = record["span_sha256_le_i64"]
    if (len(hashes) != plan.SPANS or len(set(hashes)) != plan.SPANS
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes)):
        raise ValueError("missing span identity")
    rows, length = stats.validate_report(record, plan.MODES, plan.START, plan.STRIDE,
                                         exp.quality.mass_threshold(), exp.quality.digest(mask.tobytes()),
                                         int(mask.sum()), n_spans=plan.SPANS)
    if any(row[m]["max_gate_tv"] > limit+2.e-6 for m, limit in exp.limits(cfg).items() for row in rows):
        raise ValueError("violated a declared TV cap")
    pairs = {a+"_vs_"+b: stats.paired_bootstrap(rows, a, b) for a, b in PAIRS}
    return dict(evidence=record["evidence"], inputs=plan.FROZEN, positions=length*len(rows),
                native_checks=record["native_consistency_checks"], bootstrap=record["bootstrap"],
                primary_pair=list(PAIRS[0]), primary_metric=cfg["primary_metric"],
                metrics=record["summary"], comparisons=pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=exp.REPORT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    text = json.dumps(summarize(json.loads(args.input.read_text())), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
