#!/usr/bin/env python3
"""Validate the held-out prices experiment and keep CPU and GPU estimands separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import continuation_quality as exp, verification_quality as quality
from luckyroute._safety import atomic_write_text
from scripts import replay_continuation as rep, summarize_quality as stats, summarize_transfer_quality as transfer

PAIRS = (
    ("value", "occurrence"), ("value", "position"), ("value", "purchases"),
    ("clipped", "value"), ("clipped", "residual"), ("half", "residual"),
    ("occurrence", "purchases"), ("occurrence", "uniform_recover"),
    ("aug_value", "aug_occurrence"), ("aug_value", "value"), ("aug_clipped", "aug_value"),
    ("aug_value", "mixture"), ("aug_occurrence", "mixture"), ("aug_occurrence", "parallel"),
    ("aug_occurrence", "uniform_recover"), ("aug_clipped", "parallel"),
    ("value", "parallel"), ("value", "uniform_recover"),
)


def samples(report, archive, hot):
    """Bind the shortlists to the native recorded demand, apart from any scores."""
    hashes = report["span_sha256_le_i64"]
    if (len(hashes) != exp.SPANS or len(set(hashes)) != exp.SPANS
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
        raise ValueError("invalid passage fingerprints")
    with np.load(archive, allow_pickle=False) as data:
        if hashes != data["spans"].tolist():
            raise ValueError("different sample schedule")
        ids, z, g, loads = (data[t] for t in ("ids", "keys", "scores", "loads"))
    shape = (exp.SPANS, exp.L, exp.SAMPLE, 2*exp.K)
    if (any(a.shape != shape for a in (ids, z, g)) or z.dtype != np.float32 or g.dtype != np.float32
            or loads.shape != (exp.SPANS, exp.L, exp.T//exp.W) or loads.dtype != np.uint8
            or np.any(loads > exp.W*exp.K) or
            loads.sum(axis=(1, 2)).tolist() != [r["exact"]["cold_union"] for r in report["spans"]]):
        raise ValueError("impossible workload or changed cold counts")
    layers = []
    for j, h in enumerate(hot):
        arrays = [x[:, j].reshape(-1, 2*exp.K) for x in (ids, z, g)]
        key, mix = rep.trial.decode(*arrays, h)
        membership = rep.mg.membership(arrays[0][:, :exp.K], exp.E)
        counts = (membership.reshape(exp.SPANS, -1, exp.W, exp.E).any(axis=2) & ~h).sum(axis=2)
        if not np.array_equal(counts, loads[:, j, :exp.SAMPLE//exp.W]):
            raise ValueError("sample does not reproduce the measured demand")
        layers.append((key, mix, h))
    return layers


def summarize(path=exp.REPORT, archive=exp.ARCHIVE, plan_path=rep.PLAN):
    report = json.loads(path.read_text())
    plan = rep.read_plan(plan_path)
    primary = json.loads(transfer.PRIMARY.read_text())
    transfer._fingerprints(report, primary, [archive, *exp.sources(plan_path)])
    hot = quality.masks_and_penalties()[0]
    rows, _ = stats.validate_report(report, rep.MODES, exp.START, exp.STRIDE, quality.mass_threshold(),
                                    quality.digest(hot.tobytes()), int(hot.sum()), n_spans=exp.SPANS)
    if (report.get("fixed_key_matching") != exp.experiment(plan) or report.get("layout_for")
            or max(row["parallel"]["max_gate_tv"] for row in rows) > quality.mass_threshold()+2e-6):
        raise ValueError("invalid controls or changed plan")
    for offset in (8192, 10240, 11264, 12288, 13312, 14336, 15360):
        delta = (exp.START-offset) % exp.STRIDE
        if min(delta, exp.STRIDE-delta) <= exp.T:
            raise ValueError("input overlaps another DeepSeek-V4.1 comparison")
    layers = samples(report, archive, hot)
    return {
        "model": report["model"], "schedule": report["span_schedule"],
        "native_checks": report["native_consistency_checks"],
        "gpu_teacher_forcing": {
            "note": "Full forwards with simulated residency. Operational prices target the same pilot request count.",
            "positions": exp.SPANS*exp.T, "scores": report["summary"], "plan": exp.experiment(plan),
            "bootstrap": report["bootstrap"],
            "comparisons": {f"{a}_vs_{b}": stats.paired_bootstrap(rows, a, b) for a, b in PAIRS},
        },
        "cpu_fixed_inputs": {
            "note": "Native sampled inputs only, equal accounting price within each table. "
                    "The offline solver can see the rest of each block.",
            "fee": rep.SCALES, "positions": exp.SAMPLE*exp.SPANS, "evidence": rep.score(layers, plan),
        },
        "sha256": {p.name: quality.digest(p.read_bytes()) for p in (path, archive, plan_path, Path(__file__))},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=exp.REPORT)
    ap.add_argument("--archive", type=Path, default=exp.ARCHIVE)
    ap.add_argument("--plan", type=Path, default=rep.PLAN)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(summarize(args.report, args.archive, args.plan), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

