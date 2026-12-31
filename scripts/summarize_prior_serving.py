#!/usr/bin/env python3
"""Recompute Cache-Prior scoring, cycle accounting and the frozen rate test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text
from scripts import bench_prior_serving as study, summarize_counterbalanced as paired
from scripts.summarize_partition_tasks import geometry, matches


def validate(data, plan, *, pilot=False, partial=False):
    expected, _ = study.controls(plan, pilot)
    ref = json.loads(study.partition.OUTPUT.read_bytes())["manifest"]
    expected.update({k: ref[k] for k in ("hardware", "versions")})
    for key in ("batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
                "tokenizer.json", "config.json", "model.safetensors.index.json"):
        digest = ref["sha256"][key]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("missing server or model fingerprint")
        expected["sha256"][key] = digest
    todo = study.partition.counter.validate_progress(data, plan, expected)
    if not data["runs"] or (todo and not partial):
        raise ValueError("incomplete Cache-Prior study")
    blocks = paired._rows(data, plan)
    cycles = {arm: [] for arm in study.ARMS}
    for run in data["runs"]:
        for row in run["prompts"].values():
            if (not re.fullmatch(r"[0-9a-f]{64}", row["score"].get("visible_sha256", ""))
                    or (row["score"]["truncated"] and row["completion_tokens"] != study.numeric.CAP)):
                raise ValueError("invalid fingerprint or termination")
            cycles[run["mode"]].append(geometry(row, False))
    return blocks, {a: {k: sum(x[k] for x in values) for k in values[0]}
                    for a, values in cycles.items() if values}


def summarize(data, plan, *, partial=False, pilot=False):
    blocks, cycles = validate(data, plan, pilot=pilot, partial=partial)
    progress = dict(pilot=pilot, complete=data["complete"], validated_runs=len(data["runs"]))
    if partial:
        return progress
    if any(not x["wide"] for x in cycles.values()):
        raise ValueError("no long verifier calls")
    if pilot:
        return dict(progress, geometry=cycles)
    result = paired.comparison(plan, blocks, study.FROZEN, "paired group of 16 questions", arms=study.ARMS)
    rows = {arm: {} for arm in study.ARMS}
    for run in data["runs"]:
        rows[run["mode"]].update(run["prompts"])
    digest = {}
    for a, b in (("prior", "carry"), ("prior", "reset"), ("reset", "carry")):
        flags = [matches(row, rows[b][k]) for k, row in rows[a].items()]
        digest[f"{b}_vs_{a}"] = {name: sum(f[name] for f in flags) for name in flags[0]}
    if result["n_items"] != study.SIZE*study.BLOCKS:
        raise ValueError("unexpected study population")
    return dict(result, geometry=cycles, fingerprints=digest,
                scope="Fixed block-frequency logical mask. Physical cache evolves. "
                      "A verifier-only adaptation of Cache-Prior on biased selection keys, protected winner, "
                      "earlier range calibration. No differences in mixture reduction order at identical IDs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=study.OUTPUT)
    p.add_argument("--pilot", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--partial", action="store_true")
    args = p.parse_args()
    report = summarize(json.loads(args.input.read_text()), study.read_plan(pilot=args.pilot),
                       partial=args.partial, pilot=args.pilot)
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")

