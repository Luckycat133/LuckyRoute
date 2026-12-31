#!/usr/bin/env python3
"""Validate and summarize the reversed-order prompt suite and response agreement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_routing_state as experiment, summarize_verification as stats

ARMS = experiment.MODES
PAIRS = stats.PAIRS + (
    ("mass", "unpenalized"), ("paid", "unpenalized"), ("uniform_recover", "unpenalized"),
    ("uniform_recover", "uniform"), ("mass", "uniform_recover"), ("mass", "uniform"), ("paid", "mass"),
    ("fixed_uniform", "uniform"), ("fixed_mass", "mass"), ("fixed_token_mass", "mass"),
    ("fixed_token_mass", "fixed_mass"), ("fixed_mass", "fixed_uniform"),
)


def validate(report, *, partial=False):
    local, prompts, _ = experiment.build_plan()
    runs = report["runs"]
    if ((not partial and report["complete"] is not True)
            or report["complete"] is not (len(runs) == len(experiment.SCHEDULE))
            or not 0 < len(runs) <= len(experiment.SCHEDULE)):
        raise ValueError("unexpected run count or completion marker")
    source = report["manifest"]
    for key, value in local.items():
        if key == "sha256":
            if any(source[key].get(name) != h for name, h in value.items()):
                raise ValueError("local inputs differ from recorded study")
        elif value != source.get(key):
            raise ValueError(f"unexpected control {key}")
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "moe_offload.py", "decode_moe.py"):
        if not re.fullmatch("[a-f0-9]{64}", source["sha256"].get(name, "")):
            raise ValueError("missing model or engine fingerprints")
    from scripts.summarize_numeric import check_start
    for run, expected in zip(runs, experiment.SCHEDULE):
        check_start(run)
        experiment.check_run(run, expected, prompts)
        for row in run["prompts"].values():
            score = row["score"]
            if (not re.fullmatch("[a-f0-9]{64}", score["content_sha256"])
                    or not re.fullmatch("[a-f0-9]{16}", row["text_sha16"])
                    or type(score["length"]) is not int
                    or (score["length"] == 0) != (score["content_sha256"] == experiment.numeric.digest(b""))):
                raise ValueError("invalid response digest")
            if abs(row["ssd_mb_read"] - 18.80064 * row["moe_misses"]) > .05001:
                raise ValueError("inconsistent logical byte count")


def summarize(report):
    validate(report)
    # Project onto the same metric definitions as the earlier pilot.
    src = report["manifest"]
    header = dict(src, arms=list(ARMS), common_env={"OMLX_V41_PREFETCH_MODE": src["prefetch"]})
    summary = stats.summarize(dict(manifest=header, runs=report["runs"]), arms=ARMS, pairs=PAIRS)
    summary["repeat_unit"] = (
        "Text includes reasoning deltas. Separate visible-content hashes count agreement "
        "only if both responses contain nonempty visible content. Neither measure scores correctness."
    )
    for name in ARMS:
        first, second = [run["prompts"] for run in report["runs"] if run["mode"] == name]
        scores = [r["score"] for group in (first, second) for r in group.values()]
        paired = [(first[k]["score"], second[k]["score"]) for k in first
                  if first[k]["score"]["length"] and second[k]["score"]["length"]]
        summary["arms"][name].update(
            length_limited=sum(r["finish"] == "length" for r in scores),
            empty_visible_responses=sum(r["length"] == 0 for r in scores),
            visible_pairs=len(paired),
            identical_visible_pairs=sum(x["content_sha256"] == y["content_sha256"] for x, y in paired),
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=experiment.DEFAULT_OUT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(summarize(json.loads(args.input.read_text())), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
