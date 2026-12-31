#!/usr/bin/env python3
"""Audit ranked serving metrics across fixed within-group prompt positions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_ranked_serving as study
from scripts.summarize_ranked_serving import validate

ARMS = study.ARMS
SEGMENTS = (("early", slice(2)), ("later", slice(2, None)), ("full", slice(None)))


def _totals(rows: dict, keys: list) -> dict:
    # The server stores integer request milliseconds and TTFT to 0.01 ms.
    times = [rows[k]["ttft_ms"] * 100 for k in keys]
    if any(t < 0 or abs(t - round(t)) > 1e-6 for t in times):
        raise ValueError("expected time to first token in hundredths of a millisecond")
    return dict(
        request_ms=sum(round(rows[k]["total_s"] * 1000) for k in keys),
        ttft_hundredths_ms=sum(map(round, times)),
        verifier_misses=sum(rows[k]["verifier_misses"] for k in keys),
        moe_misses=sum(rows[k]["moe_misses"] for k in keys),
    )


def _segment_stats(groups: list, n: int) -> dict:
    metrics = {}
    for key in groups[0]["plain"]:
        totals = {arm: sum(group[arm][key] for group in groups) for arm in ARMS}
        delta = totals["forecast"] - totals["plain"]
        omitted = [delta - g["forecast"][key] + g["plain"][key] for g in groups]
        metrics[key] = dict(arms=totals, delta=delta, mean=delta/n,
                            leave_one_group_out=dict(min=min(omitted), max=max(omitted)))
    return dict(n=n, metrics=metrics)


def by_position(blocks: list, plan: dict) -> dict:
    """Follow the planned arrival sequence, independent of map order and question ID."""
    plan_blocks = plan["blocks"]
    if len(blocks) != len(plan_blocks) or len(blocks) < 2:
        raise ValueError("invalid block count or length mismatch")
    groups = {name: [] for name, _ in SEGMENTS}
    seen = set()
    for block, grp in zip(plan_blocks, blocks):
        keys = [str(item["index"]) for item in block["items"]]
        if len(keys) != study.SIZE or len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError("wrong group size or duplicate item index")
        seen.update(keys)
        if set(grp) != set(ARMS) or any(set(rows) != set(keys) for rows in grp.values()):
            raise ValueError("mismatched arm or row keys")
        for name, segment in SEGMENTS:
            groups[name].append({arm: _totals(grp[arm], keys[segment]) for arm in ARMS})
    return {name: _segment_stats(groups[name], len(blocks)*len(range(study.SIZE)[segment]))
            for name, segment in SEGMENTS}


def build_report(data: dict, plan: dict) -> dict:
    validate(data, plan, pilot=False, partial=False)
    blocks: list[dict] = []
    for run in data["runs"]:
        block_idx = run["block"]
        while len(blocks) <= block_idx:
            blocks.append({})
        blocks[block_idx][run["mode"]] = run["prompts"]
    return {"plan_sha256": study.FROZEN, "segments": by_position(blocks, plan)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=study.OUTPUT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    plan = study.read_plan(pilot=False)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    text = json.dumps(build_report(data, plan), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        atomic_write_text(args.out, text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
