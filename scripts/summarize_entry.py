#!/usr/bin/env python3
"""Validate and summarize Entry-serving counterbalanced studies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_entry as study, summarize_counterbalanced as paired
from scripts.summarize_partition_tasks import geometry, matches

LAYERS = 40
EXPERTS = 384
ENTRY_SCOPE = (
    "Scope: 'live' is verifier-only live plus reuse reset; 'entry' is conditional on prior traffic. "
    "No inference about generalization or detection of equal hidden state given identical masks."
)


def _validate_entry_row(row, *, caps=None):
    entry = row.get("entry")
    if not isinstance(entry, dict) or set(entry) != {"sha256", "occupied", "overlap"}:
        raise ValueError("invalid per-row entry metadata")
    if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
        raise ValueError("invalid entry sha256")
    for field in ("occupied", "overlap"):
        vals = entry.get(field)
        if (not isinstance(vals, list) or len(vals) != LAYERS
                or any(type(v) is not int or not 0 <= v <= EXPERTS for v in vals)):
            raise ValueError(f"invalid entry {field} counts")
    if caps is None:
        raise ValueError("missing entry capacity vector")
    if len(caps) != LAYERS:
        raise ValueError("invalid entry capacity vector")
    for occ, ov, cap_len in zip(entry["occupied"], entry["overlap"], caps):
        lo = max(0, occ + cap_len - EXPERTS)
        hi = min(cap_len, occ)
        if not lo <= ov <= hi:
            raise ValueError("entry overlap outside set-intersection bounds")


def _entry_caps(payload):
    doc = json.loads(payload.decode() if isinstance(payload, (bytes, bytearray)) else payload)
    arm = study.hooks.ARM
    profiles = doc.get("profiles", {})
    profile = profiles.get(arm, {})
    residents = profile.get("logical_residents")
    if not isinstance(residents, list) or len(residents) != LAYERS:
        raise ValueError(f"missing logical_residents for arm {arm}")
    return [len(x) for x in residents]


def validate(data, plan, *, pilot=False, partial=False):
    if plan.get("dataset") != "GSM8K main train":
        raise ValueError("unexpected plan dataset")
    expected, payload = study.controls(plan, pilot)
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
        raise ValueError("incomplete entry study")
    blocks = paired._rows(data, plan, expected_dataset="GSM8K main train")
    cycles = {arm: [] for arm in study.ARMS}
    entry_rows = {arm: {} for arm in study.ARMS}
    seen_entries = {}
    caps = _entry_caps(payload)
    for run in data["runs"]:
        arm = run["mode"]
        for key, row in run["prompts"].items():
            score = row["score"]
            if (not re.fullmatch(r"[0-9a-f]{64}", score.get("visible_sha256", ""))
                    or (score["truncated"] and row["completion_tokens"] != study.numeric.CAP)):
                raise ValueError("invalid fingerprint or termination")
            _validate_entry_row(row, caps=caps)
            entry = row["entry"]
            digest = entry["sha256"]
            counts = (tuple(entry["occupied"]), tuple(entry["overlap"]))
            prior = seen_entries.get(digest)
            if prior is None:
                seen_entries[digest] = counts
            elif prior != counts:
                raise ValueError(f"entry digest collision with differing counts for item {key}")
            entry_rows[arm][key] = entry
            cycles[arm].append(geometry(row, False))
    totals = {a: {k: sum(x[k] for x in values) for k in values[0]}
              for a, values in cycles.items() if values}
    return blocks, totals, entry_rows, caps


def _entry_stats(entry_rows, blocks, plan, *, caps=None):
    first_ids = [str(block["items"][0]["index"]) for block in plan["blocks"]]
    all_ids = [str(item["index"]) for block in plan["blocks"] for item in block["items"]]
    occupancy_vs_static = {}
    for arm in study.ARMS:
        rows = [entry_rows[arm][k] for k in all_ids if k in entry_rows[arm]]
        if not rows:
            continue
        occ = [sum(r["occupied"][i] for r in rows) / len(rows) for i in range(LAYERS)]
        ov = [sum(r["overlap"][i] for r in rows) / len(rows) for i in range(LAYERS)]
        rec = dict(rows=len(rows), mean_occupied_per_layer=occ,
                   mean_overlap_with_static_per_layer=ov)
        if caps is not None:
            mismatches = [i for i in range(LAYERS)
                          if any(r["occupied"][i] != caps[i] for r in rows)]
            rec["logical_resident_size_mismatches"] = [
                dict(layer=i, logical_resident_count=caps[i])
                for i in mismatches
            ]
        occupancy_vs_static[arm] = rec
    pairwise = {}
    pairs = [(a, b) for i, a in enumerate(study.ARMS) for b in study.ARMS[i + 1:]]
    for a, b in pairs:
        first_same = sum(
            entry_rows[a][k]["sha256"] == entry_rows[b][k]["sha256"]
            for k in first_ids if k in entry_rows[a] and k in entry_rows[b]
        )
        all_same = sum(
            entry_rows[a][k]["sha256"] == entry_rows[b][k]["sha256"]
            for k in all_ids if k in entry_rows[a] and k in entry_rows[b]
        )
        pairwise[f"{b}_vs_{a}"] = dict(first_request_identical=first_same, all_request_identical=all_same)
    return dict(occupancy_vs_static=occupancy_vs_static, pairwise_identical_entry=pairwise)


def _aggregate_traffic(data):
    agg = {}
    for arm in study.ARMS:
        rows = [row for run in data["runs"] if run["mode"] == arm for row in run["prompts"].values()]
        if not rows:
            continue
        misses = sum(int(r["moe_misses"]) for r in rows)
        ssd_mb = sum(float(r["ssd_mb_read"]) for r in rows)
        ttft_s = sum(float(r["ttft_ms"]) / 1000.0 for r in rows)
        agg[arm] = dict(
            requests=len(rows),
            moe_misses=misses,
            logical_decimal_mb=ssd_mb,
            ttft_s_sum=ttft_s,
        )
    return agg


def _digest_matches(data):
    rows = {arm: {} for arm in study.ARMS}
    for run in data["runs"]:
        rows[run["mode"]].update(run["prompts"])
    out = {}
    for a, b in ((study.ARMS[0], study.ARMS[1]), (study.ARMS[0], study.ARMS[2]), (study.ARMS[1], study.ARMS[2])):
        common = [k for k in rows[a] if k in rows[b]]
        if not common:
            continue
        flags = [matches(rows[a][k], rows[b][k]) for k in common]
        out[f"{b}_vs_{a}"] = {name: sum(int(bool(f[name])) for f in flags) for name in flags[0]}
    return out


def summarize(data, plan, *, partial=False, pilot=False):
    blocks, cycles, entry_rows, caps = validate(data, plan, pilot=pilot, partial=partial)
    progress = dict(pilot=pilot, complete=data["complete"], validated_runs=len(data["runs"]))
    if partial:
        return progress
    entry_summary = _entry_stats(entry_rows, blocks, plan, caps=caps)
    traffic = _aggregate_traffic(data)
    digest = _digest_matches(data)
    if any(not x["wide"] for x in cycles.values()):
        raise ValueError("no long verifier calls")
    if pilot:
        return dict(progress, geometry=cycles, entry=entry_summary, traffic=traffic, digest_matches=digest)
    result = paired.comparison(plan, blocks, study.FROZEN, "paired group of 18 questions", arms=study.ARMS)
    if result["n_items"] != study.SIZE * study.BLOCKS:
        raise ValueError("unexpected study population")
    return dict(
        result,
        geometry=cycles,
        entry=entry_summary,
        traffic=traffic,
        digest_matches=digest,
        scope=ENTRY_SCOPE,
    )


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
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
