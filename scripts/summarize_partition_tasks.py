#!/usr/bin/env python3
"""Arithmetic replication of fixed-mask verifier partition stability."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from scripts import bench_partition_tasks as experiment, summarize_numeric as numeric
from scripts.audit_paper_results import paired_counts


def geometry(row, short):
    """Decode the width and retained input count of every verifier cycle."""
    encoded = row["partition"]
    if (not isinstance(encoded, str) or not re.fullmatch("[0-9a-f]+", encoded)
            or len(encoded) != 2*row["mtp_cycles"]):
        raise ValueError("missing or malformed verifier steps")
    steps = bytes.fromhex(encoded)
    widths = [v >> 4 for v in steps]
    kept = [v & 15 for v in steps]
    if any(not 1 <= r <= w <= (2 if short else experiment.hooks.ep.WIDTH) for w, r in zip(widths, kept)):
        raise ValueError("unexpected verification geometry")
    # One byte per committed cycle, low 7 bits give the input width
    # including the anchor before clipping. High bit denotes a context copy.
    log = row.get("proposal_log")
    if (not isinstance(log, str) or len(log) != len(encoded)
            or not re.fullmatch("[0-9a-f]+", log)):
        raise ValueError("malformed proposal log")
    samples = bytes.fromhex(log)
    if any(w > (v & 127) for w, v in zip(widths, samples)):
        raise ValueError("verified more positions than proposed")
    over = [v for v in samples if (v & 127) > experiment.hooks.ep.WIDTH]
    # The first generated token is an anchor, then each committed input
    # accounts for one more queued token. Stop or a cap can cut that queue.
    tail = sum(kept)+1-row["mtp_tokens"]
    if not 0 <= tail < kept[-1]:
        raise ValueError("inconsistent output and committed lengths")
    return dict(calls=len(steps), verified=sum(widths), retained=sum(kept), dropped=sum(widths)-sum(kept),
                rejections=sum(w > r for w, r in zip(widths, kept)), wide=sum(w > 2 for w in widths),
                trailing=tail, above_eight=len(over), copied_above_eight=sum(v >= 128 for v in over))


def validate(data, plan, *, partial=False):
    expected, _ = experiment.controls(plan)
    manifest = data["manifest"]
    if any(manifest.get(k) != v for k, v in expected.items() if k != "sha256"):
        raise ValueError("different order, prompts or runtime")
    hashes = manifest["sha256"]
    if any(hashes.get(k) != h for k, h in expected["sha256"].items()):
        raise ValueError("changed local sources")
    if any(not re.fullmatch(r"[0-9a-f]{64}", hashes.get(k, "")) for k in (
            "batch_generator.py", "mtp.py", "decode_moe.py", "moe_offload.py",
            "tokenizer.json", "config.json", "model.safetensors.index.json")):
        raise ValueError("missing model or server fingerprint")
    n = len(data["runs"])
    order = list(experiment.ORDER[:n])
    if (not 1 <= n <= len(experiment.ORDER) or data["complete"] is not (n == len(experiment.ORDER))
            or (not partial and not data["complete"])):
        raise ValueError("incomplete or unexpected progress")
    checked = numeric._check_half(
        dict(data, manifest=dict(manifest, order=order), complete=True),
        0, experiment.indices(), expected_order=order)
    measurements = {}
    by_id = {}
    for run in data["runs"]:
        mode = run["mode"]
        rows = run["prompts"]
        records = []
        for name, raw in rows.items():
            s = raw["score"]
            if ("text_preview" in raw or not re.fullmatch("[0-9a-f]{64}", s.get("visible_sha256", ""))
                    or (s["truncated"] and raw["completion_tokens"] != experiment.numeric.CAP)):
                raise ValueError("missing visible digest or invalid finish")
            lengths = by_id.setdefault(name, raw["prompt_tokens"])
            if lengths != raw["prompt_tokens"]:
                raise ValueError("different input token count")
            records.append(geometry(raw, experiment.hooks.settings(mode)[1]))
        values = list(checked[mode].values())
        totals = {k: sum(x[k] for x in records) for k in records[0]}
        if (not mode.endswith("_short")) and not totals["wide"]:
            raise ValueError("ordinary schedule did not exercise any longer drafts")
        measurements[mode] = dict(**totals, questions=len(values), correct=sum(x["correct"] for x in values),
                                  truncated=sum(x["truncated"] for x in values),
                                  missing=sum(x["missing"] for x in values), tokens=sum(x["tokens"] for x in values))
    return measurements


def matches(a, b):
    """Compare one response in the usual and shortened schedules."""
    x, y = a["score"], b["score"]
    visible = x["visible_sha256"] == y["visible_sha256"]
    same = (visible and a["text_sha16"] == b["text_sha16"]
            and a["completion_tokens"] == b["completion_tokens"] and x["truncated"] == y["truncated"])
    parsed = x["prediction"] is not None and x["prediction"] == y["prediction"]
    if visible and x["prediction"] != y["prediction"]:
        raise ValueError("inconsistent scoring of identical visible answers")
    stopped = not x["truncated"] and not y["truncated"]
    return dict(match=same, both_stopped=stopped, stopped_match=stopped and same,
                stopped_visible_match=stopped and visible, stopped_numeric_match=stopped and parsed,
                both_correct=x["correct"] and y["correct"], changed_verdict=x["correct"] != y["correct"])


def traffic(usual, short, names):
    """Descriptive engine counters for the same set of requests in both runs.

    Includes prefill. The short and usual servers are separate, so deleting
    one pair from the totals cannot undo its effect on later cache contents.
    """
    if not names:
        return None
    totals = {}
    for label, arm in (("usual", usual), ("short", short)):
        rows = [arm[i] for i in names]
        hits = sum(r["moe_hits"] for r in rows)
        misses = sum(r["moe_misses"] for r in rows)
        totals[label] = dict(lookups=hits+misses, hits=hits, misses=misses,
                             calls=sum(r["mtp_cycles"] for r in rows),
                             tokens=sum(r["completion_tokens"] for r in rows))
    changes = [short[i]["moe_misses"]-usual[i]["moe_misses"] for i in names]
    delta = totals["short"]["misses"]-totals["usual"]["misses"]
    return dict(questions=len(names), **totals, miss_delta=delta,
                fewer=sum(v < 0 for v in changes), more=sum(v > 0 for v in changes),
                omit_one_delta=[delta-max(changes), delta-min(changes)] if len(names) > 1 else None)


def summarize(data, plan, *, partial=False):
    runs = validate(data, plan, partial=partial)
    out = dict(frozen=experiment.FROZEN, primary=plan["primary"], runs=runs, complete=data["complete"],
               evidence="Scored greedy generation on four fresh servers. Fixed order. No timing inference.")
    if not data["complete"]:
        return out
    pairs, counters = {}, {}
    arms = {r["mode"]: r["prompts"] for r in data["runs"]}
    both = {key: [] for key in ("call", "epoch")}
    for key in both:
        base, short = arms[key], arms[key+"_short"]
        rows = [matches(base[i], short[i]) for i in base]
        pairs[key] = {k: sum(x[k] for x in rows) for k in rows[0]}
        both[key] = [x["match"] for x in rows]
        matched = [i for i, match in zip(base, both[key]) if match]
        counters[key] = dict(all=traffic(base, short, list(base)), matched=traffic(base, short, matched))
    x, y = both.values()
    comparison = paired_counts(len(x), sum(x), sum(y),
                               sum(b and not a for a, b in zip(x, y)),
                               sum(a and not b for a, b in zip(x, y)))
    return dict(out, schedules=pairs, carry_vs_reset=comparison, engine_counters=counters,
                caveat="Question-level binomial intervals and paired tests assume independent questions. "
                       "Serving order and within-run cache state may induce dependence.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=experiment.OUTPUT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    report = summarize(json.loads(args.input.read_text()), experiment.read_plan(), partial=args.partial)
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")
