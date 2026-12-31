#!/usr/bin/env python3
"""Drop the unretained suffix of real verifier calls, holding scores fixed.

This replays counterfactual routing at the observed layer inputs. It does
not roll out an alternative target, recompute acceptance or time the model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import rejection_audit as audit
from luckyroute._safety import atomic_write_text
from scripts import capture_suffix_calls as cap


def verify_metadata(info, pilot):
    current, prompts, _ = cap.suite.build_plan()
    current.pop("rounds")
    current.pop("order")
    if pilot:
        current["items"] = current["items"][:2]
        prompts = prompts[:2]
    saved = info["runtime"]
    files = current.pop("sha256")
    if (any(saved.get(k) != v for k, v in current.items())
            or any(saved["sha256"].get(k) != v for k, v in files.items())
            or any(info["observer"].get(p.name) != cap.numeric.digest(p.read_bytes()) for p in
                   (Path(cap.__file__), Path(cap.suite.__file__)))
            or any(not re.fullmatch("[a-f0-9]{64}", info["observer"].get(k, ""))
                   for k in ("batch_generator.py", "mtp.py"))
            or info["profile"] != cap.ARM or info["profile_verified"] is not True
            or info["pilot"] is not pilot or len(info["requests"]) != len(prompts)):
        raise ValueError("capture, profile, inputs or version differ")
    return prompts


def analyze(records, data):
    n, groups = 0, []
    for i, row in enumerate(records):
        if len(row["calls"]) != 1:
            raise ValueError("expected exactly one target per cycle")
        width, retained = row["calls"][0], row["kept"]
        if (not all(type(u) is int for u in (width, retained, row["step"], row["reject"], row["advance"]))
                or row["step"] != i or not 1 <= retained <= width <= cap.WIDTH
                or row["reject"] not in (0, 1) or type(row["sized"]) is not bool
                or (not row["sized"] and row["reject"] != int(retained < width))
                or row["advance"] not in (retained, retained+1)):
            raise ValueError(f"invalid acceptance or KV advance at cycle {i}: {row}")
        ids = data[:, n:n+width]
        if ids.shape != (3, width, cap.LAYERS, cap.K):
            raise ValueError("incomplete gate capture")
        groups.append(dict(**audit.compare(*ids, retained), reject=row["reject"],
                           sized=row["sized"], extra_kv=row["advance"]-retained))
        n += width
    return groups, n


def totals(rows):
    counts = {k: sum(g[k] for g in rows) for k in
              ("width", "accepted", "reject", "changed_layer_rows", "changed_positions",
               "all_vs_prefix_layer_rows", "all_vs_prefix_positions", "sized", "extra_kv")}
    truncated = [g for g in rows if g["width"] > g["accepted"]]
    counts.update(cycles=len(rows), unretained_inputs=counts["width"]-counts["accepted"],
                  checked_layer_rows=counts["width"]*cap.LAYERS, shortened_calls=len(truncated),
                  shortened_retained=sum(g["accepted"] for g in truncated),
                  changed_calls=sum(g["changed_positions"] > 0 for g in truncated),
                  changed_last=sum(g["changed_last_layers"] > 0 for g in truncated),
                  causal_changes=0,
                  width_histogram=dict(sorted(Counter(g["width"] for g in rows).items())))
    return counts


def summarize(archive=cap.ARCHIVE, pilot=False):
    with np.load(archive, allow_pickle=False) as saved:
        info, raw = json.loads(str(saved["info"])), saved["shortlists"]
    prompts = verify_metadata(info, pilot)
    if (raw.dtype != np.uint16 or raw.ndim != 4 or raw.shape[0] != 3 or not raw.size
            or raw.shape[2:] != (cap.LAYERS, cap.K) or raw.max() >= cap.EXPERTS):
        raise ValueError("invalid packed IDs")
    offset = ordinal = 0
    rows, items = [], {}
    for p, request in zip(prompts, info["requests"]):
        count, emitted = request["mtp_cycles"], request["mtp_tokens"]
        if (type(count) is not int or count < 1 or request["measured"] is not p.measured
                or type(emitted) is not int or not 0 < request["completion_tokens"] <= p.max_tokens
                or emitted-request["completion_tokens"] not in (0, 1)):
            raise ValueError(f"inconsistent server counters for {p.name}")
        part = info["cycles"][ordinal:ordinal+count]
        if len(part) != count:
            raise ValueError("missing verifier cycle")
        checked, n = analyze(part, raw[:, offset:])
        total = totals(checked)
        # A length/stop condition may truncate the final emission queue.
        if not 0 <= total["accepted"] + 1-emitted < checked[-1]["accepted"]:
            raise ValueError(f"inconsistent final output queue for {p.name}")
        if p.measured:
            rows.extend(checked)
            items[p.name] = total
        offset += n
        ordinal += count
    if len(info["cycles"]) != ordinal or offset != raw.shape[1]:
        raise ValueError("unaccounted cycles or shortlist positions")
    return dict(scope="CPU shortlist replay on instrumented live Uniform + reuse calls. "
                      "Hold layer inputs and masks fixed. Exclude warm-up from reported totals. "
                      "Retained positions include the anchor before queue truncation. "
                      "No alternative logits, acceptance or timings measured.",
                pilot=pilot, prompts=items, total=totals(rows),
                rejection_only=totals([r for r in rows if r["reject"]]),
                changed_by_layer=np.sum([r["changed_by_layer"] for r in rows], axis=0).tolist(),
                sha256={p.name: cap.numeric.digest(p.read_bytes()) for p in
                        (archive, Path(audit.__file__), Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=cap.ARCHIVE)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(summarize(args.archive, args.pilot), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

