#!/usr/bin/env python3
"""Static width-eight transfer, including partially mismatched count sources.

The earlier validation trace revealed a weakness of pooling after screening.
The confirmation trace is evaluated only after fixing the comparisons below.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.placement_transfer import rank_mask
from luckyroute.tie_transfer import screened_pool, screened_transfer
from scripts.bench_numeric import PILOT, read_pilot
from scripts.replay_transfer_guard import (CHUNK, COUNTS, PLACEMENT, POLICY, PROBES, SECOND, THIRD,
                                           WIDTH, read_counts)

CONFIRMATION = ROOT / "artifacts/transfer_confirmation.npz"
LAYOUT = tuple(json.loads(POLICY.read_text())["profiles"]["prefix"]["caps_050"])
STEPS = (0, 4, 8, 12, 16, 20, 24, 28, 32)
PILOT_CHUNKS = 32


def priors():
    sample, _ = read_counts(COUNTS)
    source = sample[:PILOT_CHUNKS]
    for n in STEPS:
        rotated = np.roll(source[:n].sum(axis=0), 192, axis=1)
        yield f"rotate_{n}", rotated + source[n:].sum(axis=0), PILOT_CHUNKS * CHUNK // WIDTH
    with np.load(PLACEMENT, allow_pickle=False) as archive:
        meta = json.loads(str(archive["info"]))
        historical = archive["train_counts"][:, meta["widths"].index(WIDTH)].sum(axis=0)
        yield "historical", historical, meta["traces"]["train"]["tokens"] // WIDTH
    observed, _, _ = read_pilot()
    with np.load(PILOT, allow_pickle=False) as archive:
        # Variable-width live gate calls, included only as a different source.
        yield "arithmetic", observed, int(archive["widths"].sum())


def candidates(src, nblocks, probe):
    """Receive only the prologue. Never consult any rows of the evaluation suffix."""
    sizes = dict(source_blocks=nblocks, local_blocks=len(probe)*CHUNK//WIDTH)
    chosen, decision = screened_transfer(src, probe, LAYOUT, **sizes)
    gated, _ = screened_pool(src, probe, LAYOUT, **sizes)
    counts = probe.sum(axis=0)
    return dict(local=rank_mask(counts, LAYOUT), source=rank_mask(src, LAYOUT),
                raw=rank_mask(src+counts, LAYOUT), screened=gated, selected=chosen), decision


def evaluate(target):
    counts, route_hash = read_counts(target)
    prior_ids = {read_counts(p)[1] for p in (COUNTS, SECOND, THIRD) if p != target}
    if route_hash in prior_ids:
        raise ValueError("unexpected or duplicate trace")
    prologue, tail = np.split(counts, [PILOT_CHUNKS])
    if len(tail) * CHUNK != 6144:
        raise ValueError("unexpected scoring geometry")
    test = tail.sum(axis=0)
    rows = []
    for name, src, blocks in priors():
        for n in PROBES:
            layouts, decision = candidates(src, blocks, prologue[:n//CHUNK])
            scores = {k: int(test[~mask].sum()) for k, mask in layouts.items()}
            if any(tuple(mask.sum(axis=1)) != LAYOUT for mask in layouts.values()):
                raise ValueError("changed capacities")
            rows.append(dict(prior=name, pilot=n, source_blocks=blocks, decision=decision,
                             cold_union=scores))
    summary = {}
    for policy in ("source", "raw", "screened", "selected"):
        ratios = [r["cold_union"][policy] / r["cold_union"]["local"] - 1. for r in rows]
        summary[policy] = dict(better=sum(x<0 for x in ratios), worse=sum(x>0 for x in ratios),
                               equal=sum(x==0 for x in ratios), min_change=min(ratios), max_change=max(ratios))
    return dict(route_sha256=route_hash, summary=summary, records=rows)


def replay(confirmation=CONFIRMATION):
    data = dict(evidence="CPU replay, fixed native routes and logical masks. No physical movement or quality inference.",
                scope="The rotation changes an increasing prefix of the source, not the target.",
                model="DeepSeek-V4.1", width=WIDTH, slots=sum(LAYOUT), positions_scored=6144,
                design=evaluate(THIRD))
    if confirmation:
        data["confirmation"] = evaluate(confirmation)
    paths = [COUNTS, THIRD, PLACEMENT, POLICY, PILOT] + ([confirmation] if confirmation else [])
    data["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design-only", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = replay(None if args.design_only else CONFIRMATION)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
