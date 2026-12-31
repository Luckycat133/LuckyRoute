#!/usr/bin/env python3
"""Replay source admission on static routing traces.

Only the third trace was excluded from coverage-rule design. All placement masks for one
scenario have exactly the same per-layer capacities. These are single-device
counts; no cross-device or physical transfer results are inferred.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text
from luckyroute.placement_transfer import rank_mask
from luckyroute.tie_transfer import screened_pool, tie_transfer, vetted_transfer
from scripts.replay_placement_transfer import (extract, CHUNK, COUNTS, PROBES, POLICY, WIDTH,
                                               PLACEMENT)

SECOND = ROOT / "artifacts/transfer_comparison.npz"
THIRD = ROOT / "artifacts/transfer_validation.npz"


def read_counts(path):
    with np.load(path, allow_pickle=False) as d:
        counts = d["counts"]
        if (counts.dtype != np.uint8 or counts.shape != (128, 40, 384) or d["width"].item() != WIDTH
                or d["chunk"].item() != CHUNK or counts.max() > CHUNK // WIDTH
                or not counts.any(axis=-1).all()):
            raise ValueError("expected 128 chunks with width-eight counts in every layer")
        return counts, str(d["route_sha256"])


def evaluate(train, probe, test, caps, source_blocks):
    vetted, cv, meta = vetted_transfer(train, probe, caps)
    methods = {"local": rank_mask(probe.sum(axis=0), caps), "source": rank_mask(train, caps),
               "pooled": cv, "vetted": vetted}
    for rule in ("prior", "agreement", "signed"):
        methods["tie_" + rule] = tie_transfer(train, probe, caps, rule=rule)[0]
    methods["screened"], gate = screened_pool(
        train, probe, caps, source_blocks=source_blocks, local_blocks=len(probe) * (CHUNK // WIDTH))
    methods["screened_cv"] = cv if gate["admitted"] else methods["local"]
    counts = {}
    for name, mask in methods.items():
        if not np.array_equal(mask.sum(axis=1), caps):
            raise AssertionError("capacity changed")
        counts[name] = int(test[:, ~mask].sum())
    return dict(meta, coverage_gate=gate, test_union=counts, changed_vs_local=int((vetted & ~methods["local"]).sum()))


def replay(second_path=SECOND, third_path=None):
    with np.load(PLACEMENT, allow_pickle=False) as d:
        meta = json.loads(str(d["info"]))
        source = d["train_counts"][:, meta["widths"].index(WIDTH)].sum(axis=0)
    first, first_id = read_counts(COUNTS)
    second, second_id = read_counts(second_path)
    if (first_id != meta["traces"]["external"]["route_ids_sha256_le_u32"] or first_id == second_id):
        raise ValueError("duplicate or unexpected routing sample")
    layers = json.loads(POLICY.read_text())["profiles"]["prefix"]["caps_050"]
    budgets = {"layered": layers, **{f"flat_{c}": [c]*40 for c in (128, 176, 240)}}
    pilot = first[:max(PROBES)//CHUNK].sum(axis=0)
    records = []
    targets = {"development": first, "comparison": second}
    hashes = {"development": first_id, "comparison": second_id}
    if third_path:
        third, third_id = read_counts(third_path)
        if third_id in hashes.values():
            raise ValueError("validation trace already used in design")
        targets["validation"] = third
        hashes["validation"] = third_id
    for split, target in targets.items():
        priors = {"historical": source, "rotated": np.roll(source, 192, axis=1)}
        if split != "development":
            priors.update({"same_domain": pilot, "same_domain_rotated": np.roll(pilot, 192, axis=1)})
        test = target[max(PROBES)//CHUNK:]
        for p in PROBES:
            probe = target[:p//CHUNK]
            for label, caps in budgets.items():
                for name, train in priors.items():
                    length = max(PROBES) if name.startswith("same_domain") else meta["traces"]["train"]["tokens"]
                    result = evaluate(train, probe, test, caps, length // WIDTH)
                    records.append(dict(split=split, layout=label, slots=sum(caps), pilot=p, prior=name, **result))
    return dict(evidence="CPU evaluation of fixed expert IDs with emulated residency",
                width=WIDTH, model="DeepSeek-V4.1", validation_chunk=CHUNK,
                pilot_sizes=list(PROBES), test_positions=6144, same_domain_source_positions=2048,
                historical_source_positions=meta["traces"]["train"]["tokens"],
                rule_design="First two traces used to design the coverage gate. Only validation is held out for this gate.",
                route_sha256=hashes, records=records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys", type=Path, help="Export second trace counts to a new path")
    ap.add_argument("--counts", type=Path, default=SECOND)
    ap.add_argument("--validation", type=Path, help="Independent final count archive")
    ap.add_argument("--validation-keys", type=Path, help="Export final trace to --validation before replay")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.keys:
        extract(args.keys, args.counts)
    if args.validation_keys:
        if not args.validation:
            ap.error("--validation-keys requires --validation")
        extract(args.validation_keys, args.validation)
    payload = json.dumps(replay(args.counts, args.validation), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
