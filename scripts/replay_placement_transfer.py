#!/usr/bin/env python3
"""CPU placement transfer with a disjoint, common evaluation suffix.

Use --export with --keys once to publish only 64-position count summaries.
No timing, quality estimates or changes to the active cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute._safety import atomic_write_text
from luckyroute.block_placement import block_counts
from luckyroute.placement_transfer import rank_mask, transfer
from scripts.replay_block_placement import _key_routes

PLACEMENT = ROOT / "artifacts/placement_counts.npz"
COUNTS = ROOT / "artifacts/transfer_counts.npz"
POLICY = ROOT / "artifacts/verification_policy.json"
CHUNK = 64
WIDTH = 8
SHAPE = (40, 8192, 384)
PROBES = (128, 512, 2048)


def extract(keys_path, output):
    keys = np.load(keys_path, mmap_mode="r", allow_pickle=False)
    if keys.shape != SHAPE or keys.dtype.kind != "f":
        raise ValueError("expected the independent 8192-position forward trace")
    layers, length, experts = SHAPE
    groups = length // CHUNK
    counts = np.zeros((groups, layers, experts), dtype=np.uint8)
    digest = hashlib.sha256()
    for layer in range(layers):
        ids = _key_routes(keys[layer], 6)
        digest.update(ids.astype("<u4", copy=False).tobytes())
        for i, rows in enumerate(np.split(ids, groups)):
            counts[i, layer] = block_counts(rows, experts, WIDTH)
    with output.open("xb") as stream:
        np.savez_compressed(stream, counts=counts, route_sha256=digest.hexdigest(),
                            chunk=CHUNK, width=WIDTH)


def measure(source, observed, test, caps):
    """Fit on prologue only. Charge each held-out union against the final mask."""
    mask, w, cv = transfer(source, observed, caps)
    local = rank_mask(observed.sum(axis=0), caps)
    prior = rank_mask(source, caps)
    if not np.array_equal(mask.sum(axis=1), caps):
        raise AssertionError("slot budget changed")

    def heldout(layout):
        return int(test[:, ~layout].sum())

    return {
        "selected_prior_weight": w,
        "validation_cold_union": {str(k): v for k, v in cv.items()},
        "test_cold_union": {"local": heldout(local), "prior": heldout(prior), "selected": heldout(mask)},
        "test_by_span_selected": [int(span[~mask].sum()) for span in test],
        "changed_slots_vs_local": int((mask & ~local).sum()),
    }


def replay(counts_path=COUNTS):
    with np.load(counts_path, allow_pickle=False) as a:
        counts = a["counts"]
        digest = str(a["route_sha256"].item())
        if (a["width"].item() != WIDTH or a["chunk"].item() != CHUNK
                or counts.shape != (SHAPE[1] // CHUNK, SHAPE[0], SHAPE[2])
                or counts.dtype != np.uint8 or counts.max() > CHUNK // WIDTH):
            raise ValueError("wrong local count archive")
    with np.load(PLACEMENT, allow_pickle=False) as a:
        info = json.loads(a["info"].item())
        if info["traces"]["external"]["route_ids_sha256_le_u32"] != digest:
            raise ValueError("route identity mismatch")
        idx = info["widths"].index(WIDTH)
        if not np.array_equal(counts.sum(axis=0), a["external_counts"][0, idx]):
            raise ValueError("external counts disagree")
        source = a["train_counts"][:, idx].sum(axis=0)
    test = counts[max(PROBES)//CHUNK:].reshape(12, 512//CHUNK, 40, 384).sum(axis=1)
    caps = json.loads(POLICY.read_text())["profiles"]["prefix"]["caps_050"]
    scenarios = {"uniform_128": [128] * 40, "uniform_176": [176] * 40,
                 "uniform_240": [240] * 40, "layered": caps}
    results = {}
    for name, budget in scenarios.items():
        results[name] = {"slots": sum(budget), "probes": {}}
        for p in PROBES:
            local = counts[:p//CHUNK]
            results[name]["probes"][str(p)] = {
                "aligned": measure(source, local, test, budget),
                "misaligned": measure(np.roll(source, 192, axis=1), local, test, budget),
            }
    return {
        "evidence": "CPU replay. Static placements, equal-cost misses and emulated slot budgets only.",
        "model": "DeepSeek-V4.1", "layers": 40, "width": WIDTH, "chunk": CHUNK,
        "source_positions": info["traces"]["train"]["tokens"],
        "source_route_sha256": info["traces"]["train"]["route_ids_sha256_le_u32"],
        "local_route_sha256": digest, "test_start": max(PROBES), "test_positions": 6144,
        "protocol": "Transfer weight minimizes leave-one-chunk-out cold unions on a prefix. "
                    "Ties prefer lower weight. Synthetic mismatch shifts source IDs by 192. "
                    "All probes use the same final 12 spans. No live adaptation or model rerouting.",
        "layouts": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keys", type=Path, help="Private gate keys for count export")
    ap.add_argument("--export", type=Path, help="New aggregate archive path")
    ap.add_argument("--counts", type=Path, default=COUNTS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if bool(args.keys) != bool(args.export):
        ap.error("use --keys with --export")
    if args.export:
        extract(args.keys, args.export)
    output = json.dumps(replay(args.export or args.counts), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
