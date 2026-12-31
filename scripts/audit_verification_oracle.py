#!/usr/bin/env python3
"""Resolve prefix-union gaps from exported anonymous row constraints on CPU."""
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
from luckyroute.verification import required_cold, rerank_blocks
from luckyroute.verification_oracle import compress, solve
from scripts.replay_verification import first_pass, masks_and_penalties


RESIDUAL = ROOT / "artifacts" / "verification_residual.json"
REFERENCE = ROOT / "benchmarks" / "results" / "verification_independent.json"


def extract(keys_path, reference):
    """Keep only blocks with a nonzero gap. Drop token, layer and expert IDs."""
    keys = np.load(keys_path, mmap_mode="r", allow_pickle=False)
    if keys.shape != (40, reference["positions"], 384) or keys.dtype != np.float32:
        raise ValueError("wrong shape or type of captured keys")
    masks, penalties, scales = masks_and_penalties()
    k = reference["top_k"]
    digest = hashlib.sha256()
    out = {w: dict(required=0, online=0, gaps=[]) for w in reference["widths"]}
    for raw, hot, pen, scale in zip(keys, masks, penalties, scales):
        digest.update(hot.tobytes())
        digest.update(raw.tobytes())
        first = first_pass(raw, pen, scale, k)
        for w, totals in out.items():
            x, ids = raw.reshape(-1, int(w), len(hot)), first.reshape(-1, int(w), k)
            required = required_cold(x, ids, hot, prefix=True)
            feasible = rerank_blocks(x, ids, hot, "minimum")
            chosen = np.zeros(x.shape, dtype=bool)
            np.put_along_axis(chosen, feasible, True, axis=-1)
            used = chosen.any(axis=1) & ~hot
            if (required & ~used).any():
                raise AssertionError("minimum policy violates a witness")
            totals["required"] += int(required.sum())
            totals["online"] += int(used.sum())
            for i in np.flatnonzero((used & ~required).any(axis=1)):
                totals["gaps"].append(compress(x[i], ids[i], hot, required[i], feasible[i]))
    if digest.hexdigest() != reference["keys_and_masks_sha256"]:
        raise ValueError("external key digest mismatch")
    return {"keys_and_masks_sha256": digest.hexdigest(), "widths": out}


def audit(archive, reference):
    results = {}
    if (archive["keys_and_masks_sha256"] != reference["keys_and_masks_sha256"]
            or archive["widths"].keys() != reference["widths"].keys()):
        raise ValueError("incompatible reference")
    for w, data in archive["widths"].items():
        ref = reference["widths"][w]
        forced, online = data["required"], data["online"]
        gaps = data["gaps"]
        if (forced != ref["prefix"]["necessary_cold"] or online != ref["minimum"]["cold_union"]
                or online - forced != sum(len(p["witness"]) for p in gaps)
                or any(not p["witness"] or p["k"] != reference["top_k"] for p in gaps)):
            raise ValueError("residual totals disagree with replay")
        checks = [solve(p) for p in gaps]
        fixed = forced - sum(p["base"] for p in gaps)
        low, high = (fixed + sum(r[name] for r in checks) for name in ["lower", "upper"])
        if not 0 <= fixed <= forced <= low <= high <= online:
            raise AssertionError("inconsistent bounds")
        results[w] = dict(blocks=reference["positions"] * reference["layers"] // int(w),
                          gaps=len(gaps), unresolved=sum(r["lower"] != r["upper"] for r in checks),
                          tested_subsets=sum(r["examined"] for r in checks),
                          necessary=forced, offline_lower=low, offline_upper=high, causal=online)
    return {
        "evidence": "CPU fixed-key replay, per-row first-pass floors, prefix eligibility. "
                    "Offline choice of the union may inspect future rows. No serving claims.",
        "keys_and_masks_sha256": archive["keys_and_masks_sha256"], "widths": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keys", type=Path, help="Export constraints from private keys to a fresh archive")
    p.add_argument("--archive", type=Path, default=RESIDUAL)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    reference = json.loads(args.reference.read_text())
    if args.keys:
        if args.archive.exists():
            raise FileExistsError(args.archive)
        archive = extract(args.keys, reference)
        audit(archive, reference)
        with args.archive.open("x") as stream:
            json.dump(archive, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    result = audit(json.loads(args.archive.read_text()), reference)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, output)
    else:
        print(output, end="")
