#!/usr/bin/env python3
"""Audit a TV load floor and a causal subset policy on anonymized CPU blocks."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute import mixture_oracle as oracle
from luckyroute._safety import atomic_write_text
from scripts.replay_verification import masks_and_penalties, mass_threshold

ARCHIVE = ROOT / "artifacts" / "mixture_choices.npz"
REFERENCE = ROOT / "benchmarks/results/verification_independent.json"
K, WIDTH = 6, 8


def anonymize(exact, hot):
    """Number cold IDs by first appearance separately in each block. Zero is resident."""
    ids = np.where(hot[exact], -1, exact)
    local = []
    for block in ids.reshape(-1, WIDTH*K).tolist():
        names = {-1: 0}
        local.append([names.setdefault(e, len(names)) for e in block])
    return np.array(local, dtype=np.uint8).reshape(exact.shape)


def extract(capture, archive, reference):
    keys, scores = [np.load(capture / f"{name}.npy", mmap_mode="r") for name in ("keys", "scores")]
    if (keys.shape != (40, 8192, 384) or scores.shape != keys.shape
            or keys.dtype != np.float32 or scores.dtype != np.float32):
        raise ValueError("expected the full primary gate capture")
    hot = masks_and_penalties()[0]
    digest, gates = hashlib.sha256(), hashlib.sha256()
    rows, lower, weak, ranked = [], [], [], []
    for z, g, h in zip(keys, scores, hot):
        digest.update(h.tobytes())
        digest.update(z.tobytes())
        gates.update(g.tobytes())
        if not np.isfinite(z).all() or not np.any(g):
            raise ValueError("invalid gate inputs")
        exact = np.argsort(-z, kind="stable")[:, :K]
        available = h & (z > -9000)
        np.put_along_axis(available, exact, False, axis=1)
        if (available.sum(axis=1) < K).any():
            raise ValueError("need k usable resident substitutes")
        # The minimum-mass list is a feasibility witness only.
        light = np.partition(np.where(available, g, np.inf), K-1)[:, :K]
        best = np.argsort(np.where(available, -z, np.inf), kind="stable")[:, :K]
        args = exact, g, h, mass_threshold()
        rows.append(anonymize(exact, h))
        lower.append(oracle.eligibility(*args))
        weak.append(oracle.eligibility(*args, spare_scores=np.sort(light)))
        ranked.append(oracle.eligibility(*args, spare_scores=np.take_along_axis(g, best, axis=1)))
    if digest.hexdigest() != reference["keys_and_masks_sha256"]:
        raise ValueError("different source trace")
    with archive.open("xb") as f:
        np.savez_compressed(f, ids=rows, lower=lower, weak=weak, ranked=ranked, tau=mass_threshold(),
                            keys_and_masks_sha256=digest.hexdigest(), scores_sha256=gates.hexdigest())


def block_counts(ids, lower, weak, ranked):
    """Compare costs only at identical inputs and block boundaries."""
    lookup = [0] + [1 << i for i in range(K * WIDTH)]
    groups = [[], [], []]
    paid = serial = parallel = original = 0
    for row, words in zip(ids, zip(lower, weak, ranked)):
        ranks = [lookup[i] for i in row]
        if len({m for m in ranks if m}) != sum(m > 0 for m in ranks):
            raise ValueError("duplicate cold ID")
        for group, word in zip(groups, words):
            options = oracle.choices(ranks, word)
            group.append([mask for mask, _ in options])
        keep, code = oracle.greedy_subset(ranks, options, paid)
        if not (words[-1] >> code) & 1:
            raise ValueError("non-monotone family")
        paid |= keep
        # Drop low-key uncharged cold originals while the ranked fill is feasible.
        def ordered(free):
            dropped = 0
            chosen = free
            for j, expert in enumerate(reversed(ranks)):
                if expert and not free & expert:
                    trial = dropped | (1 << j)
                    if (words[-1] >> trial) & 1:
                        dropped = trial
                    else:
                        chosen |= expert
                        break
            return chosen | sum(m for j, m in enumerate(reversed(ranks)) if not dropped & (1 << j))
        serial = ordered(serial)
        parallel |= ordered(0)
        original |= sum(ranks)
        if serial & ~parallel:
            raise ValueError("prefix containment failed")
    lo, hi, fixed = [oracle.minimum_union(group) for group in groups]
    subset, seq, par, full = [bin(m).count("1") for m in (paid, serial, parallel, original)]
    if not lo <= hi <= fixed <= min(subset, seq) <= max(subset, seq) <= full:
        raise ValueError("contradictory bounds")
    return dict(lower=lo, feasible=hi, ranked_optimum=fixed, subset=subset, sequential=seq, parallel=par,
                exact=full, unresolved=int(lo != hi), subset_better=int(subset < seq),
                subset_worse=int(subset > seq), blocks=1)


def audit(archive, reference):
    with np.load(archive, allow_pickle=False) as a:
        ids = a["ids"]
        tables = [a[k] for k in ("lower", "weak", "ranked")]
        if (ids.shape != (40, 8192, K) or ids.dtype != np.uint8 or ids.max() > K*WIDTH
                or any(t.shape != ids.shape[:2] or t.dtype != np.uint64 for t in tables)
                or str(a["keys_and_masks_sha256"]) != reference["keys_and_masks_sha256"]
                or float(a["tau"]) != mass_threshold() or float(a["tau"]) != reference["mass_threshold"]
                or (tables[2] & ~tables[1]).any() or (tables[1] & ~tables[0]).any()):
            raise ValueError("invalid archive geometry, trace or nesting")
        scores_sha = str(a["scores_sha256"])
    data = [ids.reshape(-1, WIDTH, K).tolist()] + [t.reshape(-1, WIDTH).tolist() for t in tables]
    totals = Counter()
    for block in zip(*data):
        totals.update(block_counts(*block))
    if totals["exact"] != reference["widths"][str(WIDTH)]["unpenalized"]["cold_union"]:
        raise ValueError("unexpected original union")
    return dict(evidence="CPU replay at original keys, static source mask, double-precision TV comparisons",
                keys_and_masks_sha256=reference["keys_and_masks_sha256"], scores_sha256=scores_sha,
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                width=WIDTH, k=K, tau=mass_threshold(), counts=dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--capture", type=Path, help="Create a new anonymous archive from private exact inputs")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    ref = json.loads(REFERENCE.read_text())
    if args.capture:
        extract(args.capture, args.archive, ref)
    result = json.dumps(audit(args.archive, ref), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, result)
    else:
        print(result, end="")
