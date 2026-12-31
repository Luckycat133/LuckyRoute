#!/usr/bin/env python3
"""Empirically match the sequential rule without assuming a monotone load curve."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute import mass_guard, paid_guard
from scripts import match_verification as fit
from scripts.replay_verification import masks_and_penalties

SWEEP = ROOT / "artifacts/paid_sweep.json"


def calibrate(capture, output):
    m = fit.read()["mass_guard"]
    keys, scores = [np.load(capture / f"{k}.npy", mmap_mode="r")[:, :fit.SPAN*fit.N_FIT]
                    for k in ("keys", "scores")]
    digest = hashlib.sha256()
    limits = [i / 1000 for i in range(150, 236)] + [m["tau"]]
    counts = np.zeros(len(limits), dtype=np.int64)
    for z, g, hot in zip(keys, scores, masks_and_penalties()[0]):
        digest.update(z.tobytes())
        digest.update(g.tobytes())
        curve = mass_guard.frontier(z, g, hot, fit.K)
        for i, tau in enumerate(limits):
            mask = paid_guard._paid_mask(curve, g, hot, tau, fit.WIDTH)
            counts[i] += (mask.reshape(-1, fit.WIDTH, len(hot)).any(axis=1) & ~hot).sum()
    with np.load(fit.ARTIFACT, allow_pickle=False) as data:
        if digest.hexdigest() != str(data["keys_scores_sha256"]):
            raise ValueError("wrong key set")
    result = dict(keys_scores_sha256=digest.hexdigest(), target=m["union"], width=fit.WIDTH,
                  pilot_positions=fit.SPAN*fit.N_FIT, limits=limits, cold_union=counts.tolist())
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def read(path=SWEEP):
    table = json.loads(path.read_text())
    candidates, counts, target = table["limits"], table["cold_union"], table["target"]
    if (len(counts) != len(candidates) or not counts or candidates != sorted(set(candidates))
            or not 0 <= candidates[0] <= candidates[-1] < 1 or min(counts) < 0
            or target != fit.read()["mass_guard"]["union"]):
        raise ValueError("invalid sweep")
    i = min(range(len(counts)), key=lambda j: abs(counts[j] - target))
    return {"tau": candidates[i], "union": counts[i], "target": target}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--archive", type=Path, default=SWEEP)
    args = p.parse_args()
    if args.capture:
        calibrate(args.capture, args.archive)
    print(read(args.archive))
