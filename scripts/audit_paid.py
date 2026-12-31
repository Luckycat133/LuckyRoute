#!/usr/bin/env python3
"""Compare prefix policies at identical gate inputs and local mixture ceilings."""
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
from luckyroute import mass_guard
from luckyroute._safety import atomic_write_text
from luckyroute.paid_guard import select_paid
from scripts.replay_verification import masks_and_penalties, mass_threshold


def compare(z, g, hot, k, width, threshold):
    curve = mass_guard.frontier(z, g, hot, k)
    parallel = mass_guard.select(z, curve, threshold, width)
    serial = select_paid(z, g, hot, k, threshold, width)
    total = np.take_along_axis(g, curve.exact, axis=1).astype(np.float64)
    ans = Counter()
    visible = None
    for name, ids in (("parallel", parallel), ("paid", serial)):
        prefix = mass_guard.visible_prefix(ids, len(hot), width) & ~hot
        if visible is not None and (prefix & ~visible).any():
            raise AssertionError("new charge outside parallel prefix")
        visible = prefix
        overlap = np.take_along_axis(mass_guard.membership(ids, len(hot)), curve.exact, axis=1)
        choice_mass = np.take_along_axis(g, ids, axis=1).sum(axis=1, dtype=np.float64)
        common = np.sum(total * overlap, axis=1)
        denom = np.maximum(total.sum(axis=1), choice_mass)
        tv = 1. - np.divide(common, denom, out=np.ones_like(common), where=denom > 0.)
        if np.any(tv > threshold + 2e-6):
            raise AssertionError("TV limit exceeded")
        gap = (np.take_along_axis(z, curve.exact, axis=1).sum(axis=1, dtype=np.float64)
               - np.take_along_axis(z, ids, axis=1).sum(axis=1, dtype=np.float64))
        ans[name + "_union"] = int(prefix[width-1::width].sum())
        ans[name + "_assignments"] = int((~hot[ids]).sum())
        ans[name + "_tv_sum"] = float(tv.sum())
        ans[name + "_regret"] = float(gap.sum())
    ans["changed"] = int(np.any(serial != parallel, axis=1).sum())
    return ans


def run(capture, widths, *, local=False):
    masks = masks_and_penalties()[0]
    if local:
        from benchmarks.matched_quality import local_layouts
        masks = local_layouts()["block"][0]
    keys, scores = [np.load(capture / f"{k}.npy", mmap_mode="r") for k in ("keys", "scores")]
    if (keys.shape != (40, 8192, 384) or scores.shape != keys.shape or keys.dtype != np.float32
            or scores.dtype != np.float32 or not widths or len(set(widths)) != len(widths)
            or any(w < 1 or w > 16 or 512 % w for w in widths)):
        raise ValueError("expected complete spans, float32 gates and compatible widths")
    tau = mass_threshold()
    counts = {str(w): Counter() for w in widths}
    digest = hashlib.sha256()
    for hot, z, g in zip(masks, keys, scores):
        digest.update(hot.tobytes())
        digest.update(z.tobytes())
        if not g.any():
            raise ValueError("missing scores")
        for w in widths:
            counts[str(w)].update(compare(z, g, hot, 6, w, tau))
    result = {}
    for w, count in counts.items():
        sums = dict(count)
        for name in ("parallel", "paid"):
            sums[name + "_mean_tv"] = sums.pop(name + "_tv_sum") / (40 * 8192)
        result[w] = sums
    return dict(evidence="CPU replay on fixed exact keys and mixture scores with static masks",
                masks="local block" if local else "source tokens", rows=40*8192,
                keys_and_masks_sha256=digest.hexdigest(), tv_limit=tau, widths=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True, help="Private gate arrays from a teacher run")
    p.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--local", action="store_true", help="Use local block ranks only on the second trace")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = run(args.capture, args.widths, local=args.local)
    atomic_write_text(args.out, json.dumps(result, indent=2, allow_nan=False) + "\n")
