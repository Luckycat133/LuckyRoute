#!/usr/bin/env python3
"""Compare pin priorities and allocate a shared protection budget on fixed traces."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import joint_allocator, pin_curve, pin_priority, uniform_reuse
from luckyroute._safety import atomic_write_text
from scripts import audit_epochs as audit, summarize_continuation as passages

POLICIES = {
    "visits_8": (8, 1, 1),
    "unpaid_8": (8, 0, 1),
    "weighted_8": (8, 1, 2),
    "visits_32": (32, 1, 1),
    "unpaid_32": (32, 0, 1),
    "weighted_32": (32, 1, 2),
}
BUDGETS = (6, 12, 24)
LIMIT = 48


def greedy_cost(curves, budget):
    """For the offline marginal gains only. Cross-check the exact DP."""
    gains = curves[:, :-1]-curves[:, 1:]
    if np.any(np.diff(gains, axis=1) > 0):
        raise ValueError("expected nonincreasing pin values")
    return int(curves[:, 0].sum()-np.sort(gains.ravel())[::-1][:budget].sum())


def allocate(curves, budget):
    """Exact integer DP. Earlier layers break ties across equal-cost choices."""
    layers, sizes = curves.shape
    tables = [[(p, 0., float(v), 0.) for p, v in enumerate(row)] for row in curves]
    picks, _ = joint_allocator.solve_generic_joint_allocation(
        tables, budget, 1., [layers-i for i in range(layers)], cap_bounds=(0, sizes-1))
    if sum(picks) != budget:
        raise AssertionError("incorrect pin budget")
    return np.array(picks)


def compare(losses, p, offline=False):
    n, layers, _ = losses.shape
    full = losses.sum(0)
    quota = layers*p
    i = np.arange(layers)
    best = allocate(full, quota)
    perfect_fit = int(full[i, best].sum())
    uniform = losses[:, :, p].sum(1)
    if perfect_fit > uniform.sum() or (offline and greedy_cost(full, quota) != perfect_fit):
        raise AssertionError("invalid pin budget baseline")
    # Leave one whole prompt or passage out, not one row or one layer.
    folds = [allocate(full-x, quota) for x in losses]
    held = [int(x[i, picked].sum()) for x, picked in zip(losses, folds)]
    return dict(flat=int(uniform.sum()), in_sample=perfect_fit, cross_fit=sum(held),
                wins=int((held < uniform).sum()), losses=int((held > uniform).sum()),
                per_group=(np.asarray(held)-uniform).tolist(), in_sample_limits=best.tolist())


def summarize(groups, hot):
    if (hot.sum(1).min() < LIMIT+audit.W*audit.cap.K or len(groups) < 2):
        raise ValueError("insufficient cache capacity or too few calibration groups")
    layers = len(hot)
    tables = {label: np.zeros((len(groups), layers, LIMIT+1), np.int64)
              for label in ["recency", "offline", *POLICIES]}
    random = [Fraction(0)]*(LIMIT+1)
    for g, (native, first) in enumerate(groups):
        if native.shape != first.shape or native.shape[1:] != (layers, audit.cap.K):
            raise ValueError("invalid list geometry")
        for layer, mask in enumerate(hot):
            trace = [(x[~mask[x]].tolist(), b[~mask[b]].tolist())
                     for x, b in zip(native[:, layer], first[:, layer])]
            sim = pin_curve.stack_curve(trace)
            opt = pin_curve.offline_curve(trace)
            reservoir = pin_priority.random_curve(trace)
            for p in range(LIMIT+1):
                random[p] += reservoir[min(p, len(sim)-1)]
            for label, target in tables.items():
                if label == "recency":
                    curve = sim
                elif label == "offline":
                    curve = opt
                else:
                    curve = pin_priority.priority_curve(trace, *POLICIES[label])
                if (len(curve) != len(sim) or curve[0] != opt[0] or curve[-1] != opt[-1]
                        or any(c < a for c, a in zip(curve, opt)) or any(a < b for a, b in zip(curve, curve[1:]))):
                    raise AssertionError("invalid priority curve")
                target[g, layer] = [curve[min(p, len(curve)-1)] for p in range(LIMIT+1)]
    data = {}
    for label, array in tables.items():
        data[label] = dict(curve=array.sum((0, 1)).tolist(),
                           allocation={str(p): compare(array, p, label == "offline") for p in BUDGETS})
    return dict(lengths=[len(x) for x, _ in groups], layers=layers, policies=data,
                random_expectation=[float(v) for v in random])


def generation(directory):
    groups = []
    masks = []

    def collect(name, calls, hot):
        groups.append(tuple(np.concatenate([getattr(c, key)[:c.kept] for c in calls])
                            for key in ("native", "first")))
        if masks and not np.array_equal(hot, masks[0]):
            raise AssertionError("different logical masks")
        masks.append(hot)
    audit.load(directory/"epochs_epoch.npz", "epoch", inspect_calls=collect)
    return summarize(groups, masks[0])


def text(report, archive, delta):
    masks = passages.quality.masks_and_penalties()[0]
    saved = passages.samples(json.loads(report.read_text()), archive, masks)
    native, first = [], []
    for keys, _, mask in saved:
        # The stored native top k and resident top k suffice for a
        # nonnegative uniform penalty. Break ties by smaller ID.
        k = passages.exp.K
        native.append(np.argsort(-keys, axis=1, kind="stable")[:, :k])
        first.append(uniform_reuse.select_uniform(keys, mask, k, delta, 1))
    groups = list(zip(*(np.split(np.stack(rows, 1), passages.exp.SPANS)
                        for rows in (native, first))))
    return summarize(groups, masks)


def run(directory=audit.live.DEFAULT_DIR, report=passages.exp.REPORT, archive=passages.exp.ARCHIVE):
    delta = audit.live.trial.UNIFORM_DELTA
    return dict(scope="CPU replay with fixed lists. Omitted native IDs only, no timings or model losses. "
                      "Each group starts empty. Leave-one-group-out allocation, 0 to 48 pins per layer.",
                policies=POLICIES, uniform_penalty=delta,
                generation=generation(directory), passages=text(report, archive, delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=audit.live.DEFAULT_DIR)
    parser.add_argument("--report", type=Path, default=passages.exp.REPORT)
    parser.add_argument("--archive", type=Path, default=passages.exp.ARCHIVE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(run(args.directory, args.report, args.archive), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")

