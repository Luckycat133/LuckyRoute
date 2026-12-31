#!/usr/bin/env python3
"""All sequential admission costs on fixed verifier inputs, including reversals.

The public archive retains only local equality labels of native cold experts
and two ordered mixing-score lists. No full keys, expert weights or text
are needed by the CPU audit. Changing the ceiling does not generate logits.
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

from luckyroute import mass_guard, paid_curve, paid_guard
from luckyroute._safety import atomic_write_text
from scripts import calibrate_paid as pilot, replay_priced as trial, summarize_continuation as other

ARCHIVE = ROOT/"artifacts/paid_curve_inputs.npz"
PRIMARY = ROOT/"benchmarks/results/paid_primary.json"
W, K, N = pilot.fit.WIDTH, pilot.fit.K, pilot.fit.SPAN*pilot.fit.N_FIT
PAD = 255


def compact(keys, scores, resident):
    """Rename cold IDs within each block, retaining only their equality."""
    front = mass_guard.frontier(keys, scores, resident, K)
    valid = np.arange(K) < front.count
    codes = np.where(valid, front.cold, len(resident))
    local = np.full(codes.shape, PAD, dtype=np.uint8)
    for block, out in zip(codes.reshape(-1, W*K), local.reshape(-1, W*K)):
        mask = block < len(resident)
        out[mask] = np.unique(block[mask], return_inverse=True)[1]
    cold = np.where(valid, np.take_along_axis(scores, front.cold, 1), 0.)
    return local, cold, np.take_along_axis(scores, front.hot, 1)


def restore(local, cold, hot):
    """Order cold before resident IDs. Only the within-class orders matter."""
    if (local.shape != cold.shape or cold.shape != hot.shape or local.ndim != 2
            or local.shape[1] != K or not len(local) or len(local) % W or local.dtype != np.uint8
            or any(a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 for a in (cold, hot))):
        raise ValueError("invalid curve archive")
    valid = local != PAD
    order = np.sort(local, axis=1)
    if (np.any(local[valid] >= W*K) or np.any(cold[~valid]) or np.any(valid[:, 1:] & ~valid[:, :-1])
            or np.any((order[:, 1:] != PAD) & (order[:, 1:] == order[:, :-1]))):
        raise ValueError("invalid local identity or padding")
    resident = np.arange(W*K+K) >= W*K
    keys = np.zeros((len(local), len(resident)), dtype=np.float32)
    scores = np.zeros_like(keys)
    keys[:, -K:] = np.arange(K, 0, -1)
    scores[:, -K:] = hot
    row, rank = np.nonzero(valid)
    keys[row, local[valid]] = 2*K-rank
    scores[row, local[valid]] = cold[valid]
    return keys, scores, resident


def export(folder, path):
    arrays = [np.load(folder/(name+".npy"), mmap_mode="r", allow_pickle=False) for name in ("keys", "scores")]
    if any(a.shape != (40, 8192, 384) or a.dtype != np.float32 for a in arrays):
        raise ValueError("expected the original sixteen-span gate capture")
    signature, prefix = hashlib.sha256(), hashlib.sha256()
    out = []
    for mask, z, g in zip(trial.quality.masks_and_penalties()[0], *arrays):
        signature.update(mask.tobytes())
        signature.update(z.tobytes())
        prefix.update(z[:N].tobytes())
        prefix.update(g[:N].tobytes())
        packed = compact(z, g, mask)
        # For every reachable threshold compare the full and compact curves.
        for start in range(0, len(z), N):
            s = slice(start, start+N)
            before = paid_curve.partition(z[s], g[s], mask, K, W)
            after = paid_curve.partition(*restore(*(x[s] for x in packed)), K, W)
            for field in ("block", "left", "loads"):
                if not np.array_equal(getattr(before, field), getattr(after, field)):
                    raise AssertionError("lost a decision boundary in compression")
        out.append(packed)
    if (signature.hexdigest() != json.loads(PRIMARY.read_text())["keys_and_masks_sha256"]
            or prefix.hexdigest() != json.loads(pilot.SWEEP.read_text())["keys_scores_sha256"]):
        raise ValueError("wrong reference inputs")
    local, cold, hot = map(np.stack, zip(*out))
    with path.open("xb") as f:
        np.savez_compressed(f, local=local, cold=cold, hot=hot,
                            keys_and_masks=signature.hexdigest(), pilot=prefix.hexdigest())


def read(path, primary, sweep):
    with np.load(path, allow_pickle=False) as a:
        arrays = [a[key] for key in ("local", "cold", "hot")]
        if (str(a["keys_and_masks"]) != primary["keys_and_masks_sha256"]
                or str(a["pilot"]) != sweep["keys_scores_sha256"]
                or any(x.shape != (40, 8192, K) for x in arrays)):
            raise ValueError("unexpected reference or sample size")
    return arrays



def rises(x):
    return x-np.minimum.accumulate(x)


def analyze(layers, thresholds):
    curves = []
    rows = cells = blocks = reversing = jumps = worst = bound = 0
    higher_precision = both = 0
    direct = np.zeros(len(thresholds), dtype=np.int64)
    parallel = 0
    for z, g, mask in layers:
        parts = paid_curve.partition(z, g, mask, K, W)
        costs = parts.total()
        curves.append(costs)
        rows += len(z)
        blocks += len(z)//W
        cells += len(parts.left)
        bound += parts.potential_breaks
        changes = (parts.changes() > 0) & (parts.left != 0)
        up = np.unique(parts.block[changes])
        reversing += len(up)
        check = paid_curve.partition(z, g.astype(np.float64), mask, K, W)
        up64 = np.unique(check.block[(check.changes() > 0) & (check.left != 0)])
        higher_precision += len(up64)
        both += len(np.intersect1d(up, up64, assume_unique=True))
        jumps += int(changes.sum())
        # Subtract a block-specific offset so that the running minimum
        # starts afresh whenever a new block begins.
        offset = (W*K+1)*parts.block
        worst = max(worst, int(rises(parts.loads-offset).max()))
        front = mass_guard.frontier(z, g, mask, K)
        for i, tau in enumerate(thresholds):
            raw = paid_guard._paid_mask(front, g, mask, tau, W)
            direct[i] += (raw.reshape(-1, W, len(mask)).any(axis=1) & ~mask).sum()
        parallel += trial.union(mass_guard.select(z, front, trial.quality.mass_threshold(), W), mask)
    curve = paid_curve.combine(curves)
    if not np.array_equal(direct, curve.at(thresholds)):
        raise AssertionError("curve and direct CPU decisions disagree")
    peak = rises(curve.loads)
    end = int(peak.argmax())
    start = int(curve.loads[:end+1].argmin())
    digest = hashlib.sha256(curve.threshold.astype("<f4").tobytes()+curve.loads.astype("<i8").tobytes())
    result = dict(rows=rows, blocks=blocks, parallel_target=parallel, history_intervals=cells,
                  mathematical_cut_bound=bound, blocks_with_increase=reversing, block_increases=jumps,
                  increasing_float64=higher_precision, increasing_both=both,
                  largest_block_rise=worst, total_changes=len(curve.loads)-1,
                  total_increases=int((np.diff(curve.loads)>0).sum()), largest_total_rise=int(peak[end]),
                  witness=[(float(curve.threshold[i]), int(curve.loads[i])) for i in (start, end)],
                  attainable=len(np.unique(curve.loads)), sha256=digest.hexdigest())
    return curve, result


def summarize(path):
    primary = json.loads(PRIMARY.read_text())
    sweep = json.loads(pilot.SWEEP.read_text())
    grid = pilot.read()
    arrays = read(path, primary, sweep)
    tau = trial.quality.mass_threshold()
    controls = [0., grid["tau"], tau, float(np.nextafter(np.float32(1.), np.float32(0.)))]
    fitted, fit = analyze((restore(*(a[:N] for a in part)) for part in zip(*arrays)), controls)
    if (fit["parallel_target"] != grid["target"] or sweep["pilot_positions"] != N
            or sweep["width"] != W or fitted.at(sweep["limits"]).tolist() != sweep["cold_union"]):
        raise ValueError("disagreement with the published pilot sweep")
    exact, cost = fitted.closest(grid["target"])
    controls.insert(2, exact)
    remainder, later = analyze((restore(*(a[N:] for a in part)) for part in zip(*arrays)), controls)
    comparison = paid_curve.combine((fitted, remainder))
    source = primary["widths"][str(W)]
    if (int(comparison.at(tau)) != source["paid_union"]
            or fit["parallel_target"]+later["parallel_target"] != source["parallel_union"]):
        raise ValueError("full trace and single-ceiling report disagree")
    hot = trial.quality.masks_and_penalties()[0]
    layers = other.samples(json.loads(other.exp.REPORT.read_text()), other.exp.ARCHIVE, hot)
    held, separate = analyze(layers, controls)
    for func, report in ((fitted, fit), (remainder, later), (held, separate)):
        report.update(grid_cost=int(func.at(grid["tau"])), exact_fit_cost=int(func.at(exact)),
                      original_ceiling_cost=int(func.at(tau)))
    if cost != fit["exact_fit_cost"]:
        raise AssertionError("invalid fit")
    return dict(scope="Fixed-key CPU replay. All attainable costs of the float32 sequential rule. "
                      "The extra passage sample uses only the first 64 inputs per passage. "
                      "No new full-model losses, measured transfers or serving results.",
                width=W, selected=K, pilot_grid=len(sweep["limits"]),
                parallel_ceiling=tau, grid_ceiling=grid["tau"], exact_fit_ceiling=exact,
                pilot=fit, later=later, separate=separate,
                full_primary=dict(positions=primary["rows"]//40, blocks=fit["blocks"]+later["blocks"],
                                  block_increases=fit["block_increases"]+later["block_increases"],
                                  reversing=fit["blocks_with_increase"]+later["blocks_with_increase"],
                                  reversing_float64=fit["increasing_float64"]+later["increasing_float64"],
                                  reversing_both=fit["increasing_both"]+later["increasing_both"],
                                  largest_block_rise=max(fit["largest_block_rise"],later["largest_block_rise"]),
                                  total_changes=len(comparison.loads)-1,
                                  total_increases=int((np.diff(comparison.loads)>0).sum()),
                                  largest_total_rise=int(rises(comparison.loads).max()),
                                  at_original=int(comparison.at(tau))),
                archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    cli.add_argument("--capture", type=Path, help="Regenerate the public summaries from the original gates")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.capture:
        export(args.capture, args.archive)
    text = json.dumps(summarize(args.archive), sort_keys=True, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")

