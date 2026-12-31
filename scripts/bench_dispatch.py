#!/usr/bin/env python3
"""Measure host-observed MLX routing calls on recorded DeepSeek-V4.1 gates.

No model is loaded. The inputs are pre-materialized on the device. Timing
includes Python, MLX graph construction, kernel launch and synchronization,
but excludes selection-key computation, experts, copies and weight I/O.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import mass_guard as mg, paid_guard, uniform_reuse
from luckyroute._safety import atomic_write_text
from scripts import replay_verification as replay

MODES = ("layered", "prefix", "uniform", "uniform_recover", "parallel", "sequential")
WIDTHS = (1, 4, 8, 16)
SYNCS = ("queue", "each")
K, E, LAYERS, OFFSET = 6, 384, 40, 32
SEED, WARM, REPS = 41407, 3, 5
REPORT = ROOT/"benchmarks/results/dispatch.json"
SOURCES = ("luckyroute/_dynamic_metal.py", "luckyroute/metal_kernels.py",
           "luckyroute/mass_metal.py", "luckyroute/mass_guard.py", "luckyroute/paid_guard.py",
           "luckyroute/uniform_reuse.py", "scripts/replay_verification.py", "scripts/bench_dispatch.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def provenance():
    return {f: digest((ROOT/f).read_bytes()) for f in SOURCES}


def orders():
    """Thirty complete blocks per width/sync cell, balancing position and carryover."""
    rnd = random.Random(SEED)
    cells = [(w, sync) for w in WIDTHS for sync in SYNCS]
    result = []
    for _ in range(REPS):
        rnd.shuffle(cells)
        for width, sync in cells:
            labels = list(MODES)
            rnd.shuffle(labels)
            offsets = list(range(len(MODES)))
            rnd.shuffle(offsets)
            for start in offsets:
                row = [labels[(start+i) % len(labels)] for i in (0, 1, -1, 2, -2, 3)]
                result.append([width, sync, row])
    return result


def inputs(capture, bias_file):
    # The capture is private. Store hashes and aggregate counts only.
    shape = (LAYERS, 8192, E)
    def slice_dense(name):
        a = np.load(capture/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if a.shape != shape or a.dtype != np.float32:
            raise ValueError("expected the original dense capture")
        return a[:, OFFSET:OFFSET+max(WIDTHS)].copy()
    z, g = slice_dense("keys"), slice_dense("scores")
    bias = np.load(bias_file, allow_pickle=False)
    if (bias.shape != (LAYERS, E) or bias.dtype != np.float32 or
            not np.isfinite(z).all() or not np.isfinite(g).all() or (g < 0).any()
            or not np.array_equal(z, g+bias[:, None, :])):
        raise ValueError("recorded keys do not match these scores and biases")
    hot, pen, first = replay.masks_and_penalties()
    return g, bias, hot, pen, np.asarray(first, dtype=np.float32)


def oracle(z, g, hot, penalty, scale, threshold):
    """Independent ordered IDs for one layer and width."""
    w = len(z)
    leader = np.argmax(z-scale*penalty, axis=1, keepdims=True)
    rest = np.where(np.arange(z.shape[1]) == leader, -np.inf, z-penalty)
    first = np.concatenate([leader, mg._top(np, rest, K-1)], axis=1)
    allowed = mg.visible_prefix(first, len(hot), w) | hot
    curve = mg.frontier(z, g, hot, K)
    return dict(layered=first, prefix=mg._top(np, np.where(allowed, z, -np.inf), K),
                uniform=mg._top(np, z-replay.UNIFORM_DELTA*(~hot).astype(np.float32), K),
                uniform_recover=uniform_reuse.select_uniform(z, hot, K, replay.UNIFORM_DELTA, w),
                parallel=mg.select(z, curve, threshold, w),
                sequential=paid_guard.select_paid(z, g, hot, K, threshold, w))


def setup(mx, data, threshold, width):
    from luckyroute.mass_metal import route_mass_metal
    from luckyroute.metal_kernels import route_batch_union_metal

    tasks = {mode: [] for mode in MODES}
    cpu = {mode: [] for mode in MODES}
    def ready(array):
        result = mx.array(array)
        mx.eval(result)
        return result

    scale = ready([2.56])
    pos = ready(np.ones(width, np.float32))
    ranks = ready(np.ones(K, np.float32))
    flat = ready(np.full(E, replay.UNIFORM_DELTA, np.float32))
    limit, delta = ready([2.56, threshold]), ready([2.56, replay.UNIFORM_DELTA])
    for scores, b, hot, penalty, first in zip(*data):
        g = scores[:width]
        expected = oracle(g+b, g, hot, penalty, first, threshold)
        x, bias, pen = map(ready, (g, b, penalty))
        slot = np.full(E, -1, np.int32)
        slot[hot] = np.arange(hot.sum(), dtype=np.int32)
        slots = ready(slot)
        taper = ready(np.array([first]+[1.]*(K-1), np.float32))
        for mode in MODES:
            cpu[mode].append(expected[mode])
            if mode in ("layered", "prefix", "uniform"):
                uniform = mode == "uniform"
                job = partial(route_batch_union_metal, x, bias, flat if uniform else pen,
                              slots, pos, ranks if uniform else taper, scale, width, E, K,
                              causal_batch_union=mode == "prefix", batch_union=mode == "prefix")
            else:
                uniform = mode == "uniform_recover"
                job = partial(route_mass_metal, x, bias, slots, delta if uniform else limit, K,
                              paid=mode == "sequential", uniform=uniform)
            tasks[mode].append(job)
    return tasks, cpu


def invoke(mx, tasks, sync):
    start = time.perf_counter_ns()
    if sync == "queue":
        outputs = [f() for f in tasks]
        mx.eval(*(v for row in outputs for v in row))
    else:
        outputs = []
        for f in tasks:
            result = f()
            mx.eval(*result)
            outputs.append(result)
    elapsed = time.perf_counter_ns()-start
    return elapsed, outputs


def check(outputs, expected, g):
    ids = np.stack([np.asarray(i) for i, _ in outputs])
    weights = np.stack([np.asarray(v) for _, v in outputs])
    np.testing.assert_array_equal(ids, np.stack(expected))
    values = np.take_along_axis(g, ids, -1)
    reference = values * (2.56/(values.sum(-1, keepdims=True)+1.e-20))
    np.testing.assert_allclose(weights, reference, rtol=2e-6, atol=1e-7)
    return digest(ids.astype("<u4").tobytes()+weights.astype("<f4").tobytes())


def run(capture, bias):
    import mlx.core as mx
    if mx.default_device() != mx.gpu:
        raise RuntimeError("a Metal device is required")
    data = inputs(capture, bias)
    threshold = float(replay.mass_threshold())
    mx.clear_cache()
    mx.reset_peak_memory()
    batches, signatures, reference = {}, {}, {}
    for w in WIDTHS:
        tasks, oracle_ids = setup(mx, data, threshold, w)
        batches[w], reference[w] = tasks, oracle_ids
        signatures[str(w)] = {}
        for name, seq in tasks.items():
            for sync in SYNCS:
                for _ in range(WARM):
                    _, outputs = invoke(mx, seq, sync)
                value = check(outputs, oracle_ids[name], data[0][:, :w])
                if signatures[str(w)].setdefault(name, value) != value:
                    raise ArithmeticError("synchronization changed output")
    records = []
    for w, sync, row in orders():
        durations = []
        for mode in row:
            elapsed, outputs = invoke(mx, batches[w][mode], sync)
            durations.append(elapsed)
        records.append([w, sync, row, durations])
    # Check that repeated launches have the same outputs after timing.
    for w, tasks in batches.items():
        for name, seq in tasks.items():
            _, outputs = invoke(mx, seq, "queue")
            if check(outputs, reference[w][name], data[0][:, :w]) != signatures[str(w)][name]:
                raise ArithmeticError("outputs changed during timing")
    return dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                metadata=provenance(), threshold=threshold, shape=[LAYERS, max(WIDTHS), E],
                sources=[digest(x.tobytes()) for x in data], signatures=signatures,
                peak_mlx_bytes=mx.get_peak_memory(), order_seed=SEED, warmups=WARM, records=records)



def _quantiles(series):
    return dict(zip(("p25", "median", "p75"), np.percentile(series, [25, 50, 75]).tolist()))


def summarize(report):
    def fingerprint(s):
        return isinstance(s, str) and bool(re.fullmatch("[0-9a-f]{64}", s))

    if (report["metadata"] != provenance() or report["threshold"] != replay.mass_threshold()
            or report["shape"] != [LAYERS, max(WIDTHS), E] or len(report["sources"]) != 5
            or not all(map(fingerprint, report["sources"])) or report["warmups"] != WARM
            or report["order_seed"] != SEED or not report["device"] or not report["mlx"]
            or not 0 < report["peak_mlx_bytes"] < 50_000_000
            or set(report["signatures"]) != set(map(str, WIDTHS))):
        raise ValueError("unexpected hardware metadata, input shape, peak or source change")
    for row in report["signatures"].values():
        if set(row) != set(MODES) or not all(map(fingerprint, row.values())):
            raise ValueError("missing output fingerprints")
    records = report["records"]
    if [r[:3] for r in records] != orders():
        raise ValueError("changed run order")
    cells = {}
    for width, sync, labels, times in records:
        if len(times) != len(labels) or not all(type(i) is int and i > 0 for i in times):
            raise ValueError("incomplete or invalid times")
        entry = dict(zip(labels, times))
        cells.setdefault((width, sync), []).append([entry[m]/(1000*LAYERS) for m in MODES])
    rows = []
    for (w, sync), timings in sorted(cells.items()):
        a = dict(zip(MODES, np.asarray(timings).T))
        pairs = zip(("prefix", "uniform_recover", "sequential"), ("layered", "uniform", "parallel"))
        rows.append(dict(width=w, sync=sync, blocks=len(timings),
                         us_per_call={mode: _quantiles(v) for mode, v in a.items()},
                         paired_difference_us={x+"_vs_"+y: _quantiles(a[x]-a[y]) for x, y in pairs}))
    return dict(device=report["device"], mlx=report["mlx"], peak_mlx_bytes=report["peak_mlx_bytes"],
                calls_timed=len(records)*len(MODES)*LAYERS, summary=rows,
                scope="Host wall time per router call, including MLX dispatch and synchronization. "
                      "No model, transfers or isolated kernel timings. Quartiles across blocks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="execute only the small Metal kernels")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--bias", type=Path)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--out", type=Path, help="write the derived summary here")
    args = parser.parse_args()
    if args.out and args.out.resolve() == args.report.resolve():
        parser.error("the summary must have a separate path")
    if args.live:
        if not (args.capture and args.bias) or args.report.exists():
            parser.error("provide --capture, --bias and a fresh --report")
        report = run(args.capture, args.bias)
        summary = summarize(report)
        atomic_write_text(args.report, json.dumps(report, allow_nan=False)+"\n")
    else:
        report = json.loads(args.report.read_text())
        summary = summarize(report)
    encoded = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
