#!/usr/bin/env python3
"""Paired host timing and bitwise checks of two learned admission kernels.

Live mode uses small precomputed gate arrays only. A reference policy and
the existing fused normalizer are checked before any reported timing.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import rounding_quality as trial
from luckyroute._safety import atomic_write_text
from scripts import bench_dispatch as dispatch

SEED = 50327
WIDTHS = (1, 4, 8)
REPS, WARM, L = 30, 3, dispatch.LAYERS
REPORT = ROOT/"benchmarks/results/advice_dispatch.json"
SOURCES = ("luckyroute/mass_advice_metal.py", "luckyroute/mass_metal.py",
           "luckyroute/metal_kernels.py", "luckyroute/_dynamic_metal.py",
           "scripts/check_advice_metal.py", "scripts/bench_dispatch.py", "artifacts/rounding_plan.json")


def oracle(scores, bias, hot, params, table, k, power):
    """Serial independent float32 reference. Ties favor the smaller ID."""
    order = np.argsort(-(scores+bias), axis=1, kind="stable")
    seen = np.zeros(len(hot), dtype=int)
    paid = set()
    _, scale, fee = np.asarray(params, dtype=np.float32)
    choices = []
    for t, ids in enumerate(order):
        raw = scores[t, ids[:k]]
        mass = np.cumsum(raw, dtype=np.float32)[-1]
        shares = raw/mass if mass > 0 else np.zeros_like(raw)
        for rank, i in enumerate(ids[:k]):
            if hot[i]:
                continue
            c = shares[rank]
            if power == 2:
                c *= c
            b = sum(c >= scale*x for x in (.25, .5, 1.))
            key = ((t*3+min(seen[i], 2))*k+rank)*4+b
            if c > 0 and c >= fee*(np.float32(1)-table[key]):
                paid.add(i)
            seen[i] += 1
        keep = [i for i in ids[:k] if hot[i] or i in paid]
        keep += [i for i in ids[k:] if hot[i]][:k-len(keep)]
        choices.append(keep if len(keep) == k and mass > 0 else list(ids[:k]))
    return np.array(choices, dtype=np.uint32)


def synthetic():
    rng = np.random.default_rng(SEED)
    for e, k in ((7, 1), (7, 7), (33, 3), (384, 6), (512, 8)):
        for width in (1, 2, 4, 7, 8):
            for h in (0, k-1, k, e//2, e):
                hot = rng.permutation(e) < h
                g = rng.uniform(.001, 1.2, (width, e)).astype("f")
                bias = rng.uniform(-.2, .2, e).astype("f")
                table = rng.uniform(0, 1, 96*k).astype("f")
                for power, params in ((1, [.149, .21]), (2, [.02, .028])):
                    args = (hot, np.array([2.56, *params], "f"), table, k, power)
                    yield g, bias, *args
                    yield np.ones_like(g), np.zeros_like(bias), *args
                    yield np.zeros_like(g), bias, *args


def prepare(mx, g, bias, hot, params, table, k, power):
    from luckyroute.mass_advice_metal import route_advice_metal
    from luckyroute.metal_kernels import route_batch_union_metal

    expected = oracle(g, bias, hot, params, table, k, power)
    slots = hot.astype(np.int32)-1
    src = [mx.array(v) for v in (g, bias, slots, params, table)]
    mx.eval(*src)
    algorithms = [partial(route_advice_metal, *src, k, power=power, serial=method)
                  for method in (True, False)]
    a, b = [fn() for fn in algorithms]
    mx.eval(*a, *b)
    for x, y in zip(a, b):
        if not mx.array_equal(x, y).item():
            raise RuntimeError("serial and bitset kernels differ")
    np.testing.assert_array_equal(np.asarray(b[0]), expected, err_msg=f"{power=}, shape={g.shape}")
    # Restrict the original kernel to exactly the independently chosen IDs.
    e = len(hot)
    rows = []
    for i, accepted in enumerate(expected):
        cut = np.full_like(bias, -np.inf)
        cut[accepted] = bias[accepted]
        rows.append(route_batch_union_metal(src[0][i], mx.array(cut), mx.zeros((e,)), src[2],
                                           mx.ones((1,)), mx.ones((k,)), src[3][:1],
                                           1, e, k, batch_union=False))
    ids, weights = [mx.concatenate(items) for items in zip(*rows)]
    mx.eval(ids, weights)
    np.testing.assert_array_equal(np.asarray(ids), expected)
    for out in (a, b):
        np.testing.assert_array_equal(np.asarray(out[1]).view("<u4"), np.asarray(weights).view("<u4"))
    return algorithms


def trials():
    rng = random.Random(SEED)
    cells = [(w, p, s) for w in WIDTHS for p in (1, 2) for s in ("each", "queue")]
    schedule = []
    for _ in range(REPS//2):
        rng.shuffle(cells)
        for width, power, sync in cells:
            first = rng.randrange(2)
            schedule += [[width, power, sync, first], [width, power, sync, 1-first]]
    return schedule


def provenance():
    return {p: dispatch.digest((ROOT/p).read_bytes()) for p in SOURCES}


def run(capture, bias_file):
    import mlx.core as mx
    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires a Metal device")
    mx.clear_cache()
    mx.reset_peak_memory()
    mx.set_cache_limit(3*1024**2)
    cases = positions = 0
    for args in synthetic():
        prepare(mx, *args)
        cases += 1
        positions += len(args[0])
    print(f"Checked {cases} synthetic cases on {positions} positions", flush=True)
    plan = json.loads(trial.PLAN.read_text())
    dense = dispatch.inputs(capture, bias_file)
    groups = {}
    for power, name in ((1, "mass"), (2, "square")):
        cfg = plan["objectives"][name]
        param = np.array([2.56, cfg["scale"], cfg["fee"]["proposal"]], "f")
        table = np.asarray(cfg["table"], dtype=np.float32)
        for width in WIDTHS:
            cells = []
            for scores, bias, hot in zip(*dense[:3]):
                cells.append(prepare(mx, scores[:width], bias, hot, param, table, trial.K, power))
            groups[width, power] = list(zip(*cells))
    print("Captured gate checks passed, starting paired timings", flush=True)

    def timed(ops, sync):
        start = time.perf_counter_ns()
        if sync == "each":
            for op in ops:
                mx.eval(*op())
        else:
            mx.eval(*(value for op in ops for value in op()))
        return time.perf_counter_ns() - start

    for methods in groups.values():
        for _ in range(WARM):
            for ops in methods:
                timed(ops, "queue")
                timed(ops, "each")
    records = []
    for width, power, sync, first in trials():
        pair = groups[width, power]
        times = [timed(pair[index], sync) for index in (first, 1-first)]
        records.append([width, power, sync, first, times])
    return dict(device=mx.device_info()["device_name"], mlx=mx.__version__, records=records,
                seed=SEED, warmups=WARM, files=provenance(), peak_mlx_bytes=mx.get_peak_memory(),
                capture_sha256=[dispatch.digest(x.tobytes()) for x in dense[:3]],
                bitwise_weights=True, ordered_ids=True, synthetic_cases=cases,
                synthetic_positions=positions, gate_positions=sum(WIDTHS)*2*L)


def summarize(doc):
    if (doc["files"] != provenance() or doc["seed"] != SEED or doc["warmups"] != WARM
            or doc["synthetic_cases"] != 750 or doc["synthetic_positions"] != 3300
            or doc["gate_positions"] != 2*sum(WIDTHS)*L or not doc["device"] or not doc["mlx"]
            or not 0 < doc["peak_mlx_bytes"] < 50_000_000 or doc["bitwise_weights"] is not True
            or doc["ordered_ids"] is not True or [row[:4] for row in doc["records"]] != trials()):
        raise ValueError("incomplete or unverified timing comparison")
    groups = {}
    for w, power, sync, first, times in doc["records"]:
        if len(times) != 2 or any(type(v) is not int or v <= 0 for v in times):
            raise ValueError("invalid timer reading")
        groups.setdefault((w, power, sync), []).append(times[::1-2*first])
    conditions = []
    for (w, power, sync), timings in sorted(groups.items()):
        a, b = np.asarray(timings).T/(1000*L)
        conditions.append(dict(width=w, power=power, sync=sync, blocks=len(a),
                               serial_us=dispatch._quantiles(a), bitmap_us=dispatch._quantiles(b),
                               paired_change_us=dispatch._quantiles(b-a),
                               paired_ratio=dispatch._quantiles(b/a)))
    return dict(device=doc["device"], calls=len(trials())*2*L, conditions=conditions,
                scope="Host wall time per isolated call. Same conditional rule, two implementations. "
                      "No live inference, transfer cost or model timing.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--capture", type=Path)
    p.add_argument("--bias", type=Path)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out and args.report.resolve() == args.out.resolve():
        p.error("use different paths")
    if args.live:
        if args.report.exists() or not args.capture or not args.bias:
            p.error("supply a fresh report, --capture and --bias")
        doc = run(args.capture, args.bias)
        summary = summarize(doc)
        atomic_write_text(args.report, json.dumps(doc, allow_nan=False)+"\n")
    else:
        summary = summarize(json.loads(args.report.read_text()))
    value = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, value)
    else:
        print(value, end="")


if __name__ == "__main__":
    main()
