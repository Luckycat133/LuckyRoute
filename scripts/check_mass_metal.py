#!/usr/bin/env python3
"""Small, deterministic Metal parity check. No model, server or latency claims."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import mass_guard
from luckyroute._safety import atomic_write_text


def cases():
    rng = np.random.default_rng(910)
    g = np.array([[6., 4., .1], [1., 4., 1.]], np.float32)
    for x in (g, g[::-1].copy(), g[:1]):
        yield x, np.zeros(3, np.float32), np.array([False, True, True]), 2, .25
    for e, k in ((7, 1), (7, 7), (33, 3), (384, 6), (512, 8)):
        for w in (1, 2, 7, 8, 16):
            for h in (0, 1, k - 1, e // 2, e):
                x = rng.uniform(.01, 1.2, (w, e)).astype(np.float32)
                bias = rng.normal(0., .2, e).astype(np.float32)
                hot = rng.permutation(e) < h
                for t in (0., .2350778579711914, .51, .99):
                    yield x, bias, hot, k, t
                yield np.ones_like(x), np.zeros_like(bias), hot, k, .25
                yield np.zeros_like(x), bias, hot, k, .5


def check(*, paid=False, uniform=False):
    from luckyroute.paid_guard import select_paid
    import mlx.core as mx
    from luckyroute import mass_metal
    from luckyroute.metal_kernels import route_batch_union_metal

    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires a Metal device")
    mx.clear_cache()
    mx.reset_peak_memory()
    scale = 2.56
    n = rows = 0
    for g, bias, hot, k, tau in cases():
        width, experts = g.shape
        z = g + bias
        curve = mass_guard.frontier(z, g, hot, k)
        expected = (select_paid(z, g, hot, k, tau, width) if paid else
                    mass_guard.select(z, curve, tau, width)).astype(np.uint32)
        if uniform:
            from luckyroute.uniform_reuse import select_uniform
            expected = select_uniform(z, hot, k, tau, width).astype(np.uint32)
        scores = mx.array(g)
        slots = mx.array(hot.astype(np.int32) - 1)
        ids, weights = mass_metal.route_mass_metal(
            scores, mx.array(bias), slots, mx.array([scale, tau]), k, paid=paid, uniform=uniform)
        mx.eval(ids, weights)
        np.testing.assert_array_equal(np.array(ids), expected, err_msg=f"case {n}, {k=}, {tau=}")
        # Normalize the independent ID oracle with the serving kernel. Only
        # its k approved IDs remain eligible. This fixes the reduction order.
        rr = []
        for i, allowed in enumerate(expected):
            masked_bias = np.full_like(bias, -np.inf)
            masked_bias[allowed] = bias[allowed]
            rr.append(route_batch_union_metal(
                scores[i], mx.array(masked_bias), mx.zeros((experts,)), slots,
                mx.ones((1,)), mx.ones((k,)), mx.array([scale]), 1, experts, k,
                batch_union=False,
            ))
        check_ids, check_w = (mx.concatenate(xs) for xs in zip(*rr))
        mx.eval(check_ids, check_w)
        np.testing.assert_array_equal(np.array(check_ids), expected)
        np.testing.assert_array_equal(np.array(weights).view("u4"), np.array(check_w).view("u4"),
                                      err_msg=f"weights in case {n}, {k=}, {tau=}")
        n += 1
        rows += width
    peak = mx.get_peak_memory()
    if peak >= 50_000_000:
        raise RuntimeError(f"small test exceeded memory budget: {peak}")
    return {
        "credit_paid": paid, "uniform_reuse": uniform, "device": mx.device_info()["device_name"], "seed": 910, "cases": n, "positions": rows,
        "ids_equal_numpy": True, "weights_bitwise_equal_on_matched_ids": True,
        "reference": "existing fused kernel with only oracle IDs eligible",
        "peak_mlx_bytes": peak,
        "module_sha256": hashlib.sha256(Path(mass_metal.__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--paid", action="store_true")
    group.add_argument("--uniform", action="store_true")
    opt = ap.parse_args()
    result = json.dumps(check(paid=opt.paid, uniform=opt.uniform), indent=2, allow_nan=False)
    print(result)
    if opt.out:
        atomic_write_text(opt.out, result + "\n")
