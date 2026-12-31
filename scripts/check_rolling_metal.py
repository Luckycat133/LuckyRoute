#!/usr/bin/env python3
"""Compare rolling Metal recovery with independent scalar last-use decisions.

No model loads. Run on a quiet device. This is a correctness check only.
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

from luckyroute import mass_guard, mass_metal, rolling_reuse as rolling, uniform_reuse
from luckyroute._safety import atomic_write_text
from scripts import check_epoch_metal as cases


def expected(scores, bias, hot, k, limit, uniform, horizon):
    keys = scores+bias
    if uniform:
        proposed = uniform_reuse.select_uniform(keys, hot, k, limit, 1)
    else:
        curve = mass_guard.frontier(keys, scores, hot, k)
        proposed = mass_guard.select(keys, curve, limit, 1)
    native = np.argsort(-keys, kind="stable")[:, :k]
    out = []
    for raw, row in zip(native, proposed):
        eligible = {int(e) for travel in out[-horizon:] for e in travel}
        chosen = [e for e in raw if e in row or e in eligible]
        chosen.extend(e for e in row if e not in raw)
        out.append(chosen[:k])
    return np.array(out, np.uint32)


def check(uniform):
    import mlx.core as mx
    from luckyroute.metal_kernels import route_batch_union_metal
    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires Metal")
    mx.clear_cache()
    mx.reset_peak_memory()
    calls = positions = strided = renewed = expired = 0
    scale = 2.56
    limit = .41 if uniform else .2350778579711914
    params = mx.array([scale, limit])
    for original, bias, hot, k in cases.examples():
        # Cover histories longer than a verifier call, including exact
        # expiry, repeated renewals and simultaneous bits for one expert.
        scores = np.tile(original, (3, 1))
        scores[1::11] = original[-1]
        g, b, slots = mx.array(scores), mx.array(bias), mx.array(hot.astype("i")-1)
        experts = len(hot)
        for h in (7, 16, 34):
            ids = expected(scores, bias, hot, k, limit, uniform, h)
            full = expected(scores, bias, hot, k, limit, uniform, len(scores))
            expired += int((full != ids).any(1).sum())
            # Normalize only the oracle's approved IDs with the independent
            # serving kernel, in native order, with the original scores.
            checked = []
            for i, row in enumerate(ids):
                masked_bias = np.full_like(bias, -np.inf)
                masked_bias[row] = bias[row]
                chosen, weights = route_batch_union_metal(
                    g[i], mx.array(masked_bias), mx.zeros((experts,)), slots, mx.ones((1,)),
                    mx.ones((k,)), mx.array([scale]), 1, experts, k, batch_union=False)
                mx.eval(chosen, weights)
                np.testing.assert_array_equal(np.array(chosen).reshape(-1), row)
                checked.append(np.array(weights).reshape(-1))
            oracle = np.array(checked, dtype="f").view("u4")
            for past in sorted({1, h-1, h, h+1, 40}):
                for width in range(1, 9):
                    segment = slice(past, past+width)
                    prior = mx.array(ids[max(0, past-h):past])
                    if width % 2:
                        prior = mx.stack([prior, prior], axis=-1)[..., 1]
                        strided += 1
                    actual, mixed = rolling.route_rolling(g[segment], b, slots, params, k, prior, h,
                                                         uniform=uniform)
                    mx.eval(actual, mixed)
                    msg = f"case {calls}, {h=}, {past=}, {width=}, {k=}"
                    np.testing.assert_array_equal(np.array(actual), ids[segment], err_msg=msg)
                    np.testing.assert_array_equal(np.array(mixed).view("u4"), oracle[segment], err_msg=msg)
                    if width == 8:
                        reset = expected(scores[segment], bias, hot, k, limit, uniform, h)
                        renewed += int((reset != ids[segment]).any(1).sum())
                    calls += 1
                    positions += width
    peak = mx.get_peak_memory()
    if peak >= 50_000_000 or not min(renewed, expired):
        raise RuntimeError(f"coverage or memory failure {peak=} {renewed=} {expired=}")
    return dict(uniform=uniform, cases=calls, positions=positions, strided=strided, peak_mlx_bytes=peak,
                ordered_ids_match_numpy=True, weights_bitwise_match_serving_kernel=True,
                changed_vs_call_on_full_width=renewed, changed_vs_unbounded=expired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    import mlx.core as mx
    from luckyroute import metal_kernels
    result = dict(device=mx.device_info()["device_name"], seed=4603, horizons=[7, 16, 34],
                  checks=[check(True), check(False)],
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                      Path(rolling.__file__), Path(mass_metal.__file__), Path(metal_kernels.__file__),
                      Path(cases.__file__), Path(__file__))})
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    print(payload, end="")
    if args.out:
        atomic_write_text(args.out, payload)
