#!/usr/bin/env python3
"""Device agreement for conditional cold credit, including every possible commit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import mass_guard, mass_metal, pin_metal, pin_reuse, uniform_reuse
from luckyroute._safety import atomic_write_text
from scripts import check_epoch_metal as cases


def check(uniform):
    import mlx.core as mx
    from luckyroute.metal_kernels import route_batch_union_metal
    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires Metal")
    mx.clear_cache()
    mx.reset_peak_memory()
    calls = positions = updates = rows = strided = restored = evicted = 0
    scale = 2.56
    limit = .41 if uniform else .2350778579711914
    params = mx.array([scale, limit])
    for scores, bias, hot, k in cases.examples():
        experts = len(hot)
        caps = sorted({0, 1, k, min(24, experts), min(48, experts), experts})
        layers = len(caps)
        state = pin_metal.PinState.empty(caps, experts, k)
        masks = np.tile(hot, (layers, 1))
        shadow = None
        slots = mx.array(hot.astype("i")-1)
        # Use the same lists in all layers so different capacities exercise
        # different eligibility and eviction decisions at the same instant.
        keys = scores+bias
        if uniform:
            proposed = uniform_reuse.select_uniform(keys, hot, k, limit, 1)
        else:
            curve = mass_guard.frontier(keys, scores, hot, k)
            proposed = mass_guard.select(keys, curve, limit, 1)
        native = np.argsort(-keys, kind="stable")[:, :k]
        g, b = mx.array(scores), mx.array(bias)
        weight_cache = {}
        for step, width in enumerate((8, 8, 1, 2, 3, 4, 5, 6, 7, 8)):
            start = 0 if step == 0 else (8 if step == 1 else 4)
            sl = slice(start, start+width)
            section = g[sl]
            if width % 2:
                section = mx.stack([section, section], axis=-1)[..., 1]
                strided += layers
            native3 = np.repeat(native[sl, None], layers, axis=1).astype("u4")
            first3 = np.repeat(proposed[sl, None], layers, axis=1).astype("u4")
            ids, weights, logs = zip(*[state.route(layer, section, b, slots, params, uniform=uniform)
                                        for layer in range(layers)])
            expected, _ = pin_reuse.recover(native3, first3, masks, caps, width, shadow)
            actual, w = mx.stack(ids, axis=1), mx.stack(weights, axis=1)
            mx.eval(actual, w)
            label = f"{uniform=} {experts=} {k=} {width=} {step=} {calls=}"
            np.testing.assert_array_equal(np.asarray(actual), expected, err_msg=label)
            restored += int((expected != first3).any(-1).sum())
            evicted += int((expected[:, 1:] != expected[:, -1:]).any(-1).sum())
            reference = np.empty_like(expected)
            for t, layer in np.ndindex(width, layers):
                row = expected[t, layer]
                key = (start+t, row.tobytes())
                if key not in weight_cache:
                    masked = np.full_like(bias, -np.inf)
                    masked[row] = bias[row]
                    chosen, measured = route_batch_union_metal(
                        g[start+t], mx.array(masked), mx.zeros((experts,)), slots, mx.ones((1,)),
                        mx.ones((k,)), mx.array([scale]), 1, experts, k, batch_union=False)
                    mx.eval(chosen, measured)
                    np.testing.assert_array_equal(np.asarray(chosen).reshape(-1), row)
                    weight_cache[key] = np.asarray(measured).reshape(-1).view("u4").copy()
                reference[t, layer] = weight_cache[key]
            np.testing.assert_array_equal(np.asarray(w).view("u4"), reference, err_msg=label)
            keep = width if step < 2 else 1+step % width
            for count in range(width+1):
                successor = state.advance(logs, count)
                _, committed = pin_reuse.recover(native3, first3, masks, caps, count, shadow)
                mx.eval(successor.ranks)
                np.testing.assert_array_equal(np.asarray(successor.ranks), committed,
                                              err_msg=f"{label} {count=}")
                if successor.position != state.position+count or (not count and successor is not state):
                    raise AssertionError("invalid publication")
                updates += 1
                rows += layers
                if count == keep:
                    next_state, next_shadow = successor, committed
            state, shadow = next_state, next_shadow
            calls += layers
            positions += layers*width
    peak = mx.get_peak_memory()
    if peak >= 50_000_000 or not min(restored, evicted):
        raise RuntimeError(f"coverage or memory failure {peak=} {restored=} {evicted=}")
    return dict(uniform=uniform, cases=calls, positions=positions, strided=strided,
                prefix_checks=updates, layer_rank_vectors=rows, peak_mlx_bytes=peak,
                ordered_ids_match_numpy=True, weights_bitwise_match_serving_kernel=True,
                ranks_match_numpy=True, changed_vs_zero=restored, positive_cap_vs_unbounded=evicted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    import mlx.core as mx
    from luckyroute import metal_kernels
    result = dict(device=mx.device_info()["device_name"], seed=4603,
                  checks=[check(True), check(False)],
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                      Path(pin_metal.__file__), Path(pin_reuse.__file__), Path(mass_metal.__file__),
                      Path(metal_kernels.__file__), Path(mass_guard.__file__),
                      Path(uniform_reuse.__file__), Path(cases.__file__), Path(__file__))})
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    print(payload, end="")
    if args.out:
        atomic_write_text(args.out, payload)

