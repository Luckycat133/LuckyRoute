#!/usr/bin/env python3
"""Small Metal differential test. No checkpoint or server, no timing claims."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import epoch_metal as ep, mass_guard, mass_metal, uniform_reuse
from luckyroute._safety import atomic_write_text


def examples():
    rng = np.random.default_rng(4603)
    for experts, k in ((2, 1), (6, 6), (33, 3), (384, 6), (1024, 16)):
        for nr in sorted({0, k-1, experts//2, experts}):
            x = rng.uniform(.02, 1.5, (16, experts)).astype("f")
            hot = rng.permutation(experts) < nr
            bias = rng.uniform(-.3, .3, experts).astype("f")
            yield x, bias, hot, k
    tied = np.ones((16, 33), "f")
    yield tied, np.zeros(33, "f"), np.arange(33) % 2 == 1, 6
    # One strong cold proposal in row zero and weak repeats. It may be
    # restored through row seven only, even if the call crosses a boundary.
    y = np.tile(np.array([[1.1, 1.]], "f"), (16, 1))
    y[0, 0] = 3.
    yield y, np.zeros(2, "f"), np.array([False, True]), 1
    z = np.tile(np.array([[1.1, 1., 5.]], "f"), (16, 1))
    z[0, 0] = 5.
    yield z, np.zeros(3, "f"), np.array([False, True, True]), 2


def check(uniform):
    import mlx.core as mx
    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires Metal")
    mx.clear_cache()
    mx.reset_peak_memory()
    cases = positions = strided = restored = expired = 0
    limit = .41 if uniform else .2350778579711914
    params = mx.array([2.56, limit])
    for scores, bias, hot, k in examples():
        keys = scores+bias
        if uniform:
            expected = uniform_reuse.select_uniform(keys, hot, k, limit, ep.WIDTH)
        else:
            curve = mass_guard.frontier(keys, scores, hot, k)
            expected = mass_guard.select(keys, curve, limit, ep.WIDTH)
        g, b, slots = mx.array(scores), mx.array(bias), mx.array(hot.astype("i")-1)
        oracle, weights = mass_metal.route_mass_metal(g[:8], b, slots, params, k, uniform=uniform)
        tail = mass_metal.route_mass_metal(g[8:], b, slots, params, k, uniform=uniform)
        ids = mx.concatenate([oracle, tail[0]])
        wt = mx.concatenate([weights, tail[1]])
        mx.eval(ids, wt)
        np.testing.assert_array_equal(np.array(ids), expected)
        for past in range(8):
            state = ep.EpochState.empty(1, k).advance([oracle], past, xp=mx)
            for width in range(1, 9):
                sl = slice(past, past+width)
                prior = state.history[0]
                if past and width % 2 == 0:
                    prior = mx.stack([prior, prior], axis=-1)[..., 1]
                    strided += 1
                actual, mixed = ep.route_epoch(g[sl], b, slots, params, k, prior, uniform=uniform)
                mx.eval(actual, mixed)
                msg = f"case {cases}, {past=}, {width=}, {k=}"
                np.testing.assert_array_equal(np.array(actual), expected[sl], err_msg=msg)
                np.testing.assert_array_equal(np.array(mixed).view("u4"), np.array(wt[sl]).view("u4"),
                                              err_msg=msg)
                if past:
                    short = mass_metal.route_mass_metal(g[sl], b, slots, params, k, uniform=uniform)
                    changed = (np.array(short[0]) != expected[sl]).any(axis=1)
                    restored += int(changed[:8-past].sum())
                    expired += int(changed[8-past:].sum())
                cases += 1
                positions += width
    peak = mx.get_peak_memory()
    if peak >= 50_000_000 or not min(expired, restored):
        raise RuntimeError(f"memory budget or coverage failure {peak=} {restored=} {expired=}")
    return dict(uniform=uniform, cases=cases, positions=positions, strided=strided, peak_mlx_bytes=peak,
                ordered_ids_match_numpy=True, weights_bitwise_equal_to_whole_epochs=True,
                changed_vs_call_before_boundary=restored, changed_vs_call_after_boundary=expired)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import mlx.core as mx
    result = dict(device=mx.device_info()["device_name"], seed=4603, epoch_width=ep.WIDTH,
                  checks=[check(True), check(False)],
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                      Path(ep.__file__), Path(mass_metal.__file__), Path(__file__))})
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    print(payload, end="")
    if args.out:
        atomic_write_text(args.out, payload)
