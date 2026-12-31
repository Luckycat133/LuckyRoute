#!/usr/bin/env python3
"""Check range-boosted selection, recovery and all possible committed lengths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute import cache_reference, epoch_metal, mass_guard, mass_metal, prior_metal
from luckyroute._safety import atomic_write_text
from scripts import check_epoch_metal as cases


def examples():
    yield from cases.examples()
    # Rounding on the boosted side can collapse two unequal native keys.
    x = np.tile(np.array([1., np.nextafter(np.float32(1.), np.float32(2.)), .85, .8], "f"), (16, 1))
    yield x, np.zeros(4, "f"), np.array([True, False, False, True]), 2
    # Winner protected, second native loses to a resident after position 0.
    x = np.tile(np.array([2., 1., .9, .7], "f"), (16, 1))
    x[0, 1] = 1.8
    yield x, np.zeros(4, "f"), np.array([False, False, True, True]), 2


def oracle(keys, hot, k, boost, width):
    """CPU control in full expert space. A width of one disables recovery."""
    winner = np.argmax(keys, axis=1)
    mask = np.broadcast_to(hot, keys.shape).copy()
    mask[np.arange(len(keys)), winner] = True
    boosted = keys + np.float32(boost)*mask
    proposed = np.argsort(-boosted, kind="stable")[:, :k].astype("u4")
    chosen = cache_reference.cache_prior(keys, hot, k, float(boost)).astype("u4")
    native = np.argsort(-keys, kind="stable")[:, :k]
    rows = []
    for t in range(len(keys)):
        seen = set(chosen[t//width*width:t+1].ravel())
        eligible = set(chosen[t]) | (seen & set(native[t]))
        rows.append(sorted(eligible, key=lambda i: (-keys[t, i], i))[:k])
    return np.array(rows, dtype="u4"), proposed


def check():
    import mlx.core as mx
    from luckyroute import metal_kernels

    if mx.default_device() != mx.gpu:
        raise RuntimeError("requires Metal")
    mx.clear_cache()
    mx.reset_peak_memory()
    calls = rows = strided = commits = changed = reset_differences = 0
    scale = 2.56
    for g, b, hot, k in examples():
        experts = len(hot)
        scores = mx.array(g)
        bias = mx.array(b)
        slots = mx.array(hot.astype("i")-1)
        weights = {}
        for boost in (0., .376, 1.):
            first, log = oracle(g+b, hot, k, boost, 1)
            expected, _ = oracle(g+b, hot, k, boost, 8)
            params = mx.array([scale, boost])
            for past in range(8):
                for width in range(1, 9):
                    sl = slice(past, past+width)
                    reset, _ = oracle((g+b)[sl], hot, k, boost, 8)
                    reset_differences += int(np.any(reset != expected[sl], axis=1).sum())
                    history = mx.array(log[:past]) if past else None
                    if history is not None and width % 2 == 0:
                        history = mx.stack([history, history], axis=-1)[..., 1]
                        strided += 1
                    for recover, prior, wanted in ((True, history, expected[sl]),
                                                   (True, None, reset), (False, None, first[sl])):
                        ids, coeffs, moves = prior_metal.route(
                            scores[sl], bias, slots, params, k, prior, recover=recover)
                        mx.eval(ids, coeffs, moves)
                        context = f"{width=} {past=} {boost=} {k=} {experts=} {recover=}"
                        np.testing.assert_array_equal(np.asarray(ids), wanted, err_msg=context)
                        np.testing.assert_array_equal(np.asarray(moves), log[sl], err_msg=context)
                        reference = []
                        for pos, row in enumerate(wanted, past):
                            key = pos, row.tobytes()
                            if key not in weights:
                                masked = np.full_like(b, -np.inf)
                                masked[row] = b[row]
                                route, w = metal_kernels.route_batch_union_metal(
                                    scores[pos], mx.array(masked), mx.zeros((experts,)), slots,
                                    mx.ones((1,)), mx.ones((k,)), mx.array([scale]), 1, experts, k,
                                    batch_union=False)
                                mx.eval(route, w)
                                np.testing.assert_array_equal(np.asarray(route).reshape(-1), row)
                                weights[key] = np.asarray(w).reshape(-1).view("u4").copy()
                            reference.append(weights[key])
                        np.testing.assert_array_equal(np.asarray(coeffs).view("u4"), np.stack(reference),
                                                      err_msg=context)
                        if recover and wanted is not reset:
                            snapshot = epoch_metal.EpochState(past, (prior,), k)
                            for kept in range(width+1):
                                state = snapshot.advance([moves], kept, xp=mx)
                                stop = past+kept
                                if stop % 8:
                                    np.testing.assert_array_equal(np.asarray(state.history[0]),
                                                                  log[stop//8*8:stop])
                                elif state.history != (None,):
                                    raise AssertionError("unexpected history at boundary")
                                commits += 1
                        calls += 1
                        rows += width
                        changed += int(np.any(wanted != first[sl], axis=1).sum())
    peak = mx.get_peak_memory()
    if peak >= 50_000_000 or not changed or not reset_differences:
        raise AssertionError("insufficient coverage or high allocation")
    sources = (prior_metal, epoch_metal, mass_guard, mass_metal, metal_kernels, cache_reference, cases)
    files = [Path(m.__file__) for m in sources]+[Path(__file__)]
    return dict(device=mx.device_info()["device_name"], seed=4603, cases=calls, positions=rows,
                commits=commits, strided=strided, changed_positions=changed, different_from_reset=reset_differences,
                peak_mlx_bytes=peak, ordered_ids_match_numpy=True, proposals_match_numpy=True,
                weights_bitwise_match_serving_kernel=True,
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    payload = json.dumps(check(), indent=2, allow_nan=False)+"\n"
    print(payload, end="")
    if args.out:
        atomic_write_text(args.out, payload)

