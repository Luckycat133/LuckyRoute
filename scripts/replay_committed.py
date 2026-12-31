#!/usr/bin/env python3
"""Verify all-layer commits on one real gate trace with synthetic interruptions.

The reference uses one 512-position span after the history study's prologue.
Archive only shortlists for the true committed path. All discarded suffix
keys are synthetic. No workload frequency or latency is inferred here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import committed_routing as streaming
from luckyroute._safety import atomic_write_text
from scripts import replay_history as hist, replay_priced as priced

ARCHIVE = ROOT / "artifacts/committed_shortlists.npz"
LENGTH, LAYERS = hist.LENGTH, hist.LAYERS
K, WIDTH = hist.K, hist.WIDTH
digest = hist.quality.digest


def reference():
    """Recover one archived span's native votes and selected block sets."""
    config = hist.policies()
    mode = list(config).index("moving_0")
    with np.load(hist.ARCHIVE, allow_pickle=False) as data:
        if (str(data["profile"]) != json.dumps(config)
                or str(data["route_sha256"]) != hist.stress.read_counts(hist.stress.COUNTS)[1]):
            raise ValueError("inconsistent development history")
        raw = data["demand"][:mode+1, 0]
    selected = np.unpackbits(np.bitwise_xor.reduce(raw, axis=0), axis=-1).view(bool)
    native = np.unpackbits(raw[0], axis=-1).view(bool)
    prior = hist.prior()
    settings = hist.schedules(*config["moving_0"])
    masks = hist.moving_mask(native, prior, settings)
    return prior, settings, masks, native, selected


def _digest(ids):
    return digest(np.asarray(ids, dtype="<u2").tobytes())


def encode(folder, path):
    prior, cfg, roster, _, _ = reference()
    keys, weights = [np.load(folder/f"{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in ("keys", "scores")]
    start = hist.FIT_SPANS*LENGTH
    span = slice(start, start+LENGTH)
    if keys.shape != weights.shape or keys.shape != (LAYERS, 16*LENGTH, hist.EXPERTS):
        raise ValueError("expected full development inputs")
    choice, lists = [], []
    for layer in range(LAYERS):
        z, g = keys[layer, span], weights[layer, span]
        ids, mask, _ = hist.history.select_epochs(z, g, prior[layer], cfg[layer])
        if not np.array_equal(mask, roster[:, layer]):
            raise ValueError("different history masks")
        top = hist.mg._top(np, z, K)
        hot = hist.mg._top(np, np.where(mask.repeat(WIDTH, axis=0), z, -np.inf), K)
        choice.append(ids)
        lists.append(np.column_stack((top, hot)))
    short = np.stack(lists)
    with path.open("xb") as f:
        np.savez_compressed(f, ids=short.astype(np.uint16), expected=_digest(choice),
                            keys=np.take_along_axis(keys[:, span], short, -1).astype("<f4"),
                            scores=np.take_along_axis(weights[:, span], short, -1).astype("<f4"))


def read(path):
    prior, cfg, roster, native, selected = reference()
    with np.load(path, allow_pickle=False) as data:
        short = [data[field] for field in ("ids", "keys", "scores")]
        expected = str(data["expected"])
    if any(a.shape != (LAYERS, LENGTH, 2*K) for a in short):
        raise ValueError("unexpected shortlist geometry")
    inputs, targets = [], []
    for layer, cols in enumerate(zip(*short)):
        mask = roster[:, layer].repeat(WIDTH, axis=0)
        z, g = priced.decode(*cols, mask)
        y, actual_mask, votes = hist.history.select_epochs(z, g, prior[layer], cfg[layer])
        need = hist.mg.membership(y, hist.EXPERTS).reshape(-1, WIDTH, hist.EXPERTS).any(axis=1)
        if (not np.array_equal(need, selected[:, layer]) or not np.array_equal(votes, native[:, layer])
                or not np.array_equal(actual_mask, roster[:, layer])):
            raise ValueError("shortlists disagree with archived votes, masks or demand")
        inputs.append((z, g))
        targets.append(y)
    if _digest(targets) != expected:
        raise ValueError("shortlist omitted a required expert")
    return prior, cfg, roster, inputs, targets


def schedule(length, pattern):
    """Deterministic stress pattern. Do not interpret as observed MTP acceptance."""
    pos = attempt = 0
    while pos < length:
        if pattern == "single":
            width = keep = 1
        elif pattern == "whole":
            width = keep = min(length-pos, 16)
        elif pattern == "interrupted":
            width = 1+(attempt*11+8) % 16
            keep = 0 if attempt % 7 == 0 else min(length-pos, 1+(attempt*5+3) % width)
        else:
            raise ValueError("unknown partition")
        yield pos, width, keep
        pos += keep
        attempt += 1


def verify(prior, cfg, roster, inputs, targets, pattern):
    seq = streaming.CommittedSequence(prior, cfg)
    n = inputs[0][0].shape[0]
    rng = np.random.default_rng(411)
    calls = rejected = cancelled = tail_rows = peak = staged = 0
    first = cfg[0]
    for start, width, keep in schedule(n, pattern):
        if seq.position != start:
            raise ValueError("layer positions diverged")
        calls += 1
        tail_rows += start % first.width
        cancelled += int(keep == 0)
        rejected += width-keep
        expected = roster[np.arange(start, start+keep)//first.width]
        with seq.begin(width) as step:
            for layer, ((z, g), y) in enumerate(zip(inputs, targets)):
                sl = slice(start, start+keep)
                # Deliberately overwrite only uncommitted rows, including calls
                # that span one or two subsequent logical epoch boundaries.
                extra = (width-keep, z.shape[1])
                keys = np.concatenate((z[sl], rng.standard_normal(extra).astype(z.dtype)))
                mixing = np.concatenate((g[sl], rng.random(extra).astype(g.dtype)))
                route = step.route(layer, keys, mixing)
                if (not np.array_equal(route.ids[:keep], y[sl])
                        or not np.array_equal(route.resident[:keep], expected[:, layer])):
                    raise ValueError("streaming decision differs on the accepted prefix")
            staged = max(staged, step.staged_bytes)
            step.commit(keep)
        peak = max(peak, seq.state_bytes)
    if seq.position != n:
        raise ValueError("incomplete simulation")
    return dict(calls=calls, accepted=n, discarded=rejected, fully_cancelled=cancelled,
                checked_layer_positions=len(inputs)*n, partial_rows_avoided_per_layer=tail_rows,
                peak_committed_array_bytes=peak, peak_staged_array_bytes=staged)


def evaluate(path=ARCHIVE):
    args = read(path)
    files = (path, hist.ARCHIVE, hist.stress.COUNTS, hist.stress.POLICY, hist.quality.THRESHOLDS,
             *(Path(m.__file__) for m in (hist, priced, hist.mg, hist.history, streaming)))
    return dict(model="DeepSeek-V4.1", evidence="CPU fixed gate inputs and synthetic rejection schedules",
                width=WIDTH, layers=LAYERS, top_k=K, history_window=hist.WINDOW,
                gain=hist.GAIN, threshold=hist.TAU, ordered_id_sha256=_digest(args[-1]),
                sha256={p.name: digest(p.read_bytes()) for p in files},
                partitions={s: verify(*args, s) for s in ("whole", "single", "interrupted")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--encode", type=Path)
    cli.add_argument("--archive", default=ARCHIVE, type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.encode:
        encode(args.encode, args.archive)
    raw = json.dumps(evaluate(args.archive), indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, raw)
    else:
        print(raw, end="")
