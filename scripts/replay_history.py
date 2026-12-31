#!/usr/bin/env python3
"""Replay unit-cost replacement on fixed keys, separately from model quality.

Encode once from a local capture. The published archive contains only
unordered sets per block, with no keys, gate weights or generated text.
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

from benchmarks import verification_quality as quality
from luckyroute import block_cache, mass_guard as mg, prefix_history as history
from luckyroute._safety import atomic_write_text
from luckyroute.placement_transfer import rank_mask
from scripts import replay_transfer_stress as stress

ARCHIVE = ROOT / "artifacts/history_development.npz"
LENGTH, WIDTH, K = 512, quality.WIDTH, quality.K
LAYERS, EXPERTS = 40, 384
BLOCKS = LENGTH // WIDTH
DEV_SPANS, FIT_SPANS = 12, 4
TAU = quality.mass_threshold()
GAIN, WINDOW = 4, 16
GRID = (TAU, .25, .27, .30, .35, .40, .50)


def prior():
    counts, _ = stress.read_counts(stress.COUNTS)
    return counts[:stress.PILOT_CHUNKS].sum(axis=0, dtype=np.int32)


def policies():
    return {"exact": (0, 0.), "fixed": (0, TAU), "light": (1, TAU), "fast": (16, TAU),
            **{f"moving_{i}": (GAIN, tau) for i, tau in enumerate(GRID)}}


def schedules(gain, tau):
    return [history.Schedule(c, K, tau, WIDTH, WINDOW, gain) for c in stress.LAYOUT]


def pack(rows):
    """XOR adjacent policies before packing, to reduce storage on similar traces."""
    data = np.stack(rows)
    if data.dtype != np.bool_ or data.shape[-1] != EXPERTS:
        raise ValueError("bad demand sets")
    data[1:] = data[1:] ^ data[:-1]
    return np.packbits(data, axis=-1)


def unpack(data, modes, spans):
    if (data.shape != (modes, spans, BLOCKS, LAYERS, EXPERTS//8) or data.dtype != np.uint8):
        raise ValueError("invalid packed demand geometry")
    rows = np.unpackbits(data, axis=-1).view(np.bool_)
    for i in range(1, len(rows)):
        rows[i] ^= rows[i-1]
    n = rows.sum(axis=-1)
    if np.any(n < K) or np.any(n > K*WIDTH):
        raise ValueError("impossible number of distinct experts")
    return rows


def encode(folder, path):
    keys, scores = (np.load(folder / f"{n}.npy", mmap_mode="r", allow_pickle=False) for n in ("keys", "scores"))
    if keys.shape != (LAYERS, (FIT_SPANS+DEV_SPANS)*LENGTH, EXPERTS) or scores.shape != keys.shape:
        raise ValueError("expected the original native development traces")
    profiles = policies()
    fit = prior()
    orders = {k: schedules(*v) for k, v in profiles.items()}
    demand = {m: np.empty((DEV_SPANS, BLOCKS, LAYERS, EXPERTS), dtype=bool) for m in profiles}
    h = hashlib.sha256()
    for layer in range(LAYERS):
        z, g = keys[layer], scores[layer]
        all_ids = mg._top(np, z, K)
        h.update(all_ids.astype("<u4").tobytes())
        for i in range(DEV_SPANS):
            start = (FIT_SPANS+i)*LENGTH
            sl = slice(start, start+LENGTH)
            for mode, cfg in orders.items():
                ids = (all_ids[sl] if mode == "exact" else
                       history.select_epochs(z[sl], g[sl], fit[layer], cfg[layer])[0])
                hits = mg.membership(ids, EXPERTS).reshape(BLOCKS, WIDTH, EXPERTS).any(axis=1)
                demand[mode][i, :, layer] = hits
        print(f"encoded {layer+1}/{LAYERS} layers", flush=True)
    if h.hexdigest() != stress.read_counts(stress.COUNTS)[1]:
        raise ValueError("development inputs do not match native trace identity")
    with path.open("xb") as f:
        np.savez_compressed(f, demand=pack(list(demand.values())), profile=json.dumps(profiles),
                            route_sha256=h.hexdigest(), selector_sha=quality.digest(Path(history.__file__).read_bytes()))


def moving_mask(native, counts, configs):
    """Recompute eligibility from native votes. Histories reset at each span."""
    masks = np.empty_like(native)
    if not all(c.gain == configs[0].gain for c in configs):
        raise ValueError("expected a common prior multiplier")
    if not configs[0].gain:
        masks[:] = rank_mask(counts, stress.LAYOUT)
        return masks
    for layer, cfg in enumerate(configs):
        order = history.rosters(native[:, layer], counts[layer], cfg)
        masks[:, layer] = np.argsort(order, axis=1) < cfg.capacity
    return masks


def measure(selected, native, counts, configs):
    initial = rank_mask(counts, stress.LAYOUT)
    result = []
    for votes, need in zip(native, selected):
        masks = moving_mask(votes, counts, configs)
        if not np.array_equal(masks[0], initial) or np.any(masks.sum(axis=2) != stress.LAYOUT):
            raise ValueError("incorrect initial mask or capacity")
        loads = block_cache.replay(need, initial)
        if any(loads["offline"].sum(axis=0).max() > BLOCKS * WIDTH * K or
               np.any(loads[k].sum(axis=0) < loads["offline"].sum(axis=0)) for k in ("lru", "lfu")):
            raise ValueError("cache lower bound violated")
        result.append(dict(demands=int(need.sum()), initial=int((need & ~initial).sum()),
                           logical=int((need & ~masks).sum()), replacements=int((masks[1:] & ~masks[:-1]).sum()),
                           **{k: int(v.sum()) for k, v in loads.items()}))
    return {"total": {k: sum(r[k] for r in result) for k in result[0]}, "spans": result}


def evaluate(path=ARCHIVE):
    counts, identity = stress.read_counts(stress.COUNTS)
    configs = policies()
    with np.load(path, allow_pickle=False) as arc:
        if (str(arc["route_sha256"]) != identity or str(arc["profile"]) != json.dumps(configs)
                or str(arc["selector_sha"]) != quality.digest(Path(history.__file__).read_bytes())):
            raise ValueError("development archive does not match controls")
        rows = unpack(arc["demand"], len(configs), DEV_SPANS)
    actual = rows[0].reshape(-1, stress.CHUNK//WIDTH, LAYERS, EXPERTS).sum(axis=1)
    if not np.array_equal(actual, counts[stress.PILOT_CHUNKS:]):
        raise ValueError("native block sets disagree with original count archive")
    fit = prior()
    stats = {k: measure(demand, rows[0], fit, schedules(*configs[k])) for k, demand in zip(configs, rows)}
    budget = stats["fixed"]["total"]["lfu"]
    choice = min(range(len(GRID)), key=lambda i: abs(stats[f"moving_{i}"]["total"]["lfu"] - budget))
    matched = stats[f"moving_{choice}"]["total"]["lfu"]
    return {
        "evidence": "CPU replay on fixed native keys, simulated mandatory admission, no latency or model quality.",
        "model": "DeepSeek-V4.1", "slots": sum(stress.LAYOUT), "width": WIDTH, "window": WINDOW,
        "calibration": {"gain": GAIN, "lfu_target": budget, "lfu_matched": matched, "tau": GRID[choice],
                        "choice": choice, "grid": list(GRID)},
        "settings": configs, "records": stats,
        "sha256": {p.name: quality.digest(p.read_bytes()) for p in
                   (path, stress.COUNTS, stress.POLICY, quality.THRESHOLDS,
                    Path(history.__file__), Path(block_cache.__file__), Path(__file__))},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encode", type=Path, help="private native development capture with keys and scores")
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.encode:
        encode(args.encode, args.archive)
    payload = json.dumps(evaluate(args.archive), indent=2, allow_nan=False) + "\n"
    if args.out:
        atomic_write_text(args.out, payload)
    else:
        print(payload, end="")
