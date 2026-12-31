#!/usr/bin/env python3
"""Fit static placements on recorded routes and replay distinct cold loads on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luckyroute._safety import atomic_write_text, read_text_bounded, require_positive_int
from luckyroute.block_placement import block_counts, optimal_placement


def _key_routes(layer: np.ndarray, k: int) -> np.ndarray:
    """Input keys already include bias. Do not recompute gates or add a second bias."""
    ids = np.empty((len(layer), k), dtype=np.intp)
    for start in range(0, len(layer), 256):
        chunk = layer[start : start + 256]
        if not np.isfinite(chunk).all():
            raise ValueError("external keys must be finite")
        ids[start : start + len(chunk)] = np.argsort(-chunk, axis=1, kind="stable")[:, :k]
    return ids


def _trace(data, split, meta, widths, folds=1, keys=None):
    layers, experts, k = (meta[name] for name in ("n_layers", "n_experts", "topk"))
    if keys is not None:
        keys = np.load(keys, mmap_mode="r", allow_pickle=False)
        if (keys.ndim != 3 or keys.shape[0] != layers or keys.shape[2] != experts
                or not keys.shape[1] or keys.dtype.kind != "f"):
            raise ValueError("external keys must be floating-point [layers, tokens, experts]")
        tokens = keys.shape[1]
    else:
        tokens = require_positive_int(meta[f"n_{split}"], f"n_{split}")
    if folds > 1 and any(tokens % (w * folds) for w in widths):
        raise ValueError("training folds must align with all block widths, or use --folds 1")
    counts = {w: np.empty((folds, layers, experts), dtype=np.int64) for w in widths}
    digest = hashlib.sha256()
    for layer in range(layers):
        if keys is None:
            # The collector keeps the historical top8 filename even when k is six.
            ids = np.load(data / split / f"top8_L{layer:02d}.npy", mmap_mode="r", allow_pickle=False)
        else:
            ids = _key_routes(keys[layer], k)
        if ids.shape != (tokens, k):
            raise ValueError(f"unexpected {split} route shape in layer {layer}")
        for fold, rows in enumerate(np.split(ids, folds)):
            for w in widths:
                counts[w][fold, layer] = block_counts(rows, experts, w)
        digest.update(ids.astype("<u4", copy=False).tobytes())
    return counts, {
        "tokens": tokens,
        "source": "recorded_topk" if keys is None else "topk_of_supplied_selection_keys",
        "route_ids_sha256_le_u32": digest.hexdigest(),
    }


def _fit(training, widths, base, minimum, maximum, quantum):
    """Freeze all placements and model choices before reading any evaluation split."""
    layers = training[1].shape[1]
    budget = layers * base
    bounds = dict(minimum=minimum, maximum=maximum, quantum=quantum)
    fixed = dict(minimum=base, maximum=base, quantum=quantum)
    totals = {w: a.sum(axis=0) for w, a in training.items()}
    token = totals[1]
    policies, selection = {}, {}
    for w in widths:
        block = totals[w]
        plans = {
            "uniform_token": optimal_placement(token, budget, **fixed),
            "uniform_block": optimal_placement(block, budget, **fixed),
            "global_token": optimal_placement(token, budget, **bounds),
            "global_block": optimal_placement(block, budget, **bounds),
        }
        # Integer weights avoid floating-point tie drift. Each training fold
        # has complete blocks. No synthetic block spans a removed fold.
        if len(training[w]) > 1:
            cv = {}
            for m in (4, 3, 2, 1, 0):
                loss = 0
                for t, b in zip(training[1], training[w]):
                    score = (4 - m) * (token - t) + m * (block - b)
                    mask = optimal_placement(score, budget, **bounds)
                    loss += int(b[~mask].sum())
                cv[m] = loss
            best = min(cv, key=lambda m: (cv[m], -m))
            plans["cross_validated"] = optimal_placement(
                (4 - best) * token + best * block, budget, **bounds
            )
            selection[w] = {
                "block_weight": best / 4,
                "train_out_of_fold_cold_union": {str(m / 4): cv[m] for m in sorted(cv)},
            }
        best_loss = block[~plans["global_block"]].sum()
        for name, mask in plans.items():
            if mask.sum() != budget or block[~mask].sum() < best_loss:
                raise AssertionError(f"{name} violates the fixed-budget training optimum")
        policies[w] = plans
    return policies, selection


def _evaluate(counts, w, mask):
    cold = ~mask
    return {
        "cold_union": int(counts[w][cold].sum()),
        "cold_assignments": int(counts[1][cold].sum()),
    }


def _export_counts_npz(path, widths, shape, counts, traces):
    """Persist sufficient statistics, never the original IDs, text or gate inputs."""
    info = {"format": 1, "widths": widths, "shape": shape, "traces": traces}
    payload = {name + "_counts": np.stack([a[w] for w in widths], axis=1)
               for name, a in counts.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, info=json.dumps(info), **payload)


def _load_counts_npz(path, widths, folds):
    """Validate the recorded tensor geometry and per-fold assignment counts."""
    with np.load(path, allow_pickle=False) as archive:
        if "info" not in archive:
            raise ValueError("missing archive metadata")
        info = json.loads(str(archive["info"].item()))
        present = [require_positive_int(w, "width") for w in info["widths"]]
        if (info["format"] != 1 or not set(widths).issubset(present)
                or len(set(present)) != len(present)):
            raise ValueError("unsupported archive or missing width")
        shape = tuple(require_positive_int(x, "dimension") for x in info["shape"])
        layers, experts, k = shape
        traces = info["traces"]
        if k > experts or set(traces) not in ({"train", "val"}, {"train", "val", "external"}):
            raise ValueError("invalid trace metadata")
        counts = {}
        for name, trace in traces.items():
            parts = folds if name == "train" else 1
            n = require_positive_int(trace["tokens"], "tokens")
            if parts > 1 and any(n % (w * parts) for w in present):
                raise ValueError("misaligned training folds")
            key = name + "_counts"
            if key not in archive:
                raise ValueError("missing " + key)
            arr = archive[key]
            if arr.shape != (parts, len(present), layers, experts) or arr.dtype.kind not in "iu":
                raise ValueError("invalid count tensor or fold count")
            if (arr < 0).any() or (arr > n // parts).any():
                raise ValueError("expected nonnegative counts bounded by the fold size")
            freq = {w: arr[:, i] for i, w in enumerate(present)}
            if (freq[1].sum(axis=-1) != (n // parts) * k).any():
                raise ValueError("width-one totals must equal tokens times top-k per layer and fold")
            for w in present:
                if (freq[w] > np.minimum(freq[1], math.ceil(n / (parts * w)))).any():
                    raise ValueError("distinct block count exceeds occurrences or number of blocks")
            counts[name] = freq
    return shape, counts, traces


def replay(
    data=None, widths=(1, 2, 4, 8, 16), *, slots_per_layer=None, minimum=None,
    maximum=None, quantum=1, folds=5, fresh_keys=None, export_counts=None, counts_path=None,
):
    """Report count-based CPU replay only. No estimates of hardware speed or quality."""
    if counts_path is not None and data is not None:
        raise ValueError("pass either data or counts_path, not both")
    if counts_path is None and data is None:
        raise ValueError("pass data or counts_path")
    widths = tuple(require_positive_int(w, "width") for w in widths)
    if not widths or len(set(widths)) != len(widths):
        raise ValueError("widths must be nonempty and unique")
    needed = tuple(sorted(set(widths) | {1}))
    folds = require_positive_int(folds, "folds")
    if counts_path is not None:
        if fresh_keys is not None or export_counts is not None:
            raise ValueError("counts_path cannot be combined with raw trace options")
        shape, raw, info = _load_counts_npz(counts_path, needed, folds)
    else:
        data = Path(data)
        meta = json.loads(read_text_bounded(data / "meta.json"))
        shape = tuple(require_positive_int(meta[n], n) for n in ("n_layers", "n_experts", "topk"))
        raw, info = {}, {}
        raw["train"], info["train"] = _trace(data, "train", meta, needed, folds)
        raw["val"], info["val"] = _trace(data, "val_prefill", meta, needed)
        if fresh_keys is not None:
            raw["external"], info["external"] = _trace(data, "external", meta, needed, keys=fresh_keys)
        if export_counts is not None:
            _export_counts_npz(export_counts, needed, shape, raw, info)
    layers, experts, k = shape
    base = max(1, experts // 2) if slots_per_layer is None else require_positive_int(slots_per_layer, "slots")
    # Match the existing profile solver's 0.55x and 1.65x bounds.
    lo = min(base, max(k, round(0.55 * base))) if minimum is None else minimum
    hi = min(experts, round(1.65 * base)) if maximum is None else maximum
    if not 0 <= lo <= base <= hi <= experts:
        raise ValueError("uniform placement must be feasible within the capacity bounds")
    policies, selection = _fit(raw["train"], widths, base, lo, hi, quantum)
    counts, traces = {}, {}
    for name, freq in raw.items():
        split = "val_prefill" if name == "val" else name
        counts[split] = {w: a.sum(axis=0) for w, a in freq.items()}
        traces[split] = info[name]

    results = {}
    for w, plans in policies.items():
        metrics = {}
        for name, mask in plans.items():
            metrics[name] = {
                "resident_mask_sha256_u8": hashlib.sha256(mask.astype("u1").tobytes()).hexdigest(),
                "capacities": mask.sum(axis=1).tolist(),
                **{split: _evaluate(freq, w, mask) for split, freq in counts.items()},
            }
        results[str(w)] = {
            "blocks": {s: math.ceil(t["tokens"] / w) for s, t in traces.items()},
            "selection": selection.get(w),
            "policies": metrics,
        }
    return {
        "evidence": "CPU trace replay on fixed top-k routes",
        "assumptions": [
            "Unit cost per distinct cold layer-expert pair per contiguous block. No carry-over.",
            "Blocks start at token zero. A partial final block is counted.",
            "Cold assignments count individual token-expert pairs before deduplication.",
            "Only training IDs determine placement. Ties prefer lower layer then earlier rank and expert ID.",
            "No routing changes, replacement, speculation acceptance, prefetching or hardware timing.",
        ],
        "geometry": {"layers": layers, "experts_per_layer": experts, "topk": k},
        "budget": {"slots": base * layers, "uniform": base, "minimum": lo, "maximum": hi, "quantum": quantum},
        "training_folds": folds,
        "selection_rule": "Minimize out-of-fold cold union with score (1-a)*token_count + a*block_count. Ties prefer larger a." if folds > 1 else None,
        "traces": traces,
        "by_width": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--counts", dest="counts_path", type=Path, help="replay from exported aggregate counts NPZ without raw traces")
    p.add_argument("--export-counts", type=Path, help="export compressed aggregate counts NPZ from raw traces")
    p.add_argument("--fresh-keys", "--external-keys", type=Path, help="optional [L,T,E] floating-point selection keys including bias")
    p.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--slots-per-layer", type=int, help="default is half of the expert count")
    p.add_argument("--minimum", type=int)
    p.add_argument("--maximum", type=int)
    p.add_argument("--quantum", type=int, default=1)
    p.add_argument("--folds", type=int, default=5, help="aligned contiguous training folds, 1 disables selection")
    p.add_argument("--output", type=Path, default=ROOT / "benchmarks/results/block_placement.json")
    args = vars(p.parse_args())
    data = args.pop("data_dir")
    counts_path = args.pop("counts_path")
    output = args.pop("output")
    if counts_path is None and data is None:
        data = os.environ.get("LUCKYROUTE_DATA_DIR")
    if not data and not counts_path:
        p.error("pass --data-dir, --counts, or set LUCKYROUTE_DATA_DIR")
    report = replay(data, counts_path=counts_path, **args)
    atomic_write_text(output, json.dumps(report, indent=2, allow_nan=False) + "\n")
    for w, row in report["by_width"].items():
        for split in report["traces"]:
            losses = {name: metrics[split]["cold_union"] for name, metrics in row["policies"].items()}
            print(f"width={w} split={split} cold_union={losses}")


if __name__ == "__main__":
    main()
