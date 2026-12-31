#!/usr/bin/env python3
"""CPU verification-block replay on fixed router keys, with no throughput model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.prior_art_ablation import load_expert_embeddings_numpy
from luckyroute._safety import atomic_write_text, safe_topk_indices
from luckyroute.hot_router import compute_dynamic_redundancy
from luckyroute.joint_allocator import DATA_DIR
from luckyroute.verification import required_cold, rerank_blocks
from luckyroute import mass_guard
from scripts.bench_verification import GRID, HEAD, PROFILE, UNIFORM_DELTA

THRESHOLDS = ROOT / "artifacts" / "verification_thresholds.npz"


def masks_and_penalties():
    cfg = json.loads(PROFILE.read_text())["profiles"]["prefix"]
    emb = load_expert_embeddings_numpy(HEAD)
    if emb is None:
        raise ValueError("expert embeddings required")
    with np.load(GRID, allow_pickle=False) as data:
        order = np.argsort(-data["train_counts"], axis=1, kind="stable")
    if emb.shape[:2] != order.shape or order.shape != (40, 384):
        raise ValueError("unexpected router geometry")
    hot = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(hot, order, np.arange(order.shape[1]) < np.array(cfg["caps_050"])[:, None], axis=1)
    red = np.stack([compute_dynamic_redundancy(u, mask) for u, mask in zip(emb, hot)])
    a = cfg["redundancy_alpha"]
    penalties = np.asarray(cfg["deltas"], dtype=np.float32)[:, None] * (1 - a + a * red) * ~hot
    return hot, penalties.astype(np.float32), cfg["rank0_scales"]


def mass_threshold():
    with np.load(THRESHOLDS, allow_pickle=False) as data:
        return mass_guard.match_union(data["limits"], int(data["target"]))


def fit_threshold(data, out, width=8):
    """Compute one order statistic from the calibration split only."""
    masks, penalties, scales = masks_and_penalties()
    bias = np.load(data / "gate_biases_fp32.npy")
    critical, target, uniform = [], 0, Counter()
    for layer, hot in enumerate(masks):
        g = np.load(data / "val_prefill" / f"scores_L{layer:02d}.npy").astype(np.float32)
        z = g + bias[layer]
        curve = mass_guard.frontier(z, g, hot, 6)
        critical.append(mass_guard.critical_thresholds(curve, len(hot), width))

        def cost(ids):
            mask = mass_guard.membership(ids, len(hot)).reshape(-1, width, len(hot))
            return int((np.any(mask, axis=1) & ~hot).sum())

        target += cost(first_pass(z, penalties[layer], scales[layer], 6))
        for step in (-1, 0, 1):
            delta = np.float32(UNIFORM_DELTA + .01 * step)
            uniform[step] += cost(first_pass(z, delta * ~hot, 1., 6))
    limits = np.sort(np.concatenate(critical))
    if min(uniform, key=lambda i: abs(uniform[i] - target)) != 0:
        raise ValueError("uniform penalty is not locally matched on the hundredth grid")
    print("Calibration target", target, "uniform neighborhood", dict(uniform),
          "gate TV threshold", mass_guard.match_union(limits, target))
    with Path(out).open("xb") as handle:
        np.savez_compressed(handle, limits=limits, target=target, width=width,
                            uniform_counts=[uniform[i] for i in (-1, 0, 1)],
                            profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest())


def first_pass(keys, penalty, rank_zero, k):
    leading = np.argmax(keys - rank_zero * penalty, axis=-1, keepdims=True)
    rest = keys - penalty
    np.put_along_axis(rest, leading, -np.inf, axis=-1)
    return np.concatenate((leading, safe_topk_indices(rest, k - 1)), axis=-1)


def metrics(keys, resident, ids, exact, first):
    def value(index):
        return np.take_along_axis(keys, index, axis=-1).sum(axis=-1, dtype=np.float64)

    def cold(index):
        mask = np.zeros(keys.shape, dtype=bool)
        np.put_along_axis(mask, index, True, axis=-1)
        return np.any(mask, axis=1) & ~resident

    delta = value(ids) - value(first)
    fetched = cold(ids)
    return Counter(
        cold_union=int(fetched.sum()), extra_cold=int((fetched & ~cold(first)).sum()),
        cold_assignments=int((~resident[ids]).sum()),
        key_regret=float((value(exact) - value(ids)).sum()),
        rows_improved=int((delta > 1e-9).sum()), rows_worse=int((delta < -1e-9).sum()),
        prefixes_worse=int((np.cumsum(delta, axis=1) < -1e-9).sum()),
        exact_agreement=int((np.sort(ids) == np.sort(exact)).all(axis=-1).sum()),
    )


def replay(data, widths, fresh_keys=None, fresh_scores=None):
    masks, penalties, scales = masks_and_penalties()
    threshold = mass_threshold()
    n, e = masks.shape
    k = 6
    if any(w < 1 or w > 16 for w in widths) or len(set(widths)) != len(widths):
        raise ValueError("widths must be unique and in [1, 16]")
    fresh = np.load(fresh_keys, mmap_mode="r") if fresh_keys else None
    bias = np.load(data / "gate_biases_fp32.npy") if fresh is None else None
    scores = np.load(fresh_scores, mmap_mode="r") if fresh_scores else None
    if fresh is not None and (fresh.ndim != 3 or fresh.shape[0] != n or not fresh.shape[1]
                              or fresh.shape[2] != e or fresh.dtype.kind != "f"):
        raise ValueError("expected floating point [layer, position, expert] keys")
    if scores is not None and (fresh is None or scores.shape != fresh.shape):
        raise ValueError("provide matching external keys and mixing scores")
    by_width = {w: {} for w in widths}
    digest = hashlib.sha256()
    for layer in range(n):
        hot, pen = masks[layer], penalties[layer]
        if fresh is None:
            raw = np.load(data / "val_prefill" / f"scores_L{layer:02d}.npy")
            mix = raw.astype(np.float32)
            keys = mix + bias[layer]
        else:
            keys = np.asarray(fresh[layer], dtype=np.float32)
            mix = np.asarray(scores[layer], dtype=np.float32) if scores is not None else None
        if keys.shape[1] != e or not np.isfinite(keys).all():
            raise ValueError("trace shape or nonfinite input")
        digest.update(hot.tobytes())
        digest.update(keys.tobytes())
        exact = safe_topk_indices(keys, k)
        first = first_pass(keys, pen, scales[layer], k)
        uniform = first_pass(keys, np.float32(UNIFORM_DELTA) * ~hot, 1., k)
        curve = mass_guard.frontier(keys, mix, hot, k) if mix is not None else None
        for width in widths:
            if keys.shape[0] % width:
                raise ValueError("block width must divide trace length")
            x = keys.reshape(-1, width, e)
            base, start = (a.reshape(-1, width, k) for a in (exact, first))
            policies = {"unpenalized": base, "single": start, "uniform": uniform.reshape(-1, width, k)}
            if curve is not None:
                guarded = mass_guard.select(keys, curve, threshold, width)
                policies["mass_guard"] = guarded.reshape(-1, width, k)
            for mode in ("prefix", "full", "minimum", "budget"):
                policies[mode] = rerank_blocks(x, start, hot, mode)
            for mode, ids in policies.items():
                m = metrics(x, hot, ids, base, start)
                if mode in ("prefix", "full"):
                    forced = required_cold(x, start, hot, prefix=mode == "prefix")
                    m["necessary_cold"] = int(forced.sum())
                    if m["necessary_cold"] > m["cold_union"]:
                        raise AssertionError("invalid lower bound")
                if mode in ("prefix", "full", "minimum", "budget") and (
                        m["extra_cold"] or m["prefixes_worse"] or (mode != "budget" and m["rows_worse"])):
                    raise AssertionError((layer, width, mode, m))
                by_width[width].setdefault(mode, Counter()).update(m)
    return {
        "evidence": "CPU replay of fixed keys and train-frequency resident masks",
        "split": "calibration (prefill)" if fresh is None else "external fixed keys",
        "model": "DeepSeek-V4.1", "layers": n, "positions": len(keys),
        "experts": e, "top_k": k, "slots": int(masks.sum()),
        "uniform_penalty": UNIFORM_DELTA, "mass_threshold": threshold,
        "profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "keys_and_masks_sha256": digest.hexdigest(), "widths": by_width,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--keys", type=Path, help="Optional independent [layer, position, expert] key array")
    parser.add_argument("--scores", type=Path, help="Unbiased mixing scores for the external keys")
    parser.add_argument("--fit-threshold", type=Path, help="Write calibration thresholds to a new NPZ and exit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fit_threshold:
        if args.keys or args.scores or args.out:
            parser.error("fit uses only the calibration split")
        fit_threshold(args.data, args.fit_threshold)
        sys.exit()
    if args.out is None:
        parser.error("--out is required for replay")
    result = replay(args.data, args.widths, args.keys, args.scores)
    atomic_write_text(args.out, json.dumps(result, indent=2) + "\n")
    print("CPU replay", result["split"], result["positions"], result["layers"], args.out.name)
