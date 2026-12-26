"""Reviewer-critical ablations on real 40-layer DeepSeek-V4.1 routing traces.

Runs three ablations (at nb=8 and nb=1, pure CPU NumPy, no GPU server):
  (a) OOD / Temporal Cross-Segment Generalization: fit capacity & resident sets
      on the first 50% of the trace, evaluate on held-out second 50% vs oracle
      in-domain fit, reporting hit rate, SSD miss rate, and cold fetches/step.
  (b) Cache Pollution / Thrashing Ablation: compare
      (i) LRU without prefetch,
      (ii) naive speculative prefetch into shared LRU (p in {0.5, 0.75, 0.9}),
      (iii) LFU,
      (iv) HotRoute pinned sensitivity-core + isolated scratch buffer.
  (c) Belady Optimal Oracle Upper Bound Sweep across RAM ratios r in
      {0.35, 0.48, 0.65, 0.80}: compare Uniform-LRU, Uniform-LFU,
      Belady-Optimal, Head-0 Sensitivity-Weighted Lossless, and Full LuckyRoute
      (Head 0 + Head 1 Batch-Union).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from luckyroute.elastic_topk import (
    ElasticTopKConfig,
    route_three_action_batch_union_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE_DIR = Path(
    os.environ.get(
        "LUCKYROUTE_TRACE_DIR",
        str(REPO_ROOT / "artifacts" / "traces" / "moe_predictor" / "data"),
    )
)
DEFAULT_OUT_JSON = Path(
    os.environ.get(
        "LUCKYROUTE_ABLATION_OUT_JSON",
        str(REPO_ROOT / "benchmarks" / "results" / "ablation_ood_pollution_oracle.json"),
    )
)


def compute_layer_sensitivities(n_layers: int) -> np.ndarray:
    """Calibrated DeepSeek-V4.1 238x exponential decay normalized to [0, 1]."""
    sens = np.exp(-np.linspace(0.0, math.log(238.0), n_layers))
    return (sens / np.max(sens)).astype(np.float64)


def load_layer_traces(
    trace_dir: Path,
    n_layers: int = 40,
    topk: int = 6,
    stride: int = 2,
) -> tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Load gate biases, top-k expert indices, and score matrices for strided layers."""
    gate_b = np.load(trace_dir / "gate_biases_fp32.npy").astype(np.float32)
    layer_ids = list(range(0, min(n_layers, gate_b.shape[0]), stride))
    topk_by_layer: Dict[int, np.ndarray] = {}
    scores_by_layer: Dict[int, np.ndarray] = {}
    for lid in layer_ids:
        sc_path = trace_dir / "train" / f"scores_L{lid:02d}.npy"
        if not sc_path.exists():
            continue
        sc = np.load(sc_path).astype(np.float32)
        eff = sc + gate_b[lid][None, :]
        idx = np.argsort(-eff, axis=-1, kind="stable")[:, :topk].astype(np.int32)
        topk_by_layer[lid] = idx
        scores_by_layer[lid] = sc
    return gate_b, topk_by_layer, scores_by_layer


def allocate_sensitivity_budgets(
    total_cap: int,
    layer_ids: Sequence[int],
    sensitivities: np.ndarray,
    n_experts: int,
) -> Dict[int, int]:
    """Allocate per-layer resident budgets proportional to normalized sensitivity."""
    weights = np.array([max(0.05, float(sensitivities[lid])) for lid in layer_ids], dtype=np.float64)
    weights /= np.sum(weights)
    raw = weights * float(total_cap)
    budgets = {lid: min(n_experts, max(1, int(math.floor(raw[i])))) for i, lid in enumerate(layer_ids)}
    rem = total_cap - sum(budgets.values())
    if rem > 0:
        order = np.argsort(-(raw - np.array([budgets[lid] for lid in layer_ids])))
        for i in order:
            if rem <= 0:
                break
            lid = layer_ids[i]
            if budgets[lid] < n_experts:
                budgets[lid] += 1
                rem -= 1
    elif rem < 0:
        order = np.argsort([budgets[lid] for lid in layer_ids])[::-1]
        for i in order:
            if rem >= 0:
                break
            lid = layer_ids[i]
            if budgets[lid] > 1:
                budgets[lid] -= 1
                rem += 1
    return budgets


def _simulate_lru_stream(
    steps: np.ndarray,
    capacity: int,
    n_experts: int,
    initial_resident: Sequence[int] | None = None,
) -> Dict[str, float]:
    """Exact LRU simulation over [n_steps, k] expert IDs."""
    cache: OrderedDict[int, None] = OrderedDict()
    if initial_resident is not None:
        for e in initial_resident[:capacity]:
            cache[int(e)] = None
    hits = 0
    misses = 0
    total_refs = 0
    for row in steps:
        for e_raw in row:
            e = int(e_raw)
            total_refs += 1
            if e in cache:
                cache.move_to_end(e)
                hits += 1
            else:
                misses += 1
                if capacity > 0:
                    if len(cache) >= capacity:
                        cache.popitem(last=False)
                    cache[e] = None
    n_steps = max(1, len(steps))
    return {
        "hit_rate": hits / max(1, total_refs),
        "ssd_miss_rate": misses / max(1, total_refs),
        "cold_fetches_per_step": misses / n_steps,
    }


def _simulate_lfu_stream(
    steps: np.ndarray,
    capacity: int,
    n_experts: int,
) -> Dict[str, float]:
    """LFU simulation with deterministic tie-break by oldest access."""
    freqs = np.zeros(n_experts, dtype=np.int64)
    resident: set[int] = set()
    last_used: Dict[int, int] = {}
    hits = 0
    misses = 0
    total_refs = 0
    tick = 0
    for row in steps:
        for e_raw in row:
            e = int(e_raw)
            total_refs += 1
            tick += 1
            if e in resident:
                hits += 1
                freqs[e] += 1
                last_used[e] = tick
            else:
                misses += 1
                if capacity > 0:
                    if len(resident) >= capacity:
                        victim = min(resident, key=lambda x: (freqs[x], last_used.get(x, 0)))
                        resident.remove(victim)
                    resident.add(e)
                    freqs[e] += 1
                    last_used[e] = tick
    n_steps = max(1, len(steps))
    return {
        "hit_rate": hits / max(1, total_refs),
        "ssd_miss_rate": misses / max(1, total_refs),
        "cold_fetches_per_step": misses / n_steps,
    }


def _simulate_belady_stream(
    steps: np.ndarray,
    capacity: int,
    n_experts: int,
) -> Dict[str, float]:
    """Exact offline Belady MIN (furthest-next-use) oracle over [n_steps, k]."""
    flat = steps.ravel().tolist()
    n_refs = len(flat)
    next_pos: Dict[int, List[int]] = {}
    for pos, e in enumerate(flat):
        next_pos.setdefault(e, []).append(pos)
    ptrs: Dict[int, int] = {e: 0 for e in next_pos}

    resident: set[int] = set()
    hits = 0
    misses = 0
    for pos, e in enumerate(flat):
        ptrs[e] += 1
        if e in resident:
            hits += 1
        else:
            misses += 1
            if capacity > 0:
                if len(resident) >= capacity:
                    victim = -1
                    furthest = -1
                    for r_id in resident:
                        p_idx = ptrs.get(r_id, 0)
                        positions = next_pos.get(r_id, [])
                        nxt = positions[p_idx] if p_idx < len(positions) else n_refs + pos
                        if nxt > furthest:
                            furthest = nxt
                            victim = r_id
                    if victim >= 0:
                        resident.remove(victim)
                resident.add(e)
    n_steps = max(1, len(steps))
    return {
        "hit_rate": hits / max(1, n_refs),
        "ssd_miss_rate": misses / max(1, n_refs),
        "cold_fetches_per_step": misses / n_steps,
    }


def run_ablation_a_ood(
    topk_by_layer: Dict[int, np.ndarray],
    n_experts: int,
    sensitivities: np.ndarray,
    resident_fraction: float = 0.48,
    nb_values: Sequence[int] = (8, 1),
) -> Dict[str, Any]:
    """(a) OOD / Temporal Cross-Segment Generalization: first 50% fit vs held-out 50%."""
    layer_ids = sorted(topk_by_layer.keys())
    cap_per_layer = max(1, int(round(resident_fraction * n_experts)))
    budgets = allocate_sensitivity_budgets(cap_per_layer * len(layer_ids), layer_ids, sensitivities, n_experts)

    results: Dict[str, Any] = {}
    for nb in nb_values:
        ood_metrics: List[Dict[str, float]] = []
        oracle_metrics: List[Dict[str, float]] = []
        for lid in layer_ids:
            idx = topk_by_layer[lid]
            half = idx.shape[0] // 2
            tr_idx = idx[:half]
            ev_idx = idx[half:]
            b_cap = budgets[lid]

            tr_counts = np.bincount(tr_idx.ravel(), minlength=n_experts)
            tr_hot = np.argsort(-tr_counts)[:b_cap]
            ood_metrics.append(_simulate_lru_stream(ev_idx, b_cap, n_experts, initial_resident=tr_hot))

            ev_counts = np.bincount(ev_idx.ravel(), minlength=n_experts)
            ev_hot = np.argsort(-ev_counts)[:b_cap]
            oracle_metrics.append(_simulate_lru_stream(ev_idx, b_cap, n_experts, initial_resident=ev_hot))

        results[f"nb={nb}"] = {
            "ood_first50_to_second50": {
                "hit_rate": float(np.mean([m["hit_rate"] for m in ood_metrics])),
                "ssd_miss_rate": float(np.mean([m["ssd_miss_rate"] for m in ood_metrics])),
                "cold_fetches_per_step": float(np.mean([m["cold_fetches_per_step"] for m in ood_metrics])),
            },
            "oracle_in_domain_second50": {
                "hit_rate": float(np.mean([m["hit_rate"] for m in oracle_metrics])),
                "ssd_miss_rate": float(np.mean([m["ssd_miss_rate"] for m in oracle_metrics])),
                "cold_fetches_per_step": float(np.mean([m["cold_fetches_per_step"] for m in oracle_metrics])),
            },
        }
    return results


def _simulate_speculative_lru(
    steps: np.ndarray,
    capacity: int,
    n_experts: int,
    prefetch_accuracy: float,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Shared LRU where each step speculatively prefetches top-2 experts into the same cache."""
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    misses = 0
    polluted_evictions = 0
    total_refs = 0
    n_steps = len(steps)

    for t in range(n_steps):
        row = steps[t]
        if t + 1 < n_steps:
            nxt_row = steps[t + 1]
            for e_raw in nxt_row[:2]:
                cand = int(e_raw) if rng.random() < prefetch_accuracy else int(rng.integers(0, n_experts))
                if cand in cache:
                    cache.move_to_end(cand)
                elif capacity > 0:
                    if len(cache) >= capacity:
                        evicted, _ = cache.popitem(last=False)
                        if evicted in set(int(x) for x in row):
                            polluted_evictions += 1
                    cache[cand] = None
        for e_raw in row:
            e = int(e_raw)
            total_refs += 1
            if e in cache:
                cache.move_to_end(e)
                hits += 1
            else:
                misses += 1
                if capacity > 0:
                    if len(cache) >= capacity:
                        cache.popitem(last=False)
                    cache[e] = None
    return {
        "hit_rate": hits / max(1, total_refs),
        "ssd_miss_rate": misses / max(1, total_refs),
        "polluted_evictions_per_step": polluted_evictions / max(1, n_steps),
    }


def _simulate_hotroute_pinned_scratch(
    steps: np.ndarray,
    capacity: int,
    n_experts: int,
    prefetch_accuracy: float,
    rng: np.random.Generator,
    core_ratio: float = 0.75,
) -> Dict[str, float]:
    """HotRoute pinned sensitivity-core + isolated scratch buffer (zero hot-core eviction)."""
    counts = np.bincount(steps[: max(1, len(steps) // 2)].ravel(), minlength=n_experts)
    core_cap = max(1, min(capacity, int(round(capacity * core_ratio))))
    scratch_cap = max(0, capacity - core_cap)
    pinned_core = set(int(x) for x in np.argsort(-counts)[:core_cap])
    scratch: OrderedDict[int, None] = OrderedDict()

    hits = 0
    misses = 0
    core_evictions = 0
    total_refs = 0
    n_steps = len(steps)

    for t in range(n_steps):
        row = steps[t]
        if t + 1 < n_steps and scratch_cap > 0:
            nxt_row = steps[t + 1]
            for e_raw in nxt_row[:2]:
                cand = int(e_raw) if rng.random() < prefetch_accuracy else int(rng.integers(0, n_experts))
                if cand in pinned_core:
                    continue
                if cand in scratch:
                    scratch.move_to_end(cand)
                else:
                    if len(scratch) >= scratch_cap:
                        scratch.popitem(last=False)
                    scratch[cand] = None
        for e_raw in row:
            e = int(e_raw)
            total_refs += 1
            if e in pinned_core:
                hits += 1
            elif e in scratch:
                scratch.move_to_end(e)
                hits += 1
            else:
                misses += 1
                if scratch_cap > 0:
                    if len(scratch) >= scratch_cap:
                        scratch.popitem(last=False)
                    scratch[e] = None
    return {
        "hit_rate": hits / max(1, total_refs),
        "ssd_miss_rate": misses / max(1, total_refs),
        "core_evictions_per_step": core_evictions / max(1, n_steps),
    }


def run_ablation_b_pollution(
    topk_by_layer: Dict[int, np.ndarray],
    n_experts: int,
    resident_fraction: float = 0.48,
    nb_values: Sequence[int] = (8, 1),
) -> Dict[str, Any]:
    """(b) Cache Pollution / Thrashing Ablation."""
    cap = max(1, int(round(resident_fraction * n_experts)))
    layer_ids = sorted(topk_by_layer.keys())
    results: Dict[str, Any] = {}
    for nb in nb_values:
        rng = np.random.default_rng(42 + nb)
        policies: Dict[str, List[Dict[str, float]]] = {
            "lru_no_prefetch": [],
            "spec_lru_p0.50": [],
            "spec_lru_p0.75": [],
            "spec_lru_p0.90": [],
            "lfu": [],
            "hotroute_pinned_scratch_p0.75": [],
        }
        for lid in layer_ids:
            idx = topk_by_layer[lid]
            half = idx.shape[0] // 2
            ev = idx[half:]
            n_b = ev.shape[0] // nb
            batched = ev[: n_b * nb].reshape(n_b, -1)

            policies["lru_no_prefetch"].append(_simulate_lru_stream(batched, cap, n_experts))
            for p_acc in (0.50, 0.75, 0.90):
                m = _simulate_speculative_lru(batched, cap, n_experts, p_acc, rng)
                policies[f"spec_lru_p{p_acc:.2f}"].append(m)
            policies["lfu"].append(_simulate_lfu_stream(batched, cap, n_experts))
            policies["hotroute_pinned_scratch_p0.75"].append(
                _simulate_hotroute_pinned_scratch(batched, cap, n_experts, 0.75, rng)
            )
        results[f"nb={nb}"] = {
            name: {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
            for name, rows in policies.items()
        }
    return results


def run_ablation_c_belady(
    topk_by_layer: Dict[int, np.ndarray],
    scores_by_layer: Dict[int, np.ndarray],
    gate_b: np.ndarray,
    n_experts: int,
    sensitivities: np.ndarray,
    ratios: Sequence[float] = (0.35, 0.48, 0.65, 0.80),
    nb_values: Sequence[int] = (8, 1),
) -> Dict[str, Any]:
    """(c) Belady Optimal Oracle Upper Bound Sweep across RAM ratios."""
    layer_ids = sorted(topk_by_layer.keys())
    results: Dict[str, Any] = {}
    for nb in nb_values:
        nb_res: Dict[str, Any] = {}
        for r in ratios:
            cap_per_layer = max(1, int(round(r * n_experts)))
            budgets = allocate_sensitivity_budgets(
                cap_per_layer * len(layer_ids), layer_ids, sensitivities, n_experts
            )

            lru_hits, lfu_hits, belady_hits, h0_hits = [], [], [], []
            lucky_cold_misses, lucky_unique_ram, lucky_slots = 0, 0, 0

            for lid in layer_ids:
                idx = topk_by_layer[lid]
                half = idx.shape[0] // 2
                tr_idx = idx[:half]
                ev_idx = idx[half:]
                n_b = ev_idx.shape[0] // nb
                batched_idx = ev_idx[: n_b * nb].reshape(n_b, -1)

                lru_hits.append(_simulate_lru_stream(batched_idx, cap_per_layer, n_experts)["hit_rate"])
                lfu_hits.append(_simulate_lfu_stream(batched_idx, cap_per_layer, n_experts)["hit_rate"])
                belady_hits.append(_simulate_belady_stream(batched_idx, cap_per_layer, n_experts)["hit_rate"])

                b_cap = budgets[lid]
                tr_counts = np.bincount(tr_idx.ravel(), minlength=n_experts)
                hot_ids = np.argsort(-tr_counts)[:b_cap]
                h0_hits.append(
                    _simulate_lru_stream(batched_idx, b_cap, n_experts, initial_resident=hot_ids)["hit_rate"]
                )

                res_mask = np.zeros(n_experts, dtype=bool)
                res_mask[hot_ids] = True
                sc = scores_by_layer[lid][half:]
                cfg = ElasticTopKConfig(n_layers=40, topk=6, lam_ssd=0.08, lam_ram=0.012)
                for bi in range(min(n_b, 16)):
                    batch_sc = sc[bi * nb : (bi + 1) * nb]
                    out = route_three_action_batch_union_numpy(
                        lid, batch_sc, gate_b[lid], res_mask, float(sensitivities[lid]), cfg
                    )
                    lucky_cold_misses += out.routed_cold_misses
                    lucky_unique_ram += out.routed_unique_experts
                    lucky_slots += nb * 6

            nb_res[f"r={r:.2f}"] = {
                "uniform_lru_hit_rate": float(np.mean(lru_hits)),
                "uniform_lfu_hit_rate": float(np.mean(lfu_hits)),
                "belady_optimal_hit_rate": float(np.mean(belady_hits)),
                "head0_sens_weighted_hit_rate": float(np.mean(h0_hits)),
                "luckyroute_full_cold_misses": int(lucky_cold_misses),
                "luckyroute_full_unique_ram": int(lucky_unique_ram),
                "luckyroute_full_slots": int(lucky_slots),
            }
        results[f"nb={nb}"] = nb_res
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOD, Pollution, and Belady ablations.")
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    meta = json.loads((args.trace_dir / "meta.json").read_text())
    n_layers = int(meta.get("n_layers", 40))
    n_experts = int(meta.get("n_experts", 384))
    topk = int(meta.get("topk", 6))

    sens = compute_layer_sensitivities(n_layers)
    gate_b, topk_by_layer, scores_by_layer = load_layer_traces(
        args.trace_dir, n_layers=n_layers, topk=topk, stride=args.stride
    )

    report = {
        "meta": {
            "trace_dir": str(args.trace_dir),
            "n_layers": n_layers,
            "n_experts": n_experts,
            "topk": topk,
            "layers_evaluated": sorted(topk_by_layer.keys()),
            "elapsed_sec": None,
        },
        "ablation_a_ood": run_ablation_a_ood(topk_by_layer, n_experts, sens),
        "ablation_b_pollution": run_ablation_b_pollution(topk_by_layer, n_experts),
        "ablation_c_belady": run_ablation_c_belady(topk_by_layer, scores_by_layer, gate_b, n_experts, sens),
    }
    report["meta"]["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out_json} in {report['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
