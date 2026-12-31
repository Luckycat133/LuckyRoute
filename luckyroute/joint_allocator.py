"""Offline joint capacity and routing calibration.

The discrete optimizer is exact for its input cost tables. Miss estimates and
layerwise KL proxies still require validation after full-model deployment.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ._safety import atomic_write_text, env_path, read_text_bounded

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS_DIR = env_path("LUCKYROUTE_ARTIFACTS_DIR", _REPO_ROOT / "artifacts")
DATA_DIR = env_path(
    "LUCKYROUTE_DATA_DIR",
    Path("artifacts/traces/moe_predictor/data"),
)
PROFILES_PATH = _ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
OUT_PATH = _ARTIFACTS_DIR / "deepseek_v41_joint_alloc.json"

# Stock MoE-CORE v2 capacities @ 0.50 (sum=7680)
MOE_CORE_V2_CAPS = [
    288, 288, 216, 216, 208, 224, 176, 184, 176, 168,
    192, 176, 208, 224, 168, 248, 144, 192, 184, 264,
    176, 160, 184, 216, 144, 128, 136, 192, 136, 152,
    160, 168, 160, 184, 176, 184, 176, 232, 232, 240,
]

# Real live misses observed under E8_hr_fast_bu_rp in OMLX_V41_PROFILE=1 (517 verify cycles)
LIVE_E8_MISSES = [
    171, 107, 86, 86, 101, 107, 74, 91, 126, 141, 117, 143, 164, 178, 165, 280,
    161, 153, 159, 245, 174, 174, 164, 243, 143, 90, 131, 137, 116, 135, 143, 129,
    120, 130, 143, 144, 151, 146, 156, 156,
]

# Real live misses observed under E11_joint_turbo_v2 in OMLX_V41_PROFILE=1 (812 verify cycles)
LIVE_E11_MISSES = [
    178, 120, 93, 78, 91, 100, 67, 96, 112, 109, 91, 105, 130, 150, 117, 225,
    95, 120, 109, 217, 110, 123, 116, 196, 89, 57, 72, 93, 74, 90, 82, 86,
    96, 99, 98, 110, 100, 156, 173, 197,
]


def solve_generic_joint_allocation(
    layer_tables: List[List[Tuple[int, float, float, float]]],
    total_slots: int,
    lam_miss: float,
    layer_priorities: List[float],
    cap_bounds: Tuple[int, int] = (96, 384),
    live_miss_weights: Optional[List[float]] = None,
) -> Tuple[List[int], List[float]]:
    """Minimize the tabulated KL proxy plus weighted misses at an exact slot sum.

    A layer contributes exactly one (capacity, penalty, miss rate, KL) row.
    Equal-capacity rows can be collapsed before the multiple-choice knapsack
    recurrence. Priorities only resolve cost ties, never change the objective.
    An unattainable budget is an error, including gaps inside the grid.
    """
    n = len(layer_tables)
    weights = live_miss_weights if live_miss_weights is not None else [1.0] * n
    if not n or len(weights) != n or len(layer_priorities) != n:
        raise ValueError("expected one priority and weight per nonempty layer")
    low, high = cap_bounds
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer))
           for x in (total_slots, low, high)) or not 0 <= low <= high:
        raise ValueError("expected integer slots and ordered nonnegative bounds")
    if not math.isfinite(lam_miss) or lam_miss < 0 or not all(map(math.isfinite, layer_priorities)):
        raise ValueError("invalid miss multiplier or layer priority")

    # Process the highest priority last, breaking ties in its favour.
    order = sorted(range(n), key=lambda i: (layer_priorities[i], -i))
    choices: List[Dict[int, Tuple[float, float]]] = []
    for layer in order:
        weight = float(weights[layer])
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"invalid miss weight at layer {layer}")
        best: Dict[int, Tuple[float, float]] = {}
        for cap, delta, miss, kl in layer_tables[layer]:
            if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)):
                raise ValueError(f"noninteger capacity at layer {layer}")
            if not low <= cap <= high:
                continue
            cost = float(kl) + float(lam_miss) * weight * float(miss)
            if not all(map(math.isfinite, (delta, miss, kl, cost))) or min(delta, miss, kl) < 0:
                raise ValueError(f"invalid cost or penalty at layer {layer}")
            candidate = (cost, float(delta))
            if cap not in best or candidate < best[cap]:
                best[int(cap)] = candidate
        if not best:
            raise ValueError(f"layer {layer} has no admissible rows")
        choices.append(best)

    minima = [min(rows) for rows in choices]
    spans = [max(rows) - lo for rows, lo in zip(choices, minima)]
    target = int(total_slots) - sum(minima)
    stride = math.gcd(*(c - lo for rows, lo in zip(choices, minima) for c in rows)) or 1
    infeasible = f"no feasible allocation for {total_slots} slots on the supplied grid"
    if not 0 <= target <= sum(spans) or target % stride:
        raise ValueError(infeasible)
    target //= stride
    # Use only reachable states for sparse, potentially very wide input grids.
    # For ordinary expert counts shift whole cost vectors at once in NumPy.
    sparse = target > 1_000_000 // n
    trace = []
    costs = {0: 0.0} if sparse else np.zeros(1, dtype=np.float64)
    remaining = sum(spans) // stride
    for rows, lo, span in zip(choices, minima, spans):
        remaining -= span // stride
        if sparse:
            next_costs, parent = {}, {}
            for cap in sorted(rows, reverse=True):
                offset = (cap - lo) // stride
                for used, prev in costs.items():
                    dest = used + offset
                    if target - remaining <= dest <= target:
                        value = prev + rows[cap][0]
                        if value < next_costs.get(dest, math.inf):
                            next_costs[dest], parent[dest] = value, cap
        else:
            size = min(target + 1, len(costs) + span // stride)
            next_costs = np.full(size, np.inf)
            parent = np.full(size, -1, dtype=np.int64)
            for cap in sorted(rows, reverse=True):
                offset = (cap - lo) // stride
                if offset >= size:
                    continue
                dest = slice(offset, offset + len(costs))
                old = next_costs[dest]
                values = costs[:len(old)] + rows[cap][0]
                improved = values < old
                np.copyto(old, values, where=improved)
                np.copyto(parent[dest], cap, where=improved)
        costs = next_costs
        trace.append(parent)
    if (sparse and target not in costs) or not math.isfinite(costs[target]):
        raise ValueError(infeasible)

    caps, deltas = [0] * n, [0.0] * n
    for i in reversed(range(n)):
        cap = int(trace[i][target])
        caps[order[i]], deltas[order[i]] = cap, choices[i][cap][1]
        target -= (cap - minima[i]) // stride
    return caps, deltas


def load_layer_data(profiles_path: Path = PROFILES_PATH) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray]:
    gate_b = np.load(DATA_DIR / "gate_biases_fp32.npy")
    prof = json.loads(read_text_bounded(profiles_path))
    sens = prof["layer_sensitivity"]
    kl_d035 = np.array([r["measured_kl_d035"] for r in sens], dtype=np.float64)
    val_saved_d035 = np.array([r["val_miss_saved_d035"] for r in sens], dtype=np.float64)
    kl_per_sub = kl_d035 / np.maximum(val_saved_d035, 1e-4)  # Sensitivity proxy per displaced fraction

    train_ranks: List[np.ndarray] = []
    val_effs: List[np.ndarray] = []
    val_top_exact: List[np.ndarray] = []
    for lid in range(40):
        tr_idx = np.load(DATA_DIR / "train" / f"top8_L{lid:02d}.npy")
        counts = np.bincount(tr_idx.reshape(-1), minlength=384)
        order = np.argsort(-counts, kind="stable")
        train_ranks.append(order)

        sc_va = np.load(DATA_DIR / "val_prefill" / f"scores_L{lid:02d}.npy").astype(np.float32)
        eff = sc_va + gate_b[lid][None, :]
        val_effs.append(eff)
        top_ex = np.argsort(-eff, axis=-1, kind="stable")[:, :6].copy()
        val_top_exact.append(top_ex)
    return kl_per_sub, train_ranks, val_effs, val_top_exact, kl_d035


def eval_layer_point(
    eff: np.ndarray,
    top_ex: np.ndarray,
    hot_rank_order: np.ndarray,
    cap: int,
    delta: float,
    rank0_scale: float = 1.0,
    topk: Optional[int] = None,
) -> Tuple[float, float]:
    """Return (cold_miss_rate, substituted_route_fraction) at (cap, delta, rank0_scale)."""
    n, e = eff.shape
    k = int(topk) if topk is not None else int(top_ex.shape[-1])
    hot = np.zeros(e, dtype=np.bool_)
    hot[hot_rank_order[:cap]] = True

    if delta <= 0.0:
        miss_rate = float(np.mean(~hot[top_ex]))
        return miss_rate, 0.0

    # Exact baseline misses
    base_cold = ~hot[top_ex]
    pen = np.where(hot, 0.0, delta).astype(np.float32)

    if k >= e:
        sel = np.broadcast_to(np.arange(e, dtype=np.int64)[None, :], (n, e))
    elif rank0_scale != 1.0:
        # Rank-0 uses reduced penalty rank0_scale * delta; ranks 1..(k-1) use full delta
        adj0 = eff - (rank0_scale * pen)[None, :]
        r0 = np.argmax(adj0, axis=-1)
        if k == 1:
            sel = r0[:, None]
        else:
            adj = eff - pen[None, :]
            adj[np.arange(n), r0] = -np.inf
            r_rest = np.argsort(-adj, axis=-1, kind="stable")[:, : k - 1]
            sel = np.concatenate([r0[:, None], r_rest], axis=-1)
    else:
        adj = eff - pen[None, :]
        sel = np.argsort(-adj, axis=-1, kind="stable")[:, :k]

    miss_rate = float(np.mean(~hot[sel]))
    # Substituted fraction = fraction of exact top-k routes replaced by hot experts
    sub_frac = max(0.0, float(np.mean(base_cold)) - miss_rate)
    return miss_rate, sub_frac


class _Ranked(NamedTuple):
    score: np.ndarray
    ids: np.ndarray


def _pair_grid(eff: np.ndarray, order: np.ndarray, capacities: Sequence[int], k: int):
    """Build all hot/cold order statistics in two scans of one score sort.

    At each capacity change it suffices to merge the previous k best ranks
    with the newly visible ranks. IDs resolve ties across the two lists.
    """
    n, e = eff.shape
    caps = sorted(set(capacities))
    if not caps or caps[0] < 0 or caps[-1] > e or not 1 <= k <= e:
        raise ValueError("invalid grid or top-k")
    dtype = np.uint16 if e <= np.iinfo(np.uint16).max else np.int32
    by_score = np.argsort(-eff, axis=1, kind="stable").astype(dtype)
    inverse = np.empty_like(by_score)
    np.put_along_axis(inverse, by_score, np.arange(e, dtype=dtype)[None, :], axis=1)
    by_frequency = inverse[:, order]
    ids = np.pad(by_score, ((0, 0), (0, 1)), constant_values=e)
    scores = np.pad(eff, ((0, 0), (0, 1)), constant_values=-np.inf)

    def scan(start, sequence):
        best = np.full((n, k), e, dtype=dtype)
        result = {}
        for cap in sequence:
            lo, hi = sorted((start, cap))
            merged = np.concatenate((best, by_frequency[:, lo:hi]), axis=1)
            best = np.sort(merged, axis=1)[:, :k]
            top = np.take_along_axis(ids, best, axis=1)
            result[cap] = _Ranked(np.take_along_axis(scores, top, axis=1), top)
            start = cap
        return result

    hot = scan(0, caps)
    cold = scan(e, reversed(caps))
    return {cap: (hot[cap], cold[cap], _eval_from_top_pair(hot[cap], cold[cap], 0., 1.)[0])
            for cap in caps}


def _eval_from_top_pair(
    top_hot: _Ranked,
    top_cold: _Ranked,
    delta: float,
    rank0_scale: float,
    base_mr: Optional[float] = None,
) -> Tuple[float, float]:
    """Count winning cold entries against the reversed hot list in O(k) per row.

    The surrogate has a uniform penalty on cold experts in a layer. For each
    rank j, cold[j] wins a seat iff it precedes hot[k-1-j] in the sorted merge.
    A different penalty at rank zero requires removing the leader first.
    """
    k = top_hot.score.shape[-1]

    def wins(cold, hot, penalty):
        left = top_cold.score[:, cold] - penalty
        right = top_hot.score[:, hot]
        return (left > right) | ((left == right) & (top_cold.ids[:, cold] < top_hot.ids[:, hot]))

    if base_mr is None:
        base_mr = float(np.mean(wins(slice(None), slice(None, None, -1), 0.)))
    if delta <= 0.0:
        return base_mr, 0.0

    if rank0_scale == 1.0:
        mr = float(np.mean(wins(slice(None), slice(None, None, -1), delta)))
    else:
        cold_first = wins(0, 0, np.float32(rank0_scale) * np.float32(delta))
        if k == 1:
            mr = float(np.mean(cold_first))
        else:
            after_cold = wins(slice(1, None), slice(k-2, None, -1), delta).sum(axis=1)
            after_hot = wins(slice(None, -1), slice(None, 0, -1), delta).sum(axis=1)
            mr = float(np.mean(np.where(cold_first, 1 + after_cold, after_hot))) / k
    return mr, max(0.0, base_mr - mr)


def solve_joint_allocation(
    total_slots: int = 7680,
    cap_grid: Tuple[int, ...] = (96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384),
    delta_grid: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.38, 0.45, 0.55, 0.65, 0.80, 0.95, 1.15, 1.40),
    lam_miss: float = 0.025,
    kl_power: float = 1.65,
) -> Dict[str, Any]:
    """Optimize a discrete (C_L, delta_L) table for proxy KL + miss cost
    subject to sum_L C_L == total_slots."""
    t0 = time.perf_counter()
    kl_per_sub, train_ranks, val_effs, _, kl_d035 = load_layer_data()

    # Precompute exact (miss, est_kl) table for all 40 layers x |cap_grid| x |delta_grid|
    # A power-law proxy is calibrated at delta=0.35 for each layer.
    # Rank-0 protection = 0.55 on sensitive L00..L15, 0.75 on L16..L23, 1.0 on insensitive L24..L39!
    rank0_by_layer = [0.55 if l < 16 else (0.75 if l < 24 else 1.0) for l in range(40)]  # noqa: E741
    table: List[List[Tuple[int, float, float, float]]] = []  # per layer: list of (cap, delta, miss, kl)
    pairs = [_pair_grid(eff, rank, [*cap_grid, 192, core], 6)
             for eff, rank, core in zip(val_effs, train_ranks, MOE_CORE_V2_CAPS)]

    def point(lid, cap, d, scale):
        hot, cold, base = pairs[lid][cap]
        return _eval_from_top_pair(hot, cold, d, scale, base)

    # Reference substitution at (cap=192, delta=0.35) for convex calibration
    ref_sub_035 = []
    for lid in range(40):
        _, s035 = point(lid, 192, 0.35, 1.0)
        ref_sub_035.append(max(s035, 1e-4))
    for lid in range(40):
        rows = []
        r0s = rank0_by_layer[lid]
        s_ref = ref_sub_035[lid]
        for cap in cap_grid:
            for d in delta_grid:
                mr, sub = point(lid, cap, d, r0s)
                # Convex KL model anchored EXACTLY at measured_kl_d035 when sub == s_ref!
                est_kl = float(kl_d035[lid] * ((sub / s_ref) ** kl_power)) if sub > 0 else 0.0
                rows.append((cap, d, mr, est_kl))
        table.append(rows)

    def eval_profile(caps: List[int], deltas: List[float], r0s: List[float]) -> Dict[str, float]:
        tot_m, tot_kl = 0.0, 0.0
        for lid in range(40):
            mr, sub = point(lid, caps[lid], deltas[lid], r0s[lid])
            tot_m += mr
            tot_kl += float(kl_d035[lid] * ((sub / ref_sub_035[lid]) ** kl_power)) if sub > 0 else 0.0
        return {
            "sum_caps": int(sum(caps)),
            "avg_miss_rate": round(tot_m / 40.0, 5),
            "avg_hit_rate": round(1.0 - tot_m / 40.0, 5),
            "est_total_kl": round(tot_kl, 5),
            "shallow_L00_L15_avg_cap": round(float(np.mean(caps[:16])), 1),
            "mid_L16_L23_avg_cap": round(float(np.mean(caps[16:24])), 1),
            "deep_L24_L39_avg_cap": round(float(np.mean(caps[24:])), 1),
        }

    # Evaluate baselines on identical val set
    prof = json.loads(read_text_bounded(PROFILES_PATH))
    e8_deltas = prof["profiles"]["taper_fast_bu_rp"]["deltas"]
    e8_r0 = [0.65] * 40
    # Note: E8 has redundancy_alpha=0.45 (~0.77 avg scale); approximate effective delta
    e8_eff_deltas = [d * 0.77 for d in e8_deltas]

    base_unif = eval_profile([192] * 40, [0.0] * 40, [1.0] * 40)
    base_core = eval_profile(MOE_CORE_V2_CAPS, [0.0] * 40, [1.0] * 40)
    base_e8 = eval_profile(MOE_CORE_V2_CAPS, e8_eff_deltas, e8_r0)

    print(f"[JointAlloc] Precomputed 40 x {len(cap_grid)} x {len(delta_grid)} table in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  Baseline Uniform192 Exact : hit={base_unif['avg_hit_rate']*100:.2f}% | miss={base_unif['avg_miss_rate']*100:.2f}% | est_KL={base_unif['est_total_kl']:.4f}")
    print(f"  Baseline MoE-CORE v2 Exact: hit={base_core['avg_hit_rate']*100:.2f}% | miss={base_core['avg_miss_rate']*100:.2f}% | est_KL={base_core['est_total_kl']:.4f}")
    print(f"  Current Champion E8 (Core): hit={base_e8['avg_hit_rate']*100:.2f}% | miss={base_e8['avg_miss_rate']*100:.2f}% | est_KL={base_e8['est_total_kl']:.4f} | caps(S/M/D)={base_e8['shallow_L00_L15_avg_cap']}/{base_e8['mid_L16_L23_avg_cap']}/{base_e8['deep_L24_L39_avg_cap']}")

    # Solve each trade-off on the same admissible grid.
    joint_profiles: Dict[str, Any] = {}
    for pname, lm in [
        ("joint_balanced", 0.15),
        ("joint_fast", 0.32),
        ("joint_turbo", 0.65),
        ("joint_extreme", 1.25),
    ]:
        caps, deltas = solve_generic_joint_allocation(
            table, total_slots, lm, kl_per_sub.tolist(), (min(cap_grid), max(cap_grid))
        )
        stats = eval_profile(caps, deltas, rank0_by_layer)
        miss_vs_e8 = (1.0 - stats["avg_miss_rate"] / max(base_e8["avg_miss_rate"], 1e-9)) * 100.0
        kl_vs_e8 = (stats["est_total_kl"] / max(base_e8["est_total_kl"], 1e-9) - 1.0) * 100.0
        print(
            f"  {pname:16s} (sum={stats['sum_caps']}): hit={stats['avg_hit_rate']*100:.2f}% | miss={stats['avg_miss_rate']*100:.2f}% "
            f"({miss_vs_e8:+.1f}% vs E8!) | est_KL={stats['est_total_kl']:.4f} ({kl_vs_e8:+.1f}% vs E8!) "
            f"| caps(S/M/D)={stats['shallow_L00_L15_avg_cap']}/{stats['mid_L16_L23_avg_cap']}/{stats['deep_L24_L39_avg_cap']}"
        )
        joint_profiles[pname] = {
            "caps_050": caps,
            "deltas": deltas,
            "rank0_scales": rank0_by_layer,
            "stats": stats,
            "miss_reduction_vs_e8_pct": round(miss_vs_e8, 1),
            "kl_change_vs_e8_pct": round(kl_vs_e8, 1),
        }

    out = {
        "total_slots_050": total_slots,
        "baselines": {
            "uniform_192_exact": base_unif,
            "moe_core_v2_exact": base_core,
            "champion_e8_moe_core": base_e8,
        },
        "joint_profiles": joint_profiles,
    }
    atomic_write_text(OUT_PATH, json.dumps(out, indent=2))
    print(f"\n[JointAlloc] Saved exact joint solutions to {OUT_PATH}", flush=True)
    return out


def fit_empirical_kl_exponent(
    pareto_path: Path = _ARTIFACTS_DIR / "pareto_report.json",
    subs: Optional[Sequence[float]] = None,
    kls: Optional[Sequence[float]] = None,
    clamp: Optional[Tuple[float, float]] = None,
    fallback: float = 2.0,
) -> Dict[str, float]:
    """Empirically fit KL(sub) = a * sub^gamma on measured full-vocab uniform-penalty sweep.

    Accepts either direct `(subs, kls)` arrays (for universal multi-model calibration) or
    reads legacy DeepSeek-V4.1 `pareto_report.json` when `subs`/`kls` are omitted.
    """
    if (subs is None) != (kls is None):
        raise ValueError("supply both subs and kls")
    if clamp is not None and (len(clamp) != 2 or not all(map(math.isfinite, clamp))
                              or not 0 < clamp[0] <= clamp[1]):
        raise ValueError("expected ordered positive finite exponent limits")
    if not math.isfinite(fallback) or fallback <= 0:
        raise ValueError("invalid fallback exponent")
    if subs is None:
        pq = json.loads(read_text_bounded(pareto_path))["quality"]
        base_mr = float(pq["exact"]["cold_miss_rate"])
        probes = [pq[key] for key in ("uniform_d020", "uniform_d040", "uniform_d070")]
        subs = [base_mr - float(probe["cold_miss_rate"]) for probe in probes]
        kls = [float(probe["kl_mean"]) for probe in probes]
    x, y = (np.asarray(v, dtype=np.float64) for v in (subs, kls))
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("expected matching 1D subs and kls")
    valid = np.isfinite(x) & np.isfinite(y) & (x > 1e-6) & (y > 1e-8)
    log_x, observed = np.log(x[valid]), y[valid]
    if len(log_x) < 2 or np.std(log_x) < 1e-6:
        gamma = float(np.clip(fallback, *clamp)) if clamp else fallback
        return {"a": 1.0, "gamma": round(gamma, 4), "r2": 0.0}
    log_y = np.log(observed)
    slope = np.polyfit(log_x, log_y, 1)[0]
    # Refit the intercept after constraining gamma. Report the original-scale
    # R² of the exported coefficients, including negative R² if the fit is poor.
    gamma = round(float(np.clip(slope, *clamp) if clamp else slope), 4)
    a = float(np.exp(np.mean(log_y - gamma * log_x)))
    pred = a * x[valid] ** gamma
    ss = float(np.sum((observed - observed.mean()) ** 2))
    err = float(np.sum((observed - pred) ** 2))
    r2 = 1.0 - err / ss if ss > 0.0 else float(np.allclose(pred, observed))
    return {"a": a, "gamma": gamma, "r2": round(r2, 6)}


def solve_model_joint_profiles(
    layer_kls: Any,
    val_effs: Sequence[np.ndarray],
    train_ranks: Sequence[np.ndarray],
    n_experts: int,
    topk: int,
    resident_fraction: float,
    gamma: float = 2.0,
    delta_grid: Optional[Sequence[float]] = None,
    model_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model-agnostic pure-validation Head 0 + Head 1 joint profile solver (ZERO live-trace dependency).

    Works for ANY `(n_layers, n_experts, topk, score_func, penalty_space)` and builds 3 runnable
    profiles (`head0_only`, `lucky_pareto`, `lucky_speed`) strictly conserving
    `sum(caps) == round(n_experts * resident_fraction) * n_layers` within
    `[max(topk, int(round(base_cap * 0.55))), min(n_experts, int(round(base_cap * 1.65)))]`.
    """
    n_layers = len(val_effs)
    if n_layers == 0:
        raise ValueError("val_effs must contain at least one layer")
    if len(train_ranks) != n_layers or len(layer_kls) != n_layers:
        raise ValueError(
            f"Length mismatch: val_effs={n_layers}, train_ranks={len(train_ranks)}, layer_kls={len(layer_kls)}"
        )

    if isinstance(layer_kls[0], dict):
        kls = np.array([max(float(r.get("kl", 0.0)), 1e-7) for r in layer_kls], dtype=np.float64)
    else:
        kls = np.array([max(float(x), 1e-7) for x in layer_kls], dtype=np.float64)

    effs_f32 = [np.asarray(e, dtype=np.float32) for e in val_effs]
    ranks_i32 = [np.asarray(r, dtype=np.int64) for r in train_ranks]
    meta = dict(model_meta or {})
    kl_power = float(gamma)

    raw_base_cap = int(round(n_experts * float(resident_fraction)))
    if not 1 <= topk <= n_experts or not 0 < resident_fraction <= 1 or raw_base_cap < 1:
        raise ValueError("invalid expert count, topk or resident fraction")
    if not math.isfinite(kl_power) or kl_power <= 0:
        raise ValueError("gamma must be finite and positive")
    for lid, (eff, ranks) in enumerate(zip(effs_f32, ranks_i32)):
        if (eff.ndim != 2 or not eff.shape[0] or eff.shape[1] != n_experts
                or not np.isfinite(eff).all()
                or not np.array_equal(np.sort(ranks), np.arange(n_experts))):
            raise ValueError(f"invalid scores or expert ranking at layer {lid}")
    base_cap = raw_base_cap
    total_slots = raw_base_cap * n_layers
    cap_lo = max(int(topk), int(round(base_cap * 0.55)))
    cap_hi = min(int(n_experts), int(round(base_cap * 1.65)))
    if cap_lo > base_cap:
        cap_lo = min(cap_lo, base_cap)
    if cap_hi < base_cap:
        cap_hi = max(cap_hi, base_cap)

    step = max(1, (cap_hi - cap_lo) // 16)
    cap_grid = sorted(set(list(range(cap_lo, cap_hi + 1, step)) + [cap_lo, base_cap, cap_hi]))

    # Estimate scale-invariant routing margin distribution from validation effective keys
    pair_cache = [_pair_grid(eff, order, cap_grid, topk)
                  for eff, order in zip(effs_f32, ranks_i32)]
    base_pairs = [grid[base_cap] for grid in pair_cache]
    margins_chunks: List[np.ndarray] = []
    base_mrs: List[float] = []
    for l in range(n_layers):  # noqa: E741
        th, tc, bmr = base_pairs[l]
        base_mrs.append(bmr)
        # Positive switching margin of cold experts beating the weakest top-k hot expert
        with np.errstate(invalid="ignore"):
            m = tc.score - th.score[:, ::-1]
        pos = m[(m > 0.0) & np.isfinite(m)]
        if pos.size > 0:
            margins_chunks.append(pos)
    base_mr = float(np.mean(base_mrs))

    if meta.get("probe_delta") is not None and float(meta["probe_delta"]) > 0.0:
        ref_delta = float(meta["probe_delta"])
    elif margins_chunks:
        all_m = np.concatenate(margins_chunks)
        p75 = float(np.percentile(all_m, 75))
        ref_delta = max(0.02, round(p75 * 1.5, 4))
    else:
        ref_delta = 0.35

    if delta_grid is None:
        mults = (0.0, 0.12, 0.25, 0.40, 0.55, 0.75, 1.0, 1.25, 1.55, 1.90, 2.35, 2.90, 3.60, 4.50, 5.80, 7.50)
        d_grid = sorted({round(ref_delta * m, 5) for m in mults})
    else:
        d_grid = sorted({max(0.0, float(d)) for d in delta_grid} | {0.0})

    # Reference substitution at (base_cap, ref_delta, rank0_scale=1.0) for convex KL anchoring
    ref_subs: List[float] = []
    for l in range(n_layers):  # noqa: E741
        th, tc, _ = base_pairs[l]
        _, s_ref = _eval_from_top_pair(th, tc, ref_delta, 1.0, base_mr=base_mrs[l])
        ref_subs.append(max(s_ref, 1e-4))

    priorities = [float(kls[l]) for l in range(n_layers)]  # noqa: E741
    mean_kl = max(float(np.mean(kls)), 1e-7)
    sens_weights = [float(np.clip((kls[l] / mean_kl) ** 0.5, 0.25, 4.0)) for l in range(n_layers)]  # noqa: E741

    def _eval_exact_profile(caps: List[int], deltas: List[float], r0s: List[float]) -> Tuple[float, float]:
        tot_m = 0.0
        tot_kl = 0.0
        for l in range(n_layers):  # noqa: E741
            th, tc, bmr_c = pair_cache[l][caps[l]]
            mr, sub = _eval_from_top_pair(th, tc, deltas[l], r0s[l], base_mr=bmr_c)
            tot_m += mr
            if sub > 0.0:
                tot_kl += float(kls[l] * ((sub / ref_subs[l]) ** kl_power))
        return tot_m / float(n_layers), tot_kl

    def _band_avgs(caps: List[int]) -> List[float]:
        s_end = max(1, int(math.ceil(0.3 * n_layers)))
        m_end = max(s_end + 1, int(math.ceil(0.6 * n_layers)))
        sh = float(np.mean(caps[:s_end]))
        md = float(np.mean(caps[s_end:m_end])) if s_end < m_end and m_end <= n_layers else sh
        dp = float(np.mean(caps[m_end:])) if m_end < n_layers else md
        return [round(sh, 1), round(md, 1), round(dp, 1)]

    # 1. Head 0 only (sensitivity-aware caps, all deltas = 0.0, head2_enabled = False)
    head0_tables: List[List[Tuple[int, float, float, float]]] = [
        [(cap, 0.0, pair_cache[l][cap][2], 0.0) for cap in cap_grid]
        for l in range(n_layers)  # noqa: E741
    ]
    head0_caps, head0_deltas = solve_generic_joint_allocation(
        layer_tables=head0_tables,
        total_slots=total_slots,
        lam_miss=1.0,
        layer_priorities=priorities,
        cap_bounds=(cap_lo, cap_hi),
        live_miss_weights=sens_weights,
    )
    h0_r0s = [1.0] * n_layers
    h0_mr, h0_kl = _eval_exact_profile(head0_caps, head0_deltas, h0_r0s)

    # 2 & 3. Joint Head 0 + Head 1 profiles (`lucky_pareto`, `lucky_speed`)
    max_d_grid = max(d_grid) if d_grid else ref_delta * 7.5
    joint_specs = [
        # (name, target_miss_cut, r0_sh, r0_mid, max_d_sh_mult, red_alpha, head2_max_src)
        ("lucky_pareto", 0.65, 0.45, 0.75, 0.75, 0.40, int(round(0.5 * n_layers))),
        ("lucky_speed", 0.785, 0.55, 0.80, 1.05, 0.30, None),
    ]

    profiles: Dict[str, Any] = {
        "head0_only": {
            "mode": "off",
            "caps": [int(c) for c in head0_caps],
            "caps_resident_fraction": float(resident_fraction),
            "deltas": [0.0] * n_layers,
            "rank0_scales": h0_r0s,
            "redundancy_alpha": 0.0,
            "batch_union": False,
            "spec_anchor_scale": 0.85,
            "spec_pos_slope": 0.16,
            "layer_aware_spec_slope": True,
            "adaptive_shift_boost": True,
            "head2_enabled": False,
            "use_head2": False,
            "head2_max_src_layer": None,
            "stats": {
                "sum_caps": int(sum(head0_caps)),
                "avg_miss_rate": round(h0_mr, 5),
                "miss_reduction_pct": round((1.0 - h0_mr / max(base_mr, 1e-9)) * 100.0, 1) if base_mr > 1e-9 else 0.0,
                "est_total_kl": round(h0_kl, 5),
                "caps_S_M_D": _band_avgs(head0_caps),
            },
        }
    }

    shallow_cut = 0.3 * n_layers
    mid_cut = 0.6 * n_layers
    non_shallow_span = max(1.0, float(n_layers) - math.ceil(shallow_cut))

    for pname, target_cut, r0_sh, r0_mid, max_d_sh_mult, red_alpha, h2_max_src in joint_specs:
        r0s = [
            float(r0_sh) if l < shallow_cut else (float(r0_mid) if l < mid_cut else 1.0)
            for l in range(n_layers)  # noqa: E741
        ]
        max_d_sh = max_d_sh_mult * ref_delta
        tables: List[List[Tuple[int, float, float, float]]] = []
        for l in range(n_layers):  # noqa: E741
            if l < shallow_cut:
                d_cap = max_d_sh
            else:
                frac = min(1.0, max(0.0, (float(l) - shallow_cut + 1.0) / non_shallow_span))
                d_cap = max_d_sh + (max_d_grid - max_d_sh) * frac
            allowed_d = [d for d in d_grid if d <= d_cap + 1e-9] or [0.0]
            rows: List[Tuple[int, float, float, float]] = []
            for cap in cap_grid:
                th, tc, bmr_c = pair_cache[l][cap]
                for d in allowed_d:
                    mr, sub = _eval_from_top_pair(th, tc, d, r0s[l], base_mr=bmr_c)
                    est_kl = float(kls[l] * ((sub / ref_subs[l]) ** kl_power)) if sub > 0.0 else 0.0
                    rows.append((cap, d, mr, est_kl))
            tables.append(rows)

        target_mr = base_mr * (1.0 - target_cut)
        kl_scale = max(float(np.mean(kls)), 1e-5)
        lo_lam = 1e-4 * kl_scale
        hi_lam = 2e3 * kl_scale

        def _solve_lam(lm: float, _tables=tables, _r0s=r0s) -> Tuple[List[int], List[float], float, float, float]:
            c_l, d_l = solve_generic_joint_allocation(
                layer_tables=_tables,
                total_slots=total_slots,
                lam_miss=lm,
                layer_priorities=priorities,
                cap_bounds=(cap_lo, cap_hi),
            )
            mr_l, kl_l = _eval_exact_profile(c_l, d_l, _r0s)
            return c_l, d_l, mr_l, kl_l, lm

        # Expand hi_lam if needed so upper bracket achieves target_mr (when feasible)
        hi_sol = _solve_lam(hi_lam)
        for _ in range(6):
            if hi_sol[2] <= target_mr:
                break
            hi_lam *= 4.0
            nxt = _solve_lam(hi_lam)
            hi_sol = nxt

        best_sol = hi_sol
        best_err = abs(best_sol[2] - target_mr)
        for _ in range(14):
            mid_lam = math.sqrt(lo_lam * hi_lam)
            cand = _solve_lam(mid_lam)
            err = abs(cand[2] - target_mr)
            if err < best_err:
                best_sol, best_err = cand, err
            if cand[2] > target_mr:
                lo_lam = mid_lam
            else:
                hi_lam = mid_lam

        caps_opt, deltas_opt, mr_opt, kl_opt, lam_opt = best_sol
        # Compensate slightly for dynamic redundancy scaling (~1 - 0.35*red_alpha) on live inference
        eff_scale = 1.0 / max(1.0 - 0.35 * red_alpha, 0.75)
        max_live_d = max_d_grid * 1.15
        live_deltas = [round(min(max_live_d, float(d) * eff_scale), 4) for d in deltas_opt]

        profiles[pname] = {
            "mode": "calibrated",
            "caps": [int(c) for c in caps_opt],
            "caps_resident_fraction": float(resident_fraction),
            "deltas": live_deltas,
            "rank0_scales": r0s,
            "redundancy_alpha": float(red_alpha),
            "batch_union": True,
            "spec_anchor_scale": 0.85,
            "spec_pos_slope": 0.16,
            "layer_aware_spec_slope": True,
            "adaptive_shift_boost": True,
            "head2_enabled": True,
            "use_head2": True,
            "head2_max_src_layer": h2_max_src,
            "stats": {
                "sum_caps": int(sum(caps_opt)),
                "lambda_miss": round(float(lam_opt), 6),
                "avg_miss_rate": round(mr_opt, 5),
                "miss_reduction_pct": round((1.0 - mr_opt / max(base_mr, 1e-9)) * 100.0, 1) if base_mr > 1e-9 else 0.0,
                "est_total_kl": round(kl_opt, 5),
                "caps_S_M_D": _band_avgs(caps_opt),
            },
        }

    model_type = str(meta.get("model_type") or meta.get("family") or "unknown")
    model_name = str(meta.get("model_name") or model_type)
    head2_weights = meta.get("head2_weights")
    if isinstance(head2_weights, Path):
        head2_weights = str(head2_weights)

    return {
        "model_type": model_type,
        "model_name": model_name,
        "n_layers": int(n_layers),
        "n_experts": int(n_experts),
        "topk": int(topk),
        "score_func": str(meta.get("score_func", "sigmoid")),
        "penalty_space": str(meta.get("penalty_space", "score")),
        "resident_fraction": float(resident_fraction),
        "kl_gamma": round(kl_power, 4),
        "head2_weights": head2_weights,
        "profiles": profiles,
    }


def register_luckyroute_v3_profiles(
    profiles_path: Path = PROFILES_PATH,
    total_slots: int = 7680,
    kl_power: Optional[float] = None,
    use_live_feedback: bool = True,
    export_grid: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recalibrate the balanced and speed profiles from validation trajectories.

    The returned statistics describe the surrogate grid before runtime penalty
    rescaling. Disable live feedback to remove the optional miss weights.
    """
    if export_grid is not None and use_live_feedback:
        raise ValueError("only pure validation grids can be exported")
    fit = fit_empirical_kl_exponent()
    if kl_power is None:
        kl_power = fit["gamma"]
    print(f"[LuckyRoute-v3] Empirical KL convexity fit: KL = {fit['a']} * sub^{fit['gamma']} (R^2={fit['r2']})", flush=True)
    _, train_ranks, val_effs, _, kl_d035 = load_layer_data(profiles_path)
    e11_pressure = np.ones(40)
    if use_live_feedback:
        e11_pressure = np.asarray(LIVE_E11_MISSES, dtype=np.float64)
        e11_pressure /= e11_pressure.mean()
    live_w = (1.0 + 0.35 * np.maximum(0, e11_pressure - 1.0)).tolist()

    cap_grid = tuple(range(112, 385, 8))
    delta_grid = (0.0, 0.05, 0.10, 0.14, 0.18, 0.22, 0.28, 0.35, 0.45, 0.55, 0.70, 0.85, 1.00, 1.20, 1.40, 1.65, 1.90, 2.15, 2.40, 2.70)

    # Hot/cold order statistics do not depend on the penalty, rank or
    # operating point. Materialize once, then merge two length-k lists.
    pairs = [_pair_grid(eff, order, cap_grid, 6)
             for eff, order in zip(val_effs, train_ranks)]
    ref_sub_035 = [
        max(_eval_from_top_pair(*layer[192][:2], 0.35, 1.0, layer[192][2])[1], 1e-4)
        for layer in pairs
    ]

    specs = [
        ("lucky_pareto_v3", 0.75, 0.50, 0.75, 0.26, 2.60, 0.30),
        ("lucky_speed_v3", 1.25, 0.55, 0.80, 0.32, 2.70, 0.25),
    ]
    prof_doc = json.loads(read_text_bounded(profiles_path))
    summary: Dict[str, Any] = {}
    for pname, lm, r0_sh, r0_mid, max_d_sh, max_d_dp, red_alpha in specs:
        r0s = [r0_sh if l < 12 else (r0_mid if l < 24 else 1.0) for l in range(40)]  # noqa: E741
        tables: List[List[Tuple[int, float, float, float]]] = []
        for lid in range(40):
            d_cap = max_d_sh if lid < 12 else (max_d_sh + (max_d_dp - max_d_sh) * ((lid - 11) / 28.0))
            rows = []
            for cap in cap_grid:
                hot, cold, base_mr = pairs[lid][cap]
                for d in delta_grid:
                    if d > d_cap + 1e-6:
                        continue
                    mr, sub = _eval_from_top_pair(hot, cold, d, r0s[lid], base_mr)
                    est_kl = float(kl_d035[lid] * ((sub / ref_sub_035[lid]) ** kl_power)) if sub > 0 else 0.0
                    rows.append((cap, d, mr, est_kl))
            tables.append(rows)

        priorities = (kl_d035 * e11_pressure if use_live_feedback else kl_d035).tolist()
        if export_grid is not None and pname == "lucky_pareto_v3":
            # Only aggregate costs and training frequencies. No text, token IDs
            # or activations are needed to reproduce the optimizer's output.
            counts = np.stack([
                np.bincount(np.load(DATA_DIR / "train" / f"top8_L{i:02d}.npy").ravel(), minlength=384)
                for i in range(40)
            ])
            rows = np.asarray([[i, *row] for i, layer in enumerate(tables) for row in layer])
            with Path(export_grid).open("xb") as handle:
                np.savez_compressed(handle, rows=rows, priorities=priorities, train_counts=counts,
                                    gamma=kl_power, lam=lm)
        caps, deltas = solve_generic_joint_allocation(
            layer_tables=tables,
            total_slots=total_slots,
            lam_miss=lm,
            layer_priorities=priorities,
            cap_bounds=(112, 384),
            live_miss_weights=live_w,
        )
        # Compensate slightly for dynamic redundancy scaling (~1 - 0.35*red_alpha) on live inference
        eff_scale = 1.0 / max(1.0 - 0.35 * red_alpha, 0.75)
        live_deltas = [round(min(2.80, d * eff_scale), 3) for d in deltas]

        tot_m = tot_kl = sh_kl = 0.0
        for lid in range(40):
            _, _, mr, kl = next(r for r in tables[lid] if r[:2] == (caps[lid], deltas[lid]))
            tot_m += mr
            tot_kl += kl
            if lid < 12:
                sh_kl += kl

        prof_doc["profiles"][pname] = {
            "mode": "calibrated",
            "deltas": live_deltas,
            "redundancy_alpha": red_alpha,
            "use_head2": True,
            "head2_max_src_layer": None,
            "batch_union": True,
            "spec_anchor_scale": 0.85,
            "spec_pos_slope": 0.16,
            "rank0_scales": r0s,
            "caps_050": caps,
        }
        summary[pname] = {
            "sum_caps": int(sum(caps)),
            "avg_hit_rate": round(1.0 - tot_m / 40.0, 5),
            "avg_miss_rate": round(tot_m / 40.0, 5),
            "est_total_kl": round(tot_kl, 4),
            "est_shallow_L00_L11_kl": round(sh_kl, 4),
            "caps_S_M_D": [round(float(np.mean(caps[:16])), 1), round(float(np.mean(caps[16:24])), 1), round(float(np.mean(caps[24:])), 1)],
        }
        print(f"[LuckyRoute-v3] Registered {pname}: {summary[pname]}", flush=True)

    atomic_write_text(profiles_path, json.dumps(prof_doc, indent=2))
    return summary


if __name__ == "__main__":
    import sys

    if "--register-v3" in sys.argv:
        register_luckyroute_v3_profiles(use_live_feedback="--pure-val" not in sys.argv)
    else:
        solve_joint_allocation()
