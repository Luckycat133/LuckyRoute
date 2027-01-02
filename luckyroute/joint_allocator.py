"""Offline joint capacity and routing calibration."""
from __future__ import annotations
import ctypes, json, math, time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
import numpy as np
from . import _fastcore
from ._safety import atomic_write_text, env_path, read_text_bounded

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS_DIR = env_path("LUCKYROUTE_ARTIFACTS_DIR", _REPO_ROOT / "artifacts")
DATA_DIR = env_path("LUCKYROUTE_DATA_DIR", Path("artifacts/traces/moe_predictor/data"))
PROFILES_PATH = _ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
OUT_PATH = _ARTIFACTS_DIR / "deepseek_v41_joint_alloc.json"

MOE_CORE_V2_CAPS = [288, 288, 216, 216, 208, 224, 176, 184, 176, 168, 192, 176, 208, 224, 168, 248, 144, 192, 184, 264, 176, 160, 184, 216, 144, 128, 136, 192, 136, 152, 160, 168, 160, 184, 176, 184, 176, 232, 232, 240]
LIVE_E8_MISSES = [171, 107, 86, 86, 101, 107, 74, 91, 126, 141, 117, 143, 164, 178, 165, 280, 161, 153, 159, 245, 174, 174, 164, 243, 143, 90, 131, 137, 116, 135, 143, 129, 120, 130, 143, 144, 151, 146, 156, 156]
LIVE_E11_MISSES = [178, 120, 93, 78, 91, 100, 67, 96, 112, 109, 91, 105, 130, 150, 117, 225, 95, 120, 109, 217, 110, 123, 116, 196, 89, 57, 72, 93, 74, 90, 82, 86, 96, 99, 98, 110, 100, 156, 173, 197]

def solve_generic_joint_allocation(layer_tables: List[List[Tuple[int, float, float, float]]], total_slots: int, lam_miss: float, layer_priorities: List[float], cap_bounds: Tuple[int, int] = (96, 384), live_miss_weights: Optional[List[float]] = None) -> Tuple[List[int], List[float]]:
    n = len(layer_tables)
    weights = live_miss_weights if live_miss_weights is not None else [1.0] * n
    if not n or len(weights) != n or len(layer_priorities) != n: raise ValueError("expected one priority and weight per nonempty layer")
    low, high = cap_bounds
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (total_slots, low, high)) or not 0 <= low <= high: raise ValueError("expected integer slots and ordered nonnegative bounds")
    if not math.isfinite(lam_miss) or lam_miss < 0 or not all(map(math.isfinite, layer_priorities)): raise ValueError("invalid miss multiplier or layer priority")
    order = sorted(range(n), key=lambda i: (layer_priorities[i], -i))
    choices: List[Dict[int, Tuple[float, float]]] = []
    for layer in order:
        w = float(weights[layer])
        if not math.isfinite(w) or w < 0: raise ValueError(f"invalid miss weight at layer {layer}")
        best: Dict[int, Tuple[float, float]] = {}
        for cap, delta, miss, kl in layer_tables[layer]:
            if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)): raise ValueError(f"noninteger capacity at layer {layer}")
            if not low <= cap <= high: continue
            cost = float(kl) + float(lam_miss) * w * float(miss)
            if not all(map(math.isfinite, (delta, miss, kl, cost))) or min(delta, miss, kl) < 0: raise ValueError(f"invalid cost or penalty at layer {layer}")
            cand = (cost, float(delta))
            if cap not in best or cand < best[cap]: best[int(cap)] = cand
        if not best: raise ValueError(f"layer {layer} has no admissible rows")
        choices.append(best)
    minima = [min(r) for r in choices]; spans = [max(r) - lo for r, lo in zip(choices, minima)]
    target = int(total_slots) - sum(minima)
    stride = math.gcd(*(c - lo for r, lo in zip(choices, minima) for c in r)) or 1
    infeasible = f"no feasible allocation for {total_slots} slots on the supplied grid"
    if not 0 <= target <= sum(spans) or target % stride: raise ValueError(infeasible)
    target //= stride
    max_m = max(len(r) for r in choices); lib = _fastcore.LIB
    if lib is not None and max_m <= 512 and target <= 2_000_000:
        n_ch = np.array([len(r) for r in choices], dtype=np.int32)
        offs = np.zeros((n, 512), dtype=np.int32); cost_m = np.full((n, 512), np.inf, dtype=np.float64)
        cap_lists = [sorted(r.keys(), reverse=True) for r in choices]
        for i, (rows, lo, cl) in enumerate(zip(choices, minima, cap_lists)):
            m = len(cl); offs[i, :m] = (np.asarray(cl, dtype=np.int32) - lo) // stride; cost_m[i, :m] = [rows[c][0] for c in cl]
        out_idx = np.full(n, -1, dtype=np.int32)
        rc = int(lib.fast_joint_alloc_dp(n, target, n_ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), cost_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
        if rc == 0:
            caps, deltas = [0] * n, [0.0] * n
            for i in range(n): cap = cap_lists[i][int(out_idx[i])]; caps[order[i]], deltas[order[i]] = cap, choices[i][cap][1]
            return caps, deltas
        if rc == -2: raise ValueError(infeasible)
    sparse = target > 1_000_000 // n; trace = []; costs = {0: 0.0} if sparse else np.zeros(1, dtype=np.float64); remaining = sum(spans) // stride
    for rows, lo, span in zip(choices, minima, spans):
        remaining -= span // stride
        if sparse:
            next_costs, parent = {}, {}
            for cap in sorted(rows, reverse=True):
                off = (cap - lo) // stride
                for used, prev in costs.items():
                    dest = used + off
                    if target - remaining <= dest <= target:
                        val = prev + rows[cap][0]
                        if val < next_costs.get(dest, math.inf): next_costs[dest], parent[dest] = val, cap
        else:
            size = min(target + 1, len(costs) + span // stride); next_costs, parent = np.full(size, np.inf), np.full(size, -1, dtype=np.int64)
            for cap in sorted(rows, reverse=True):
                off = (cap - lo) // stride
                if off >= size: continue
                dest = slice(off, off + len(costs)); old = next_costs[dest]; vals = costs[:len(old)] + rows[cap][0]; imp = vals < old
                np.copyto(old, vals, where=imp); np.copyto(parent[dest], cap, where=imp)
        costs, trace = next_costs, trace + [parent]
    if (sparse and target not in costs) or not math.isfinite(costs[target]): raise ValueError(infeasible)
    caps, deltas = [0] * n, [0.0] * n
    for i in reversed(range(n)): cap = int(trace[i][target]); caps[order[i]], deltas[order[i]] = cap, choices[i][cap][1]; target -= (cap - minima[i]) // stride
    return caps, deltas

def load_layer_data(profiles_path: Path = PROFILES_PATH):
    gate_b = np.load(DATA_DIR / "gate_biases_fp32.npy"); prof = json.loads(read_text_bounded(profiles_path)); sens = prof["layer_sensitivity"]
    kl_d035 = np.array([r["measured_kl_d035"] for r in sens], dtype=np.float64); val_saved = np.array([r["val_miss_saved_d035"] for r in sens], dtype=np.float64)
    train_ranks, val_effs, val_top_exact = [], [], []
    for lid in range(40):
        counts = np.bincount(np.load(DATA_DIR / "train" / f"top8_L{lid:02d}.npy").reshape(-1), minlength=384)
        train_ranks.append(np.argsort(-counts, kind="stable"))
        eff = np.load(DATA_DIR / "val_prefill" / f"scores_L{lid:02d}.npy").astype(np.float32) + gate_b[lid][None, :]
        val_effs.append(eff); val_top_exact.append(np.argsort(-eff, axis=-1, kind="stable")[:, :6].copy())
    return kl_d035 / np.maximum(val_saved, 1e-4), train_ranks, val_effs, val_top_exact, kl_d035

def eval_layer_point(eff: np.ndarray, top_ex: np.ndarray, hot_rank_order: np.ndarray, cap: int, delta: float, rank0_scale: float = 1.0, topk: Optional[int] = None) -> Tuple[float, float]:
    n, e = eff.shape; k = int(topk) if topk is not None else int(top_ex.shape[-1]); hot = np.zeros(e, dtype=np.bool_); hot[hot_rank_order[:cap]] = True
    if delta <= 0.0: return float(np.mean(~hot[top_ex])), 0.0
    base_cold = ~hot[top_ex]; pen = np.where(hot, 0.0, delta).astype(np.float32)
    if k >= e: sel = np.broadcast_to(np.arange(e, dtype=np.int64)[None, :], (n, e))
    elif rank0_scale != 1.0:
        r0 = np.argmax(eff - (rank0_scale * pen)[None, :], axis=-1)
        if k == 1: sel = r0[:, None]
        else:
            adj = eff - pen[None, :]; adj[np.arange(n), r0] = -np.inf
            sel = np.concatenate([r0[:, None], np.argsort(-adj, axis=-1, kind="stable")[:, : k - 1]], axis=-1)
    else: sel = np.argsort(-(eff - pen[None, :]), axis=-1, kind="stable")[:, :k]
    mr = float(np.mean(~hot[sel])); return mr, max(0.0, float(np.mean(base_cold)) - mr)

class _Ranked(NamedTuple): score: np.ndarray; ids: np.ndarray

def _pair_grid(eff: np.ndarray, order: np.ndarray, capacities: Sequence[int], k: int):
    n, e = eff.shape; caps = sorted(set(capacities))
    if not caps or caps[0] < 0 or caps[-1] > e or not 1 <= k <= e: raise ValueError("invalid grid or top-k")
    dtype = np.uint16 if e <= np.iinfo(np.uint16).max else np.int32
    by_score = np.argsort(-eff, axis=1, kind="stable").astype(dtype); inverse = np.empty_like(by_score)
    np.put_along_axis(inverse, by_score, np.arange(e, dtype=dtype)[None, :], axis=1)
    by_frequency = inverse[:, order]; ids = np.pad(by_score, ((0, 0), (0, 1)), constant_values=e); scores = np.pad(eff, ((0, 0), (0, 1)), constant_values=-np.inf)
    def scan(start, seq):
        best, res = np.full((n, k), e, dtype=dtype), {}
        for cap in seq:
            lo, hi = sorted((start, cap)); best = np.sort(np.concatenate((best, by_frequency[:, lo:hi]), axis=1), axis=1)[:, :k]
            top = np.take_along_axis(ids, best, axis=1); res[cap] = _Ranked(np.take_along_axis(scores, top, axis=1), top); start = cap
        return res
    hot, cold = scan(0, caps), scan(e, reversed(caps))
    return {cap: (hot[cap], cold[cap], _eval_from_top_pair(hot[cap], cold[cap], 0., 1.)[0]) for cap in caps}

def _eval_from_top_pair(top_hot: _Ranked, top_cold: _Ranked, delta: float, rank0_scale: float, base_mr: Optional[float] = None) -> Tuple[float, float]:
    k = top_hot.score.shape[-1]
    def wins(cold, hot, pen):
        left = top_cold.score[:, cold] - pen; right = top_hot.score[:, hot]
        return (left > right) | ((left == right) & (top_cold.ids[:, cold] < top_hot.ids[:, hot]))
    if base_mr is None: base_mr = float(np.mean(wins(slice(None), slice(None, None, -1), 0.)))
    if delta <= 0.0: return base_mr, 0.0
    if rank0_scale == 1.0: mr = float(np.mean(wins(slice(None), slice(None, None, -1), delta)))
    else:
        cf = wins(0, 0, np.float32(rank0_scale) * np.float32(delta))
        if k == 1: mr = float(np.mean(cf))
        else: mr = float(np.mean(np.where(cf, 1 + wins(slice(1, None), slice(k - 2, None, -1), delta).sum(axis=1), wins(slice(None, -1), slice(None, 0, -1), delta).sum(axis=1)))) / k
    return mr, max(0.0, base_mr - mr)

def fit_empirical_kl_exponent(pareto_path: Path = _ARTIFACTS_DIR / "pareto_report.json", subs: Optional[Sequence[float]] = None, kls: Optional[Sequence[float]] = None, clamp: Optional[Tuple[float, float]] = None, fallback: float = 2.0) -> Dict[str, float]:
    if (subs is None) != (kls is None): raise ValueError("supply both subs and kls")
    if clamp is not None and (len(clamp) != 2 or not all(map(math.isfinite, clamp)) or not 0 < clamp[0] <= clamp[1]): raise ValueError("expected ordered positive finite exponent limits")
    if not math.isfinite(fallback) or fallback <= 0: raise ValueError("invalid fallback exponent")
    if subs is None:
        pq = json.loads(read_text_bounded(pareto_path))["quality"]; base_mr = float(pq["exact"]["cold_miss_rate"])
        probes = [pq[k] for k in ("uniform_d020", "uniform_d040", "uniform_d070")]; subs = [base_mr - float(p["cold_miss_rate"]) for p in probes]; kls = [float(p["kl_mean"]) for p in probes]
    x, y = (np.asarray(v, dtype=np.float64) for v in (subs, kls))
    if x.ndim != 1 or x.shape != y.shape: raise ValueError("expected matching 1D subs and kls")
    valid = np.isfinite(x) & np.isfinite(y) & (x > 1e-6) & (y > 1e-8); log_x, obs = np.log(x[valid]), y[valid]
    if len(log_x) < 2 or np.std(log_x) < 1e-6: return {"a": 1.0, "gamma": round(float(np.clip(fallback, *clamp)) if clamp else fallback, 4), "r2": 0.0}
    slope = np.polyfit(log_x, np.log(obs), 1)[0]; gamma = round(float(np.clip(slope, *clamp) if clamp else slope), 4); a = float(np.exp(np.mean(np.log(obs) - gamma * log_x)))
    pred = a * x[valid] ** gamma; ss = float(np.sum((obs - obs.mean()) ** 2)); err = float(np.sum((obs - pred) ** 2))
    return {"a": a, "gamma": gamma, "r2": round(1.0 - err / ss if ss > 0.0 else float(np.allclose(pred, obs)), 6)}

def solve_model_joint_profiles(layer_kls: Any, val_effs: Sequence[np.ndarray], train_ranks: Sequence[np.ndarray], n_experts: int, topk: int, resident_fraction: float, gamma: float = 2.0, delta_grid: Optional[Sequence[float]] = None, model_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    n_layers = len(val_effs)
    if not n_layers or len(train_ranks) != n_layers or len(layer_kls) != n_layers: raise ValueError("length mismatch")
    kls = np.array([max(float(r.get("kl", 0.0) if isinstance(r, dict) else r), 1e-7) for r in layer_kls], dtype=np.float64)
    effs_f32 = [np.asarray(e, dtype=np.float32) for e in val_effs]; ranks_i32 = [np.asarray(r, dtype=np.int64) for r in train_ranks]; meta = dict(model_meta or {}); kl_power = float(gamma)
    base_cap = int(round(n_experts * float(resident_fraction)))
    if not 1 <= topk <= n_experts or not 0 < resident_fraction <= 1 or base_cap < 1 or not math.isfinite(kl_power) or kl_power <= 0: raise ValueError("invalid model params")
    for lid, (eff, ranks) in enumerate(zip(effs_f32, ranks_i32)):
        if eff.ndim != 2 or not eff.shape[0] or eff.shape[1] != n_experts or not np.isfinite(eff).all() or not np.array_equal(np.sort(ranks), np.arange(n_experts)): raise ValueError(f"invalid layer {lid}")
    total_slots = base_cap * n_layers; cap_lo = min(base_cap, max(int(topk), int(round(base_cap * 0.55)))); cap_hi = max(base_cap, min(int(n_experts), int(round(base_cap * 1.65))))
    step = max(1, (cap_hi - cap_lo) // 16); cap_grid = sorted(set(list(range(cap_lo, cap_hi + 1, step)) + [cap_lo, base_cap, cap_hi]))
    pair_cache = [_pair_grid(e, r, cap_grid, topk) for e, r in zip(effs_f32, ranks_i32)]; base_pairs = [g[base_cap] for g in pair_cache]
    margins = [m[(m > 0.0) & np.isfinite(m)] for l in range(n_layers) for m in [base_pairs[l][1].score - base_pairs[l][0].score[:, ::-1]]]
    pos = [m for m in margins if m.size]; ref_delta = float(meta["probe_delta"]) if meta.get("probe_delta") and float(meta["probe_delta"]) > 0.0 else (max(0.02, round(float(np.percentile(np.concatenate(pos), 75)) * 1.5, 4)) if pos else 0.35)
    d_grid = sorted({round(ref_delta * m, 5) for m in (0.0, 0.12, 0.25, 0.40, 0.55, 0.75, 1.0, 1.25, 1.55, 1.90, 2.35, 2.90, 3.60, 4.50, 5.80, 7.50)}) if delta_grid is None else sorted({max(0.0, float(d)) for d in delta_grid} | {0.0})
    ref_subs = [max(_eval_from_top_pair(base_pairs[l][0], base_pairs[l][1], ref_delta, 1.0, base_mr=base_pairs[l][2])[1], 1e-4) for l in range(n_layers)]
    priorities = [float(kls[l]) for l in range(n_layers)]; mean_kl = max(float(np.mean(kls)), 1e-7); sens_w = [float(np.clip((kls[l] / mean_kl) ** 0.5, 0.25, 4.0)) for l in range(n_layers)]
    def _eval(caps, deltas, r0s):
        tm = tkl = 0.0
        for l in range(n_layers):
            th, tc, bmr = pair_cache[l][caps[l]]; mr, sub = _eval_from_top_pair(th, tc, deltas[l], r0s[l], base_mr=bmr); tm += mr
            if sub > 0.0: tkl += float(kls[l] * ((sub / ref_subs[l]) ** kl_power))
        return tm / n_layers, tkl
    def _bands(caps):
        s, m = max(1, int(math.ceil(0.3 * n_layers))), max(2, int(math.ceil(0.6 * n_layers))); m = max(s + 1, m)
        sh = float(np.mean(caps[:s])); md = float(np.mean(caps[s:m])) if s < m <= n_layers else sh; dp = float(np.mean(caps[m:])) if m < n_layers else md
        return [round(sh, 1), round(md, 1), round(dp, 1)]
    base_mr = float(np.mean([p[2] for p in base_pairs]))
    h0_caps, h0_deltas = solve_generic_joint_allocation([[(c, 0.0, pair_cache[l][c][2], 0.0) for c in cap_grid] for l in range(n_layers)], total_slots, 1.0, priorities, (cap_lo, cap_hi), sens_w)
    h0_mr, h0_kl = _eval(h0_caps, h0_deltas, [1.0] * n_layers)
    profiles: Dict[str, Any] = {"head0_only": {"mode": "off", "caps": [int(c) for c in h0_caps], "caps_resident_fraction": float(resident_fraction), "deltas": [0.0] * n_layers, "rank0_scales": [1.0] * n_layers, "redundancy_alpha": 0.0, "batch_union": False, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.16, "layer_aware_spec_slope": True, "adaptive_shift_boost": True, "head2_enabled": False, "use_head2": False, "head2_max_src_layer": None, "stats": {"sum_caps": int(sum(h0_caps)), "avg_miss_rate": round(h0_mr, 5), "miss_reduction_pct": round((1.0 - h0_mr / max(base_mr, 1e-9)) * 100.0, 1) if base_mr > 1e-9 else 0.0, "est_total_kl": round(h0_kl, 5), "caps_S_M_D": _bands(h0_caps)}}}
    max_d_grid = max(d_grid) if d_grid else ref_delta * 7.5; sh_cut, mid_cut = 0.3 * n_layers, 0.6 * n_layers; span_ns = max(1.0, float(n_layers) - math.ceil(sh_cut))
    for pname, cut, r0_sh, r0_mid, d_mult, red_a, h2_max in [("lucky_pareto", 0.65, 0.45, 0.75, 0.75, 0.40, int(round(0.5 * n_layers))), ("lucky_speed", 0.785, 0.55, 0.80, 1.05, 0.30, None)]:
        r0s = [float(r0_sh) if l < sh_cut else (float(r0_mid) if l < mid_cut else 1.0) for l in range(n_layers)]
        tables = [[(c, d, *(_eval_from_top_pair(*pair_cache[l][c][:2], d, r0s[l], base_mr=pair_cache[l][c][2])[0], float(kls[l] * ((_eval_from_top_pair(*pair_cache[l][c][:2], d, r0s[l], base_mr=pair_cache[l][c][2])[1] / ref_subs[l]) ** kl_power)) if _eval_from_top_pair(*pair_cache[l][c][:2], d, r0s[l], base_mr=pair_cache[l][c][2])[1] > 0.0 else 0.0)) for c in cap_grid for d in ([d for d in d_grid if d <= (d_mult * ref_delta if l < sh_cut else d_mult * ref_delta + (max_d_grid - d_mult * ref_delta) * min(1.0, max(0.0, (l - sh_cut + 1.0) / span_ns))) + 1e-9] or [0.0])] for l in range(n_layers)]
        target_mr = base_mr * (1.0 - cut); lo_lam, hi_lam = 1e-4 * max(float(np.mean(kls)), 1e-5), 2e3 * max(float(np.mean(kls)), 1e-5)
        def _solve_lam(lm): c_l, d_l = solve_generic_joint_allocation(tables, total_slots, lm, priorities, (cap_lo, cap_hi)); mr_l, kl_l = _eval(c_l, d_l, r0s); return c_l, d_l, mr_l, kl_l, lm
        hi_sol = _solve_lam(hi_lam)
        for _ in range(6):
            if hi_sol[2] <= target_mr: break
            hi_lam *= 4.0; hi_sol = _solve_lam(hi_lam)
        best_sol, best_err = hi_sol, abs(hi_sol[2] - target_mr)
        for _ in range(14):
            mid = math.sqrt(lo_lam * hi_lam); cand = _solve_lam(mid); err = abs(cand[2] - target_mr)
            if err < best_err: best_sol, best_err = cand, err
            if cand[2] > target_mr: lo_lam = mid
            else: hi_lam = mid
        c_opt, d_opt, mr_opt, kl_opt, lam_opt = best_sol; eff_s = 1.0 / max(1.0 - 0.35 * red_a, 0.75)
        profiles[pname] = {"mode": "calibrated", "caps": [int(c) for c in c_opt], "caps_resident_fraction": float(resident_fraction), "deltas": [round(min(max_d_grid * 1.15, float(d) * eff_s), 4) for d in d_opt], "rank0_scales": r0s, "redundancy_alpha": float(red_a), "batch_union": True, "spec_anchor_scale": 0.85, "spec_pos_slope": 0.16, "layer_aware_spec_slope": True, "adaptive_shift_boost": True, "head2_enabled": True, "use_head2": True, "head2_max_src_layer": h2_max, "stats": {"sum_caps": int(sum(c_opt)), "lambda_miss": round(float(lam_opt), 6), "avg_miss_rate": round(mr_opt, 5), "miss_reduction_pct": round((1.0 - mr_opt / max(base_mr, 1e-9)) * 100.0, 1) if base_mr > 1e-9 else 0.0, "est_total_kl": round(kl_opt, 5), "caps_S_M_D": _bands(c_opt)}}
    h2_w = meta.get("head2_weights")
    return {"model_type": str(meta.get("model_type") or meta.get("family") or "unknown"), "model_name": str(meta.get("model_name") or meta.get("model_type") or meta.get("family") or "unknown"), "n_layers": int(n_layers), "n_experts": int(n_experts), "topk": int(topk), "score_func": str(meta.get("score_func", "sigmoid")), "penalty_space": str(meta.get("penalty_space", "score")), "resident_fraction": float(resident_fraction), "kl_gamma": round(kl_power, 4), "head2_weights": str(h2_w) if isinstance(h2_w, Path) else h2_w, "profiles": profiles}

def solve_joint_allocation(total_slots: int = 7680, cap_grid: Tuple[int, ...] = tuple(range(96, 385, 16)), delta_grid: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.35, 0.55, 0.8, 1.15), lam_miss: float = 0.025, kl_power: float = 1.65) -> Dict[str, Any]:
    _, train_ranks, val_effs, _, kl_d035 = load_layer_data(); pairs = [_pair_grid(e, r, [*cap_grid, 192, core], 6) for e, r, core in zip(val_effs, train_ranks, MOE_CORE_V2_CAPS)]
    ref_sub = [max(_eval_from_top_pair(*pairs[l][192][:2], 0.35, 1.0, pairs[l][192][2])[1], 1e-4) for l in range(40)]
    tables = [[(c, d, *(_eval_from_top_pair(*pairs[l][c][:2], d, 0.55 if l < 16 else (0.75 if l < 24 else 1.0), pairs[l][c][2])[0], float(kl_d035[l] * ((_eval_from_top_pair(*pairs[l][c][:2], d, 0.55 if l < 16 else (0.75 if l < 24 else 1.0), pairs[l][c][2])[1] / ref_sub[l]) ** kl_power)) if _eval_from_top_pair(*pairs[l][c][:2], d, 0.55 if l < 16 else (0.75 if l < 24 else 1.0), pairs[l][c][2])[1] > 0.0 else 0.0)) for c in cap_grid for d in delta_grid] for l in range(40)]
    out = {"total_slots_050": total_slots, "joint_profiles": {pn: dict(zip(["caps_050", "deltas"], solve_generic_joint_allocation(tables, total_slots, lm, kl_d035.tolist(), (min(cap_grid), max(cap_grid))))) for pn, lm in [("joint_balanced", 0.15), ("joint_fast", 0.32), ("joint_turbo", 0.65), ("joint_extreme", 1.25)]}}
    atomic_write_text(OUT_PATH, json.dumps(out, indent=2)); return out

if __name__ == "__main__":
    solve_joint_allocation()
