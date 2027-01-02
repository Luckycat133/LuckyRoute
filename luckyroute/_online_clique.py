from __future__ import annotations

import ctypes, math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from . import _fastcore


@dataclass(frozen=True)
class CoActivationCliqueConfig:
    n_layers: int
    n_experts: int
    topk: int
    top_b_edges: int = 16
    track_horizon2: bool = True
    edge_decay: float = 0.96
    dirichlet_kappa: float = 3.0
    lrfu_gamma: float = 0.96
    switch_gamma: float = 0.86
    clique_fast_gamma: float = 0.90
    clique_evict_weight: float = 0.85
    switch_boost_mult: float = 2.0
    switch_miss_ratio: float = 1.35
    prefetch_k: int = 2
    prefetch_threshold: float = 0.50
    horizon2_weight: float = 0.35


class OnlineCoActivationTracker:
    """O(1)-per-step vectorized sparse top-B cross-layer Markov co-activation graph."""

    def __init__(self, cfg: CoActivationCliqueConfig) -> None:
        self.cfg = cfg
        self.n_layers, self.n_experts = int(cfg.n_layers), int(cfg.n_experts)
        self.top_b = max(1, int(cfg.top_b_edges))
        self.edge_decay, self.kappa = float(cfg.edge_decay), float(cfg.dirichlet_kappa)
        n_h1 = max(self.n_layers - 1, 0)
        self.h1_ids = np.full((n_h1, self.n_experts, self.top_b), -1, dtype=np.int16)
        self.h1_w = np.zeros((n_h1, self.n_experts, self.top_b), dtype=np.float32)
        self.h1_row_w = np.zeros((n_h1, self.n_experts), dtype=np.float32)
        self.h1_row_ts = np.zeros((n_h1, self.n_experts), dtype=np.int32)
        self.track_h2 = bool(cfg.track_horizon2) and self.n_layers >= 3
        n_h2 = max(self.n_layers - 2, 0) if self.track_h2 else 0
        self.h2_ids = np.full((n_h2, self.n_experts, self.top_b), -1, dtype=np.int16)
        self.h2_w = np.zeros((n_h2, self.n_experts, self.top_b), dtype=np.float32)
        self.h2_row_w = np.zeros((n_h2, self.n_experts), dtype=np.float32)
        self.h2_row_ts = np.zeros((n_h2, self.n_experts), dtype=np.int32)

    @property
    def memory_bytes(self) -> int:
        tot = self.h1_ids.nbytes + self.h1_w.nbytes + self.h1_row_w.nbytes + self.h1_row_ts.nbytes
        if self.track_h2:
            tot += self.h2_ids.nbytes + self.h2_w.nbytes + self.h2_row_w.nbytes + self.h2_row_ts.nbytes
        return int(tot)

    def _update_edge_table(
        self, ids: np.ndarray, weights: np.ndarray, row_w: np.ndarray, row_ts: np.ndarray,
        src_layer: int, src_experts: Sequence[int] | np.ndarray, dst_experts: Sequence[int] | np.ndarray, step: int,
    ) -> None:
        src_arr = np.asarray(src_experts, dtype=np.intp).ravel()
        dst_arr = np.asarray(dst_experts, dtype=np.intp).ravel()
        if src_arr.size == 0 or dst_arr.size == 0:
            return
        lib = _fastcore.LIB
        if lib is not None and hasattr(lib, "fast_clique_edge_update"):
            s32 = np.ascontiguousarray(src_arr, dtype=np.int32)
            d32 = np.ascontiguousarray(dst_arr, dtype=np.int32)
            ids_c = np.ascontiguousarray(ids[src_layer], dtype=np.int16)
            w_c = np.ascontiguousarray(weights[src_layer], dtype=np.float32)
            rw_c = np.ascontiguousarray(row_w[src_layer], dtype=np.float32)
            ts_c = np.ascontiguousarray(row_ts[src_layer], dtype=np.int32)
            lib.fast_clique_edge_update(self.n_experts, self.top_b, ctypes.c_float(self.edge_decay), ctypes.c_int32(step), s32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), s32.size, d32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), d32.size, ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
            ids[src_layer], weights[src_layer], row_w[src_layer], row_ts[src_layer] = ids_c, w_c, rw_c, ts_c
            return
        decay = np.float32(self.edge_decay)
        row_w[src_layer, src_arr] = row_w[src_layer, src_arr] * decay + np.float32(1.0)
        weights[src_layer, src_arr] *= decay
        row_ts[src_layer, src_arr] = step

        r_ids = ids[src_layer, src_arr]
        r_ws = weights[src_layer, src_arr]
        k_n = r_ids.shape[0]
        dst_i16 = dst_arr.astype(np.int16)
        match = r_ids[:, :, None] == dst_i16[None, None, :]
        ki_hit, slot_hit, di_hit = np.nonzero(match)
        if ki_hit.size:
            np.add.at(r_ws, (ki_hit, slot_hit), 1.0)
        hit_dst_mask = np.zeros((k_n, dst_arr.size), dtype=bool)
        if ki_hit.size:
            hit_dst_mask[ki_hit, di_hit] = True

        for ki in range(k_n):
            miss_dsts = dst_arr[~hit_dst_mask[ki]]
            if miss_dsts.size == 0:
                continue
            row_id, row_w_k = r_ids[ki], r_ws[ki]
            for d in miss_dsts:
                empty = np.flatnonzero(row_id == -1)
                if empty.size > 0:
                    s = int(empty[0])
                    row_id[s], row_w_k[s] = d, 1.0
                else:
                    s = int(np.argmin(row_w_k))
                    if row_w_k[s] <= 1.0:
                        row_id[s], row_w_k[s] = d, 1.0
                    else:
                        row_w_k[s] -= 0.5
        ids[src_layer, src_arr] = r_ids
        weights[src_layer, src_arr] = r_ws

    def update(self, src_layer: int, src_experts, dst_experts, step: int, horizon: int = 1) -> None:
        if horizon == 1 and 0 <= src_layer < self.n_layers - 1:
            self._update_edge_table(self.h1_ids, self.h1_w, self.h1_row_w, self.h1_row_ts, src_layer, src_experts, dst_experts, step)
        elif horizon == 2 and self.track_h2 and 0 <= src_layer < self.n_layers - 2:
            self._update_edge_table(self.h2_ids, self.h2_w, self.h2_row_w, self.h2_row_ts, src_layer, src_experts, dst_experts, step)

    def _noisy_or_from_table(self, ids: np.ndarray, weights: np.ndarray, row_w: np.ndarray, src_layer: int, src_experts) -> Dict[int, float]:
        src_arr = np.asarray(src_experts, dtype=np.intp).ravel()
        if src_arr.size == 0:
            return {}
        rw = row_w[src_layer, src_arr]
        keep = rw > 1e-9
        if not np.any(keep):
            return {}
        src_k = src_arr[keep]
        lib = _fastcore.LIB
        if lib is not None and hasattr(lib, "fast_clique_noisy_or"):
            s32 = np.ascontiguousarray(src_k, dtype=np.int32)
            ids_c = np.ascontiguousarray(ids[src_layer], dtype=np.int16)
            w_c = np.ascontiguousarray(weights[src_layer], dtype=np.float32)
            rw_c = np.ascontiguousarray(row_w[src_layer], dtype=np.float32)
            out = np.empty(self.n_experts, dtype=np.float32)
            lib.fast_clique_noisy_or(self.n_experts, self.top_b, ctypes.c_float(self.kappa), s32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), s32.size, ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            nz = np.flatnonzero(out > 0.0)
            return {int(d): float(out[d]) for d in nz}
        denom = (rw[keep] + np.float32(self.kappa))[:, None]
        r_ids = ids[src_layer, src_k].ravel()
        p_u = (weights[src_layer, src_k] / denom).ravel()
        valid = (r_ids >= 0) & (p_u > 1e-6)
        if not np.any(valid):
            return {}
        d_val = r_ids[valid].astype(np.int64)
        p_c = np.minimum(p_u[valid], np.float32(0.999)).astype(np.float64)
        log_not = np.zeros(self.n_experts, dtype=np.float64)
        np.add.at(log_not, d_val, np.log(1.0 - p_c))
        active_d = np.flatnonzero(log_not < 0.0)
        return {int(d): float(1.0 - math.exp(log_not[d])) for d in active_d}

    def predict_downstream_probs(self, dst_layer: int, prev1_experts, step: int, prev2_experts=None) -> Dict[int, float]:
        probs: Dict[int, float] = {}
        if prev1_experts is not None and 1 <= dst_layer < self.n_layers:
            probs = self._noisy_or_from_table(self.h1_ids, self.h1_w, self.h1_row_w, dst_layer - 1, prev1_experts)
        if self.track_h2 and prev2_experts is not None and 2 <= dst_layer < self.n_layers and self.cfg.horizon2_weight > 0.0:
            p2 = self._noisy_or_from_table(self.h2_ids, self.h2_w, self.h2_row_w, dst_layer - 2, prev2_experts)
            w2 = float(self.cfg.horizon2_weight)
            for d, pv in p2.items():
                probs[d] = 1.0 - (1.0 - probs.get(d, 0.0)) * (1.0 - w2 * pv)
        return probs

    def upstream_clique_support_vector(self, dst_layer: int, upstream_activity: np.ndarray, step: int, active_thresh: float = 0.05) -> np.ndarray:
        sup = np.zeros(self.n_experts, dtype=np.float32)
        if dst_layer <= 0 or dst_layer >= self.n_layers:
            return sup
        src_l = dst_layer - 1
        nz = np.flatnonzero(upstream_activity > active_thresh)
        if nz.size == 0:
            return sup
        w_sum = float(np.sum(upstream_activity[nz]))
        if w_sum <= 1e-8:
            return sup
        rw = self.h1_row_w[src_l, nz]
        keep = rw > 1e-9
        if not np.any(keep):
            return sup
        nz = nz[keep]
        scales = (upstream_activity[nz].astype(np.float32) / np.float32(w_sum)) / (rw[keep] + np.float32(self.kappa))
        ids = self.h1_ids[src_l, nz]
        ws = self.h1_w[src_l, nz] * scales[:, None]
        valid = ids >= 0
        if np.any(valid):
            np.add.at(sup, ids[valid], ws[valid])
        return sup

    def hybrid_prefetch_scores(self, dst_layer: int, prev1_experts, step: int, zeroshot_gate_scores=None, markov_weight: float = 0.45, prev2_experts=None) -> np.ndarray:
        m_probs = self.predict_downstream_probs(dst_layer, prev1_experts, step, prev2_experts)
        m_vec = np.zeros(self.n_experts, dtype=np.float32)
        if m_probs:
            ks = np.fromiter(m_probs.keys(), dtype=np.intp, count=len(m_probs))
            vs = np.fromiter(m_probs.values(), dtype=np.float32, count=len(m_probs))
            m_vec[ks] = vs
        if zeroshot_gate_scores is None:
            return m_vec
        zs = np.asarray(zeroshot_gate_scores, dtype=np.float32).ravel()
        if zs.size != self.n_experts:
            raise ValueError(f"zeroshot_gate_scores size {zs.size} != n_experts {self.n_experts}")
        z_lo, z_hi = float(np.min(zs)), float(np.max(zs))
        z_norm = (zs - z_lo) / max(z_hi - z_lo, 1e-6)
        mw = float(np.clip(markov_weight, 0.0, 1.0))
        return ((1.0 - mw) * z_norm + mw * m_vec).astype(np.float32)


@dataclass
class CliqueCacheStats:
    total_refs: int = 0
    demand_misses: int = 0
    prefetches_issued: int = 0
    prefetch_immediate_hits: int = 0
    prefetch_window_hits: int = 0
    evictions: int = 0
    switch_events: int = 0

    @property
    def demand_miss_rate(self) -> float:
        return self.demand_misses / max(self.total_refs, 1)

    @property
    def prefetch_immediate_precision(self) -> float:
        return self.prefetch_immediate_hits / max(self.prefetches_issued, 1)

    @property
    def prefetch_window_precision(self) -> float:
        return self.prefetch_window_hits / max(self.prefetches_issued, 1)


class CoActivationCliqueCache:
    name: str = "CoActivationCliqueCache"

    def __init__(self, cfg: CoActivationCliqueConfig, capacities: Sequence[int], prefetch_window_horizon: int = 16) -> None:
        if len(capacities) != cfg.n_layers:
            raise ValueError(f"Expected {cfg.n_layers} capacities, got {len(capacities)}")
        self.cfg = cfg
        self.n_layers, self.n_experts = int(cfg.n_layers), int(cfg.n_experts)
        self.capacities = np.ascontiguousarray(capacities, dtype=np.int64).copy()
        self.prefetch_window_horizon = max(1, int(prefetch_window_horizon))
        self.tracker = OnlineCoActivationTracker(cfg)
        self.resident = np.ascontiguousarray(np.zeros((self.n_layers, self.n_experts), dtype=np.uint8))
        self.res_count = np.zeros(self.n_layers, dtype=np.int64)
        self.last_used = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.crf = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.act_fast = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.pf_pin_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.pf_pending_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self._miss_ema_short = np.full(self.n_layers, 0.15, dtype=np.float64)
        self._miss_ema_long = np.full(self.n_layers, 0.15, dtype=np.float64)
        self.step = 0
        self.stats = CliqueCacheStats()
        self._ptrs = self._cache_ptrs()

    def _cache_ptrs(self) -> Tuple[int, ...]:
        t = self.tracker
        return (
            int(self.capacities.ctypes.data),
            int(t.h1_ids.ctypes.data), int(t.h1_w.ctypes.data), int(t.h1_row_w.ctypes.data), int(t.h1_row_ts.ctypes.data),
            int(t.h2_ids.ctypes.data), int(t.h2_w.ctypes.data), int(t.h2_row_w.ctypes.data), int(t.h2_row_ts.ctypes.data),
            int(self.resident.ctypes.data), int(self.res_count.ctypes.data), int(self.last_used.ctypes.data),
            int(self.crf.ctypes.data), int(self.act_fast.ctypes.data), int(self.pf_pin_step.ctypes.data),
            int(self.pf_pending_step.ctypes.data), int(self._miss_ema_short.ctypes.data), int(self._miss_ema_long.ctypes.data),
        )

    def get_resident_mask(self, layer_idx: int) -> np.ndarray:
        return self.resident[int(layer_idx)].view(bool)

    def get_slot_table(self, layer_idx: int) -> np.ndarray:
        mask = self.resident[int(layer_idx)].view(bool)
        table = np.full(self.n_experts, -1, dtype=np.int32)
        idx = np.flatnonzero(mask)
        table[idx] = np.arange(idx.size, dtype=np.int32)
        return table

    def _eviction_scores(self, layer_idx: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
        l = int(layer_idx)  # noqa: E741
        res_idx = np.flatnonzero(self.resident[l].view(bool))
        if res_idx.size == 0:
            return res_idx, np.empty(0, dtype=np.float32)
        in_switch = self._miss_ema_short[l] > self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
        dt = np.maximum(step - self.last_used[l, res_idx], 0).astype(np.float32)
        gamma_eff = np.float32(self.cfg.switch_gamma if in_switch else self.cfg.lrfu_gamma)
        base = np.log1p(np.maximum(self.crf[l, res_idx], np.float32(0.0))) * np.power(gamma_eff, dt)
        lam_c = float(self.cfg.clique_evict_weight) * (float(self.cfg.switch_boost_mult) if in_switch else 1.0)
        c_sup = self.tracker.upstream_clique_support_vector(l, self.act_fast[l - 1], step)[res_idx] if (l > 0 and lam_c > 0.0) else np.zeros(res_idx.size, dtype=np.float32)
        b_scale = float(np.median(base)) + 0.5
        pin_bonus = np.where(self.pf_pin_step[l, res_idx] == step, np.float32(1e5), np.float32(0.0))
        rec_tie = np.float32(1e-6) * self.last_used[l, res_idx].astype(np.float32)
        return res_idx, (base + np.float32(lam_c * b_scale) * c_sup + pin_bonus + rec_tie).astype(np.float32)

    def _evict_n(self, layer_idx: int, step: int, n_evict: int) -> int:
        l = int(layer_idx)  # noqa: E741
        res_idx, scores = self._eviction_scores(l, step)
        if res_idx.size == 0 or n_evict <= 0:
            return 0
        k = min(int(n_evict), int(res_idx.size))
        order = np.argpartition(scores, k - 1)[:k]
        vics = res_idx[order]
        self.resident[l, vics] = 0
        self.res_count[l] -= k
        self.pf_pending_step[l, vics] = -1
        self.stats.evictions += k
        return k

    def _evict_one(self, layer_idx: int, step: int) -> int:
        l = int(layer_idx)  # noqa: E741
        res_idx, scores = self._eviction_scores(l, step)
        if res_idx.size == 0:
            return -1
        vic = int(res_idx[int(np.argmin(scores))])
        self.resident[l, vic] = 0
        self.res_count[l] -= 1
        self.pf_pending_step[l, vic] = -1
        self.stats.evictions += 1
        return vic

    def _admit(self, layer_idx: int, expert_id: int, step: int, is_prefetch: bool = False) -> None:
        l, e = int(layer_idx), int(expert_id)  # noqa: E741
        if self.resident[l, e]:
            return
        cap = int(self.capacities[l])
        if cap <= 0:
            return
        if self.res_count[l] >= cap:
            self._evict_n(l, step, int(self.res_count[l]) - cap + 1)
        self.resident[l, e] = 1
        self.res_count[l] += 1
        if is_prefetch:
            self.pf_pin_step[l, e] = step
            self.pf_pending_step[l, e] = step
            self.stats.prefetches_issued += 1

    def resize_capacities(self, new_capacities: Sequence[int]) -> int:
        if len(new_capacities) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} capacities, got {len(new_capacities)}")
        evicted = 0
        for l in range(self.n_layers):  # noqa: E741
            nc = max(0, min(int(new_capacities[l]), self.n_experts))
            self.capacities[l] = nc
            if self.res_count[l] > nc:
                evicted += self._evict_n(l, self.step, int(self.res_count[l]) - nc)
        return evicted

    def prefetch_for_layer(self, dst_layer: int, prev1_experts, step: int, prev2_experts=None, zeroshot_gate_scores=None) -> List[int]:
        pf_k = int(self.cfg.prefetch_k)
        if pf_k <= 0 or dst_layer <= 0 or dst_layer >= self.n_layers or int(self.capacities[dst_layer]) <= 0:
            return []
        if zeroshot_gate_scores is not None:
            sc_vec = self.tracker.hybrid_prefetch_scores(dst_layer, prev1_experts, step, zeroshot_gate_scores, prev2_experts=prev2_experts)
            cand_scores = np.where(~self.resident[dst_layer].view(bool), sc_vec, np.float32(-1.0))
            k_eff = min(pf_k, self.n_experts)
            top_idx = np.argpartition(-cand_scores, k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(-cand_scores[top_idx])]
            chosen = [int(e) for e in top_idx if float(cand_scores[e]) >= self.cfg.prefetch_threshold]
        else:
            probs = self.tracker.predict_downstream_probs(dst_layer, prev1_experts, step, prev2_experts)
            cold_cands = sorted(((p, d) for d, p in probs.items() if not self.resident[dst_layer, d] and p >= self.cfg.prefetch_threshold), reverse=True)
            chosen = [d for _, d in cold_cands[:pf_k]]
        for c_e in chosen:
            self._admit(dst_layer, c_e, step, is_prefetch=True)
        return chosen

    def step_token(self, layer_experts, zeroshot_gate_scores=None) -> Tuple[int, int, List[List[int]]]:
        if len(layer_experts) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(layer_experts)}")
        t = self.step
        lib = _fastcore.LIB
        if lib is not None and hasattr(lib, "fast_online_clique_step_all_layers"):
            counts = np.array([len(layer_experts[l]) for l in range(self.n_layers)], dtype=np.int32)
            max_c = max(int(counts.max()) if counts.size else 0, 1)
            le_arr = np.full((self.n_layers, max_c), -1, dtype=np.int32)
            for l in range(self.n_layers):  # noqa: E741
                arr = np.asarray(layer_experts[l], dtype=np.int32).ravel()
                if arr.size:
                    le_arr[l, :arr.size] = arr
            has_zs = 1 if zeroshot_gate_scores is not None else 0
            zs_arr = np.ascontiguousarray(zeroshot_gate_scores, dtype=np.float32) if has_zs else None
            pf_k = max(int(self.cfg.prefetch_k), 1)
            out_pf_ids = np.full((self.n_layers, pf_k), -1, dtype=np.int32)
            out_pf_cnt = np.zeros(self.n_layers, dtype=np.int32)
            stats_io = np.zeros(7, dtype=np.int64)
            ptrs = self._ptrs
            cfg = self.cfg
            lib.fast_online_clique_step_all_layers(
                self.n_layers, self.n_experts, self.tracker.top_b, int(self.tracker.track_h2), t,
                self.prefetch_window_horizon,
                ctypes.c_float(cfg.edge_decay), ctypes.c_float(cfg.dirichlet_kappa), ctypes.c_float(cfg.lrfu_gamma),
                ctypes.c_float(cfg.switch_gamma), ctypes.c_float(cfg.clique_fast_gamma), ctypes.c_float(cfg.clique_evict_weight),
                ctypes.c_float(cfg.switch_boost_mult), ctypes.c_float(cfg.switch_miss_ratio),
                ctypes.c_float(cfg.prefetch_threshold), ctypes.c_float(cfg.horizon2_weight),
                int(cfg.prefetch_k), has_zs,
                le_arr.ctypes.data, counts.ctypes.data, max_c,
                zs_arr.ctypes.data if zs_arr is not None else None,
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7], ptrs[8],
                ptrs[9], ptrs[10], ptrs[11], ptrs[12], ptrs[13], ptrs[14], ptrs[15], ptrs[16], ptrs[17],
                stats_io.ctypes.data, out_pf_ids.ctypes.data, out_pf_cnt.ctypes.data,
            )
            st = self.stats
            st.total_refs += int(stats_io[0]); st.demand_misses += int(stats_io[1]); st.prefetches_issued += int(stats_io[2])
            st.prefetch_immediate_hits += int(stats_io[3]); st.prefetch_window_hits += int(stats_io[4])
            st.evictions += int(stats_io[5]); st.switch_events += int(stats_io[6])
            pf_by_l = [list(map(int, out_pf_ids[l, :out_pf_cnt[l]])) for l in range(self.n_layers)]
            self.step += 1
            return int(stats_io[1]), int(stats_io[0]), pf_by_l
        self.act_fast *= np.float32(self.cfg.clique_fast_gamma)
        gamma_rec = float(self.cfg.lrfu_gamma)
        step_misses = step_refs = 0
        prefetched_by_layer: List[List[int]] = [[] for _ in range(self.n_layers)]
        prev1 = prev2 = None
        for l in range(self.n_layers):  # noqa: E741
            uniq_ex = np.unique(np.asarray(layer_experts[l], dtype=np.int64).ravel())
            l_refs = int(uniq_ex.size); step_refs += l_refs; self.stats.total_refs += l_refs
            res_l = self.resident[l, uniq_ex].view(bool)
            miss_ex = uniq_ex[~res_l]; l_misses = int(miss_ex.size)
            step_misses += l_misses; self.stats.demand_misses += l_misses
            if l_misses > 0 and int(self.capacities[l]) > 0:
                cap = int(self.capacities[l])
                need_evict = max(0, int(self.res_count[l]) + min(l_misses, cap) - cap)
                if need_evict > 0:
                    self._evict_n(l, t, need_evict)
                admit_ex = miss_ex[-cap:] if l_misses > cap else miss_ex
                self.resident[l, admit_ex] = 1
                self.res_count[l] = int(np.sum(self.resident[l]))
            hit_ex = uniq_ex[res_l]
            if hit_ex.size > 0:
                imm = self.pf_pin_step[l, hit_ex] == t
                self.stats.prefetch_immediate_hits += int(np.sum(imm))
                p_ts = self.pf_pending_step[l, hit_ex]
                win = (p_ts >= 0) & ((t - p_ts) <= self.prefetch_window_horizon)
                self.stats.prefetch_window_hits += int(np.sum(win))
                self.pf_pending_step[l, hit_ex[win]] = -1
            last_u = self.last_used[l, uniq_ex]
            dt_e = np.where(last_u >= 0, np.maximum(t - last_u, 0), 0).astype(np.float64)
            self.crf[l, uniq_ex] = (self.crf[l, uniq_ex].astype(np.float64) * np.power(gamma_rec, dt_e) + 1.0).astype(np.float32)
            self.last_used[l, uniq_ex] = t; self.act_fast[l, uniq_ex] += np.float32(1.0)
            l_mr = l_misses / max(l_refs, 1)
            prev_short = self._miss_ema_short[l]
            self._miss_ema_short[l] = 0.80 * self._miss_ema_short[l] + 0.20 * l_mr
            self._miss_ema_long[l] = 0.985 * self._miss_ema_long[l] + 0.015 * l_mr
            thresh = self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
            if prev_short <= thresh and self._miss_ema_short[l] > thresh:
                self.stats.switch_events += 1
            if prev1 is not None and l >= 1:
                self.tracker.update(l - 1, prev1, uniq_ex, step=t, horizon=1)
            if prev2 is not None and l >= 2:
                self.tracker.update(l - 2, prev2, uniq_ex, step=t, horizon=2)
            if l + 1 < self.n_layers:
                zs_next = None if zeroshot_gate_scores is None else zeroshot_gate_scores[l + 1]
                prefetched_by_layer[l + 1] = self.prefetch_for_layer(l + 1, uniq_ex, t, prev2_experts=prev1, zeroshot_gate_scores=zs_next)
            prev2, prev1 = prev1, uniq_ex
        self.step += 1
        return step_misses, step_refs, prefetched_by_layer
