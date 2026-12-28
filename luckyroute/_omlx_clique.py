from __future__ import annotations

import threading
from .online_luckyroute import CoActivationCliqueConfig, OnlineCoActivationTracker
from luckyroute._omlx_config import _get_mx, _is_mx_array
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from luckyroute._omlx_kernels import _env_flag
from luckyroute._omlx_config import ENV_CLIQUE_PREFETCH, PREFILL_BATCH_THRESHOLD


class OmlxCliqueMixin:
    """Clique prefetch, eviction, and miss-tracking helpers for HotRouteRuntime."""
    def _init_clique_tracker(self, n_experts: int, topk: int = 6) -> None:
        ne = max(2, int(n_experts))
        tk = max(1, min(int(topk), ne))
        ccfg = CoActivationCliqueConfig(
            n_layers=self.n_layers,
            n_experts=ne,
            topk=tk,
            track_horizon2=bool(self.cfg.clique_track_horizon2),
            prefetch_k=max(0, int(self.cfg.clique_prefetch_k)),
            prefetch_threshold=float(self.cfg.clique_prefetch_threshold),
            clique_evict_weight=float(self.cfg.clique_evict_weight),
            switch_boost_mult=float(self.cfg.clique_switch_boost_mult),
        )
        self.n_experts = ne
        if self.topk <= 0:
            self.topk = tk
        self.clique_tracker = OnlineCoActivationTracker(ccfg)
        self._clique_act_fast = np.zeros((self.n_layers, ne), dtype=np.float32)

    def _ensure_clique_tracker(self, n_experts: int, topk: int = 6) -> Optional[OnlineCoActivationTracker]:
        if not self.clique_prefetch_enabled:
            return None
        if self.clique_tracker is None and n_experts > 0:
            self._init_clique_tracker(n_experts=n_experts, topk=topk)
        return self.clique_tracker

    @staticmethod
    def _get_slot_table(slots_obj: Any) -> Optional[Any]:
        """Extract live [E] slot table from DeepSeek-V4.1 `_slot_table_mx`, universal `cache.map`, mx.array, or np.ndarray."""
        if slots_obj is None:
            return None
        if _is_mx_array(slots_obj) or isinstance(slots_obj, np.ndarray):
            return slots_obj
        st_mx = getattr(slots_obj, "_slot_table_mx", None)
        if st_mx is None:
            st_mx = getattr(slots_obj, "map", None)
        return st_mx

    def _is_cache_filling(self, cache_obj: Any, lid: int) -> bool:
        """O(1) zero-GPU-sync Empty-Slot Exact Warmup Guard for live SlotCache / OffloadedExpert."""
        if cache_obj is None:
            return False
        # Generic oMLX OffloadedExpert exposes a CPU list `free` of unoccupied slots
        free = getattr(cache_obj, "free", None)
        if free is not None and bool(free):
            return True
        if not (self.zero_shot_online_enabled and self.cfg.online_empty_slot_exact_warmup):
            return False
        alloc = getattr(cache_obj, "allocated", None)
        cap = getattr(cache_obj, "capacity", None)
        if isinstance(alloc, int) and isinstance(cap, int) and cap > 0 and alloc < cap:
            return True
        # Pure-CPU NumPy array check (zero GPU interaction!)
        if isinstance(cache_obj, np.ndarray) and self.caps is not None and lid < len(self.caps):
            n_res = int(np.sum(cache_obj)) if cache_obj.dtype == np.bool_ else int(np.sum(cache_obj >= 0))
            if n_res < int(self.caps[lid]):
                return True
        return False

    def cold_penalty_vec(
        self,
        lid: int,
        cache_obj: Any,
        cache_ver: Optional[int] = None,
        apply_shift: bool = True,
    ) -> Optional[Any]:
        """Return [E] fp32 cold-expert penalty vector (0 for resident experts), or None if disabled.

        Accepts either a live cache/slots object exposing `_slot_table_mx` or `map` (with optional
        `misses` counter), or a direct `mx.array` / `np.ndarray` boolean mask or int32 slot table.
        """
        if self.cfg.mode in ("off", "prefetch"):
            return None
        if self._is_cache_filling(cache_obj, lid):
            return None
        delta = self.deltas[lid] if lid < len(self.deltas) else 0.0
        if delta <= 0.0:
            return None

        if _is_mx_array(cache_obj) or isinstance(cache_obj, np.ndarray):
            st_ref = cache_obj
            ver = int(cache_ver) if cache_ver is not None else -1
        else:
            st_ref = self._get_slot_table(cache_obj)
            if st_ref is None:
                return None
            if cache_ver is None:
                raw_ver = getattr(cache_obj, "misses", None)
                ver = int(raw_ver) if raw_ver is not None else -1
            else:
                ver = int(cache_ver)

        # Fast-path cache hit BEFORE launching any GPU `st_ref >= 0` or redundancy ops!
        tid = threading.get_ident()
        dver = self._online_delta_version
        base_pen = None
        if ver >= 0:
            cached = self._red_cache.get(lid)
            if (
                cached is not None
                and cached[0] == tid
                and cached[1] == ver
                and cached[2] == id(st_ref)
                and cached[3] == dver
            ):
                base_pen = cached[4]

        if base_pen is None:
            if _is_mx_array(st_ref):
                mx = _get_mx()
                in_ram = st_ref if st_ref.dtype == mx.bool_ else (st_ref >= 0)
                if (
                    self.redundancy_alpha > 0.0
                    and self.expert_embs is not None
                    and lid < int(self.expert_embs.shape[0])
                ):
                    if self.expert_sims is not None:
                        sims = self.expert_sims[lid].astype(mx.float32)
                    else:
                        u = self.expert_embs[lid]
                        sims = u @ u.T
                    sims_ram = mx.where(in_ram[None, :], sims, -1.0)
                    red = mx.clip(mx.max(sims_ram, axis=-1), 0.0, 1.0)
                    scale = (1.0 - self.redundancy_alpha) + self.redundancy_alpha * red
                    base_pen = mx.where(in_ram, 0.0, delta * scale)
                else:
                    base_pen = mx.where(in_ram, 0.0, delta)
            else:
                st_np = np.asarray(st_ref)
                in_ram_np = st_np if st_np.dtype == np.bool_ else (st_np >= 0)
                if (
                    self.redundancy_alpha > 0.0
                    and self.expert_embs is not None
                    and lid < int(self.expert_embs.shape[0])
                ):
                    if self.expert_sims is not None:
                        sims_np = np.asarray(self.expert_sims[lid], dtype=np.float32)
                    else:
                        u_np = np.asarray(self.expert_embs[lid], dtype=np.float32)
                        sims_np = u_np @ u_np.T
                    sims_ram_np = np.where(in_ram_np[None, :], sims_np, np.float32(-1.0))
                    red_np = np.clip(np.max(sims_ram_np, axis=-1), np.float32(0.0), np.float32(1.0))
                    scale_np = (1.0 - self.redundancy_alpha) + self.redundancy_alpha * red_np
                    base_pen = np.where(in_ram_np, np.float32(0.0), np.float32(delta) * scale_np).astype(np.float32)
                else:
                    base_pen = np.where(in_ram_np, np.float32(0.0), np.float32(delta)).astype(np.float32)
            if ver >= 0:
                self._red_cache[lid] = (tid, ver, id(st_ref), dver, base_pen, st_ref)

        if apply_shift:
            shift_scale = self._shift_scale(lid)
            if shift_scale != 1.0:
                return base_pen * (np.float32(shift_scale) if isinstance(base_pen, np.ndarray) else shift_scale)
        return base_pen

    def _invalidate_penalty_caches(self) -> None:
        self._online_delta_version += 1
        self._red_cache.clear()
        self._eff_bias_cache.clear()

    def _route_count_exceeds_prefill(self, arr: Any, n_routes: Optional[int] = None) -> bool:
        """Return True if batch/route count exceeds PREFILL_BATCH_THRESHOLD without GPU sync."""
        topk_mult = max(1, self.topk if self.topk > 0 else 1)
        if n_routes is not None and int(n_routes) > PREFILL_BATCH_THRESHOLD * topk_mult:
            return True
        shape = getattr(arr, "shape", None)
        if shape is not None and len(shape) > 0:
            # If 1D flat expert ids, total > threshold * topk; if 2D/3D (nb, ne) or (b, nb, ne), check leading dims
            if len(shape) == 1:
                if int(shape[0]) > PREFILL_BATCH_THRESHOLD * topk_mult:
                    return True
            elif len(shape) == 2:
                if int(shape[0]) > PREFILL_BATCH_THRESHOLD:
                    return True
            elif len(shape) >= 3:
                if int(shape[0]) * int(shape[1]) > PREFILL_BATCH_THRESHOLD:
                    return True
        return False

    def _score_batch_exceeds_prefill(self, scores: Any, hidden: Any = None) -> bool:
        """Return True if score/hidden batch exceeds PREFILL_BATCH_THRESHOLD without GPU sync."""
        hidden_shape = getattr(hidden, "shape", None)
        if hidden_shape is not None and len(hidden_shape) >= 2:
            n_tok = int(hidden_shape[0]) if len(hidden_shape) == 2 else int(hidden_shape[0]) * int(hidden_shape[1])
            return n_tok > PREFILL_BATCH_THRESHOLD
        shape = getattr(scores, "shape", None)
        if shape is None or len(shape) == 0:
            return False
        if len(shape) == 2:
            return int(shape[0]) > PREFILL_BATCH_THRESHOLD
        if len(shape) >= 3:
            return (int(shape[0]) * int(shape[1])) > PREFILL_BATCH_THRESHOLD
        if len(shape) == 1:
            tracker = getattr(self, "clique_tracker", None)
            n_experts = int(getattr(self, "n_experts", 0) or getattr(tracker, "n_experts", 0) or 0)
            if n_experts <= 1:
                return False
            return (int(shape[0]) // n_experts) > PREFILL_BATCH_THRESHOLD
        return False

    def record_layer_experts(
        self,
        lid: int,
        selected_experts: Sequence[int] | np.ndarray,
        n_miss: Optional[int] = None,
        n_routes: Optional[int] = None,
    ) -> None:
        """O(k*B) causal CPU observation hook for OnlineCoActivationTracker + clique hit tracking."""
        if not self.clique_prefetch_enabled or lid < 0 or lid >= self.n_layers:
            return
        if self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        if _is_mx_array(selected_experts) and self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        raw = np.asarray(selected_experts, dtype=np.int64).ravel()
        if raw.size == 0 or raw.size > PREFILL_BATCH_THRESHOLD * max(1, self.topk if self.topk > 0 else 1):
            return
        uniq = np.unique(raw)
        max_id = int(np.max(uniq))
        tracker = self._ensure_clique_tracker(
            n_experts=max(self.n_experts, max_id + 1),
            topk=self.topk if self.topk > 0 else max(1, int(uniq.size)),
        )
        if tracker is None:
            return

        # Advance step counter whenever a new forward pass wraps around to an earlier layer
        if self._clique_last_lid >= 0 and lid <= self._clique_last_lid:
            self._clique_step += 1
            if self._clique_act_fast is not None:
                self._clique_act_fast *= np.float32(tracker.cfg.clique_fast_gamma)
        t = self._clique_step
        self._clique_last_lid = lid
        self.clique_stats["observations"] += 1

        # Score prefetch immediate & window hits before recording new activity
        pin_map = self._clique_pf_pin_step[lid]
        pend_map = self._clique_pf_pending[lid]
        for e_raw in uniq:
            e = int(e_raw)
            if pin_map.get(e) == t:
                self.clique_stats["prefetch_immediate_hits"] += 1
            p_ts = pend_map.get(e)
            if p_ts is not None:
                if (t - p_ts) <= 16:
                    self.clique_stats["prefetch_window_hits"] += 1
                pend_map.pop(e, None)
            if self._clique_act_fast is not None and e < self._clique_act_fast.shape[1]:
                self._clique_act_fast[lid, e] += np.float32(1.0)

        # Causal co-activation update (L-1 -> L and L-2 -> L)
        prev1 = self._clique_last_experts.get(lid - 1)
        if prev1 is not None and lid >= 1:
            tracker.update(lid - 1, prev1, uniq, step=t, horizon=1)
        prev2 = self._clique_last_experts.get(lid - 2)
        if prev2 is not None and lid >= 2 and tracker.track_h2:
            tracker.update(lid - 2, prev2, uniq, step=t, horizon=2)
        self._clique_last_experts[lid] = uniq

        # Per-layer topic-switch detector (short vs long miss EMA)
        if n_miss is not None and n_routes is not None and n_routes > 0:
            l_mr = max(0.0, min(1.0, float(n_miss) / float(n_routes)))
            prev_short = self._clique_miss_short[lid]
            self._clique_miss_short[lid] = 0.80 * prev_short + 0.20 * l_mr
            self._clique_miss_long[lid] = 0.985 * self._clique_miss_long[lid] + 0.015 * l_mr
            thresh = tracker.cfg.switch_miss_ratio * max(self._clique_miss_long[lid], 0.02)
            was_sw = prev_short > thresh
            now_sw = self._clique_miss_short[lid] > thresh
            self._clique_in_switch[lid] = now_sw
            if (not was_sw) and now_sw:
                self.clique_stats["switch_events"] += 1

    def _is_expert_resident_cpu(self, next_cache: Any, expert_id: int) -> bool:
        """O(1) CPU-only residency check (never calls mx.eval or triggers GPU-CPU sync!)."""
        if next_cache is None:
            return False
        if isinstance(next_cache, np.ndarray):
            if expert_id < 0 or expert_id >= next_cache.shape[0]:
                return False
            return bool(next_cache[expert_id]) if next_cache.dtype == np.bool_ else bool(next_cache[expert_id] >= 0)
        slot_of = getattr(next_cache, "slot_of", None)
        if isinstance(slot_of, dict):
            return expert_id in slot_of
        slot_of_priv = getattr(next_cache, "_slot_of", None)
        if isinstance(slot_of_priv, dict):
            return expert_id in slot_of_priv
        res_set = getattr(next_cache, "resident_set", None)
        if isinstance(res_set, (set, frozenset)):
            return expert_id in res_set
        st_np = getattr(next_cache, "_slot_table_np", None)
        if isinstance(st_np, np.ndarray) and 0 <= expert_id < st_np.shape[0]:
            return bool(st_np[expert_id] >= 0)
        return False

    def predict_clique_prefetch(
        self,
        src_lid: int,
        src_experts: Optional[Sequence[int] | np.ndarray] = None,
        next_cache: Any = None,
        horizon: int = 1,
        max_prefetch: Optional[int] = None,
        zeroshot_scores: Optional[np.ndarray] = None,
    ) -> List[int]:
        """Predict cold downstream experts at `src_lid + horizon` via O(k*B) Empirical-Bayes Noisy-OR."""
        if not self.clique_prefetch_enabled or self.clique_tracker is None:
            return []
        dst_lid = int(src_lid) + int(horizon)
        if dst_lid <= 0 or dst_lid >= self.n_layers:
            return []
        pf_k = int(self.cfg.clique_prefetch_k if max_prefetch is None else max_prefetch)
        if pf_k <= 0:
            return []

        prev1 = (
            np.asarray(src_experts, dtype=np.int64).ravel()
            if src_experts is not None
            else self._clique_last_experts.get(src_lid)
        )
        if prev1 is None or prev1.size == 0:
            return []
        prev2 = self._clique_last_experts.get(src_lid - 1) if horizon == 1 else None
        t = self._clique_step

        if zeroshot_scores is not None:
            scores_vec = self.clique_tracker.hybrid_prefetch_scores(
                dst_layer=dst_lid,
                prev1_experts=prev1,
                step=t,
                zeroshot_gate_scores=np.asarray(zeroshot_scores, dtype=np.float32),
                markov_weight=float(self.cfg.clique_markov_weight),
                prev2_experts=prev2,
            )
            cands = [
                (float(scores_vec[e]), e)
                for e in range(scores_vec.size)
                if float(scores_vec[e]) >= self.cfg.clique_prefetch_threshold
                and not self._is_expert_resident_cpu(next_cache, e)
            ]
        else:
            if horizon == 1:
                probs = self.clique_tracker.predict_downstream_probs(
                    dst_layer=dst_lid,
                    prev1_experts=prev1,
                    step=t,
                    prev2_experts=prev2,
                )
            elif horizon == 2 and self.clique_tracker.track_h2:
                probs = self.clique_tracker._noisy_or_from_table(
                    self.clique_tracker.h2_ids,
                    self.clique_tracker.h2_w,
                    self.clique_tracker.h2_row_w,
                    self.clique_tracker.h2_row_ts,
                    src_lid,
                    prev1,
                    t,
                )
            else:
                return []
            cands = [
                (p, e)
                for e, p in probs.items()
                if p >= self.cfg.clique_prefetch_threshold
                and not self._is_expert_resident_cpu(next_cache, e)
            ]

        if not cands:
            return []
        cands.sort(reverse=True)
        chosen = [int(e) for _, e in cands[:pf_k]]
        pin_map = self._clique_pf_pin_step[dst_lid]
        pend_map = self._clique_pf_pending[dst_lid]
        for e in chosen:
            pin_map[e] = t
            pend_map[e] = t
        self.clique_stats["prefetches_issued"] += len(chosen)
        return chosen

    def issue_clique_prefetch(
        self,
        src_lid: int,
        next_cache: Any,
        src_experts: Optional[Sequence[int] | np.ndarray] = None,
        horizon: int = 1,
        max_prefetch: Optional[int] = None,
        zeroshot_scores: Optional[np.ndarray] = None,
    ) -> int:
        """Predict and issue async `next_cache.read_ahead(cold_ids)` with zero GPU sync."""
        if next_cache is None or not hasattr(next_cache, "read_ahead"):
            return 0
        if getattr(next_cache, "warm", False):
            return 0
        cold_ids = self.predict_clique_prefetch(
            src_lid=src_lid,
            src_experts=src_experts,
            next_cache=next_cache,
            horizon=horizon,
            max_prefetch=max_prefetch,
            zeroshot_scores=zeroshot_scores,
        )
        if not cold_ids:
            return 0
        return int(next_cache.read_ahead(cold_ids))

    def clique_eviction_scores(
        self,
        lid: int,
        resident_ids: Sequence[int] | np.ndarray,
        base_scores: Optional[Sequence[float] | np.ndarray] = None,
    ) -> np.ndarray:
        """Compute clique-protected retention scores for resident experts (lower -> evict first)."""
        res = np.asarray(resident_ids, dtype=np.int64).ravel()
        if res.size == 0:
            return np.empty(0, dtype=np.float32)
        base = (
            np.ones(res.size, dtype=np.float32)
            if base_scores is None
            else np.asarray(base_scores, dtype=np.float32).ravel()
        )
        if not self.clique_prefetch_enabled or self.clique_tracker is None or lid < 0 or lid >= self.n_layers:
            return base.copy()

        in_switch = bool(self._clique_in_switch[lid])
        lam_c = float(self.cfg.clique_evict_weight) * (float(self.cfg.clique_switch_boost_mult) if in_switch else 1.0)
        c_sup = np.zeros(res.size, dtype=np.float32)
        if lid > 0 and lam_c > 0.0 and self._clique_act_fast is not None:
            sup_full = self.clique_tracker.upstream_clique_support_vector(
                lid, self._clique_act_fast[lid - 1], self._clique_step
            )
            valid = (res >= 0) & (res < sup_full.size)
            c_sup[valid] = sup_full[res[valid]]

        b_scale = float(np.median(base)) + 0.5
        t = self._clique_step
        pin_map = self._clique_pf_pin_step[lid]
        pin_bonus = np.array([1e5 if pin_map.get(int(e)) == t else 0.0 for e in res], dtype=np.float32)
        return (base + np.float32(lam_c * b_scale) * c_sup + pin_bonus).astype(np.float32)

    def select_clique_eviction_victim(
        self,
        lid: int,
        resident_ids: Sequence[int] | np.ndarray,
        base_scores: Optional[Sequence[float] | np.ndarray] = None,
    ) -> int:
        """Return resident expert ID with lowest clique-protected retention score."""
        res = np.asarray(resident_ids, dtype=np.int64).ravel()
        if res.size == 0:
            return -1
        scores = self.clique_eviction_scores(lid, res, base_scores=base_scores)
        return int(res[int(np.argmin(scores))])

    def record_layer_miss(
        self,
        lid: int,
        n_miss: int,
        n_routes: int,
        *,
        selected_experts: Optional[Sequence[int] | np.ndarray] = None,
        router_entropy: Optional[float] = None,
        router_margin: Optional[float] = None,
        h_norm: Optional[float] = None,
    ) -> None:
        """Update per-layer EWMA miss rate (alpha=0.15) and optional vNext online/clique trackers (O(1) CPU)."""
        if n_routes <= 0 or n_routes > PREFILL_BATCH_THRESHOLD * max(1, self.topk if self.topk > 0 else 1):
            return
        if selected_experts is not None and self._route_count_exceeds_prefill(selected_experts, n_routes):
            return
        rate = max(0.0, min(1.0, float(n_miss) / float(n_routes)))
        prev = self._miss_ewma.get(lid, 0.0)
        self._miss_ewma[lid] = 0.85 * prev + 0.15 * rate
        if self.zero_shot_online_enabled and 0 <= lid < self.n_layers:
            ema_a = 0.25 if self._online_seen_layer[lid] else 1.0
            self._online_miss_ema[lid] = (1.0 - ema_a) * self._online_miss_ema[lid] + ema_a * rate
            self._online_seen_layer[lid] = True
            if (
                self.sensitivity_proxy is not None
                and router_entropy is not None
                and router_margin is not None
            ):
                self.sensitivity_proxy.observe_router(
                    lid, router_entropy, router_margin, mean_h_norm=h_norm
                )
            if lid == self.n_layers - 1:
                self._online_step_from_telemetry()
        if self.clique_prefetch_enabled and selected_experts is not None:
            self.record_layer_experts(lid, selected_experts, n_miss=n_miss, n_routes=n_routes)

    def _observe_cache_counters_cpu(self, lid: int, cache_obj: Any, nb: int, topk: int) -> None:
        """Observe CPU-side cache hit/miss counters without GPU sync for Zero-Shot Online."""
        if self.cfg.mode in ("off", "prefetch"):
            return
        if not self.zero_shot_online_enabled or cache_obj is None:
            return
        if not (0 <= lid < self.n_layers):
            return
        if not (1 <= nb <= PREFILL_BATCH_THRESHOLD):
            return
        hits = getattr(cache_obj, "hits", None)
        misses = getattr(cache_obj, "misses", None)
        if not (isinstance(hits, int) and not isinstance(hits, bool)):
            return
        if not (isinstance(misses, int) and not isinstance(misses, bool)):
            return
        prev = self._online_cache_counters.get(lid)
        self._online_cache_counters[lid] = (hits, misses)
        if prev is None:
            return
        dh = hits - prev[0]
        dm = misses - prev[1]
        if dh < 0 or dm < 0:
            return
        total = dh + dm
        if total <= 0:
            return
        n_routes_obs = min(total, max(1, nb * max(1, topk)))
        n_miss_obs = int(round((dm / float(total)) * n_routes_obs))
        self.record_layer_miss(lid, n_miss_obs, n_routes_obs)
