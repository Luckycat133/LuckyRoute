from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute._dynamic_gates import EntropyGateConfig, EntropyGatedLuckyRoute, _batch_topk_numpy, compute_entropy_concentration_gate, compute_normalized_entropy, compute_softmax_entropy_gate
from luckyroute._online_calibration import OnlineLuckyRouteConfig, OnlineStepTelemetry, ZeroShotSensitivityProxy, _mirror_capacity, hamilton_round_capacities, project_box_simplex_kl


def _integer_bound(cfg, horizon, gradient, continuous):
    n_layers, cap_lo, cap_hi, total_slots, eta_cap = int(cfg.n_layers), int(cfg.cap_lo), int(cfg.cap_hi), int(cfg.total_slots), float(cfg.eta_cap)
    fallback = 2.0 * gradient * horizon
    if total_slots == 0 or n_layers == 1 or total_slots in (n_layers * cap_lo, n_layers * cap_hi):
        return 0.0
    if cap_lo == 0 or eta_cap == 0.0:
        return fallback
    slots = 0.5 * n_layers + 2.0 * (n_layers // 2) * (max(1, int(cfg.min_slot_transfer)) - 1)
    delay = 2.0 * (max(1, int(cfg.rebalance_interval)) - 1) * eta_cap * gradient * gradient * math.sqrt(horizon)
    return min(continuous + delay + horizon * gradient * slots / total_slots, fallback)


class OnlineSelfCalibratingLuckyRoute:
    name: str = "OnlineSelfCalibratingLuckyRoute"

    def __init__(self, cfg: OnlineLuckyRouteConfig, decoder_block_indices=None, n_decoder_blocks=None, gate_weights=None) -> None:
        for name, val in (("n_layers", cfg.n_layers), ("n_experts", cfg.n_experts), ("topk", cfg.topk), ("cap_lo", cfg.cap_lo), ("cap_hi", cfg.cap_hi), ("total_slots", cfg.total_slots)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        if cfg.n_layers < 1 or not (1 <= cfg.topk <= cfg.n_experts) or not (0 <= cfg.cap_lo <= cfg.cap_hi <= cfg.n_experts) or cfg.total_slots < 0:
            raise ValueError("Invalid layer/expert/capacity bounds")
        if cfg.target_miss_rate is not None and not (np.isfinite(cfg.target_miss_rate) and 0.0 <= float(cfg.target_miss_rate) <= 1.0):
            raise ValueError("target_miss_rate out of range")
        if not (np.isfinite(cfg.eta_cap) and cfg.eta_cap >= 0.0 and np.isfinite(cfg.sub_scale) and cfg.sub_scale > 0.0 and np.isfinite(float(cfg.kl_power))):
            raise ValueError("Invalid numeric config")
        if cfg.router_space not in ("score", "softmax") or cfg.kl_power <= 1.0:
            raise ValueError("Invalid router_space or kl_power")
        if not (cfg.n_layers * cfg.cap_lo <= cfg.total_slots <= cfg.n_layers * cfg.cap_hi):
            raise ValueError(f"Infeasible total_slots={cfg.total_slots}")

        self.cfg, self.n_layers, self.n_experts, self.topk = cfg, int(cfg.n_layers), int(cfg.n_experts), int(cfg.topk)
        self.sensitivity_proxy = ZeroShotSensitivityProxy(self.n_layers, decoder_block_indices, n_decoder_blocks, gate_weights, cfg.sensitivity_cfg)
        init_c = np.full(self.n_layers, float(cfg.total_slots) / float(self.n_layers), dtype=np.float64)
        self.c_cont = project_box_simplex_kl(init_c, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
        self.caps = hamilton_round_capacities(self.c_cont, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)
        self.deltas = np.zeros(self.n_layers, dtype=np.float64)
        self.lam_miss = float(cfg.lam_miss_init)
        self.ema_sub = np.zeros(self.n_layers, dtype=np.float64)
        self.ema_miss = np.zeros(self.n_layers, dtype=np.float64)
        self.ema_base_miss = np.zeros(self.n_layers, dtype=np.float64)
        self.online_counts = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.step_count = 0
        self._grad_sum = np.zeros(self.n_layers, dtype=np.float64)
        self._played_loss = self._tracking_l1 = self._miss_sum = 0.0
        self.total_slots_moved = 0
        self.history: List[OnlineStepTelemetry] = []
        default_gate = EntropyGateConfig.for_softmax_router() if cfg.router_space == "softmax" else EntropyGateConfig()
        self.gate_cfg = cfg.gate_cfg or default_gate
        self._routers = [
            EntropyGatedLuckyRoute(self.gate_cfg, batch_union=cfg.batch_union, rank_scales=(cfg.rank0_shallow_scale if u < 0.40 else (cfg.rank0_mid_scale if u < 0.65 else cfg.rank0_deep_scale),))
            for u in self.sensitivity_proxy.depth_frac
        ]

    @property
    def sensitivity(self) -> np.ndarray:
        return self.sensitivity_proxy.estimate_sensitivity(normalize=True)

    def get_cold_penalty_vector(self, layer_idx: int) -> np.ndarray:
        return np.full(self.n_experts, np.float32(max(float(self.deltas[int(layer_idx)]), 0.0)), dtype=np.float32)

    def get_hot_mask(self, layer_idx: int) -> np.ndarray:
        l, cap = int(layer_idx), int(self.caps[int(layer_idx)])  # noqa: E741
        mask = np.zeros(self.n_experts, dtype=bool)
        if cap >= self.n_experts:
            mask[:] = True
        elif cap > 0:
            mask[np.argsort(-self.online_counts[l], kind="mergesort")[:cap]] = True
        return mask

    def route_layer(self, layer_idx: int, scores_or_logits: np.ndarray, slot_table: np.ndarray, bias=None, route_scale: float = 1.0, norm_topk_prob: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        l = int(layer_idx)  # noqa: E741
        cold_pen, router = self.get_cold_penalty_vector(l), self._routers[l]
        if self.cfg.router_space == "softmax":
            return router.route_softmax(scores_or_logits, cold_pen, slot_table, topk=self.topk, norm_topk_prob=norm_topk_prob)
        b_vec = np.zeros(self.n_experts, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        return router.route_scores(scores_or_logits, b_vec, cold_pen, slot_table, topk=self.topk, route_scale=route_scale)

    def _observations(self, layer_scores_or_logits, layer_biases, layer_resident_masks, use_entropy_gate):
        n_layers, n_experts, topk = self.n_layers, self.n_experts, self.topk
        is_softmax, k_eff, deltas = self.cfg.router_space == "softmax", min(topk, max(0, n_experts - 1)), self.deltas
        miss_rate = lambda ram_m, sel_i: np.mean(~np.take_along_axis(ram_m[:, None, :], sel_i, axis=-1), axis=(1, 2))
        start = 0
        while start < n_layers:
            nb = max(1, np.asarray(layer_scores_or_logits[start]).size // max(1, n_experts))
            limit = min(n_layers, start + max(1, 65536 // max(1, nb * n_experts)))
            end = start + 1
            while end < limit and np.asarray(layer_scores_or_logits[end]).size == nb * n_experts:
                end += 1
            span, cnt = range(start, end), end - start
            arr = np.stack([np.asarray(layer_scores_or_logits[i], dtype=np.float32).reshape(nb, n_experts) for i in span], axis=0)
            bias = None if (is_softmax or layer_biases is None) else np.stack([np.zeros((1, n_experts), dtype=np.float32) if layer_biases[i] is None else np.asarray(layer_biases[i], dtype=np.float32).reshape(1, n_experts) for i in span], axis=0)
            ram = np.stack([(np.asarray(m) if np.asarray(m).dtype == np.bool_ else (np.asarray(m) >= 0)).reshape(n_experts) for m in (self.get_hot_mask(i) if layer_resident_masks is None else layer_resident_masks[i] for i in span)], axis=0)
            z = arr if bias is None else (arr + bias)
            d_span = deltas[start:end]
            has_d = bool(np.any(d_span > 0.0))
            if has_d and use_entropy_gate:
                gate, h_norm = (compute_softmax_entropy_gate(arr, cfg=self.gate_cfg)[:2] if is_softmax else compute_entropy_concentration_gate(arr, bias, cfg=self.gate_cfg)[:2])
            else:
                h_norm, gate = compute_normalized_entropy(z, inv_temp=self.gate_cfg.inv_temp)[0], None
            if n_experts <= 1:
                margin = np.zeros((cnt, nb), dtype=np.float32)
            else:
                part = np.partition(z, -(k_eff + 1), axis=-1)[..., -(k_eff + 1):]
                part.sort(axis=-1)
                margin = np.maximum(np.mean(part[..., 1:], axis=-1) - part[..., 0], np.float32(0.0))
            exact = np.argpartition(-z, topk - 1, axis=-1)[..., :topk]
            base_mr = miss_rate(ram, exact)
            if not has_d:
                mr = base_mr
            elif use_entropy_gate and gate is not None:
                pos_s = self._routers[start]._pos_scale(nb).astype(np.float32)
                rank_s = np.stack([self._routers[i]._rank_scale(topk) for i in span], axis=0).astype(np.float32)
                d_f = np.maximum(d_span, 0.0).astype(np.float32)[:, None, None]
                pen = np.where((~ram)[:, None, :] & (d_f > 0.0), d_f * pos_s[None, :, None] * gate, np.float32(0.0))
                sel = _batch_topk_numpy(z, pen, ram, rank_s, topk, self._routers[start].batch_union, False)
                mr = miss_rate(ram, sel)
            else:
                d_f = np.maximum(d_span, 0.0).astype(np.float32)[:, None, None]
                sel = np.argpartition(-(z - np.where(ram[:, None, :], np.float32(0.0), d_f)), topk - 1, axis=-1)[..., :topk]
                mr = miss_rate(ram, sel)
            entropies, margins = np.mean(h_norm, axis=-1), np.mean(margin, axis=-1)
            for k, i in enumerate(span):
                yield i, float(entropies[k]), float(margins[k]), exact[k], float(base_mr[k]), float(base_mr[k]) if float(deltas[i]) <= 0.0 else float(mr[k])
            start = end

    def _validate_step(self, layer_scores_or_logits, layer_biases, layer_resident_masks, layer_h_norms) -> None:
        for name, seq, req in (("layer_scores_or_logits", layer_scores_or_logits, True), ("layer_biases", layer_biases, False), ("layer_resident_masks", layer_resident_masks, False), ("layer_h_norms", layer_h_norms, False)):
            if seq is None:
                if req: raise ValueError(f"{name} is required")
                continue
            if not hasattr(seq, "__len__") or len(seq) != self.n_layers:
                raise ValueError(f"{name} must have length {self.n_layers}")
        for i in range(self.n_layers):
            s = np.asarray(layer_scores_or_logits[i])
            if s.dtype.kind not in "fiu" or s.ndim not in (1, 2) or s.shape[-1] != self.n_experts or (s.ndim == 2 and s.shape[0] < 1):
                raise ValueError(f"layer {i} layer_scores_or_logits invalid")
            with np.errstate(over="ignore"):
                if not np.all(np.isfinite(s.astype(np.float32, copy=False))):
                    raise ValueError(f"layer {i} layer_scores_or_logits non-finite")
            if layer_biases is not None and layer_biases[i] is not None:
                b = np.asarray(layer_biases[i])
                if b.dtype.kind not in "fiu" or b.shape != (self.n_experts,):
                    raise ValueError(f"layer {i} layer_biases invalid")
                with np.errstate(over="ignore"):
                    if not np.all(np.isfinite(b.astype(np.float32, copy=False))):
                        raise ValueError(f"layer {i} layer_biases non-finite")
            if layer_resident_masks is not None:
                m_raw = layer_resident_masks[i]
                if m_raw is None or np.asarray(m_raw).dtype.kind not in "biu" or np.asarray(m_raw).shape != (self.n_experts,):
                    raise ValueError(f"layer {i} layer_resident_masks invalid")
            if layer_h_norms is not None and layer_h_norms[i] is not None:
                h = np.asarray(layer_h_norms[i])
                if h.ndim != 0 or h.dtype.kind not in "fiu" or not (math.isfinite(float(h)) and float(h) >= 0.0):
                    raise ValueError(f"layer {i} layer_h_norms invalid")

    def step_update(self, layer_scores_or_logits, layer_biases=None, layer_resident_masks=None, layer_h_norms=None, use_entropy_gate: bool = True) -> OnlineStepTelemetry:
        self._validate_step(layer_scores_or_logits, layer_biases, layer_resident_masks, layer_h_norms)
        step, p_conv, s_scale = self.step_count, float(self.cfg.kl_power), float(self.cfg.sub_scale)
        step_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_base_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_sub = np.zeros(self.n_layers, dtype=np.float64)
        p_frontier = np.zeros(self.n_layers, dtype=np.float64)
        ema_a = 0.25 if step > 0 else 1.0
        hw = max(1, int(self.cfg.frontier_half_width))
        for l, h_mean, m_mean, exact_top, base_mr, mr in self._observations(layer_scores_or_logits, layer_biases, layer_resident_masks, use_entropy_gate):
            self.sensitivity_proxy.observe_router(l, h_mean, m_mean, mean_h_norm=None if layer_h_norms is None else layer_h_norms[l])
            sub = max(0.0, base_mr - mr)
            step_base_miss[l], step_miss[l], step_sub[l] = base_mr, mr, sub
            self.ema_base_miss[l] = (1.0 - ema_a) * self.ema_base_miss[l] + ema_a * base_mr
            self.ema_miss[l] = (1.0 - ema_a) * self.ema_miss[l] + ema_a * mr
            self.ema_sub[l] = (1.0 - ema_a) * self.ema_sub[l] + ema_a * sub
            self.online_counts[l] *= self.cfg.count_decay
            np.add.at(self.online_counts[l], exact_top.reshape(-1), 1.0)
            order = np.argsort(-self.online_counts[l], kind="mergesort")
            c_cur = int(self.caps[l])
            band = order[max(0, c_cur - hw) : min(self.n_experts, c_cur + hw)]
            p_frontier[l] = float(np.mean(self.online_counts[l, band])) / max(float(np.sum(self.online_counts[l])), 1.0) if band.size > 0 else 0.0

        a_eff = float(self.cfg.sensitivity_scale) * self.sensitivity_proxy.estimate_sensitivity(normalize=True)
        rho_miss = np.where(step_base_miss > 1e-4, step_miss / np.maximum(step_base_miss, 1e-12), 0.0)
        dkl_ds = p_conv * a_eff * (np.maximum(self.ema_sub, 1e-4) ** (p_conv - 1.0)) / (s_scale ** p_conv)
        grad_c = -p_frontier * (rho_miss * self.lam_miss + (1.0 - rho_miss) * np.minimum(dkl_ds, self.lam_miss))

        tracking = float(np.abs(self.caps - self.c_cont).sum()) / max(1, self.cfg.total_slots)
        g_std = float(np.std(grad_c))
        g_norm = np.zeros_like(grad_c)
        if g_std > 1e-12:
            g_norm = (grad_c - float(np.mean(grad_c))) / g_std
            self.c_cont = _mirror_capacity(self.c_cont, g_norm, float(self.cfg.eta_cap) / math.sqrt(float(step + 1)), self.cfg.total_slots, self.cfg.cap_lo, self.cfg.cap_hi)

        self._grad_sum += g_norm
        self._tracking_l1 += tracking
        self._played_loss += float(np.dot(g_norm, self.caps)) / max(1, self.cfg.total_slots)
        self._miss_sum += float(np.mean(step_miss))
        slots_moved = 0
        if (step + 1) % max(1, int(self.cfg.rebalance_interval)) == 0:
            cand_caps = hamilton_round_capacities(self.c_cont, self.cfg.total_slots, self.cfg.cap_lo, self.cfg.cap_hi)
            delta_caps = np.abs(cand_caps - self.caps)
            if int(np.max(delta_caps)) >= int(self.cfg.min_slot_transfer):
                slots_moved = int(np.sum(delta_caps) // 2)
                self.caps = cand_caps
                self.total_slots_moved += slots_moved

        s_target = np.clip(s_scale * np.power((self.lam_miss * s_scale) / np.maximum(p_conv * a_eff, 1e-10), 1.0 / (p_conv - 1.0)), 0.0, self.cfg.max_sub_target)
        s_target = np.where(s_target < self.cfg.min_sub_target, 0.0, s_target)
        margin_scale = np.maximum(self.sensitivity_proxy.ema_margin, 1e-4)
        new_deltas = np.clip(self.deltas + (float(self.cfg.eta_delta) / math.sqrt(float(step + 1))) * margin_scale * (s_target - self.ema_sub) * 12.0, 0.0, self.cfg.max_delta_margin_mult * margin_scale)
        self.deltas = np.where(s_target <= 0.0, 0.0, new_deltas)

        if self.cfg.target_miss_rate is not None:
            err = float(np.mean(step_miss)) - float(self.cfg.target_miss_rate)
            eta_l = float(self.cfg.eta_dual) / math.sqrt(float(step + 1))
            self.lam_miss = float(np.clip(self.lam_miss * math.exp(float(np.clip(eta_l * err * 20.0, -0.5, 0.5))), self.cfg.lam_min, self.cfg.lam_max))

        self.step_count += 1
        n_sh = n_dp = max(1, self.n_layers // 3)
        tel = OnlineStepTelemetry(self.step_count, float(np.mean(step_miss)), float(np.mean(step_base_miss)), float(np.mean(step_sub)), self.lam_miss, int(np.sum(self.caps)), slots_moved, float(np.mean(self.caps[:n_sh])), float(np.mean(self.caps[-n_dp:])), float(np.mean(self.deltas[:n_sh])), float(np.mean(self.deltas[-n_dp:])))
        self.history.append(tel)
        return tel

    def regret_bound_certificate(self, horizon_t: Optional[int] = None, grad_linf: float = 1.0) -> Dict[str, float]:
        if horizon_t is None:
            t_val = max(1, int(self.step_count))
        else:
            if isinstance(horizon_t, bool) or not isinstance(horizon_t, (int, np.integer)) or int(horizon_t) <= 0:
                raise ValueError("horizon_t must be a positive integer or None")
            t_val = int(horizon_t)
        grad_linf_f = float(grad_linf)
        if not math.isfinite(grad_linf_f) or grad_linf_f < 0.0:
            raise ValueError("grad_linf must be a finite non-negative number")
        n_layers, g_bound = int(self.n_layers), max(grad_linf_f, math.sqrt(max(0, int(self.n_layers) - 1)))
        cap_lo, cap_hi, eta_cap, total_slots = int(self.cfg.cap_lo), int(self.cfg.cap_hi), float(self.cfg.eta_cap), float(self.cfg.total_slots)
        kl_diameter, kl_diameter_defined = (math.log(cap_hi / cap_lo), 1.0) if (cap_lo > 0 and cap_hi > 0) else (0.0, 0.0)
        cum_regret_bound = 2.0 * g_bound * float(t_val) if (cap_lo == 0 or eta_cap == 0.0) else (kl_diameter / eta_cap + eta_cap * (g_bound * g_bound)) * math.sqrt(float(t_val))
        if not math.isfinite(cum_regret_bound):
            raise ValueError("cumulative_regret_bound is not finite")
        target_miss = self.cfg.target_miss_rate
        grad_sum = np.asarray(self._grad_sum, dtype=np.float64)
        caps = np.full(n_layers, cap_lo, dtype=np.int64)
        remaining = int(round(total_slots)) - int(np.sum(caps))
        for idx in np.argsort(grad_sum, kind="stable"):
            if remaining <= 0: break
            add = min(max(0, cap_hi - int(caps[idx])), remaining)
            caps[idx] += add
            remaining -= add
        best_static_loss = float(np.dot(grad_sum, caps.astype(np.float64))) / max(1.0, total_slots)
        observed_steps = int(self.step_count)
        return {
            "horizon_T": float(t_val), "n_layers": float(n_layers), "kl_diameter": float(kl_diameter),
            "kl_diameter_defined": float(kl_diameter_defined), "cumulative_regret_bound": float(cum_regret_bound),
            "avg_step_regret_bound": float(cum_regret_bound / float(t_val)),
            "dual_budget_violation_bound": 0.0 if target_miss is None else max(0.0, 1.0 - float(target_miss)),
            "scheduled_integer_regret_bound": _integer_bound(self.cfg, t_val, g_bound, cum_regret_bound),
            "observed_tracking_l1": float(self._tracking_l1), "observed_steps": float(observed_steps),
            "observed_regret": float(self._played_loss) - best_static_loss,
            "observed_miss_excess": max(0.0, (float(self._miss_sum) / float(observed_steps)) - float(target_miss)) if (observed_steps > 0 and target_miss is not None) else 0.0,
        }
