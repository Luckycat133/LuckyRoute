from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute._online_calibration import (
    OnlineLuckyRouteConfig,
    OnlineStepTelemetry,
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
    hamilton_round_capacities,
    paired_bootstrap_ci,
    pearson_corr,
    project_box_simplex_kl,
    _mirror_capacity,
    spearman_corr,
)
from luckyroute._dynamic_gates import (
    EntropyGateConfig,
    EntropyGatedLuckyRoute,
    _batch_topk_numpy,
    compute_entropy_concentration_gate,
    compute_normalized_entropy,
    compute_softmax_entropy_gate,
)


def _integer_bound(cfg, horizon, gradient, continuous):
    """Cumulative surrogate regret upper bound for periodic integer capacity changes.

    Models exact continuous updates with periodic integer capacity rounding and no
    external allocation overrides. Represents a theoretical surrogate bound only;
    makes no hardware or realized policy claims.
    """
    n_layers = int(cfg.n_layers)
    cap_lo = int(cfg.cap_lo)
    cap_hi = int(cfg.cap_hi)
    total_slots = int(cfg.total_slots)
    eta_cap = float(cfg.eta_cap)
    fallback = 2.0 * gradient * horizon
    if total_slots == 0 or n_layers == 1 or total_slots == n_layers * cap_lo or total_slots == n_layers * cap_hi:
        return 0.0
    if cap_lo == 0 or eta_cap == 0.0:
        return fallback
    rebalance_interval = max(1, int(cfg.rebalance_interval))
    min_transfer = max(1, int(cfg.min_slot_transfer))
    slots = 0.5 * n_layers + 2.0 * (n_layers // 2) * (min_transfer - 1)
    delay = 2.0 * (rebalance_interval - 1) * eta_cap * gradient * gradient * math.sqrt(horizon)
    bound = continuous + delay + horizon * gradient * slots / total_slots
    return min(bound, fallback)


class OnlineSelfCalibratingLuckyRoute:
    """Adapt integer slot counts and cold penalties from per-layer statistics.

    The controller uses a heuristic sensitivity model. Capacity updates use
    entropic mirror descent on a linear surrogate followed by periodic rounding.
    A miss target optionally adjusts the penalty price.
    """

    name: str = "OnlineSelfCalibratingLuckyRoute"

    def __init__(
        self,
        cfg: OnlineLuckyRouteConfig,
        decoder_block_indices: Optional[Sequence[int]] = None,
        n_decoder_blocks: Optional[int] = None,
        gate_weights: Optional[np.ndarray] = None,
    ) -> None:
        n_layers, n_experts, topk = cfg.n_layers, cfg.n_experts, cfg.topk
        cap_lo, cap_hi, total_slots = cfg.cap_lo, cfg.cap_hi, cfg.total_slots
        target_miss_rate = cfg.target_miss_rate
        eta_cap, sub_scale, kl_power = cfg.eta_cap, cfg.sub_scale, cfg.kl_power
        for _name, _val in (
            ("n_layers", n_layers), ("n_experts", n_experts), ("topk", topk),
            ("cap_lo", cap_lo), ("cap_hi", cap_hi), ("total_slots", total_slots),
        ):
            if isinstance(_val, (bool, np.bool_)) or not isinstance(_val, (int, np.integer)):
                raise TypeError(f"{_name} must be an integer")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not (1 <= topk <= n_experts):
            raise ValueError("topk must satisfy 1 <= topk <= n_experts")
        if not (0 <= cap_lo <= cap_hi <= n_experts):
            raise ValueError("cap_lo, cap_hi must satisfy 0 <= cap_lo <= cap_hi <= n_experts")
        if total_slots < 0:
            raise ValueError("total_slots must be >= 0")
        if target_miss_rate is not None and not (np.isfinite(target_miss_rate) and 0.0 <= float(target_miss_rate) <= 1.0):
            raise ValueError("target_miss_rate must be None or finite in [0, 1]")
        if not (np.isfinite(eta_cap) and float(eta_cap) >= 0.0):
            raise ValueError("eta_cap must be finite and nonnegative")
        if not (np.isfinite(sub_scale) and float(sub_scale) > 0.0):
            raise ValueError("sub_scale must be finite and positive")
        if not np.isfinite(float(kl_power)):
            raise ValueError("kl_power must be finite")
        if cfg.router_space not in ("score", "softmax"):
            raise ValueError(f"Unsupported router_space: {cfg.router_space}")
        if cfg.kl_power <= 1.0:
            raise ValueError(f"kl_power must be > 1.0 for strict convexity, got {cfg.kl_power}")
        if cfg.total_slots < cfg.n_layers * cfg.cap_lo or cfg.total_slots > cfg.n_layers * cfg.cap_hi:
            raise ValueError(
                f"Infeasible total_slots={cfg.total_slots} for {cfg.n_layers} layers "
                f"with bounds [{cfg.cap_lo}, {cfg.cap_hi}]"
            )

        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.topk = int(cfg.topk)

        self.sensitivity_proxy = ZeroShotSensitivityProxy(
            n_layers=self.n_layers,
            decoder_block_indices=decoder_block_indices,
            n_decoder_blocks=n_decoder_blocks,
            gate_weights=gate_weights,
            cfg=cfg.sensitivity_cfg,
        )

        # Primal state: continuous capacities on box-simplex + committed integer capacities
        init_c = float(cfg.total_slots) / float(self.n_layers)
        self.c_cont = project_box_simplex_kl(
            np.full(self.n_layers, init_c, dtype=np.float64),
            cfg.total_slots,
            cfg.cap_lo,
            cfg.cap_hi,
        )
        self.caps = hamilton_round_capacities(self.c_cont, cfg.total_slots, cfg.cap_lo, cfg.cap_hi)

        # Head 1 base penalties per layer (starts at 0.0 -> exact routing on step 0!)
        self.deltas = np.zeros(self.n_layers, dtype=np.float64)
        self.lam_miss = float(cfg.lam_miss_init)

        # Online per-layer running stats
        self.ema_sub = np.zeros(self.n_layers, dtype=np.float64)
        self.ema_miss = np.zeros(self.n_layers, dtype=np.float64)
        self.ema_base_miss = np.zeros(self.n_layers, dtype=np.float64)
        self.online_counts = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.step_count = 0
        self._grad_sum = np.zeros(self.n_layers, dtype=np.float64)
        self._played_loss = 0.0
        self._tracking_l1 = 0.0
        self._miss_sum = 0.0
        self.total_slots_moved = 0
        self.history: List[OnlineStepTelemetry] = []

        # Entropy-gated router instances per depth zone (rank-0 protection automatically tapered!)
        default_gate = (
            EntropyGateConfig.for_softmax_router()
            if cfg.router_space == "softmax"
            else EntropyGateConfig()
        )
        self.gate_cfg = cfg.gate_cfg or default_gate
        self._routers: List[EntropyGatedLuckyRoute] = []
        for l in range(self.n_layers):  # noqa: E741
            u_l = float(self.sensitivity_proxy.depth_frac[l])
            if u_l < 0.40:
                r0 = cfg.rank0_shallow_scale
            elif u_l < 0.65:
                r0 = cfg.rank0_mid_scale
            else:
                r0 = cfg.rank0_deep_scale
            self._routers.append(
                EntropyGatedLuckyRoute(
                    gate_cfg=self.gate_cfg,
                    batch_union=cfg.batch_union,
                    rank_scales=(r0,),
                )
            )

    @property
    def sensitivity(self) -> np.ndarray:
        """Current normalized zero-shot + online sensitivity estimate a_hat."""
        return self.sensitivity_proxy.estimate_sensitivity(normalize=True)

    def get_cold_penalty_vector(self, layer_idx: int) -> np.ndarray:
        """Return per-expert base cold penalty vector [E] float32 for layer `layer_idx`."""
        d = float(self.deltas[int(layer_idx)])
        return np.full(self.n_experts, np.float32(max(d, 0.0)), dtype=np.float32)

    def get_hot_mask(self, layer_idx: int) -> np.ndarray:
        """Return current top-C_L hot resident mask [E] bool from online usage counts."""
        l = int(layer_idx)  # noqa: E741
        cap = int(self.caps[l])
        mask = np.zeros(self.n_experts, dtype=bool)
        if cap <= 0:
            return mask
        if cap >= self.n_experts:
            mask[:] = True
            return mask
        order = np.argsort(-self.online_counts[l], kind="mergesort")
        mask[order[:cap]] = True
        return mask

    def route_layer(
        self,
        layer_idx: int,
        scores_or_logits: np.ndarray,
        slot_table: np.ndarray,
        bias: Optional[np.ndarray] = None,
        route_scale: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route a token batch at `layer_idx` using current online `delta_L` + EntropyGatedLuckyRoute.

        Guarantees exact 0.0-ULP parity when `deltas[layer_idx] == 0.0` and Stage-2
        Batch-Union Free-Ride Monotonicity.
        """
        l = int(layer_idx)  # noqa: E741
        cold_pen = self.get_cold_penalty_vector(l)
        router = self._routers[l]
        if self.cfg.router_space == "softmax":
            return router.route_softmax(
                logits=scores_or_logits,
                cold_pen=cold_pen,
                slot_table=slot_table,
                topk=self.topk,
                norm_topk_prob=norm_topk_prob,
            )
        b_vec = (
            np.zeros(self.n_experts, dtype=np.float32)
            if bias is None
            else np.asarray(bias, dtype=np.float32)
        )
        return router.route_scores(
            scores=scores_or_logits,
            bias=b_vec,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=self.topk,
            route_scale=route_scale,
        )

    def _observations(
        self,
        layer_scores_or_logits: Sequence[np.ndarray],
        layer_biases: Optional[Sequence[Optional[np.ndarray]]],
        layer_resident_masks: Optional[Sequence[np.ndarray]],
        use_entropy_gate: bool,
    ):
        """Yield (layer_idx, h_mean, m_mean, exact_sel, base_mr, mr) per layer in groups of at most 65536 scores or one layer."""
        n_layers, n_experts, topk = self.n_layers, self.n_experts, self.topk
        is_softmax = self.cfg.router_space == "softmax"
        k_eff = min(topk, max(0, n_experts - 1))
        deltas = self.deltas

        def _miss_rate(ram_mask, sel_idx):
            return np.mean(~np.take_along_axis(ram_mask[:, None, :], sel_idx, axis=-1), axis=(1, 2))

        start = 0
        while start < n_layers:
            nb = max(1, np.asarray(layer_scores_or_logits[start]).size // max(1, n_experts))
            limit = min(n_layers, start + max(1, 65536 // max(1, nb * n_experts)))
            end = start + 1
            while end < limit and np.asarray(layer_scores_or_logits[end]).size == nb * n_experts:
                end += 1
            span = range(start, end)
            cnt = end - start
            arr = np.stack([np.asarray(layer_scores_or_logits[i], dtype=np.float32).reshape(nb, n_experts) for i in span], axis=0)
            bias = None if (is_softmax or layer_biases is None) else np.stack([
                np.zeros((1, n_experts), dtype=np.float32) if layer_biases[i] is None
                else np.asarray(layer_biases[i], dtype=np.float32).reshape(1, n_experts)
                for i in span
            ], axis=0)
            ram = np.stack([
                (np.asarray(m) if np.asarray(m).dtype == np.bool_ else (np.asarray(m) >= 0)).reshape(n_experts)
                for m in (self.get_hot_mask(i) if layer_resident_masks is None else layer_resident_masks[i] for i in span)
            ], axis=0)
            z = arr if bias is None else (arr + bias)
            d_span = deltas[start:end]
            has_d = bool(np.any(d_span > 0.0))
            if has_d and use_entropy_gate:
                if is_softmax:
                    gate, h_norm, _, _ = compute_softmax_entropy_gate(arr, cfg=self.gate_cfg)
                else:
                    gate, h_norm, _ = compute_entropy_concentration_gate(arr, bias, cfg=self.gate_cfg)
            else:
                h_norm, _, _ = compute_normalized_entropy(z, inv_temp=self.gate_cfg.inv_temp)
                gate = None
            if n_experts <= 1:
                margin = np.zeros((cnt, nb), dtype=np.float32)
            else:
                part = np.partition(z, -(k_eff + 1), axis=-1)[..., -(k_eff + 1):]
                part.sort(axis=-1)
                margin = np.maximum(np.mean(part[..., 1:], axis=-1) - part[..., 0], np.float32(0.0))
            exact = np.argpartition(-z, topk - 1, axis=-1)[..., :topk]
            base_mr = _miss_rate(ram, exact)
            if not has_d:
                mr = base_mr
            elif use_entropy_gate and gate is not None:
                pos_s = self._routers[start]._pos_scale(nb).astype(np.float32)
                rank_s = np.stack([self._routers[i]._rank_scale(topk) for i in span], axis=0).astype(np.float32)
                d_f = np.maximum(d_span, 0.0).astype(np.float32)[:, None, None]
                pen = np.where((~ram)[:, None, :] & (d_f > 0.0), d_f * pos_s[None, :, None] * gate, np.float32(0.0))
                sel = _batch_topk_numpy(z, pen, ram, rank_s, topk, self._routers[start].batch_union, False)
                mr = _miss_rate(ram, sel)
            else:
                d_f = np.maximum(d_span, 0.0).astype(np.float32)[:, None, None]
                adj = z - np.where(ram[:, None, :], np.float32(0.0), d_f)
                sel = np.argpartition(-adj, topk - 1, axis=-1)[..., :topk]
                mr = _miss_rate(ram, sel)
            entropies = np.mean(h_norm, axis=-1)
            margins = np.mean(margin, axis=-1)
            for k, i in enumerate(span):
                mr_i = float(base_mr[k]) if float(deltas[i]) <= 0.0 else float(mr[k])
                yield i, float(entropies[k]), float(margins[k]), exact[k], float(base_mr[k]), mr_i
            start = end

    def _validate_step(
        self,
        layer_scores_or_logits,
        layer_biases,
        layer_resident_masks,
        layer_h_norms,
    ) -> None:
        seqs = (
            ("layer_scores_or_logits", layer_scores_or_logits, True),
            ("layer_biases", layer_biases, False),
            ("layer_resident_masks", layer_resident_masks, False),
            ("layer_h_norms", layer_h_norms, False),
        )
        for name, seq, required in seqs:
            if seq is None:
                if required:
                    raise ValueError(f"{name} is required")
                continue
            if not hasattr(seq, "__len__") or len(seq) != self.n_layers:
                raise ValueError(f"{name} must have length {self.n_layers}")
        for i in range(self.n_layers):
            s = np.asarray(layer_scores_or_logits[i])
            if s.dtype.kind not in "fiu" or s.ndim not in (1, 2):
                raise ValueError(f"layer {i} layer_scores_or_logits invalid shape/dtype")
            if (s.shape[-1] != self.n_experts) or (s.ndim == 2 and s.shape[0] < 1):
                raise ValueError(f"layer {i} layer_scores_or_logits shape mismatch")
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
                if m_raw is None:
                    raise ValueError(f"layer {i} layer_resident_masks entry is None")
                m = np.asarray(m_raw)
                if m.dtype.kind not in "biu" or m.shape != (self.n_experts,):
                    raise ValueError(f"layer {i} layer_resident_masks invalid")
            if layer_h_norms is not None and layer_h_norms[i] is not None:
                h_raw = layer_h_norms[i]
                h = np.asarray(h_raw)
                if h.ndim != 0 or h.dtype.kind not in "fiu":
                    raise ValueError(f"layer {i} layer_h_norms invalid")
                val = float(h)
                if not (math.isfinite(val) and val >= 0.0):
                    raise ValueError(f"layer {i} layer_h_norms out of range")

    def step_update(
        self,
        layer_scores_or_logits: Sequence[np.ndarray],
        layer_biases: Optional[Sequence[Optional[np.ndarray]]] = None,
        layer_resident_masks: Optional[Sequence[np.ndarray]] = None,
        layer_h_norms: Optional[Sequence[Optional[float]]] = None,
        use_entropy_gate: bool = True,
    ) -> OnlineStepTelemetry:
        """Perform one online Primal-Dual Mirror Descent update across all layers.

        Args:
            layer_scores_or_logits: Sequence of length `n_layers`, each `[B, E]` float32
                unperturbed router scores (or logits for softmax routers).
            layer_biases: Optional sequence of per-layer router biases `[E]`.
            layer_resident_masks: Optional sequence of live resident masks `[E]` bool
                (or int32 slot tables `>= 0`). If omitted, uses the controller's own
                online top-`C_L` hot masks.
            layer_h_norms: Optional sequence of mean residual-stream L2 norms per layer.
            use_entropy_gate: If True, routes using `EntropyGatedLuckyRoute` (full online
                coupling); if False, uses flat `delta_L` (fast ablation mode).

        Returns:
            OnlineStepTelemetry snapshot of the step.
        """
        self._validate_step(layer_scores_or_logits, layer_biases, layer_resident_masks, layer_h_norms)
        step = self.step_count
        p_conv = float(self.cfg.kl_power)
        s_scale = float(self.cfg.sub_scale)
        step_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_base_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_sub = np.zeros(self.n_layers, dtype=np.float64)
        p_frontier = np.zeros(self.n_layers, dtype=np.float64)

        # 1. Observe router stats, route batch, and update online expert frequency counts
        for l, h_mean, m_mean, exact_top, base_mr, mr in self._observations(
            layer_scores_or_logits, layer_biases, layer_resident_masks, use_entropy_gate
        ):
            hn_l = None if layer_h_norms is None else layer_h_norms[l]
            self.sensitivity_proxy.observe_router(l, h_mean, m_mean, mean_h_norm=hn_l)
            sub = max(0.0, base_mr - mr)

            step_base_miss[l] = base_mr
            step_miss[l] = mr
            step_sub[l] = sub

            ema_a = 0.25 if step > 0 else 1.0
            self.ema_base_miss[l] = (1.0 - ema_a) * self.ema_base_miss[l] + ema_a * base_mr
            self.ema_miss[l] = (1.0 - ema_a) * self.ema_miss[l] + ema_a * mr
            self.ema_sub[l] = (1.0 - ema_a) * self.ema_sub[l] + ema_a * sub

            # Update online decayed expert usage counts & estimate boundary-slot frontier density
            self.online_counts[l] *= self.cfg.count_decay
            np.add.at(self.online_counts[l], exact_top.reshape(-1), 1.0)
            order = np.argsort(-self.online_counts[l], kind="mergesort")
            hw = max(1, int(self.cfg.frontier_half_width))
            c_cur = int(self.caps[l])
            band = order[max(0, c_cur - hw) : min(self.n_experts, c_cur + hw)]
            tot_cnt = max(float(np.sum(self.online_counts[l])), 1.0)
            p_frontier[l] = float(np.mean(self.online_counts[l, band])) / tot_cnt if band.size > 0 else 0.0

        # 2. Compute current zero-shot + online sensitivity estimate a_eff
        a_hat = self.sensitivity_proxy.estimate_sensitivity(normalize=True)
        a_eff = float(self.cfg.sensitivity_scale) * a_hat

        # 3. Approximate slot utility from empirical frequencies and a sensitivity proxy.
        #    -dL/dc_L = p_frontier_L * [ rho_miss_L * lam + (1 - rho_miss_L) * min(dKL/ds_L, lam) ]
        grad_c = np.zeros(self.n_layers, dtype=np.float64)
        for l in range(self.n_layers):  # noqa: E741
            bmr = step_base_miss[l]
            rho_miss = (step_miss[l] / bmr) if bmr > 1e-4 else 0.0
            dkl_ds = (
                p_conv
                * a_eff[l]
                * (max(self.ema_sub[l], 1e-4) ** (p_conv - 1.0))
                / (s_scale ** p_conv)
            )
            slot_val = p_frontier[l] * (rho_miss * self.lam_miss + (1.0 - rho_miss) * min(dkl_ds, self.lam_miss))
            grad_c[l] = -slot_val

        # Entropic Mirror Descent step with scale-normalized gradient + exact KL box-simplex projection
        tracking = float(np.abs(self.caps - self.c_cont).sum()) / max(1, self.cfg.total_slots)
        g_std = float(np.std(grad_c))
        g_norm = np.zeros_like(grad_c)
        if g_std > 1e-12:
            g_norm = (grad_c - float(np.mean(grad_c))) / g_std
            eta_c = float(self.cfg.eta_cap) / math.sqrt(float(step + 1))
            self.c_cont = _mirror_capacity(
                self.c_cont, g_norm, eta_c, self.cfg.total_slots, self.cfg.cap_lo, self.cfg.cap_hi
            )

        # Score the current normalized gradient with the allocation used before rebalancing.
        self._grad_sum += g_norm
        self._tracking_l1 += tracking
        self._played_loss += float(np.dot(g_norm, self.caps)) / max(1, self.cfg.total_slots)
        self._miss_sum += float(np.mean(step_miss))
        # Epoch-batched integer rounding with hysteresis (zero slot thrashing between epochs!)
        slots_moved = 0
        if (step + 1) % max(1, int(self.cfg.rebalance_interval)) == 0:
            cand_caps = hamilton_round_capacities(
                self.c_cont, self.cfg.total_slots, self.cfg.cap_lo, self.cfg.cap_hi
            )
            delta_caps = np.abs(cand_caps - self.caps)
            if int(np.max(delta_caps)) >= int(self.cfg.min_slot_transfer):
                slots_moved = int(np.sum(delta_caps) // 2)
                self.caps = cand_caps
                self.total_slots_moved += slots_moved

        # 4. Head 1 KKT primal update for delta_L (scale-invariant margin units!)
        #    KKT condition: p * a_eff_L * s^(p-1) / s_scale^p == lam_miss
        s_target = s_scale * np.power(
            (self.lam_miss * s_scale) / np.maximum(p_conv * a_eff, 1e-10),
            1.0 / (p_conv - 1.0),
        )
        s_target = np.clip(s_target, 0.0, self.cfg.max_sub_target)
        s_target = np.where(s_target < self.cfg.min_sub_target, 0.0, s_target)

        eta_d = float(self.cfg.eta_delta) / math.sqrt(float(step + 1))
        margin_scale = np.maximum(self.sensitivity_proxy.ema_margin, 1e-4)
        new_deltas = self.deltas + eta_d * margin_scale * (s_target - self.ema_sub) * 12.0
        new_deltas = np.clip(new_deltas, 0.0, self.cfg.max_delta_margin_mult * margin_scale)
        # Keep exact 0.0 when target substitution is 0 (preserves 0.0-ULP shallow layers!)
        self.deltas = np.where(s_target <= 0.0, 0.0, new_deltas)

        # 5. Optional multiplicative Dual Ascent on lam_miss to enforce target_miss_rate
        if self.cfg.target_miss_rate is not None:
            obs_miss = float(np.mean(step_miss))
            eta_l = float(self.cfg.eta_dual) / math.sqrt(float(step + 1))
            err = obs_miss - float(self.cfg.target_miss_rate)
            # Clip exponent for numerical stability
            self.lam_miss = float(
                np.clip(
                    self.lam_miss * math.exp(float(np.clip(eta_l * err * 20.0, -0.5, 0.5))),
                    self.cfg.lam_min,
                    self.cfg.lam_max,
                )
            )

        self.step_count += 1
        n_sh = max(1, self.n_layers // 3)
        n_dp = max(1, self.n_layers // 3)
        tel = OnlineStepTelemetry(
            step=self.step_count,
            mean_miss_rate=float(np.mean(step_miss)),
            mean_base_miss_rate=float(np.mean(step_base_miss)),
            mean_sub_rate=float(np.mean(step_sub)),
            lam_miss=self.lam_miss,
            total_slots_allocated=int(np.sum(self.caps)),
            slots_moved=slots_moved,
            shallow_mean_cap=float(np.mean(self.caps[:n_sh])),
            deep_mean_cap=float(np.mean(self.caps[-n_dp:])),
            shallow_mean_delta=float(np.mean(self.deltas[:n_sh])),
            deep_mean_delta=float(np.mean(self.deltas[-n_dp:])),
        )
        self.history.append(tel)
        return tel

    def regret_bound_certificate(
        self,
        horizon_t: Optional[int] = None,
        grad_linf: float = 1.0,
    ) -> Dict[str, float]:
        """Return regret certificate.

        The idealized bound applies only to exact continuous normalized KL
        projection. The scheduled integer bound also accounts for Hamilton
        rounding at the configured interval and threshold, assuming no outside
        changes to the allocation. Observed tracking is the cumulative L1 gap
        before each update, in normalized units. Signed regret is measured
        on the observed linear surrogate versus the best fixed integer box allocation
        independent of the horizon argument. Model KL and budget compliance remain empirical.
        """
        if horizon_t is None:
            t_val = max(1, int(self.step_count))
        else:
            if isinstance(horizon_t, bool) or not isinstance(horizon_t, (int, np.integer)):
                raise ValueError("horizon_t must be a positive integer or None")
            t_val = int(horizon_t)
            if t_val <= 0:
                raise ValueError("horizon_t must be positive")

        grad_linf_f = float(grad_linf)
        if not math.isfinite(grad_linf_f) or grad_linf_f < 0.0:
            raise ValueError("grad_linf must be a finite non-negative number")

        n_layers = int(self.n_layers)
        g_bound = max(grad_linf_f, math.sqrt(max(0, n_layers - 1)))
        cap_lo, cap_hi = int(self.cfg.cap_lo), int(self.cfg.cap_hi)
        eta_cap, total_slots = float(self.cfg.eta_cap), float(self.cfg.total_slots)

        if cap_lo > 0 and cap_hi > 0:
            kl_diameter, kl_diameter_defined = math.log(cap_hi / cap_lo), 1.0
        else:
            kl_diameter, kl_diameter_defined = 0.0, 0.0

        if cap_lo == 0 or eta_cap == 0.0:
            cum_regret_bound = 2.0 * g_bound * float(t_val)
        else:
            cum_regret_bound = (kl_diameter / eta_cap + eta_cap * (g_bound * g_bound)) * math.sqrt(float(t_val))
        if not math.isfinite(cum_regret_bound):
            raise ValueError("cumulative_regret_bound is not finite")

        avg_regret_bound = cum_regret_bound / float(t_val)
        target_miss = self.cfg.target_miss_rate
        dual_violation_bound = 0.0 if target_miss is None else max(0.0, 1.0 - float(target_miss))

        observed_steps = int(self.step_count)
        grad_sum = np.asarray(self._grad_sum, dtype=np.float64)
        caps = np.full(n_layers, cap_lo, dtype=np.int64)
        remaining = int(round(total_slots)) - int(np.sum(caps))
        for idx in np.argsort(grad_sum, kind="stable"):
            if remaining <= 0:
                break
            add = min(max(0, cap_hi - int(caps[idx])), remaining)
            caps[idx] += add
            remaining -= add

        best_static_loss = float(np.dot(grad_sum, caps.astype(np.float64))) / max(1.0, total_slots)
        observed_regret = float(self._played_loss) - best_static_loss
        observed_miss_excess = (
            max(0.0, (float(self._miss_sum) / float(observed_steps)) - float(target_miss))
            if observed_steps > 0 and target_miss is not None else 0.0
        )
        return {
            "horizon_T": float(t_val), "n_layers": float(n_layers), "kl_diameter": float(kl_diameter),
            "kl_diameter_defined": float(kl_diameter_defined), "cumulative_regret_bound": float(cum_regret_bound),
            "avg_step_regret_bound": float(avg_regret_bound), "dual_budget_violation_bound": float(dual_violation_bound),
            "scheduled_integer_regret_bound": _integer_bound(self.cfg, t_val, g_bound, cum_regret_bound),
            "observed_tracking_l1": float(self._tracking_l1),
            "observed_steps": float(observed_steps), "observed_regret": float(observed_regret),
            "observed_miss_excess": float(observed_miss_excess),
        }
