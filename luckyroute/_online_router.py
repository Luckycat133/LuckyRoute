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
    spearman_corr,
)
from luckyroute.dynamic_router import EntropyGateConfig, EntropyGatedLuckyRoute, compute_normalized_entropy

class OnlineSelfCalibratingLuckyRoute:
    """Zero-Calibration Online Primal-Dual Mirror Descent Controller for LuckyRoute.

    Jointly adapts:
      - Head 0 per-layer RAM capacities ``C_L(t)`` under EXACT ``sum_L C_L(t) == total_slots``
        via Entropic Mirror Descent (Exponentiated Gradient) + KL-Bregman box-simplex
        projection + Hamilton largest-remainder rounding, using the exact Envelope-Theorem
        slot-utility gradient.
      - Head 1 per-layer cold penalties ``delta_L(t)`` via scale-invariant margin-normalized
        KKT tracking, feeding directly into `EntropyGatedLuckyRoute`.
      - Optional Dual Ascent on ``lambda_miss(t)`` when a target SSD miss budget is specified.

    Requires ZERO offline calibration files, ZERO hardcoded traces, and ZERO GPU execution.
    """

    name: str = "OnlineSelfCalibratingLuckyRoute"

    def __init__(
        self,
        cfg: OnlineLuckyRouteConfig,
        decoder_block_indices: Optional[Sequence[int]] = None,
        n_decoder_blocks: Optional[int] = None,
        gate_weights: Optional[np.ndarray] = None,
    ) -> None:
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

    def _compute_batch_router_stats(
        self,
        scores_or_logits: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, np.ndarray]:
        """Return (mean_norm_entropy, mean_topk_margin, exact_topk_indices)."""
        arr = np.asarray(scores_or_logits, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        z = arr if (bias is None or self.cfg.router_space == "softmax") else (arr + np.asarray(bias, dtype=np.float32)[None, :])
        inv_t = self.gate_cfg.inv_temp
        h_norm, _, _ = compute_normalized_entropy(z, inv_temp=inv_t)
        k_eff = min(self.topk, self.n_experts - 1)
        part = np.partition(z, -(k_eff + 1), axis=-1)[:, -(k_eff + 1) :]
        part.sort(axis=-1)
        margin = np.maximum(np.mean(part[:, 1:], axis=-1) - part[:, 0], np.float32(0.0))
        exact_top = np.argpartition(-z, self.topk - 1, axis=-1)[:, : self.topk]
        return float(np.mean(h_norm)), float(np.mean(margin)), exact_top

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
        if len(layer_scores_or_logits) != self.n_layers:
            raise ValueError(
                f"Expected {self.n_layers} layer tensors, got {len(layer_scores_or_logits)}"
            )

        step = self.step_count
        p_conv = float(self.cfg.kl_power)
        s_scale = float(self.cfg.sub_scale)
        step_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_base_miss = np.zeros(self.n_layers, dtype=np.float64)
        step_sub = np.zeros(self.n_layers, dtype=np.float64)
        p_frontier = np.zeros(self.n_layers, dtype=np.float64)

        # 1. Observe router stats, route batch, and update online expert frequency counts
        for l in range(self.n_layers):  # noqa: E741
            arr = np.asarray(layer_scores_or_logits[l], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            b_l = None if layer_biases is None else layer_biases[l]
            h_mean, m_mean, exact_top = self._compute_batch_router_stats(arr, b_l)
            hn_l = None if layer_h_norms is None else layer_h_norms[l]
            self.sensitivity_proxy.observe_router(l, h_mean, m_mean, mean_h_norm=hn_l)

            if layer_resident_masks is not None:
                st = np.asarray(layer_resident_masks[l])
                in_ram = st if st.dtype == np.bool_ else (st >= 0)
            else:
                in_ram = self.get_hot_mask(l)

            base_mr = float(np.mean(~in_ram[exact_top]))
            d_l = float(self.deltas[l])
            if d_l <= 0.0:
                mr = base_mr
                sub = 0.0
            elif use_entropy_gate:
                sel_idx, _ = self.route_layer(
                    layer_idx=l,
                    scores_or_logits=arr,
                    slot_table=in_ram,
                    bias=b_l,
                )
                mr = float(np.mean(~in_ram[sel_idx]))
                sub = max(0.0, base_mr - mr)
            else:
                z = arr if (b_l is None or self.cfg.router_space == "softmax") else (arr + np.asarray(b_l, dtype=np.float32)[None, :])
                adj = z - np.where(in_ram, np.float32(0.0), np.float32(d_l))[None, :]
                sel_idx = np.argpartition(-adj, self.topk - 1, axis=-1)[:, : self.topk]
                mr = float(np.mean(~in_ram[sel_idx]))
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

        # 3. Exact Envelope-Theorem gradient for Head 0 slot capacities C_L:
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
        g_std = float(np.std(grad_c))
        if g_std > 1e-12:
            g_norm = (grad_c - float(np.mean(grad_c))) / g_std
            eta_c = float(self.cfg.eta_cap) / math.sqrt(float(step + 1))
            self.c_cont = project_box_simplex_kl(
                self.c_cont * np.exp(-eta_c * g_norm),
                total_slots=self.cfg.total_slots,
                cap_lo=self.cfg.cap_lo,
                cap_hi=self.cfg.cap_hi,
            )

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
        """Compute finite-sample Online Mirror Descent regret bound certificate.

        For Entropic Mirror Descent on the normalized box-simplex of dimension N
        with KL divergence diameter D_KL <= log(N) and gradient L_inf bound G:
            Regret_T <= (log(N) / eta_0 + 0.5 * eta_0 * G^2) * sqrt(T)
        per unit total capacity, with average per-step regret O(sqrt(log(N) / T)).
        """
        T = max(1, int(horizon_t if horizon_t is not None else max(self.step_count, 1)))
        kl_diam = math.log(max(self.n_layers, 2))
        eta0 = max(float(self.cfg.eta_cap), 1e-6)
        g2 = float(grad_linf) ** 2
        # Optimal constant-rate-equivalent bound with eta_t = eta0 / sqrt(t)
        cum_regret_bound = (kl_diam / eta0 + eta0 * g2) * math.sqrt(float(T))
        avg_regret_bound = cum_regret_bound / float(T)
        # Dual budget violation bound O(1 / sqrt(T)) under Slater condition
        dual_violation_bound = (
            (math.log(self.cfg.lam_max / max(self.cfg.lam_min, 1e-6)) / max(self.cfg.eta_dual, 1e-6) + 1.0)
            / math.sqrt(float(T))
        )
        return {
            "horizon_T": float(T),
            "n_layers": float(self.n_layers),
            "kl_diameter": kl_diam,
            "cumulative_regret_bound": cum_regret_bound,
            "avg_step_regret_bound": avg_regret_bound,
            "dual_budget_violation_bound": dual_violation_bound,
        }
