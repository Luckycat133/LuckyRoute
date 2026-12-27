from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from luckyroute.online_luckyroute import (
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
)

from luckyroute._tiered_types import (
    ModelTierSpec,
    build_default_model_specs,
)

# 1. Closed-Form KKT & Convex Lagrangian 3-Tier Precision Allocator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TieredAllocatorConfig:
    """Configuration for ``TieredPrecisionAllocator``."""

    n_layers: int
    n_experts: int
    bytes_per_expert_4bit: int
    bytes_per_expert_2bit: int
    ram_budget_bytes: int
    tau_ssd_ms: float  # Effective unhidden NVMe SSD stall latency per cold expert miss (ms/tok)
    tau_deq_ms: float  # Extra GPU 2-bit dequant compute latency per Tier-1 expert activation (ms/tok)
    lam_latency: float = 0.0022  # Quality-vs-latency Lagrange multiplier (NLL/token per ms/token)
    quant_nll_total: float = 0.052827  # Full-model 2-bit NLL delta anchored to WikiText-2 oQ2h
    min_4bit_per_layer: int = 8  # Minimum 4-bit hot core per layer
    max_total_per_layer: Optional[int] = None  # Defaults to n_experts
    allow_2bit: bool = True
    kl_power: float = 1.65  # Convexity exponent for routing substitution KL

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0:
            raise ValueError("n_layers and n_experts must be positive")
        if self.bytes_per_expert_4bit <= 0 or self.bytes_per_expert_2bit <= 0:
            raise ValueError("Expert byte sizes must be positive")
        if self.bytes_per_expert_2bit >= self.bytes_per_expert_4bit:
            raise ValueError(
                f"2-bit expert bytes ({self.bytes_per_expert_2bit}) must be strictly "
                f"less than 4-bit expert bytes ({self.bytes_per_expert_4bit})"
            )
        if self.min_4bit_per_layer < 0 or self.min_4bit_per_layer > self.n_experts:
            raise ValueError(f"Invalid min_4bit_per_layer={self.min_4bit_per_layer}")
        min_req = self.n_layers * self.min_4bit_per_layer * self.bytes_per_expert_4bit
        if self.ram_budget_bytes < min_req:
            raise ValueError(
                f"ram_budget_bytes={self.ram_budget_bytes} cannot satisfy "
                f"min_4bit_per_layer={self.min_4bit_per_layer} (need >= {min_req})"
            )

    @property
    def byte_ratio(self) -> float:
        return float(self.bytes_per_expert_2bit) / float(self.bytes_per_expert_4bit)

    @property
    def max_per_layer(self) -> int:
        return self.n_experts if self.max_total_per_layer is None else min(self.n_experts, self.max_total_per_layer)


@dataclass(frozen=True)
class TierAllocationPlan:
    """Result of solving the 3-tier byte-constrained capacity & penalty allocation."""

    cap_4bit: Tuple[int, ...]
    cap_2bit: Tuple[int, ...]
    cap_ssd: Tuple[int, ...]
    delta_2bit: Tuple[float, ...]
    delta_ssd: Tuple[float, ...]
    layer_quant_nll_coeff: Tuple[float, ...]
    breakeven_active: Tuple[bool, ...]
    ram_used_bytes: int
    ram_budget_bytes: int
    dual_byte_price_mu: float
    expected_tier0_mass: float
    expected_tier1_mass: float
    expected_tier2_mass: float
    expected_quant_nll: float
    expected_latency_ms: float
    objective_value: float

    @property
    def total_ram_experts(self) -> int:
        return int(sum(self.cap_4bit) + sum(self.cap_2bit))

    @property
    def ram_utilization(self) -> float:
        return float(self.ram_used_bytes) / max(float(self.ram_budget_bytes), 1.0)

    def shallow_4bit_share(self, n_shallow: int = 6) -> float:
        k = min(n_shallow, len(self.cap_4bit))
        tot = sum(self.cap_4bit[:k]) + sum(self.cap_2bit[:k])
        return float(sum(self.cap_4bit[:k])) / max(float(tot), 1.0)

    def deep_2bit_share(self, n_deep: int = 12) -> float:
        k = min(n_deep, len(self.cap_4bit))
        tot = sum(self.cap_4bit[-k:]) + sum(self.cap_2bit[-k:])
        return float(sum(self.cap_2bit[-k:])) / max(float(tot), 1.0)


def make_zipf_expert_mass(n_experts: int, zipf_alpha: float = 0.72) -> np.ndarray:
    """Return sorted descending Zipfian expert activation probabilities summing to 1.0."""
    ranks = np.arange(1, int(n_experts) + 1, dtype=np.float64)
    weights = np.power(ranks, -float(zipf_alpha))
    return weights / float(np.sum(weights))


def breakeven_condition_holds(
    q_layer: float,
    tau_deq_ms: float,
    tau_ssd_ms: float,
    byte_ratio: float,
    lam_latency: float,
) -> bool:
    """Exact closed-form KKT Break-Even Theorem predicate for Tier-1 2-bit Warm RAM.

    Returns ``True`` iff layer ``L`` strictly prefers a non-empty Tier-1 2-bit buffer
    under the separable convex Lagrangian:
        ``tau_deq + q_L / lam_latency < (1 - b_2 / b_4) * tau_ssd``.
    """
    if lam_latency <= 0.0 or tau_ssd_ms <= 0.0 or byte_ratio >= 1.0:
        return False
    lhs = float(tau_deq_ms) + float(q_layer) / float(lam_latency)
    rhs = (1.0 - float(byte_ratio)) * float(tau_ssd_ms)
    return lhs < rhs


class TieredPrecisionAllocator:
    """Exact KKT & Convex Lagrangian Joint Allocator for 3-Tier Mixed-Precision Caching.

    Jointly optimizes per-layer capacities ``(C_{L,4}, C_{L,2})`` subject to the exact
    unified-memory byte constraint
        ``sum_L (b_4 * C_{L,4} + b_2 * C_{L,2}) <= B_ram``,
    plus calibrated three-tier routing penalties ``(delta_{L,2}, delta_{L,ssd})``.

    Supports both:
      - **Calibrated sensitivity profiles** (from real per-layer KL measurements), and
      - **Zero-shot analytic profiles** via ``ZeroShotSensitivityProxy`` (zero calibration).
    """

    def __init__(self, cfg: TieredAllocatorConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def compute_layer_quant_coeffs(
        layer_sensitivity: np.ndarray,
        quant_nll_total: float,
    ) -> np.ndarray:
        """Distribute full-model 2-bit quantization NLL proportionally to sensitivity a_L."""
        sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
        return float(quant_nll_total) * (sens / float(np.sum(sens)))

    @staticmethod
    def _invert_decreasing_density(probs: np.ndarray, threshold: float, lo: int, hi: int) -> int:
        """Exact discrete argmax_{c in [lo, hi]} [ sum_{i<c} probs[i] - threshold * c ].

        Because ``probs`` is non-increasing, the discrete concave sequence
        ``F(c) - threshold * c`` is maximized by taking all indices ``i`` with
        ``probs[i] >= threshold``, clamped to ``[lo, hi]``.
        """
        if threshold <= 0.0:
            return hi
        # Count how many entries satisfy probs[i] >= threshold
        count = int(np.sum(probs >= threshold))
        return int(min(max(count, lo), hi))

    def _solve_layer_given_mu(
        self,
        probs: np.ndarray,
        q_layer: float,
        mu: float,
    ) -> Tuple[int, int, bool]:
        """Exact KKT optimum ``(u_L, v_L, tier1_active)`` for one layer at byte price ``mu``.

        Solves:
            min_{min_4 <= u <= v <= max_tot}
                beta - alpha * F(u) - (beta - alpha) * F(v) + mu * ((b_4 - b_2)*u + b_2*v)
        where ``alpha = q_L + lam_lat * tau_deq`` and ``beta = lam_lat * tau_ssd``.
        """
        cfg = self.cfg
        b4 = float(cfg.bytes_per_expert_4bit)
        b2 = float(cfg.bytes_per_expert_2bit)
        lo = cfg.min_4bit_per_layer
        hi = cfg.max_per_layer

        alpha = float(q_layer) + float(cfg.lam_latency) * float(cfg.tau_deq_ms)
        beta = float(cfg.lam_latency) * float(cfg.tau_ssd_ms)

        active = cfg.allow_2bit and breakeven_condition_holds(
            q_layer=q_layer,
            tau_deq_ms=cfg.tau_deq_ms,
            tau_ssd_ms=cfg.tau_ssd_ms,
            byte_ratio=cfg.byte_ratio,
            lam_latency=cfg.lam_latency,
        )

        if not active or beta <= alpha:
            # Constraint u == v binds: pure 2-tier (4-bit RAM + 4-bit SSD)
            thresh_4 = (mu * b4) / max(beta, 1e-18)
            u = self._invert_decreasing_density(probs, thresh_4, lo, hi)
            return u, u, False

        # Interior separable solution:
        #   f(u*) = mu * (b_4 - b_2) / alpha
        #   f(v*) = mu * b_2 / (beta - alpha)
        # Because active == True, mu*b_2/(beta-alpha) < mu*(b_4-b_2)/alpha, so v* >= u* automatically!
        thresh_u = (mu * (b4 - b2)) / max(alpha, 1e-18)
        thresh_v = (mu * b2) / max(beta - alpha, 1e-18)
        u = self._invert_decreasing_density(probs, thresh_u, lo, hi)
        v = self._invert_decreasing_density(probs, thresh_v, u, hi)
        return u, v, True

    def _layer_objective_from_uv(
        self,
        cdf: np.ndarray,
        q_layer: float,
        u: int,
        v: int,
    ) -> Tuple[float, float, float, float]:
        """Return ``(obj, tier0_mass, tier1_mass, tier2_mass)`` for integer ``(u, v)``."""
        cfg = self.cfg
        p0 = float(cdf[u])
        p1 = float(cdf[v] - cdf[u])
        p2 = float(1.0 - cdf[v])
        q_cost = float(q_layer) * p1
        lat_cost = float(cfg.lam_latency) * (float(cfg.tau_deq_ms) * p1 + float(cfg.tau_ssd_ms) * p2)
        return q_cost + lat_cost, p0, p1, p2

    def solve(
        self,
        layer_expert_probs: np.ndarray,
        layer_sensitivity: Optional[np.ndarray] = None,
        layer_margins: Optional[np.ndarray] = None,
        decoder_block_indices: Optional[Sequence[int]] = None,
        n_decoder_blocks: Optional[int] = None,
        n_bisect: int = 64,
        routing_penalty_scale: float = 1.0,
    ) -> TierAllocationPlan:
        """Solve the exact byte-budgeted 3-tier KKT allocation problem.

        Args:
            layer_expert_probs: Shape ``[N, E]`` sorted descending expert activation
                probabilities per layer (each row normalized to sum to 1.0).
            layer_sensitivity: Optional per-layer KL sensitivity ``[N]``. If ``None``,
                computes zero-shot sensitivity via ``ZeroShotSensitivityProxy``.
            layer_margins: Optional per-layer typical routing margin ``[N]`` used to
                calibrate scale-invariant 3-tier routing penalties ``(delta_2bit, delta_ssd)``.
            decoder_block_indices: Optional decoder depth indices for zero-shot proxy.
            n_decoder_blocks: Optional total decoder blocks for zero-shot proxy.
            n_bisect: Number of dual bisection iterations on byte shadow price ``mu``.
            routing_penalty_scale: Scalar multiplier on calibrated routing penalties
                (``0.0`` disables routing perturbation for exact 0.0-ULP comparison).

        Returns:
            ``TierAllocationPlan`` guaranteed to satisfy
            ``sum_L (b_4 * C_{L,4} + b_2 * C_{L,2}) <= B_ram``.
        """
        cfg = self.cfg
        probs = np.asarray(layer_expert_probs, dtype=np.float64)
        if probs.shape != (cfg.n_layers, cfg.n_experts):
            raise ValueError(
                f"Expected layer_expert_probs shape {(cfg.n_layers, cfg.n_experts)}, got {probs.shape}"
            )
        # Ensure each layer row is sorted descending and sums to 1.0
        probs_sorted = np.sort(np.maximum(probs, 0.0), axis=-1)[:, ::-1]
        row_sums = np.sum(probs_sorted, axis=-1, keepdims=True)
        probs_sorted = probs_sorted / np.maximum(row_sums, 1e-15)
        cdfs = np.zeros((cfg.n_layers, cfg.n_experts + 1), dtype=np.float64)
        cdfs[:, 1:] = np.cumsum(probs_sorted, axis=-1)
        cdfs[:, -1] = 1.0

        if layer_sensitivity is None:
            proxy = ZeroShotSensitivityProxy(
                n_layers=cfg.n_layers,
                decoder_block_indices=decoder_block_indices,
                n_decoder_blocks=n_decoder_blocks,
                cfg=ZeroShotSensitivityConfig(),
            )
            sens = proxy.estimate_sensitivity(normalize=True)
        else:
            sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
            if sens.shape != (cfg.n_layers,):
                raise ValueError(f"layer_sensitivity shape {sens.shape} != ({cfg.n_layers},)")
            sens = sens / float(np.mean(sens))

        q_coeffs = self.compute_layer_quant_coeffs(sens, cfg.quant_nll_total)
        b4 = int(cfg.bytes_per_expert_4bit)
        b2 = int(cfg.bytes_per_expert_2bit)
        budget = int(cfg.ram_budget_bytes)

        def _eval_mu(mu_val: float) -> Tuple[List[int], List[int], List[bool], int]:
            u_list: List[int] = []
            v_list: List[int] = []
            act_list: List[bool] = []
            used = 0
            for lid in range(cfg.n_layers):
                u_l, v_l, act_l = self._solve_layer_given_mu(probs_sorted[lid], q_coeffs[lid], mu_val)
                u_list.append(u_l)
                v_list.append(v_l)
                act_list.append(act_l)
                used += b4 * u_l + b2 * (v_l - u_l)
            return u_list, v_list, act_list, used

        # 1. Check mu = 0 (unconstrained optimum fits in RAM?)
        u_zero, v_zero, act_zero, used_zero = _eval_mu(0.0)
        if used_zero <= budget:
            u_sol, v_sol, act_sol, mu_star = u_zero, v_zero, act_zero, 0.0
        else:
            # 2. Bracket mu_hi so that used(mu_hi) <= budget
            mu_lo = 0.0
            # Natural upper bound: max marginal benefit per byte across all layers
            max_beta = max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9)
            mu_hi = (max_beta * float(np.max(probs_sorted[:, 0])) / max(float(b2), 1.0)) * 2.0
            for _ in range(48):
                _, _, _, used_hi = _eval_mu(mu_hi)
                if used_hi <= budget:
                    break
                mu_hi *= 2.0

            # 3. Bisect dual byte shadow price mu
            best_u, best_v, best_act, best_mu = _eval_mu(mu_hi)[:3] + (mu_hi,)
            for _ in range(n_bisect):
                mu_mid = 0.5 * (mu_lo + mu_hi)
                u_m, v_m, act_m, used_m = _eval_mu(mu_mid)
                if used_m <= budget:
                    best_u, best_v, best_act, best_mu = u_m, v_m, act_m, mu_mid
                    mu_hi = mu_mid
                else:
                    mu_lo = mu_mid
            u_sol, v_sol, act_sol, mu_star = best_u, best_v, best_act, best_mu

        # 4. Exact greedy discrete refinement using remaining byte slack (always feasible!)
        #    Evaluates the three atomic byte-feasible moves per layer:
        #      (a) Add 1 Tier-0 4-bit expert directly (cost b4)
        #      (b) Add 1 Tier-1 2-bit expert from SSD (cost b2, if allow_2bit)
        #      (c) Upgrade 1 Tier-1 2-bit expert to Tier-0 4-bit (cost b4 - b2)
        u_arr = list(u_sol)
        v_arr = list(v_sol)
        used_bytes = sum(b4 * u_arr[l] + b2 * (v_arr[l] - u_arr[l]) for l in range(cfg.n_layers))  # noqa: E741

        # Safety trim in case of extreme edge-case bracket
        while used_bytes > budget:
            worst_gain_per_byte = float("inf")
            worst_move: Optional[Tuple[int, str, int]] = None
            for lid in range(cfg.n_layers):
                cur_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid])[0]
                if v_arr[lid] > u_arr[lid]:
                    # Drop 1 Tier-1 expert back to SSD (frees b2)
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid] - 1)[0]
                    cost_per_b = (nxt_obj - cur_obj) / float(b2)
                    if cost_per_b < worst_gain_per_byte:
                        worst_gain_per_byte = cost_per_b
                        worst_move = (lid, "drop_t1", b2)
                if u_arr[lid] > cfg.min_4bit_per_layer:
                    if cfg.allow_2bit:
                        # Demote 1 Tier-0 expert to Tier-1 (frees b4 - b2)
                        nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid] - 1, v_arr[lid])[0]
                        cost_per_b = (nxt_obj - cur_obj) / float(b4 - b2)
                        if cost_per_b < worst_gain_per_byte:
                            worst_gain_per_byte = cost_per_b
                            worst_move = (lid, "demote_t0_to_t1", b4 - b2)
                    else:
                        nxt_obj = self._layer_objective_from_uv(
                            cdfs[lid], q_coeffs[lid], u_arr[lid] - 1, u_arr[lid] - 1
                        )[0]
                        cost_per_b = (nxt_obj - cur_obj) / float(b4)
                        if cost_per_b < worst_gain_per_byte:
                            worst_gain_per_byte = cost_per_b
                            worst_move = (lid, "drop_t0", b4)
            if worst_move is None:
                break
            lid, kind, freed = worst_move
            if kind == "drop_t1":
                v_arr[lid] -= 1
            elif kind == "demote_t0_to_t1":
                u_arr[lid] -= 1
            elif kind == "drop_t0":
                u_arr[lid] -= 1
                v_arr[lid] -= 1
            used_bytes -= freed

        # Greedy best-value-per-byte packing of any leftover byte slack
        max_refine_steps = cfg.n_layers * 8
        for _ in range(max_refine_steps):
            rem = budget - used_bytes
            if rem < min(b2, b4 - b2):
                break
            best_benefit_per_byte = 0.0
            best_move: Optional[Tuple[int, str, int]] = None
            for lid in range(cfg.n_layers):
                u_l, v_l = u_arr[lid], v_arr[lid]
                cur_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l, v_l)[0]
                # Move A: Upgrade 1 Tier-1 -> Tier-0 (cost b4 - b2)
                if v_l > u_l and rem >= (b4 - b2):
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l + 1, v_l)[0]
                    bpb = (cur_obj - nxt_obj) / float(b4 - b2)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "upgrade_t1_to_t0", b4 - b2)
                # Move B: Add 1 Tier-1 from SSD (cost b2)
                if cfg.allow_2bit and v_l < cfg.max_per_layer and rem >= b2:
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l, v_l + 1)[0]
                    bpb = (cur_obj - nxt_obj) / float(b2)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "add_t1", b2)
                # Move C: Add 1 Tier-0 directly from SSD when v_l == u_l (cost b4)
                if v_l == u_l and u_l < cfg.max_per_layer and rem >= b4:
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l + 1, v_l + 1)[0]
                    bpb = (cur_obj - nxt_obj) / float(b4)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "add_t0", b4)
            if best_move is None or best_benefit_per_byte <= 1e-18:
                break
            lid, kind, cost_b = best_move
            if kind == "upgrade_t1_to_t0":
                u_arr[lid] += 1
            elif kind == "add_t1":
                v_arr[lid] += 1
            elif kind == "add_t0":
                u_arr[lid] += 1
                v_arr[lid] += 1
            used_bytes += cost_b

        cap_4 = tuple(int(u) for u in u_arr)
        cap_2 = tuple(int(v - u) for u, v in zip(u_arr, v_arr))
        cap_ssd = tuple(int(cfg.n_experts - v) for v in v_arr)

        # 5. Calibrate scale-invariant 3-tier routing penalties (delta_{L,2}, delta_{L,ssd})
        #    From KKT routing optimality:
        #      delta_{L,ssd} ~ m_L * (lam_lat * tau_ssd / a_L)^{1 / (p - 1)}
        #      delta_{L,2}   ~ min(delta_{L,ssd}, m_L * ((q_L + lam_lat * tau_deq) / a_L)^{1 / (p - 1)})
        margins = (
            np.full(cfg.n_layers, 0.05, dtype=np.float64)
            if layer_margins is None
            else np.maximum(np.asarray(layer_margins, dtype=np.float64), 1e-4)
        )
        inv_exp = 1.0 / max(cfg.kl_power - 1.0, 0.25)
        d2_list: List[float] = []
        dssd_list: List[float] = []
        for lid in range(cfg.n_layers):
            if routing_penalty_scale <= 0.0:
                d2_list.append(0.0)
                dssd_list.append(0.0)
                continue
            a_l = float(sens[lid])
            m_l = float(margins[lid])
            # Relative shadow prices normalized against median layer sensitivity (1.0)
            ssd_ratio = (cfg.lam_latency * cfg.tau_ssd_ms) / max(a_l * 0.004, 1e-6)
            d_ssd = float(routing_penalty_scale) * m_l * float(np.clip(ssd_ratio ** (0.40 * inv_exp), 0.0, 2.8))
            if cap_ssd[lid] == 0:
                d_ssd = 0.0
            # Tier-1 2-bit penalty reflects quantization + dequant shadow price
            # Mildly steers marginal Tier-1 calls back to Tier-0 4-bit when a close 4-bit peer exists
            if cap_2[lid] == 0:
                d_2 = 0.0
            else:
                t1_cost = q_coeffs[lid] + cfg.lam_latency * cfg.tau_deq_ms
                t1_frac = float(np.clip(t1_cost / max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9), 0.0, 0.50))
                d_2 = float(min(d_ssd if d_ssd > 0.0 else m_l * 0.4, d_ssd * t1_frac if d_ssd > 0.0 else m_l * t1_frac))
                # Ensure mild non-zero protection if layer has 2-bit warm tail and SSD is full-RAM
                if d_ssd == 0.0 and cap_2[lid] > 0:
                    d_2 = float(routing_penalty_scale) * m_l * min(0.30, 0.45 * t1_frac)
            # Enforce canonical ordering 0 <= delta_2bit <= delta_ssd (when SSD tier exists)
            if cap_ssd[lid] > 0:
                d_2 = min(d_2, d_ssd)
            d2_list.append(max(0.0, d_2))
            dssd_list.append(max(0.0, d_ssd))

        # 6. Aggregate exact objective & expected tier masses
        tot_obj = 0.0
        tot_p0 = 0.0
        tot_p1 = 0.0
        tot_p2 = 0.0
        tot_q_nll = 0.0
        tot_lat_ms = 0.0
        for lid in range(cfg.n_layers):
            obj_l, p0_l, p1_l, p2_l = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid])
            tot_obj += obj_l
            tot_p0 += p0_l
            tot_p1 += p1_l
            tot_p2 += p2_l
            tot_q_nll += float(q_coeffs[lid]) * p1_l
            tot_lat_ms += float(cfg.tau_deq_ms) * p1_l + float(cfg.tau_ssd_ms) * p2_l

        inv_n = 1.0 / float(cfg.n_layers)
        assert used_bytes <= budget, f"Byte budget violated: {used_bytes} > {budget}"

        return TierAllocationPlan(
            cap_4bit=cap_4,
            cap_2bit=cap_2,
            cap_ssd=cap_ssd,
            delta_2bit=tuple(d2_list),
            delta_ssd=tuple(dssd_list),
            layer_quant_nll_coeff=tuple(float(x) for x in q_coeffs),
            breakeven_active=tuple(bool(x) for x in act_sol),
            ram_used_bytes=int(used_bytes),
            ram_budget_bytes=budget,
            dual_byte_price_mu=float(mu_star),
            expected_tier0_mass=float(tot_p0 * inv_n),
            expected_tier1_mass=float(tot_p1 * inv_n),
            expected_tier2_mass=float(tot_p2 * inv_n),
            expected_quant_nll=float(tot_q_nll),
            expected_latency_ms=float(tot_lat_ms),
            objective_value=float(tot_obj),
        )


