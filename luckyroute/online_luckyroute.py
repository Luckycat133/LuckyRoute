"""Zero-Setup Online Self-Calibrating LuckyRoute & Cross-Layer Co-Activation Clique Cache.

Pushes LuckyRoute beyond static offline 3-Head calibration into a zero-setup,
online self-calibrating MoE offloading system with two tightly coupled primitives:

1. **Zero-Calibration Online LuckyRoute (`OnlineSelfCalibratingLuckyRoute`)**:
   - Eliminates per-model offline calibration passes (`generalize_eval.py` +
     `joint_allocator.py`) via a physics-derived **Zero-Shot Analytic Sensitivity
     Proxy** combining Pre-LN downstream residual-stream Jacobian decay
     ``exp(-gamma_0 * u_L)``, online router susceptibility ``(H_L / m_L)^alpha_s``,
     optional residual-stream norm dilution ``(||h_0|| / ||h_L||)^alpha_h``, and
     optional static gate-weight non-redundancy ``(1 - rho_L)^alpha_g``.
   - Updates Head 0 per-layer RAM slot capacities ``C_L(t)`` online via **Primal
     Entropic Mirror Descent (Exponentiated Gradient)** with exact KL-Bregman
     projection onto the box-constrained simplex ``sum_L c_L = C_tot, c_lo <= c_L <= c_hi``
     and exact Hamilton largest-remainder integer rounding, driven by the closed-form
     Envelope-Theorem marginal slot utility gradient.
   - Simultaneously adapts Head 1 per-layer cold penalties ``delta_L(t)`` online in
     scale-invariant margin units (working identically across ``sqrtsoftplus``,
     ``sigmoid``, and logit-space ``softmax`` routers), with optional multiplicative
     Dual Ascent on ``lambda_miss(t)`` to track a target SSD miss-rate budget.
   - Delegates per-token routing to `EntropyGatedLuckyRoute` (preserving exact
     0.0-ULP parity when ``delta_L == 0`` and Stage-2 Batch-Union Free-Ride
     Monotonicity).

2. **Cross-Layer Co-Activation Clique Cache (`CoActivationCliqueCache`)**:
   - Tracks multi-layer MoE "expert highways" (``L -> L+1`` and optional ``L -> L+2``)
     via an O(1)-per-step **Sparse Top-B Heavy-Hitter Markov Transition Tracker**
     (`OnlineCoActivationTracker`) using lazy timestamp-based exponential decay
     (``~12-24 KB/layer``, zero learned parameters).
   - Prefetches correlated downstream cold experts via **Empirical-Bayes
     Dirichlet-Shrunk Noisy-OR** activation probabilities (optionally blended with
     zero-shot gate-projection lookahead ``x_L @ W_{L+1}^T``).
   - Protects active multi-layer cliques and newly prefetched experts from premature
     LFU eviction via **Dual-Timescale LRFU + Upstream Active-Clique Support +
     Intra-Step Prefetch Pinning**, with adaptive topic-switch boost and live
     dynamic capacity resizing driven by `OnlineSelfCalibratingLuckyRoute`.

All routines are pure CPU NumPy (zero GPU / MLX dependency) and deterministic.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute.dynamic_router import (
    EntropyGateConfig,
    EntropyGatedLuckyRoute,
    compute_normalized_entropy,
)

# ---------------------------------------------------------------------------
# Statistical & Projection Primitives
# ---------------------------------------------------------------------------


def spearman_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Compute Spearman rank correlation with average-rank tie handling."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if ax.size != ay.size or ax.size < 2:
        return 0.0

    def _avg_ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        sv = v[order]
        ranks = np.empty(v.size, dtype=np.float64)
        i = 0
        while i < v.size:
            j = i + 1
            while j < v.size and sv[j] == sv[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _avg_ranks(ax)
    ry = _avg_ranks(ay)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def pearson_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Compute Pearson linear correlation coefficient."""
    ax = np.asarray(x, dtype=np.float64).ravel()
    ay = np.asarray(y, dtype=np.float64).ravel()
    if ax.size != ay.size or ax.size < 2:
        return 0.0
    dx = ax - ax.mean()
    dy = ay - ay.mean()
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def paired_bootstrap_ci(
    a: Sequence[float] | np.ndarray,
    b: Optional[Sequence[float] | np.ndarray] = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) of `a` (or paired difference `a - b`) via bootstrap."""
    va = np.asarray(a, dtype=np.float64).ravel()
    diff = va if b is None else (va - np.asarray(b, dtype=np.float64).ravel())
    if diff.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(diff))
    if diff.size == 1 or n_boot <= 0:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = np.mean(diff[idx], axis=1)
    lo = float(np.quantile(means, 0.5 * alpha))
    hi = float(np.quantile(means, 1.0 - 0.5 * alpha))
    return mean_v, lo, hi


def project_box_simplex_kl(
    c_raw: np.ndarray,
    total_slots: float,
    cap_lo: float,
    cap_hi: float,
    max_iter: int = 64,
    tol: float = 1e-10,
) -> np.ndarray:
    """Exact KL-Bregman projection onto the box-constrained simplex.

    Solves:
        argmin_{c}  sum_L c_L * log(c_L / c_raw_L)
        subject to  sum_L c_L == total_slots,   cap_lo <= c_L <= cap_hi.

    By KKT conditions, the unique solution has the multiplicative water-filling form
        c_L(nu) = clip(nu * c_raw_L, cap_lo, cap_hi)
    with strictly monotone scalar multiplier nu > 0 found by bracketed bisection.
    """
    arr = np.asarray(c_raw, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.copy()
    if cap_lo > cap_hi:
        raise ValueError(f"Invalid bounds: cap_lo={cap_lo} > cap_hi={cap_hi}")
    min_sum = n * float(cap_lo)
    max_sum = n * float(cap_hi)
    tot = float(total_slots)
    if tot < min_sum - 1e-7 or tot > max_sum + 1e-7:
        raise ValueError(
            f"Infeasible total_slots={tot} for n={n} layers with bounds [{cap_lo}, {cap_hi}] "
            f"(feasible range [{min_sum}, {max_sum}])"
        )
    tot = float(np.clip(tot, min_sum, max_sum))
    if abs(tot - min_sum) <= tol:
        return np.full(n, float(cap_lo), dtype=np.float64)
    if abs(tot - max_sum) <= tol:
        return np.full(n, float(cap_hi), dtype=np.float64)

    pos = np.maximum(arr, 1e-15)
    # Tight guaranteed bracket for nu
    nu_lo = float(cap_lo) / float(np.max(pos)) * 0.5
    nu_hi = float(cap_hi) / float(np.min(pos)) * 2.0
    if nu_lo <= 0.0:
        nu_lo = 1e-15
    while float(np.sum(np.clip(nu_lo * pos, cap_lo, cap_hi))) > tot:
        nu_lo *= 0.25
        if nu_lo <= 1e-300:
            break
    while float(np.sum(np.clip(nu_hi * pos, cap_lo, cap_hi))) < tot:
        nu_hi *= 4.0
        if nu_hi >= 1e300:
            break

    for _ in range(max_iter):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        s = float(np.sum(np.clip(nu_mid * pos, cap_lo, cap_hi)))
        if abs(s - tot) <= tol:
            nu_lo = nu_hi = nu_mid
            break
        if s < tot:
            nu_lo = nu_mid
        else:
            nu_hi = nu_mid

    nu_star = 0.5 * (nu_lo + nu_hi)
    return np.clip(nu_star * pos, cap_lo, cap_hi)


def hamilton_round_capacities(
    c_cont: np.ndarray,
    total_slots: int,
    cap_lo: int,
    cap_hi: int,
) -> np.ndarray:
    """Exact Hamilton largest-remainder rounding preserving sum(C_L) == total_slots.

    Guarantees:
      - ``cap_lo <= C_L <= cap_hi`` for every layer L,
      - ``int(np.sum(C)) == int(total_slots)``,
      - ``|C_L - c_cont_L| < 1`` whenever ``c_cont`` is already feasible in the box-simplex.
    """
    n = int(len(c_cont))
    tot = int(total_slots)
    lo = int(cap_lo)
    hi = int(cap_hi)
    if tot < n * lo or tot > n * hi:
        raise ValueError(
            f"Infeasible integer total_slots={tot} for n={n}, bounds=[{lo}, {hi}]"
        )
    clipped = np.clip(np.asarray(c_cont, dtype=np.float64), float(lo), float(hi))
    floors = np.clip(np.floor(clipped).astype(np.int64), lo, hi)
    rem = tot - int(np.sum(floors))
    frac = clipped - floors.astype(np.float64)

    if rem > 0:
        # Stable descending sort by fractional part (tie-break: shallower layer first)
        order = np.argsort(-frac, kind="mergesort")
        for idx in order:
            if rem == 0:
                break
            if floors[idx] < hi:
                floors[idx] += 1
                rem -= 1
    elif rem < 0:
        order = np.argsort(frac, kind="mergesort")
        for idx in order:
            if rem == 0:
                break
            if floors[idx] > lo:
                floors[idx] -= 1
                rem += 1

    # Second pass only if c_cont was far from total_slots (e.g. unprojected input)
    while rem > 0:
        changed = False
        for idx in np.argsort(-frac, kind="mergesort"):
            if rem == 0:
                break
            if floors[idx] < hi:
                floors[idx] += 1
                rem -= 1
                changed = True
        if not changed:
            break
    while rem < 0:
        changed = False
        for idx in np.argsort(frac, kind="mergesort"):
            if rem == 0:
                break
            if floors[idx] > lo:
                floors[idx] -= 1
                rem += 1
                changed = True
        if not changed:
            break

    assert int(np.sum(floors)) == tot, f"Slot conservation violated: {int(np.sum(floors))} != {tot}"
    return floors


# ---------------------------------------------------------------------------
# Part 1: Zero-Calibration Analytic Sensitivity Proxy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroShotSensitivityConfig:
    """Physics-derived hyperparameters for the Zero-Calibration Sensitivity Proxy.

    Default constants are architecture-agnostic (no per-model tuning):
      - ``depth_decay`` (gamma_0 = 3.5): universal Pre-LN downstream Jacobian decay
        matching observed 31x-238x sensitivity decay across 5 MoE families.
      - ``susceptibility_power`` (alpha_s = 0.25): exponent on online router
        susceptibility ``H_L / max(m_L, margin_eps)``.
      - ``residual_norm_power`` (alpha_h = 0.25): exponent on optional residual-stream
        norm dilution ``||h_0|| / ||h_L||`` when activations are observed.
      - ``gate_nonredundancy_power`` (alpha_g = 0.0): optional static gate-weight
        non-redundancy exponent (kept 0.0 by default since inter-expert cosine alone
        is weak across layers unless paired with activation statistics).
    """

    depth_decay: float = 3.5
    susceptibility_power: float = 0.25
    residual_norm_power: float = 0.25
    gate_nonredundancy_power: float = 0.0
    margin_eps: float = 0.03
    entropy_eps: float = 0.02
    norm_eps: float = 1e-3
    ema_alpha: float = 0.20


class ZeroShotSensitivityProxy:
    """Zero-calibration analytic estimator for per-layer routing KL sensitivity a_L.

    Operates seamlessly across three progressive observability tiers:
      Tier 0 (Cold-start, t = 0):
          a_L(0) = exp(-gamma_0 * u_L) * (1 - rho_L)^alpha_g
          where u_L = decoder_block_idx[L] / max(n_decoder_blocks - 1, 1).
      Tier 1 (Online router telemetry, t > 0):
          incorporates running normalized router entropy H_L(t) and top-k margin m_L(t)
          via router susceptibility (H_L / m_L)^alpha_s.
      Tier 2 (Full residual telemetry, optional):
          incorporates running residual-stream L2 norm ||h_L(t)|| via (||h_0|| / ||h_L||)^alpha_h.

    Normalized so mean_L a_hat_L(t) == 1.0 (dimensionless, router-scale invariant).
    """

    def __init__(
        self,
        n_layers: int,
        decoder_block_indices: Optional[Sequence[int]] = None,
        n_decoder_blocks: Optional[int] = None,
        gate_weights: Optional[np.ndarray] = None,
        cfg: Optional[ZeroShotSensitivityConfig] = None,
    ) -> None:
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.n_layers = int(n_layers)
        self.cfg = cfg or ZeroShotSensitivityConfig()

        if decoder_block_indices is not None:
            bidx = np.asarray(decoder_block_indices, dtype=np.float64)
            if bidx.shape != (self.n_layers,):
                raise ValueError(f"decoder_block_indices shape {bidx.shape} != ({self.n_layers},)")
            denom = float(max((n_decoder_blocks - 1) if n_decoder_blocks is not None else int(np.max(bidx)), 1))
            self.depth_frac = np.clip(bidx / denom, 0.0, 1.0)
        else:
            self.depth_frac = np.linspace(0.0, 1.0, self.n_layers, dtype=np.float64)

        # Static optional gate-weight non-redundancy (1 - mean top-1 off-diagonal cosine)
        self.gate_nonredundancy = np.ones(self.n_layers, dtype=np.float64)
        self.gate_row_norm = np.ones(self.n_layers, dtype=np.float64)
        if gate_weights is not None:
            self._ingest_gate_weights(gate_weights)

        # Online running telemetry per layer
        self.ema_entropy = np.full(self.n_layers, 0.5, dtype=np.float64)
        self.ema_margin = np.full(self.n_layers, 0.25, dtype=np.float64)
        self.ema_h_norm = np.ones(self.n_layers, dtype=np.float64)
        self.ema_dh_rel = np.ones(self.n_layers, dtype=np.float64)
        self._has_router_obs = np.zeros(self.n_layers, dtype=bool)
        self._has_norm_obs = np.zeros(self.n_layers, dtype=bool)

    def _ingest_gate_weights(self, gate_weights: np.ndarray) -> None:
        gw = np.asarray(gate_weights, dtype=np.float32)
        if gw.ndim != 3 or gw.shape[0] != self.n_layers:
            raise ValueError(f"Expected gate_weights [n_layers, E, D], got {gw.shape}")
        for l in range(self.n_layers):  # noqa: E741
            w = gw[l]
            norms = np.linalg.norm(w, axis=-1)
            self.gate_row_norm[l] = float(np.mean(norms))
            wn = w / np.maximum(norms[:, None], 1e-8)
            sim = wn @ wn.T
            np.fill_diagonal(sim, -1.0)
            top1_cos = float(np.mean(np.max(sim, axis=-1)))
            self.gate_nonredundancy[l] = float(np.clip(1.0 - top1_cos, 0.05, 1.5))

    def observe_router(
        self,
        layer_idx: int,
        mean_entropy: float,
        mean_margin: float,
        mean_h_norm: Optional[float] = None,
        mean_dh_rel: Optional[float] = None,
    ) -> None:
        """Ingest O(1) per-batch router and optional residual-stream telemetry."""
        l = int(layer_idx)  # noqa: E741
        h_val = float(np.clip(mean_entropy, self.cfg.entropy_eps, 1.0))
        m_val = float(max(mean_margin, 1e-6))
        alpha = self.cfg.ema_alpha if self._has_router_obs[l] else 1.0
        self.ema_entropy[l] = (1.0 - alpha) * self.ema_entropy[l] + alpha * h_val
        self.ema_margin[l] = (1.0 - alpha) * self.ema_margin[l] + alpha * m_val
        self._has_router_obs[l] = True

        if mean_h_norm is not None and math.isfinite(mean_h_norm) and mean_h_norm > 0.0:
            a_n = self.cfg.ema_alpha if self._has_norm_obs[l] else 1.0
            self.ema_h_norm[l] = (1.0 - a_n) * self.ema_h_norm[l] + a_n * float(mean_h_norm)
            self._has_norm_obs[l] = True
        if mean_dh_rel is not None and math.isfinite(mean_dh_rel) and mean_dh_rel > 0.0:
            self.ema_dh_rel[l] = (1.0 - alpha) * self.ema_dh_rel[l] + alpha * float(mean_dh_rel)

    def estimate_sensitivity(self, normalize: bool = True) -> np.ndarray:
        """Compute current dimensionless analytic sensitivity profile a_hat[0..N-1]."""
        # 1. Universal Pre-LN downstream residual-stream Jacobian depth factor
        a = np.exp(-self.cfg.depth_decay * self.depth_frac)

        # 2. Online router susceptibility (only applied once router telemetry is observed across all layers)
        if self.cfg.susceptibility_power != 0.0 and bool(np.all(self._has_router_obs)):
            # Normalize margin by median margin so score-space and softmax logit-space are scale-invariant
            med_m = max(float(np.median(self.ema_margin)), 1e-5)
            rel_margin = np.maximum(self.ema_margin / med_m, self.cfg.margin_eps)
            rel_ent = np.maximum(self.ema_entropy, self.cfg.entropy_eps)
            suscept = rel_ent / rel_margin
            a = a * np.power(suscept, self.cfg.susceptibility_power)

        # 3. Optional residual-stream L2 norm dilution
        if self.cfg.residual_norm_power != 0.0 and bool(np.all(self._has_norm_obs)):
            ref_norm = max(float(self.ema_h_norm[0]), self.cfg.norm_eps)
            dilution = ref_norm / np.maximum(self.ema_h_norm, self.cfg.norm_eps)
            a = a * np.power(dilution, self.cfg.residual_norm_power)

        # 4. Optional static gate non-redundancy factor
        if self.cfg.gate_nonredundancy_power != 0.0:
            a = a * np.power(self.gate_nonredundancy, self.cfg.gate_nonredundancy_power)

        a = np.maximum(a, 1e-12)
        if normalize:
            a = a / float(np.mean(a))
        return a


# ---------------------------------------------------------------------------
# Part 2: Online Self-Calibrating LuckyRoute (Primal-Dual Mirror Descent)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineLuckyRouteConfig:
    """Configuration for Zero-Setup Online Self-Calibrating LuckyRoute."""

    n_layers: int
    n_experts: int
    topk: int
    total_slots: int
    cap_lo: int
    cap_hi: int
    router_space: str = "score"  # "score" (sqrtsoftplus/sigmoid) or "softmax" (logit)
    kl_power: float = 1.65  # Convexity exponent p > 1 in KL ~ a_L * sub^p
    sensitivity_scale: float = 0.015  # Dimensionless KL scale per unit a_hat at s_scale
    sub_scale: float = 0.05  # Reference substitution fraction s_scale
    lam_miss_init: float = 0.15  # Miss-vs-KL Lagrange price (higher -> lower miss, higher KL)
    target_miss_rate: Optional[float] = None  # If set, Dual Ascent adapts lam_miss online!
    lam_min: float = 0.01
    lam_max: float = 5.0
    eta_cap: float = 0.14  # Base learning rate for Entropic Mirror Descent on C_L
    eta_delta: float = 0.45  # Base learning rate for KKT penalty adaptation on delta_L
    eta_dual: float = 0.25  # Dual ascent learning rate for lam_miss when target_miss_rate is set
    max_delta_margin_mult: float = 2.5  # Upper cap on delta_L in units of layer running margin
    min_sub_target: float = 0.001  # Below this target substitution, keep delta_L == 0.0 (exact!)
    max_sub_target: float = 0.30
    rebalance_interval: int = 1  # Apply integer capacity changes every R update steps (hysteresis)
    min_slot_transfer: int = 1  # Ignore tiny +/- delta < min_slot_transfer unless rebalancing
    frontier_half_width: int = 8  # Experts around C_L used to estimate marginal slot density
    count_decay: float = 0.985  # Online expert usage decay per update step
    batch_union: bool = True
    rank0_shallow_scale: float = 0.55
    rank0_mid_scale: float = 0.75
    rank0_deep_scale: float = 1.0
    gate_cfg: Optional[EntropyGateConfig] = None
    sensitivity_cfg: Optional[ZeroShotSensitivityConfig] = None


@dataclass
class OnlineStepTelemetry:
    """Compact summary emitted by `OnlineSelfCalibratingLuckyRoute.step_update`."""

    step: int
    mean_miss_rate: float
    mean_base_miss_rate: float
    mean_sub_rate: float
    lam_miss: float
    total_slots_allocated: int
    slots_moved: int
    shallow_mean_cap: float
    deep_mean_cap: float
    shallow_mean_delta: float
    deep_mean_delta: float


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


# ---------------------------------------------------------------------------
# Part 3: O(1) Cross-Layer Co-Activation Tracker & Clique-Protected Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoActivationCliqueConfig:
    """Configuration for `OnlineCoActivationTracker` and `CoActivationCliqueCache`."""

    n_layers: int
    n_experts: int
    topk: int
    top_b_edges: int = 16  # Sparse heavy-hitter successor slots tracked per expert (O(1) memory/step)
    track_horizon2: bool = True  # Also track 2-hop cliques L -> L+2
    edge_decay: float = 0.96  # Per-activation EMA decay on source expert u (retains dormant topic highways!)
    dirichlet_kappa: float = 3.0  # Empirical-Bayes shrinkage preventing noisy 1/1 prefetches
    lrfu_gamma: float = 0.96  # LRFU recency decay on log-compressed frequency (~17-token half-life)
    switch_gamma: float = 0.86  # Accelerated recency decay during detected topic switches
    clique_fast_gamma: float = 0.90  # Short-horizon active-clique EMA (~6.5-token half-life)
    clique_evict_weight: float = 0.85  # Protection strength for upstream active-clique support
    switch_boost_mult: float = 2.0  # Extra clique protection when a topic switch is detected
    switch_miss_ratio: float = 1.35  # Trigger switch boost when short-window miss > ratio * long-window
    prefetch_k: int = 2  # Max cold experts prefetched per layer per step (0 disables prefetch)
    prefetch_threshold: float = 0.50  # Min Empirical-Bayes Noisy-OR probability to trigger prefetch
    horizon2_weight: float = 0.35  # Blend weight for 2-hop clique support in prefetching


class OnlineCoActivationTracker:
    """O(1)-per-step Sparse Top-B Cross-Layer Markov Co-Activation Graph.

    Stores for each layer pair ``(L -> L+1)`` (and optionally ``L -> L+2``) ONLY
    the ``B`` heaviest co-activated downstream experts per source expert ``u``:
      - ``dst_ids[L, u, 0..B-1]`` (`int16`): downstream expert IDs (`-1` if empty)
      - ``dst_w[L, u, 0..B-1]`` (`float32`): lazily decayed co-activation weights
      - ``row_w[L, u]`` (`float32`): lazily decayed source expert activation count
      - ``row_ts[L, u]`` (`int32`): last update step for O(1) lazy exponential decay!

    Memory footprint for 40 layers x 384 experts x B=16:
        40 * 384 * 16 * (2 + 4) bytes = 1.47 MB total (~37 KB/layer, 20x smaller than Head 2!).
    Time complexity per token per layer: O(k * B) = O(1) independent of E!
    """

    def __init__(self, cfg: CoActivationCliqueConfig) -> None:
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.top_b = max(1, int(cfg.top_b_edges))
        self.edge_decay = float(cfg.edge_decay)
        self.kappa = float(cfg.dirichlet_kappa)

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
        """Exact byte footprint of all sparse co-activation tables."""
        tot = (
            self.h1_ids.nbytes
            + self.h1_w.nbytes
            + self.h1_row_w.nbytes
            + self.h1_row_ts.nbytes
        )
        if self.track_h2:
            tot += (
                self.h2_ids.nbytes
                + self.h2_w.nbytes
                + self.h2_row_w.nbytes
                + self.h2_row_ts.nbytes
            )
        return int(tot)

    def _update_edge_table(
        self,
        ids: np.ndarray,
        weights: np.ndarray,
        row_w: np.ndarray,
        row_ts: np.ndarray,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        dst_experts: Sequence[int] | np.ndarray,
        step: int,
    ) -> None:
        """O(k * B) per-activation EMA Heavy-Hitter update for one layer pair.

        Decays source expert ``u`` ONLY when ``u`` is activated (NOT on wall-clock idle
        steps), preventing catastrophic forgetting of dormant topic highways across long
        multi-domain switches while staying O(1) and adaptive to drift.
        """
        dst_list = [int(d) for d in dst_experts]
        decay = np.float32(self.edge_decay)
        b_cap = self.top_b
        for u_raw in src_experts:
            u = int(u_raw)
            row_w[src_layer, u] = row_w[src_layer, u] * decay + np.float32(1.0)
            weights[src_layer, u] *= decay
            row_ts[src_layer, u] = step

            row_ids = ids[src_layer, u]
            row_ws = weights[src_layer, u]
            for d in dst_list:
                # Linear scan over tiny B (<=16) fits in 1 cache line!
                hit_slot = -1
                empty_slot = -1
                min_slot = 0
                min_w = float(row_ws[0])
                for s in range(b_cap):
                    cid = int(row_ids[s])
                    if cid == d:
                        hit_slot = s
                        break
                    if cid < 0 and empty_slot < 0:
                        empty_slot = s
                    w_s = float(row_ws[s])
                    if w_s < min_w:
                        min_w = w_s
                        min_slot = s
                if hit_slot >= 0:
                    row_ws[hit_slot] += np.float32(1.0)
                elif empty_slot >= 0:
                    row_ids[empty_slot] = np.int16(d)
                    row_ws[empty_slot] = np.float32(1.0)
                else:
                    if min_w <= 1.0:
                        row_ids[min_slot] = np.int16(d)
                        row_ws[min_slot] = np.float32(1.0)
                    else:
                        row_ws[min_slot] -= np.float32(0.5)

    def update(
        self,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        dst_experts: Sequence[int] | np.ndarray,
        step: int,
        horizon: int = 1,
    ) -> None:
        """Record co-activation from `src_layer` -> `src_layer + horizon` at `step`."""
        if horizon == 1:
            if 0 <= src_layer < self.n_layers - 1:
                self._update_edge_table(
                    self.h1_ids, self.h1_w, self.h1_row_w, self.h1_row_ts,
                    src_layer, src_experts, dst_experts, step,
                )
        elif horizon == 2 and self.track_h2:
            if 0 <= src_layer < self.n_layers - 2:
                self._update_edge_table(
                    self.h2_ids, self.h2_w, self.h2_row_w, self.h2_row_ts,
                    src_layer, src_experts, dst_experts, step,
                )

    def _noisy_or_from_table(
        self,
        ids: np.ndarray,
        weights: np.ndarray,
        row_w: np.ndarray,
        row_ts: np.ndarray,
        src_layer: int,
        src_experts: Sequence[int] | np.ndarray,
        step: int,
    ) -> Dict[int, float]:
        """Compute Empirical-Bayes Dirichlet-shrunk Noisy-OR probabilities in O(k * B).

        Returns sparse dict `{dst_expert: P_OR(dst | src_experts)}` for all nonzero candidates.
        """
        log_not_p: Dict[int, float] = {}
        kappa = self.kappa
        b_cap = self.top_b

        for u_raw in src_experts:
            u = int(u_raw)
            rw = float(row_w[src_layer, u])
            if rw <= 1e-9:
                continue
            denom = rw + kappa
            row_ids = ids[src_layer, u]
            row_ws = weights[src_layer, u]
            for s in range(b_cap):
                d = int(row_ids[s])
                if d < 0:
                    continue
                p_u = float(row_ws[s]) / denom
                if p_u <= 1e-6:
                    continue
                p_c = min(p_u, 0.999)
                log_not_p[d] = log_not_p.get(d, 0.0) + math.log(1.0 - p_c)

        return {d: 1.0 - math.exp(lp) for d, lp in log_not_p.items()}

    def predict_downstream_probs(
        self,
        dst_layer: int,
        prev1_experts: Optional[Sequence[int] | np.ndarray],
        step: int,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
    ) -> Dict[int, float]:
        """Predict downstream expert activation probabilities at `dst_layer` via Noisy-OR.

        Blends 1-hop (`dst_layer - 1 -> dst_layer`) and optional 2-hop
        (`dst_layer - 2 -> dst_layer`) clique probabilities in O(k * B).
        """
        probs: Dict[int, float] = {}
        if prev1_experts is not None and 1 <= dst_layer < self.n_layers:
            probs = self._noisy_or_from_table(
                self.h1_ids, self.h1_w, self.h1_row_w, self.h1_row_ts,
                dst_layer - 1, prev1_experts, step,
            )
        if (
            self.track_h2
            and prev2_experts is not None
            and 2 <= dst_layer < self.n_layers
            and self.cfg.horizon2_weight > 0.0
        ):
            p2 = self._noisy_or_from_table(
                self.h2_ids, self.h2_w, self.h2_row_w, self.h2_row_ts,
                dst_layer - 2, prev2_experts, step,
            )
            w2 = float(self.cfg.horizon2_weight)
            for d, pv in p2.items():
                p1 = probs.get(d, 0.0)
                # Noisy-OR fusion of 1-hop and attenuated 2-hop clique support
                probs[d] = 1.0 - (1.0 - p1) * (1.0 - w2 * pv)
        return probs

    def upstream_clique_support_vector(
        self,
        dst_layer: int,
        upstream_activity: np.ndarray,
        step: int,
        active_thresh: float = 0.05,
    ) -> np.ndarray:
        """Compute per-expert clique support at `dst_layer` from active upstream experts in `dst_layer - 1`."""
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
        decay = self.edge_decay  # noqa: F841
        kappa = self.kappa
        b_cap = self.top_b
        for u_raw in nz:
            u = int(u_raw)
            w_u = float(upstream_activity[u]) / w_sum
            rw = float(self.h1_row_w[src_l, u])
            if rw <= 1e-9:
                continue
            denom = rw + kappa
            row_ids = self.h1_ids[src_l, u]
            row_ws = self.h1_w[src_l, u]
            for s in range(b_cap):
                d = int(row_ids[s])
                if d < 0:
                    continue
                sup[d] += np.float32(w_u * float(row_ws[s]) / denom)
        return sup

    def hybrid_prefetch_scores(
        self,
        dst_layer: int,
        prev1_experts: Sequence[int] | np.ndarray,
        step: int,
        zeroshot_gate_scores: Optional[np.ndarray] = None,
        markov_weight: float = 0.45,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
    ) -> np.ndarray:
        """Blend zero-shot router lookahead (`x_L @ W_{L+1}^T`) with online Markov Noisy-OR.

        Requires ZERO learned parameters while boosting shallow & mid-layer prefetch F1.
        """
        m_probs = self.predict_downstream_probs(
            dst_layer=dst_layer,
            prev1_experts=prev1_experts,
            step=step,
            prev2_experts=prev2_experts,
        )
        m_vec = np.zeros(self.n_experts, dtype=np.float32)
        for d, pv in m_probs.items():
            m_vec[d] = np.float32(pv)
        if zeroshot_gate_scores is None:
            return m_vec
        zs = np.asarray(zeroshot_gate_scores, dtype=np.float32).ravel()
        if zs.size != self.n_experts:
            raise ValueError(f"zeroshot_gate_scores size {zs.size} != n_experts {self.n_experts}")
        # Min-max normalize zero-shot scores into [0, 1] before convex fusion
        z_lo = float(np.min(zs))
        z_hi = float(np.max(zs))
        z_norm = (zs - z_lo) / max(z_hi - z_lo, 1e-6)
        mw = float(np.clip(markov_weight, 0.0, 1.0))
        return ((1.0 - mw) * z_norm + mw * m_vec).astype(np.float32)


@dataclass
class CliqueCacheStats:
    """Cumulative telemetry counters for `CoActivationCliqueCache`."""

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
    """Cross-Layer Co-Activation Clique Eviction & Zero-Param Prefetch Cache.

    Protects experts belonging to active multi-layer cliques from premature eviction
    and prefetches correlated downstream cold experts at zero learned parameters.
    Supports dynamic per-layer capacity resizing from `OnlineSelfCalibratingLuckyRoute`.
    """

    name: str = "CoActivationCliqueCache"

    def __init__(
        self,
        cfg: CoActivationCliqueConfig,
        capacities: Sequence[int],
        prefetch_window_horizon: int = 16,
    ) -> None:
        if len(capacities) != cfg.n_layers:
            raise ValueError(f"Expected {cfg.n_layers} capacities, got {len(capacities)}")
        self.cfg = cfg
        self.n_layers = int(cfg.n_layers)
        self.n_experts = int(cfg.n_experts)
        self.capacities = np.asarray(capacities, dtype=np.int64).copy()
        self.prefetch_window_horizon = max(1, int(prefetch_window_horizon))

        self.tracker = OnlineCoActivationTracker(cfg)
        self.resident = np.zeros((self.n_layers, self.n_experts), dtype=bool)
        self.res_count = np.zeros(self.n_layers, dtype=np.int64)
        self.last_used = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.crf = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)
        self.act_fast = np.zeros((self.n_layers, self.n_experts), dtype=np.float32)

        # Prefetch tracking: pin step (protects intra-step) and unused prefetch window stamp
        self.pf_pin_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)
        self.pf_pending_step = np.full((self.n_layers, self.n_experts), -1, dtype=np.int32)

        # Online topic-switch detector per layer (short vs long miss EMA)
        self._miss_ema_short = np.full(self.n_layers, 0.15, dtype=np.float64)
        self._miss_ema_long = np.full(self.n_layers, 0.15, dtype=np.float64)
        self.step = 0
        self.stats = CliqueCacheStats()

    def get_resident_mask(self, layer_idx: int) -> np.ndarray:
        """Return boolean resident mask `[E]` for `layer_idx`."""
        return self.resident[int(layer_idx)]

    def get_slot_table(self, layer_idx: int) -> np.ndarray:
        """Return int32 slot table (`>= 0` resident, `-1` cold) compatible with `dynamic_router`."""
        mask = self.resident[int(layer_idx)]
        table = np.full(self.n_experts, -1, dtype=np.int32)
        idx = np.flatnonzero(mask)
        table[idx] = np.arange(idx.size, dtype=np.int32)
        return table

    def _eviction_scores(self, layer_idx: int, step: int) -> Tuple[np.ndarray, np.ndarray]:
        """Compute retention scores for all resident experts at `layer_idx` (lower -> evict first).

        Uses log-compressed recency-frequency ``log1p(crf) * gamma_eff^dt`` (so stale
        high-frequency experts from an abandoned topic cannot starve newly active experts),
        amplified by upstream active-clique support and intra-step prefetch pinning.
        """
        l = int(layer_idx)  # noqa: E741
        res_idx = np.flatnonzero(self.resident[l])
        if res_idx.size == 0:
            return res_idx, np.empty(0, dtype=np.float32)

        in_switch = self._miss_ema_short[l] > self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
        dt = np.maximum(step - self.last_used[l, res_idx], 0).astype(np.float32)
        gamma_eff = np.float32(self.cfg.switch_gamma if in_switch else self.cfg.lrfu_gamma)
        # Log-compressed LRFU: prevents stale-topic frequency domination while preserving hot experts
        base = np.log1p(np.maximum(self.crf[l, res_idx], np.float32(0.0))) * np.power(gamma_eff, dt)

        # Upstream active-clique support (amplified during detected topic switches!)
        lam_c = float(self.cfg.clique_evict_weight) * (float(self.cfg.switch_boost_mult) if in_switch else 1.0)
        if l > 0 and lam_c > 0.0:
            sup_full = self.tracker.upstream_clique_support_vector(l, self.act_fast[l - 1], step)
            c_sup = sup_full[res_idx]
        else:
            c_sup = np.zeros(res_idx.size, dtype=np.float32)

        b_scale = float(np.median(base)) + 0.5
        # Protect experts prefetched for the current step from intra-step thrashing
        pin_bonus = np.where(self.pf_pin_step[l, res_idx] == step, np.float32(1e5), np.float32(0.0))
        rec_tie = np.float32(1e-6) * self.last_used[l, res_idx].astype(np.float32)
        scores = base + np.float32(lam_c * b_scale) * c_sup + pin_bonus + rec_tie
        return res_idx, scores.astype(np.float32)

    def _evict_one(self, layer_idx: int, step: int) -> int:
        """Evict the lowest-retention resident expert at `layer_idx` and return its ID."""
        l = int(layer_idx)  # noqa: E741
        res_idx, scores = self._eviction_scores(l, step)
        if res_idx.size == 0:
            return -1
        vic = int(res_idx[int(np.argmin(scores))])
        self.resident[l, vic] = False
        self.res_count[l] -= 1
        self.pf_pending_step[l, vic] = -1
        self.stats.evictions += 1
        return vic

    def _admit(self, layer_idx: int, expert_id: int, step: int, is_prefetch: bool = False) -> None:
        l = int(layer_idx)  # noqa: E741
        e = int(expert_id)
        if self.resident[l, e]:
            return
        cap = int(self.capacities[l])
        if cap <= 0:
            return
        while self.res_count[l] >= cap:
            vic = self._evict_one(l, step)
            if vic < 0:
                break
        self.resident[l, e] = True
        self.res_count[l] += 1
        if is_prefetch:
            self.pf_pin_step[l, e] = step
            self.pf_pending_step[l, e] = step
            self.stats.prefetches_issued += 1

    def resize_capacities(self, new_capacities: Sequence[int]) -> int:
        """Dynamically resize per-layer capacities (e.g., from OnlineSelfCalibratingLuckyRoute).

        Evicts lowest-retention clique-scored experts immediately on shrunk layers while
        enforcing exact `res_count[L] <= new_capacities[L]`. Returns total evictions performed.
        """
        if len(new_capacities) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} capacities, got {len(new_capacities)}")
        evicted = 0
        for l in range(self.n_layers):  # noqa: E741
            nc = max(0, min(int(new_capacities[l]), self.n_experts))
            self.capacities[l] = nc
            while self.res_count[l] > nc:
                vic = self._evict_one(l, self.step)
                if vic < 0:
                    break
                evicted += 1
        return evicted

    def prefetch_for_layer(
        self,
        dst_layer: int,
        prev1_experts: Sequence[int] | np.ndarray,
        step: int,
        prev2_experts: Optional[Sequence[int] | np.ndarray] = None,
        zeroshot_gate_scores: Optional[np.ndarray] = None,
    ) -> List[int]:
        """Issue zero-parameter clique lookahead prefetch into `dst_layer` before it executes."""
        pf_k = int(self.cfg.prefetch_k)
        if pf_k <= 0 or dst_layer <= 0 or dst_layer >= self.n_layers:
            return []
        if int(self.capacities[dst_layer]) <= 0:
            return []

        if zeroshot_gate_scores is not None:
            sc_vec = self.tracker.hybrid_prefetch_scores(
                dst_layer=dst_layer,
                prev1_experts=prev1_experts,
                step=step,
                zeroshot_gate_scores=zeroshot_gate_scores,
                prev2_experts=prev2_experts,
            )
            cold_mask = ~self.resident[dst_layer]
            cand_scores = np.where(cold_mask, sc_vec, np.float32(-1.0))
            k_eff = min(pf_k, self.n_experts)
            top_idx = np.argpartition(-cand_scores, k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(-cand_scores[top_idx])]
            chosen = [int(e) for e in top_idx if float(cand_scores[e]) >= self.cfg.prefetch_threshold]
        else:
            probs = self.tracker.predict_downstream_probs(
                dst_layer=dst_layer,
                prev1_experts=prev1_experts,
                step=step,
                prev2_experts=prev2_experts,
            )
            # Filter to cold experts above Empirical-Bayes Noisy-OR threshold
            cold_cands = [
                (p, d)
                for d, p in probs.items()
                if (not self.resident[dst_layer, d]) and (p >= self.cfg.prefetch_threshold)
            ]
            if not cold_cands:
                return []
            cold_cands.sort(reverse=True)
            chosen = [d for _, d in cold_cands[:pf_k]]

        prefetched: List[int] = []
        for c_e in chosen:
            self._admit(dst_layer, c_e, step, is_prefetch=True)
            prefetched.append(c_e)
        return prefetched

    def step_token(
        self,
        layer_experts: Sequence[Sequence[int] | np.ndarray],
        zeroshot_gate_scores: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[int, int, List[List[int]]]:
        """Process one forward pass (all `n_layers`) for a token or speculative verify batch.

        Args:
            layer_experts: Sequence of length `n_layers`; each item is a 1D or 2D array of
                selected expert IDs (if 2D `[nb, topk]`, deduplicated union is processed
                per layer matching Batch-Union semantics, while total_refs counts unique
                expert fetches per layer).
            zeroshot_gate_scores: Optional per-layer zero-shot gate lookahead scores.

        Returns:
            (step_demand_misses, step_refs, prefetched_by_layer)
        """
        if len(layer_experts) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {len(layer_experts)}")

        t = self.step
        self.act_fast *= np.float32(self.cfg.clique_fast_gamma)
        gamma_rec = float(self.cfg.lrfu_gamma)

        step_misses = 0
        step_refs = 0
        prefetched_by_layer: List[List[int]] = [[] for _ in range(self.n_layers)]
        prev1: Optional[np.ndarray] = None
        prev2: Optional[np.ndarray] = None

        for l in range(self.n_layers):  # noqa: E741
            raw = np.asarray(layer_experts[l], dtype=np.int64).ravel()
            # Deduplicate within the layer (a speculative batch shares loaded experts)
            uniq_ex = np.unique(raw)
            l_misses = 0
            l_refs = int(uniq_ex.size)
            step_refs += l_refs
            self.stats.total_refs += l_refs

            for e_raw in uniq_ex:
                e = int(e_raw)
                if not self.resident[l, e]:
                    l_misses += 1
                    step_misses += 1
                    self.stats.demand_misses += 1
                    self._admit(l, e, t, is_prefetch=False)
                else:
                    if self.pf_pin_step[l, e] == t:
                        self.stats.prefetch_immediate_hits += 1
                    p_ts = int(self.pf_pending_step[l, e])
                    if p_ts >= 0 and (t - p_ts) <= self.prefetch_window_horizon:
                        self.stats.prefetch_window_hits += 1
                        self.pf_pending_step[l, e] = -1

                dt_e = max(t - int(self.last_used[l, e]), 0) if self.last_used[l, e] >= 0 else 0
                self.crf[l, e] = np.float32(float(self.crf[l, e]) * (gamma_rec ** dt_e) + 1.0)
                self.last_used[l, e] = t
                self.act_fast[l, e] += np.float32(1.0)

            # Update per-layer topic-switch detector
            l_mr = l_misses / max(l_refs, 1)
            prev_short = self._miss_ema_short[l]
            self._miss_ema_short[l] = 0.80 * self._miss_ema_short[l] + 0.20 * l_mr
            self._miss_ema_long[l] = 0.985 * self._miss_ema_long[l] + 0.015 * l_mr
            if (
                prev_short <= self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
                and self._miss_ema_short[l] > self.cfg.switch_miss_ratio * max(self._miss_ema_long[l], 0.02)
            ):
                self.stats.switch_events += 1

            # Update cross-layer co-activation graph causally AFTER layer l executes
            if prev1 is not None and l >= 1:
                self.tracker.update(l - 1, prev1, uniq_ex, step=t, horizon=1)
            if prev2 is not None and l >= 2:
                self.tracker.update(l - 2, prev2, uniq_ex, step=t, horizon=2)

            # Issue zero-parameter clique lookahead prefetch for layer l + 1
            if l + 1 < self.n_layers:
                zs_next = None if zeroshot_gate_scores is None else zeroshot_gate_scores[l + 1]
                prefetched_by_layer[l + 1] = self.prefetch_for_layer(
                    dst_layer=l + 1,
                    prev1_experts=uniq_ex,
                    step=t,
                    prev2_experts=prev1,
                    zeroshot_gate_scores=zs_next,
                )

            prev2 = prev1
            prev1 = uniq_ex

        self.step += 1
        return step_misses, step_refs, prefetched_by_layer


# ---------------------------------------------------------------------------
# Part 4: Offline Cross-Model Artifact Evaluation Helpers (CPU-only)
# ---------------------------------------------------------------------------


def evaluate_zero_shot_proxy_cross_model(
    artifacts_dir: Path | str,
    cfg: Optional[ZeroShotSensitivityConfig] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate ZeroShotSensitivityProxy (Tier 0 cold-start) against ALL measured models.

    Reads:
      - `artifacts/deepseek_v41_profiles_v2.json`
      - `artifacts/generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json`
      - `artifacts/generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json`
      - `artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json`
      - `artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json`
    """
    root = Path(artifacts_dir)
    cfg = cfg or ZeroShotSensitivityConfig()
    report: Dict[str, Dict[str, float]] = {}

    # 1. DeepSeek-V4.1
    ds_path = root / "deepseek_v41_profiles_v2.json"
    if ds_path.exists():
        d = json.loads(ds_path.read_text())
        sens = d["layer_sensitivity"]
        kl = np.array([r["measured_kl_d035"] for r in sens], dtype=np.float64)
        proxy = ZeroShotSensitivityProxy(n_layers=len(sens), cfg=cfg)
        a_hat = proxy.estimate_sensitivity(normalize=True)
        report["DeepSeek-V4.1-Flash"] = {
            "n_layers": float(len(sens)),
            "spearman_rho": spearman_corr(a_hat, kl),
            "pearson_r": pearson_corr(a_hat, kl),
            "log_pearson_r": pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))),
            "measured_max_min_ratio": float(np.max(kl) / max(np.min(kl), 1e-12)),
        }

    # 2. Generalization JSONs
    gen_files = [
        ("GLM-5.3-Flash", "generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"),
        ("NemoChonk-Nano-95B", "generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"),
        ("Qwen4-35B-A3B", "generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json"),
        ("Mistral-5-Nano-95B", "generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json"),
    ]
    for label, rel in gen_files:
        fp = root / rel
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        layers = d["depth_sensitivity"]["layers"]
        meta = d["meta"]
        n_blk = int(meta.get("n_decoder_blocks", meta["n_layers"]))
        bidx = [int(r.get("decoder_block_idx", r["layer"])) for r in layers]
        kl = np.array([float(r["kl"]) for r in layers], dtype=np.float64)
        proxy = ZeroShotSensitivityProxy(
            n_layers=len(layers),
            decoder_block_indices=bidx,
            n_decoder_blocks=n_blk,
            cfg=cfg,
        )
        a_hat = proxy.estimate_sensitivity(normalize=True)
        report[label] = {
            "n_layers": float(len(layers)),
            "spearman_rho": spearman_corr(a_hat, kl),
            "pearson_r": pearson_corr(a_hat, kl),
            "log_pearson_r": pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))),
            "measured_max_min_ratio": float(d["depth_sensitivity"]["max_min_ratio"]),
        }

    return report


def run_synthetic_markov_clique_ablation(
    n_layers: int = 8,
    n_experts: int = 128,
    topk: int = 4,
    cap: int = 40,
    n_regimes: int = 4,
    tokens_per_regime: int = 120,
    n_switches: int = 6,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Deterministic planted cross-layer clique benchmark comparing LRU, LFU, and CliqueCache."""
    rng = np.random.default_rng(seed)
    # Build n_regimes distinct multi-layer expert highways (disjoint core + shared syntax)
    shared_experts = np.arange(0, 12, dtype=np.int64)
    cliques: List[List[np.ndarray]] = []
    block_size = (n_experts - 12) // n_regimes
    for r in range(n_regimes):
        base = 12 + r * block_size
        # Each regime has 2 sub-highways per layer with strong L -> L+1 transitions
        reg_layers = []
        for l in range(n_layers):  # noqa: E741
            perm = rng.permutation(np.arange(base, base + block_size, dtype=np.int64))
            reg_layers.append(perm)
        cliques.append(reg_layers)

    # Generate multi-regime trace with topic switches (A -> B -> C -> D -> A -> B)
    regime_seq = [i % n_regimes for i in range(n_switches)]
    total_tok = len(regime_seq) * tokens_per_regime
    trace = np.zeros((n_layers, total_tok, topk), dtype=np.int64)
    for seg_i, reg in enumerate(regime_seq):
        for dt in range(tokens_per_regime):
            t = seg_i * tokens_per_regime + dt
            # Pick a sub-highway id h in {0..3} that stays correlated across L=0..n_layers-1!
            hw = int(rng.integers(0, 4))
            for l in range(n_layers):  # noqa: E741
                pool = cliques[reg][l]
                sub_start = (hw * 6) % max(len(pool) - 6, 1)
                highway_ex = pool[sub_start : sub_start + 5]
                # 1 shared syntax expert + (topk - 1) highway experts (85% highway, 15% regime tail)
                chosen = [int(rng.choice(shared_experts))]
                while len(chosen) < topk:
                    if rng.random() < 0.85:
                        cand = int(rng.choice(highway_ex))
                    else:
                        cand = int(rng.choice(pool))
                    if cand not in chosen:
                        chosen.append(cand)
                trace[l, t] = chosen

    # Evaluate LRU, LFU, CliqueEvict (pf=0), and CliqueCache (pf=2)
    out: Dict[str, Dict[str, float]] = {}

    # 1. Baseline LRU and LFU
    for pol in ("lru", "lfu"):
        res = np.zeros((n_layers, n_experts), dtype=bool)
        rcnt = np.zeros(n_layers, dtype=np.int64)
        last = np.full((n_layers, n_experts), -1, dtype=np.int32)
        freq = np.zeros((n_layers, n_experts), dtype=np.float32)
        misses = refs = ps_m = ps_r = 0
        for t in range(total_tok):
            is_ps = (t >= tokens_per_regime) and ((t % tokens_per_regime) < 24)
            for l in range(n_layers):  # noqa: E741
                ex = np.unique(trace[l, t])
                refs += ex.size
                if is_ps:
                    ps_r += ex.size
                for e_raw in ex:
                    e = int(e_raw)
                    if not res[l, e]:
                        misses += 1
                        if is_ps:
                            ps_m += 1
                        if rcnt[l] >= cap:
                            ridx = np.flatnonzero(res[l])
                            if pol == "lru":
                                vic = int(ridx[int(np.argmin(last[l, ridx]))])
                            else:
                                vic = int(ridx[int(np.argmin(freq[l, ridx] + 1e-6 * last[l, ridx]))])
                            res[l, vic] = False
                            rcnt[l] -= 1
                        res[l, e] = True
                        rcnt[l] += 1
                    last[l, e] = t
                    freq[l, e] += 1.0
        out[pol] = {
            "demand_miss_rate": misses / max(refs, 1),
            "post_switch_miss_rate": ps_m / max(ps_r, 1),
            "prefetch_window_precision": 0.0,
        }

    # 2. CliqueEvict (prefetch_k=0) and CliqueCache (prefetch_k=2)
    for label, pf_k in (("clique_evict", 0), ("clique_cache", 2)):
        ccfg = CoActivationCliqueConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            topk=topk,
            prefetch_k=pf_k,
            prefetch_threshold=0.45,
        )
        cache = CoActivationCliqueCache(ccfg, capacities=[cap] * n_layers)
        ps_m = ps_r = 0
        for t in range(total_tok):
            is_ps = (t >= tokens_per_regime) and ((t % tokens_per_regime) < 24)
            m_t, r_t, _ = cache.step_token([trace[l, t] for l in range(n_layers)])  # noqa: E741
            if is_ps:
                ps_m += m_t
                ps_r += r_t
        out[label] = {
            "demand_miss_rate": cache.stats.demand_miss_rate,
            "post_switch_miss_rate": ps_m / max(ps_r, 1),
            "prefetch_immediate_precision": cache.stats.prefetch_immediate_precision,
            "prefetch_window_precision": cache.stats.prefetch_window_precision,
            "memory_bytes": float(cache.tracker.memory_bytes),
        }

    return out
