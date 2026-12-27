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

def _avg_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) for tied values in a 1D array."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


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
