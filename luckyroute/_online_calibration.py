"""Online calibration and heuristic sensitivity proxy utilities.

Provides running proxy estimators and projection helpers for routing KL
calibration. The proxies reflect assumed relationships. We do not infer
measured Jacobians or calibrated KL estimates.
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
    """KL-Bregman projection onto the box-constrained simplex.

    Solves:
        argmin_{c}  sum_L c_L * log(c_L / c_raw_L)
        subject to  sum_L c_L == total_slots,   cap_lo <= c_L <= cap_hi.

    By KKT conditions, the solution has the multiplicative water-filling form
        c_L(nu) = clip(exp(log_nu + log_w_L), cap_lo, cap_hi)
    where sum_L c_L(nu) is monotone (possibly flat on saturated segments) in
    log_nu. Exact zero weights in c_raw are regularized to 1e-15 for zero-weight
    regularization / backward compatibility, while strictly positive weights
    (including very small values such as 1e-290) retain their positive magnitudes
    in the log domain within floating-point precision.
    """
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) <= 0:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}")
    max_iter_int = int(max_iter)

    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be a finite positive number, got {tol!r}")

    lo = float(cap_lo)
    hi = float(cap_hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < 0.0 or lo > hi:
        raise ValueError(f"Invalid bounds: cap_lo={cap_lo}, cap_hi={cap_hi}")

    tot = float(total_slots)
    if not math.isfinite(tot) or tot < 0.0:
        raise ValueError(f"total_slots must be a finite nonnegative number, got {total_slots!r}")

    arr = np.asarray(c_raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"c_raw must be 1D, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("c_raw must contain only finite values")
    if arr.size > 0 and np.any(arr < 0.0):
        raise ValueError("c_raw must be nonnegative")

    n = arr.size
    if n == 0:
        if tot != 0.0:
            raise ValueError(f"Infeasible total_slots={tot} for empty input")
        return np.empty(0, dtype=np.float64)

    min_sum = n * lo
    max_sum = n * hi
    if not (min_sum <= tot <= max_sum):
        raise ValueError(f"Infeasible total_slots={tot} for n={n} in [{min_sum}, {max_sum}]")

    if tot == min_sum:
        return np.full(n, lo, dtype=np.float64)
    if tot == max_sum:
        return np.full(n, hi, dtype=np.float64)

    log_w = np.log(np.where(arr > 0.0, arr, 1e-15))
    log_n = math.log(n)
    log_tot = math.log(tot)
    max_log_w = float(np.max(log_w))
    min_log_w = float(np.min(log_w))

    lb = log_tot - log_n - max_log_w
    ub = log_tot - log_n - min_log_w

    log_hi = math.log(hi) if hi > 0.0 else float("-inf")
    tol_eff = max(tol_f, 2e-13 * tot)

    def _eval(nu: float) -> tuple[np.ndarray, float]:
        with np.errstate(under="ignore", over="ignore"):
            scaled = np.minimum(log_w + nu, log_hi)
            out = np.clip(np.exp(scaled), lo, hi)
        return out, float(np.sum(out)) - tot

    out_lb, res_lb = _eval(lb)
    if abs(res_lb) <= tol_eff:
        return out_lb

    out_ub, res_ub = _eval(ub)
    if abs(res_ub) <= tol_eff:
        return out_ub

    for _ in range(max_iter_int):
        mid = 0.5 * (lb + ub)
        out, residual = _eval(mid)
        if abs(residual) <= tol_eff:
            return out
        if residual > 0.0:
            ub = mid
        else:
            lb = mid

    raise RuntimeError(
        f"project_box_simplex_kl did not converge within max_iter={max_iter_int} "
        f"(tol={tol_f}, last_residual={residual})"
    )


def _mirror_capacity(
    current: np.ndarray,
    gradient: np.ndarray,
    eta: float,
    total: int,
    lo: int,
    hi: int,
) -> np.ndarray:
    """Box KL projection of current * exp(-eta * gradient) via active-set pruning.

    The pivot leaves at least k+1 gradients at or below it and at most k strictly below. A feasible
    log-multiplier exists in [L - max(logprior), H - min(logprior)]. Clamping z
    avoids exp overflow even at eta=1e308, and active-set locking eliminates
    bisection by pruning only entries that must saturate on one side at a time.
    Zero prior weights receive a small positive floor before the mirror step.
    """
    c = np.asarray(current, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64)
    n = c.shape[0]
    lo_i, hi_i, tot_i = int(lo), int(hi), int(total)
    if tot_i == n * lo_i:
        return np.full(n, float(lo_i), dtype=np.float64)
    if tot_i == n * hi_i:
        return np.full(n, float(hi_i), dtype=np.float64)
    # k is the marginal seat index after allocating the lower bounds.
    pivot_idx = (tot_i - n * lo_i - 1) // (hi_i - lo_i)
    pivot = float(np.partition(g, pivot_idx)[pivot_idx])
    logprior = np.log(np.where(c > 0.0, c, 1e-15))
    lp_min, lp_max = float(logprior.min()), float(logprior.max())
    lo_f, hi_f = float(lo_i), float(hi_i)
    L = math.log(lo_f) if lo_f > 0.0 else -746.0
    H = math.log(hi_f)
    with np.errstate(over="ignore", under="ignore"):
        z = np.clip(logprior - float(eta) * (g - pivot), L - H + lp_min, H - L + lp_max)
    active = np.arange(n, dtype=np.int64)
    remaining, final = float(tot_i), np.empty(n, dtype=np.float64)
    while active.size:
        with np.errstate(over="ignore", under="ignore"):
            w = np.exp(z[active] - np.max(z[active]))
            raw = w * (remaining / float(np.sum(w)))
        clipped = np.clip(raw, lo_f, hi_f)
        residual = float(clipped.sum()) - remaining
        if abs(residual) <= max(1e-12, 2e-14 * remaining):
            final[active] = clipped
            return final
        # Excess after clipping requires a smaller multiplier, so lows stay
        # fixed. A deficit fixes highs instead. Never lock both sides at once.
        mask = (raw < lo_f) if residual > 0.0 else (raw > hi_f)
        if not np.any(mask):
            raise RuntimeError("_mirror_capacity active-set made no progress")
        bound = lo_f if residual > 0.0 else hi_f
        final[active[mask]] = bound
        remaining -= float(np.sum(mask)) * bound
        active = active[~mask]
    return final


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
    """Configuration hyperparameters for the heuristic sensitivity proxy.

    Values act as heuristic priors and running-proxy weights rather than
    verified cross-family fits or measured Jacobian bounds.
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
    """Heuristic running proxy for per-layer routing sensitivity weights.

    Combines depth decay with optional running router and residual statistics
    as a heuristic prior, not a proof or measured KL/Jacobian estimate.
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
        # 1. Heuristic depth-decay factor on residual-stream weights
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
