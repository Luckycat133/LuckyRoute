from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from luckyroute.dynamic_router import EntropyGateConfig


def _ranks(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    sv, n = v[order], v.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return ranks


def _corr(x, y, ranked: bool = False) -> float:
    ax, ay = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if ax.size != ay.size or ax.size < 2:
        return 0.0
    dx = (_ranks(ax) if ranked else ax) - (_ranks(ax) if ranked else ax).mean()
    dy = (_ranks(ay) if ranked else ay) - (_ranks(ay) if ranked else ay).mean()
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    return 0.0 if denom <= 1e-15 else float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def spearman_corr(x, y) -> float: return _corr(x, y, ranked=True)
def pearson_corr(x, y) -> float: return _corr(x, y, ranked=False)


def paired_bootstrap_ci(a, b=None, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    va = np.asarray(a, dtype=np.float64).ravel()
    diff = va if b is None else (va - np.asarray(b, dtype=np.float64).ravel())
    if diff.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(diff))
    if diff.size == 1 or n_boot <= 0:
        return mean_v, mean_v, mean_v
    means = np.mean(diff[np.random.default_rng(seed).integers(0, diff.size, size=(n_boot, diff.size))], axis=1)
    return mean_v, float(np.quantile(means, 0.5 * alpha)), float(np.quantile(means, 1.0 - 0.5 * alpha))


def project_box_simplex_kl(c_raw: np.ndarray, total_slots: float, cap_lo: float, cap_hi: float, max_iter: int = 64, tol: float = 1e-10) -> np.ndarray:
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) <= 0:
        raise ValueError(f"max_iter must be positive int, got {max_iter!r}")
    lo, hi, tot = float(cap_lo), float(cap_hi), float(total_slots)
    if not (math.isfinite(float(tol)) and float(tol) > 0.0 and math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi and math.isfinite(tot) and tot >= 0.0):
        raise ValueError("Invalid projection bounds/tol")
    arr = np.asarray(c_raw, dtype=np.float64)
    if arr.ndim != 1 or (arr.size > 0 and (not np.all(np.isfinite(arr)) or np.any(arr < 0.0))):
        raise ValueError("Invalid c_raw")
    n = arr.size
    if n == 0:
        if tot != 0.0: raise ValueError("Infeasible empty total_slots")
        return np.empty(0, dtype=np.float64)
    if not (n * lo <= tot <= n * hi):
        raise ValueError(f"Infeasible total_slots={tot}")
    if tot == n * lo: return np.full(n, lo, dtype=np.float64)
    if tot == n * hi: return np.full(n, hi, dtype=np.float64)
    log_w = np.log(np.where(arr > 0.0, arr, 1e-15))
    lb, ub = math.log(tot) - math.log(n) - float(np.max(log_w)), math.log(tot) - math.log(n) - float(np.min(log_w))
    log_hi = math.log(hi) if hi > 0.0 else float("-inf")
    tol_eff = max(float(tol), 2e-13 * tot)
    def _eval(nu):
        with np.errstate(under="ignore", over="ignore"):
            out = np.clip(np.exp(np.minimum(log_w + nu, log_hi)), lo, hi)
        return out, float(np.sum(out)) - tot
    for bound_v in (lb, ub):
        out_b, res_b = _eval(bound_v)
        if abs(res_b) <= tol_eff: return out_b
    for _ in range(int(max_iter)):
        mid = 0.5 * (lb + ub)
        out, res = _eval(mid)
        if abs(res) <= tol_eff: return out
        if res > 0.0: ub = mid
        else: lb = mid
    raise RuntimeError(f"project_box_simplex_kl did not converge (last_residual={res})")


def _mirror_capacity(current: np.ndarray, gradient: np.ndarray, eta: float, total: int, lo: int, hi: int) -> np.ndarray:
    c, g = np.asarray(current, dtype=np.float64), np.asarray(gradient, dtype=np.float64)
    n, lo_i, hi_i, tot_i = c.shape[0], int(lo), int(hi), int(total)
    if tot_i == n * lo_i: return np.full(n, float(lo_i), dtype=np.float64)
    if tot_i == n * hi_i: return np.full(n, float(hi_i), dtype=np.float64)
    pivot_idx = (tot_i - n * lo_i - 1) // (hi_i - lo_i)
    pivot = float(np.partition(g, pivot_idx)[pivot_idx])
    logprior = np.log(np.where(c > 0.0, c, 1e-15))
    lo_f, hi_f = float(lo_i), float(hi_i)
    L = math.log(lo_f) if lo_f > 0.0 else -746.0
    H = math.log(hi_f)
    with np.errstate(over="ignore", under="ignore"):
        z = np.clip(logprior - float(eta) * (g - pivot), L - H + float(logprior.min()), H - L + float(logprior.max()))
    active, remaining, final = np.arange(n, dtype=np.int64), float(tot_i), np.empty(n, dtype=np.float64)
    while active.size:
        with np.errstate(over="ignore", under="ignore"):
            w = np.exp(z[active] - np.max(z[active]))
            raw = w * (remaining / float(np.sum(w)))
        clipped = np.clip(raw, lo_f, hi_f)
        residual = float(clipped.sum()) - remaining
        if abs(residual) <= max(1e-12, 2e-14 * remaining):
            final[active] = clipped
            return final
        mask = (raw < lo_f) if residual > 0.0 else (raw > hi_f)
        if not np.any(mask): raise RuntimeError("_mirror_capacity active-set made no progress")
        bound = lo_f if residual > 0.0 else hi_f
        final[active[mask]] = bound
        remaining -= float(np.sum(mask)) * bound
        active = active[~mask]
    return final


def hamilton_round_capacities(c_cont: np.ndarray, total_slots: int, cap_lo: int, cap_hi: int) -> np.ndarray:
    n, tot, lo, hi = int(len(c_cont)), int(total_slots), int(cap_lo), int(cap_hi)
    if tot < n * lo or tot > n * hi:
        raise ValueError(f"Infeasible integer total_slots={tot}")
    clipped = np.clip(np.asarray(c_cont, dtype=np.float64), float(lo), float(hi))
    floors = np.clip(np.floor(clipped).astype(np.int64), lo, hi)
    rem = tot - int(np.sum(floors))
    frac = clipped - floors.astype(np.float64)
    while rem != 0:
        order = np.argsort(-frac if rem > 0 else frac, kind="mergesort")
        changed = False
        for idx in order:
            if rem == 0: break
            if rem > 0 and floors[idx] < hi: floors[idx] += 1; rem -= 1; changed = True
            elif rem < 0 and floors[idx] > lo: floors[idx] -= 1; rem += 1; changed = True
        if not changed: break
    return floors


@dataclass(frozen=True)
class ZeroShotSensitivityConfig:
    depth_decay: float = 3.5
    susceptibility_power: float = 0.25
    residual_norm_power: float = 0.25
    gate_nonredundancy_power: float = 0.0
    margin_eps: float = 0.03
    entropy_eps: float = 0.02
    norm_eps: float = 1e-3
    ema_alpha: float = 0.20


class ZeroShotSensitivityProxy:
    def __init__(self, n_layers: int, decoder_block_indices=None, n_decoder_blocks=None, gate_weights=None, cfg=None) -> None:
        if n_layers <= 0: raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.n_layers, self.cfg = int(n_layers), cfg or ZeroShotSensitivityConfig()
        if decoder_block_indices is not None:
            bidx = np.asarray(decoder_block_indices, dtype=np.float64)
            if bidx.shape != (self.n_layers,): raise ValueError("decoder_block_indices shape mismatch")
            denom = float(max((n_decoder_blocks - 1) if n_decoder_blocks is not None else int(np.max(bidx)), 1))
            self.depth_frac = np.clip(bidx / denom, 0.0, 1.0)
        else:
            self.depth_frac = np.linspace(0.0, 1.0, self.n_layers, dtype=np.float64)
        self.gate_nonredundancy = np.ones(self.n_layers, dtype=np.float64)
        self.gate_row_norm = np.ones(self.n_layers, dtype=np.float64)
        if gate_weights is not None:
            self._ingest_gate_weights(gate_weights)
        self.ema_entropy = np.full(self.n_layers, 0.5, dtype=np.float64)
        self.ema_margin = np.full(self.n_layers, 0.25, dtype=np.float64)
        self.ema_h_norm = np.ones(self.n_layers, dtype=np.float64)
        self.ema_dh_rel = np.ones(self.n_layers, dtype=np.float64)
        self._has_router_obs = np.zeros(self.n_layers, dtype=bool)
        self._has_norm_obs = np.zeros(self.n_layers, dtype=bool)

    def _ingest_gate_weights(self, gate_weights: np.ndarray) -> None:
        gw = np.asarray(gate_weights, dtype=np.float32)
        if gw.ndim != 3 or gw.shape[0] != self.n_layers: raise ValueError("Invalid gate_weights shape")
        for l in range(self.n_layers):  # noqa: E741
            w = gw[l]
            norms = np.linalg.norm(w, axis=-1)
            self.gate_row_norm[l] = float(np.mean(norms))
            wn = w / np.maximum(norms[:, None], 1e-8)
            sim = wn @ wn.T
            np.fill_diagonal(sim, -1.0)
            self.gate_nonredundancy[l] = float(np.clip(1.0 - float(np.mean(np.max(sim, axis=-1))), 0.05, 1.5))

    def observe_router(self, layer_idx: int, mean_entropy: float, mean_margin: float, mean_h_norm=None, mean_dh_rel=None) -> None:
        l = int(layer_idx)  # noqa: E741
        alpha = self.cfg.ema_alpha if self._has_router_obs[l] else 1.0
        self.ema_entropy[l] = (1.0 - alpha) * self.ema_entropy[l] + alpha * float(np.clip(mean_entropy, self.cfg.entropy_eps, 1.0))
        self.ema_margin[l] = (1.0 - alpha) * self.ema_margin[l] + alpha * float(max(mean_margin, 1e-6))
        self._has_router_obs[l] = True
        if mean_h_norm is not None and math.isfinite(mean_h_norm) and mean_h_norm > 0.0:
            a_n = self.cfg.ema_alpha if self._has_norm_obs[l] else 1.0
            self.ema_h_norm[l] = (1.0 - a_n) * self.ema_h_norm[l] + a_n * float(mean_h_norm)
            self._has_norm_obs[l] = True
        if mean_dh_rel is not None and math.isfinite(mean_dh_rel) and mean_dh_rel > 0.0:
            self.ema_dh_rel[l] = (1.0 - alpha) * self.ema_dh_rel[l] + alpha * float(mean_dh_rel)

    def estimate_sensitivity(self, normalize: bool = True) -> np.ndarray:
        a = np.exp(-self.cfg.depth_decay * self.depth_frac)
        if self.cfg.susceptibility_power != 0.0 and bool(np.all(self._has_router_obs)):
            med_m = max(float(np.median(self.ema_margin)), 1e-5)
            a = a * np.power(np.maximum(self.ema_entropy, self.cfg.entropy_eps) / np.maximum(self.ema_margin / med_m, self.cfg.margin_eps), self.cfg.susceptibility_power)
        if self.cfg.residual_norm_power != 0.0 and bool(np.all(self._has_norm_obs)):
            ref_norm = max(float(self.ema_h_norm[0]), self.cfg.norm_eps)
            a = a * np.power(ref_norm / np.maximum(self.ema_h_norm, self.cfg.norm_eps), self.cfg.residual_norm_power)
        if self.cfg.gate_nonredundancy_power != 0.0:
            a = a * np.power(self.gate_nonredundancy, self.cfg.gate_nonredundancy_power)
        a = np.maximum(a, 1e-12)
        return a / float(np.mean(a)) if normalize else a


@dataclass(frozen=True)
class OnlineLuckyRouteConfig:
    n_layers: int; n_experts: int; topk: int; total_slots: int; cap_lo: int; cap_hi: int
    router_space: str = "score"; kl_power: float = 1.65; sensitivity_scale: float = 0.015; sub_scale: float = 0.05
    lam_miss_init: float = 0.15; target_miss_rate: Optional[float] = None; lam_min: float = 0.01; lam_max: float = 5.0
    eta_cap: float = 0.14; eta_delta: float = 0.45; eta_dual: float = 0.25; max_delta_margin_mult: float = 2.5
    min_sub_target: float = 0.001; max_sub_target: float = 0.30; rebalance_interval: int = 1; min_slot_transfer: int = 1
    frontier_half_width: int = 8; count_decay: float = 0.985; batch_union: bool = True
    rank0_shallow_scale: float = 0.55; rank0_mid_scale: float = 0.75; rank0_deep_scale: float = 1.0
    gate_cfg: Optional[EntropyGateConfig] = None; sensitivity_cfg: Optional[ZeroShotSensitivityConfig] = None


@dataclass
class OnlineStepTelemetry:
    step: int; mean_miss_rate: float; mean_base_miss_rate: float; mean_sub_rate: float; lam_miss: float
    total_slots_allocated: int; slots_moved: int; shallow_mean_cap: float; deep_mean_cap: float
    shallow_mean_delta: float; deep_mean_delta: float
