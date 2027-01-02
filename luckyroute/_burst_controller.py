from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np
from ._burst_sam import fuse_sam_and_mtp_alphas
@dataclass(frozen=True)
class MoEHardwareProfile:
    name: str; family: str; n_layers: int; n_experts: int; topk: int; resident_fraction: float
    mb_per_expert: float; ssd_bandwidth_gb_s: float; gpu_base_ms: float; gpu_slope_ms_per_tok: float; draft_ms_per_tok: float
    prefetch_overlap_frac: float = 0.72; batch_correlation: float = 0.38; cold_zipf_pool_frac: float = 0.28
    penalty_space: str = "score"; native_mtp_depth: int = 4
@dataclass(frozen=True)
class BurstControllerConfig:
    d_min: int = 1; d_max: int = 15; ema_beta: float = 0.25; burst_hit_threshold: float = 0.985
    cold_hit_threshold: float = 0.955; cold_max_d: int = 4; hysteresis_margin: float = 0.015
    max_step_up: int = 4; max_step_down: int = 8
@dataclass(frozen=True)
class BurstDecision:
    draft_len: int; verify_nodes: int; expected_accepted: float; expected_cold_union: float
    expected_gpu_ms: float; expected_ssd_ms: float; expected_cycle_ms: float; expected_tps: float
    mode: str; curve_tps: Tuple[float, ...]
def expected_tokens_accepted(alphas: Sequence[float]) -> float:
    total = prod = 1.0
    for a in alphas: prod *= float(np.clip(a, 0.0, 1.0)); total += prod
    return total
def expected_cold_union_per_layer(n_nodes: int, miss_rate: float, n_experts: int, topk: int, resident_fraction: float,
                                   batch_correlation: float = 0.38, cold_zipf_pool_frac: float = 0.28) -> float:
    if n_nodes <= 0 or miss_rate <= 0.0: return 0.0
    m1 = float(topk) * float(np.clip(miss_rate, 0.0, 1.0))
    n_cold = max(float(topk), float(n_experts) * max(1.0 - float(resident_fraction), 0.02))
    m_cold = max(float(topk), n_cold * float(np.clip(cold_zipf_pool_frac, 0.05, 1.0)), m1 + 1e-6)
    n_eff = 1.0 + max(0, int(n_nodes) - 1) * (1.0 - float(np.clip(batch_correlation, 0.0, 0.99)))
    return float(m_cold * (1.0 - math.pow(1.0 - min(m1 / m_cold, 0.999999), n_eff)))
def expected_total_cold_union(n_nodes: int, miss_rate: float, hw: MoEHardwareProfile,
                              batch_correlation_override: Optional[float] = None) -> float:
    rho = hw.batch_correlation if batch_correlation_override is None else float(batch_correlation_override)
    return float(hw.n_layers) * expected_cold_union_per_layer(n_nodes, miss_rate, hw.n_experts, hw.topk,
                                                              hw.resident_fraction, rho, hw.cold_zipf_pool_frac)
def predict_cycle_metrics(draft_len: int, alphas: Sequence[float], hit_rate: float, hw: MoEHardwareProfile,
                          sam_prefix_len: int = 0, prefetch_hide_frac: Optional[float] = None,
                          tree_expected_accepted: Optional[float] = None, tree_extra_nodes: int = 0,
                          cold_union_override: Optional[float] = None) -> Tuple[float, float, float, float, float]:
    d = max(0, int(draft_len)); n_nodes = 1 + d + max(0, int(tree_extra_nodes))
    exp_acc = float(tree_expected_accepted) if tree_expected_accepted is not None else expected_tokens_accepted(alphas[:d])
    gpu_v = hw.gpu_base_ms + hw.gpu_slope_ms_per_tok * float(n_nodes - 1)
    gpu_t = gpu_v + hw.draft_ms_per_tok * float(max(0, d - max(0, int(sam_prefix_len))))
    miss = float(np.clip(1.0 - float(hit_rate), 0.0, 1.0))
    cold_u = float(max(0.0, cold_union_override)) if cold_union_override is not None else expected_total_cold_union(n_nodes, miss, hw)
    raw_ssd = (cold_u * hw.mb_per_expert / max(hw.ssd_bandwidth_gb_s * 1024.0, 1e-6)) * 1000.0
    overlap = hw.prefetch_overlap_frac if prefetch_hide_frac is None else float(np.clip(prefetch_hide_frac, 0.0, 1.0))
    ssd_ms = max(0.0, raw_ssd - overlap * gpu_v)
    cycle_ms = max(gpu_t + ssd_ms, 1e-3)
    return float(exp_acc / (cycle_ms / 1000.0)), float(exp_acc), float(cold_u), float(gpu_t), float(ssd_ms)
class AdaptiveBurstController:
    def __init__(self, hw: MoEHardwareProfile, cfg: Optional[BurstControllerConfig] = None,
                 initial_hit_rate: float = 0.98, initial_alpha: float = 0.78) -> None:
        self.hw, self.cfg = hw, cfg or BurstControllerConfig()
        self.ema_hit_rate = float(np.clip(initial_hit_rate, 0.0, 1.0))
        self.ema_alpha = float(np.clip(initial_alpha, 0.05, 0.99))
        self.current_d = int(np.clip(hw.native_mtp_depth, self.cfg.d_min, self.cfg.d_max))
        self.step_count = 0
    def observe(self, observed_hit_rate: float, observed_accept_rate: Optional[float] = None) -> None:
        b = self.cfg.ema_beta
        self.ema_hit_rate = (1.0 - b) * self.ema_hit_rate + b * float(np.clip(observed_hit_rate, 0.0, 1.0))
        if observed_accept_rate is not None:
            self.ema_alpha = (1.0 - b) * self.ema_alpha + b * float(np.clip(observed_accept_rate, 0.05, 0.995))
        self.step_count += 1
    def _default_alpha_curve(self, d_max: int) -> np.ndarray:
        return np.array([float(np.clip(self.ema_alpha * (0.985 ** i), 0.05, 0.99)) for i in range(d_max)], dtype=np.float64)
    def select_draft_length(self, step_alphas=None, hit_rate=None, sam_match=None,
                            prefetch_hide_frac=None, apply_hysteresis: bool = True) -> BurstDecision:
        cfg = self.cfg
        hr = self.ema_hit_rate if hit_rate is None else float(np.clip(hit_rate, 0.0, 1.0))
        base = list(step_alphas) if step_alphas is not None and len(step_alphas) > 0 else self._default_alpha_curve(cfg.d_max).tolist()
        sam_len = len(sam_match.tokens) if (sam_match is not None and sam_match.match_len > 0 and len(sam_match.tokens) > 0) else 0
        if sam_len > 0:
            alphas_arr = fuse_sam_and_mtp_alphas(sam_match, base, cfg.d_max)
        else:
            arr = [float(base[i]) if i < len(base) else float(base[-1]) * (0.92 ** (i - len(base) + 1)) for i in range(cfg.d_max)]
            alphas_arr = np.clip(np.array(arr, dtype=np.float64), 0.0, 0.995)
        eff_max = min(cfg.d_max, cfg.cold_max_d) if (hr < cfg.cold_hit_threshold and sam_len == 0) else cfg.d_max
        curve_tps: List[float] = []; best_d = cfg.d_min; best_m = (-1.0,); cur_m = None
        for d in range(cfg.d_min, eff_max + 1):
            m = predict_cycle_metrics(d, alphas_arr, hr, self.hw, min(sam_len, d), prefetch_hide_frac)
            curve_tps.append(m[0])
            if d == self.current_d: cur_m = m
            if m[0] > best_m[0]: best_m, best_d = m, d
        chosen = best_d
        if apply_hysteresis and cur_m is not None and cfg.d_min <= self.current_d <= eff_max:
            if best_m[0] < cur_m[0] * (1.0 + cfg.hysteresis_margin): chosen = self.current_d
            elif chosen > self.current_d + cfg.max_step_up and sam_len < chosen: chosen = self.current_d + cfg.max_step_up
            elif chosen < self.current_d - cfg.max_step_down: chosen = self.current_d - cfg.max_step_down
        chosen = int(np.clip(chosen, cfg.d_min, eff_max))
        tps, exp_acc, cold_u, gpu_ms, ssd_ms = predict_cycle_metrics(chosen, alphas_arr, hr, self.hw, min(sam_len, chosen), prefetch_hide_frac)
        self.current_d = chosen
        mode = "sam_burst" if (sam_len >= 4 and chosen >= 8) else "burst" if (hr >= cfg.burst_hit_threshold and chosen >= 8) else "contracted" if (chosen <= cfg.cold_max_d and hr < cfg.burst_hit_threshold) else "balanced"
        return BurstDecision(chosen, 1 + chosen, exp_acc, cold_u, gpu_ms, ssd_ms, gpu_ms + ssd_ms, tps, mode, tuple(curve_tps))
