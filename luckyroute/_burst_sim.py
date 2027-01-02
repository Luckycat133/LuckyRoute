from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from ._burst_controller import (
    AdaptiveBurstController, BurstControllerConfig, MoEHardwareProfile,
    expected_tokens_accepted, expected_total_cold_union, predict_cycle_metrics,
)
from ._burst_sam import SAMDraftMatch, fuse_sam_and_mtp_alphas

MODEL_PROFILES: Dict[str, MoEHardwareProfile] = {
    "DeepSeek-V4.1": MoEHardwareProfile("DeepSeek-V4.1-Flash-1214", "deepseek_v41", 40, 384, 6, 0.50, 18.80, 5.30, 59.0, 1.85, 0.55, 0.72, 0.38, 0.26, "score", 4),
    "GLM-5.3-Flash": MoEHardwareProfile("GLM-5.3-Flash-oQ4e-mtp", "glm5_next", 42, 288, 8, 0.48, 14.16, 5.30, 50.0, 1.70, 0.65, 0.68, 0.36, 0.30, "score", 3),
    "Mistral-5-Nano": MoEHardwareProfile("Mistral-5-Nano-95B-oQ4e-mtp", "mistral_large5", 28, 512, 10, 0.48, 3.34, 5.30, 34.0, 1.20, 0.50, 0.70, 0.34, 0.25, "score", 3),
    "Mistral-5-Flash": MoEHardwareProfile("Mistral-5-Flash-422B-oQ4e-mtp", "mistral_large5", 40, 512, 10, 0.50, 10.50, 5.30, 56.0, 1.95, 0.60, 0.70, 0.34, 0.25, "score", 3),
    "Qwen4-35B": MoEHardwareProfile("Qwen4-35B-A3B-oQ4e-mtp", "qwen4_moe", 40, 256, 8, 0.48, 1.77, 5.30, 29.0, 1.05, 0.45, 0.70, 0.36, 0.25, "logit", 3),
}

@dataclass(frozen=True)
class WorkloadRegime:
    name: str; stock_hit_rate: float; lucky_hit_rate: float; mtp_alpha: float
    sam_trigger_prob: float; sam_match_len: int; sam_alpha: float; tree_branch_gain: float

FAMILY_REGIMES: Dict[str, Tuple[WorkloadRegime, ...]] = {
    "DeepSeek-V4.1": (WorkloadRegime("coding_burst_sam", 0.9495, 0.9975, 0.85, 0.65, 11, 0.95, 1.18), WorkloadRegime("coding_warm", 0.9495, 0.9960, 0.84, 0.25, 8, 0.93, 1.20), WorkloadRegime("topic_switch", 0.9150, 0.9725, 0.60, 0.05, 5, 0.88, 1.24), WorkloadRegime("cold_start", 0.9070, 0.9600, 0.78, 0.00, 0, 0.00, 1.18)),
    "GLM-5.3-Flash": (WorkloadRegime("coding_burst_sam", 0.8285, 0.9650, 0.75, 0.65, 11, 0.94, 1.18), WorkloadRegime("coding_warm", 0.8285, 0.9568, 0.74, 0.25, 8, 0.92, 1.20), WorkloadRegime("topic_switch", 0.8400, 0.9490, 0.60, 0.05, 5, 0.87, 1.22), WorkloadRegime("cold_start", 0.8160, 0.9340, 0.65, 0.00, 0, 0.00, 1.16)),
    "Mistral-5-Nano": (WorkloadRegime("coding_burst_sam", 0.9240, 0.9870, 0.60, 0.65, 11, 0.94, 1.22), WorkloadRegime("coding_warm", 0.9240, 0.9865, 0.59, 0.25, 8, 0.92, 1.24), WorkloadRegime("topic_switch", 0.9070, 0.9710, 0.52, 0.05, 5, 0.87, 1.25), WorkloadRegime("cold_start", 0.8790, 0.9320, 0.64, 0.00, 0, 0.00, 1.18)),
    "Mistral-5-Flash": (WorkloadRegime("coding_burst_sam", 0.9200, 0.9880, 0.76, 0.65, 11, 0.94, 1.20), WorkloadRegime("coding_warm", 0.9200, 0.9860, 0.74, 0.25, 8, 0.92, 1.22), WorkloadRegime("topic_switch", 0.8950, 0.9680, 0.56, 0.05, 5, 0.87, 1.24), WorkloadRegime("cold_start", 0.8750, 0.9450, 0.68, 0.00, 0, 0.00, 1.18)),
    "Qwen4-35B": (WorkloadRegime("coding_burst_sam", 0.9455, 0.9880, 0.74, 0.65, 11, 0.94, 1.20), WorkloadRegime("coding_warm", 0.9455, 0.9875, 0.73, 0.25, 8, 0.92, 1.22), WorkloadRegime("topic_switch", 0.9350, 0.9740, 0.66, 0.05, 5, 0.87, 1.24), WorkloadRegime("cold_start", 0.9140, 0.9540, 0.69, 0.00, 0, 0.00, 1.18)),
}

@dataclass(frozen=True)
class StrategySimResult:
    strategy: str; mean_d: float; mean_accepted: float; mean_cold_union: float; mean_ssd_mb_per_tok: float
    mean_gpu_ms: float; mean_ssd_ms: float; throughput_tps: float; speedup_vs_stock: float

def _mk_res(name, n, d, tok, cold, gpu, ssd, mb, base_tps=None):
    tps = tok / (max(gpu + ssd, 1e-9) / 1000.0)
    return StrategySimResult(name, d / n, tok / n, cold / n, (cold * mb) / max(tok, 1e-6), gpu / n, ssd / n, tps, tps / max(base_tps or tps, 1e-6))

def simulate_family_regime(family_key: str, regime: WorkloadRegime, n_steps: int = 80, seed: int = 42) -> Dict[str, StrategySimResult]:
    hw = MODEL_PROFILES[family_key]; rng = np.random.default_rng(seed)
    sam_fires = rng.random(n_steps) < regime.sam_trigger_prob
    hit_jitter = rng.normal(0.0, 0.003, size=n_steps); alpha_jitter = rng.normal(0.0, 0.025, size=n_steps)
    def step_alphas(t, use_sam, d_cap=15):
        a = float(np.clip(regime.mtp_alpha + alpha_jitter[t], 0.35, 0.95))
        mc = [float(np.clip(a * (0.985 ** i), 0.20, 0.96)) for i in range(d_cap)]
        if use_sam and sam_fires[t] and regime.sam_match_len > 0:
            ml = min(regime.sam_match_len, d_cap)
            sc = tuple(float(np.clip(regime.sam_alpha * (0.988 ** i), 0.40, 0.98)) for i in range(ml))
            return fuse_sam_and_mtp_alphas(SAMDraftMatch(ml, tuple(range(ml)), sc, 0), mc, d_cap), ml
        return np.array(mc, dtype=np.float64), 0
    def run_fixed(name, hb, fd, use_sam, hide):
        s = [0.0] * 5
        for t in range(n_steps):
            hr = float(np.clip(hb + hit_jitter[t], 0.50, 0.9995)); al, sl = step_alphas(t, use_sam, max(fd, 15))
            _, acc, cu, g, sd = predict_cycle_metrics(fd, al, hr, hw, min(sl, fd), hide)
            for i, v in enumerate((acc, g + sd, g, sd, cu)): s[i] += v
        return name, float(fd) * n_steps, s
    fixed = [
        run_fixed("stock_fixed_mtp", regime.stock_hit_rate, hw.native_mtp_depth, False, 0.25),
        run_fixed("stock_naive_burst", regime.stock_hit_rate, 12, True, 0.25),
        run_fixed("lucky_fixed_mtp", regime.lucky_hit_rate, hw.native_mtp_depth, False, hw.prefetch_overlap_frac),
    ]
    raw = []
    for name, td, s in fixed: raw.append((name, td, s))
    for strat, use_tree in (("lucky_adaptive_burst", False), ("lucky_tree_burst", True)):
        ctrl = AdaptiveBurstController(hw, BurstControllerConfig(1, 15), regime.lucky_hit_rate, regime.mtp_alpha)
        td = 0.0; s = [0.0] * 5
        for t in range(n_steps):
            hr = float(np.clip(regime.lucky_hit_rate + hit_jitter[t], 0.50, 0.9995)); al, sl = step_alphas(t, True, 15)
            sm = SAMDraftMatch(sl, tuple(range(sl)), tuple(float(x) for x in al[:sl]), 0) if sl > 0 else None
            dec = ctrl.select_draft_length(al, hr, sm, apply_hysteresis=(t > 0))
            tup = (dec.draft_len, dec.expected_accepted, dec.expected_cold_union, dec.expected_gpu_ms, dec.expected_ssd_ms)
            if use_tree:
                lam = (s[0] / (s[1] / 1000.0)) if s[1] > 0.0 else dec.expected_tps
                best_surp = dec.expected_accepted - lam * (dec.expected_cycle_ms / 1000.0)
                for ks in (2, 4):
                    dp = min(dec.draft_len, 15 - ks)
                    if dp < 1: continue
                    unc = float(np.clip(1.0 - float(al[0]), 0.04, 0.55))
                    bl = 1.0 + (regime.tree_branch_gain - 1.0) * (0.55 if ks == 2 else 0.95) * min(1.0, unc / 0.25)
                    t_acc = min(1.0 + float(dp), expected_tokens_accepted(al[:dp]) * bl)
                    cp0 = expected_total_cold_union(1 + dp, 1.0 - hr, hw)
                    cp1 = expected_total_cold_union(1 + dp + ks, 1.0 - hr, hw)
                    _, at, ct, gt, sdt = predict_cycle_metrics(dp, al, hr, hw, min(sl, dp), None, t_acc, ks, cp0 + 0.35 * max(0.0, cp1 - cp0))
                    surp = at - lam * ((gt + sdt) / 1000.0)
                    if surp > best_surp: best_surp, tup = surp, (dp + ks, at, ct, gt, sdt)
            ctrl.observe(hr, float(al[0])); td += tup[0]
            for i, v in enumerate((tup[1], tup[3] + tup[4], tup[3], tup[4], tup[2])): s[i] += v
        raw.append((strat, td, s))
    base_tps = raw[0][2][0] / (max(raw[0][2][1], 1e-9) / 1000.0)
    return {n: _mk_res(n, n_steps, td, s[0], s[4], s[2], s[3], hw.mb_per_expert, base_tps) for n, td, s in raw}

def simulate_all_families(n_steps: int = 80, seed: int = 42):
    return {k: {r.name: simulate_family_regime(k, r, n_steps, seed + 31 * i) for i, r in enumerate(rs)} for k, rs in FAMILY_REGIMES.items()}
