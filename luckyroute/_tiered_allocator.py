from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np
from luckyroute.online_luckyroute import ZeroShotSensitivityConfig, ZeroShotSensitivityProxy


@dataclass(frozen=True)
class TieredAllocatorConfig:
    n_layers: int; n_experts: int; bytes_per_expert_4bit: int; bytes_per_expert_2bit: int; ram_budget_bytes: int
    tau_ssd_ms: float; tau_deq_ms: float; lam_latency: float = 0.0022; quant_nll_total: float = 0.052827
    min_4bit_per_layer: int = 8; max_total_per_layer: Optional[int] = None; allow_2bit: bool = True; kl_power: float = 1.65

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0 or self.bytes_per_expert_4bit <= 0 or self.bytes_per_expert_2bit <= 0: raise ValueError("Invalid allocator sizes")
        if self.bytes_per_expert_2bit >= self.bytes_per_expert_4bit: raise ValueError("2-bit bytes must be < 4-bit bytes")
        if not (0 <= self.min_4bit_per_layer <= self.n_experts): raise ValueError("Invalid min_4bit_per_layer")
        min_req = self.n_layers * self.min_4bit_per_layer * self.bytes_per_expert_4bit
        if self.ram_budget_bytes < min_req: raise ValueError("Insufficient ram_budget_bytes")

    @property
    def byte_ratio(self) -> float: return float(self.bytes_per_expert_2bit) / float(self.bytes_per_expert_4bit)
    @property
    def max_per_layer(self) -> int: return self.n_experts if self.max_total_per_layer is None else min(self.n_experts, self.max_total_per_layer)


@dataclass(frozen=True)
class TierAllocationPlan:
    cap_4bit: Tuple[int, ...]; cap_2bit: Tuple[int, ...]; cap_ssd: Tuple[int, ...]
    delta_2bit: Tuple[float, ...]; delta_ssd: Tuple[float, ...]; layer_quant_nll_coeff: Tuple[float, ...]
    breakeven_active: Tuple[bool, ...]; ram_used_bytes: int; ram_budget_bytes: int; dual_byte_price_mu: float
    expected_tier0_mass: float; expected_tier1_mass: float; expected_tier2_mass: float
    expected_quant_nll: float; expected_latency_ms: float; objective_value: float

    @property
    def total_ram_experts(self) -> int: return int(sum(self.cap_4bit) + sum(self.cap_2bit))
    @property
    def ram_utilization(self) -> float: return float(self.ram_used_bytes) / max(float(self.ram_budget_bytes), 1.0)
    def shallow_4bit_share(self, n_shallow: int = 6) -> float:
        k = min(n_shallow, len(self.cap_4bit)); tot = sum(self.cap_4bit[:k]) + sum(self.cap_2bit[:k])
        return float(sum(self.cap_4bit[:k])) / max(float(tot), 1.0)
    def deep_2bit_share(self, n_deep: int = 12) -> float:
        k = min(n_deep, len(self.cap_4bit)); tot = sum(self.cap_4bit[-k:]) + sum(self.cap_2bit[-k:])
        return float(sum(self.cap_2bit[-k:])) / max(float(tot), 1.0)


def make_zipf_expert_mass(n_experts: int, zipf_alpha: float = 0.72) -> np.ndarray:
    w = np.power(np.arange(1, int(n_experts) + 1, dtype=np.float64), -float(zipf_alpha))
    return w / float(np.sum(w))


def breakeven_condition_holds(q_layer: float, tau_deq_ms: float, tau_ssd_ms: float, byte_ratio: float, lam_latency: float) -> bool:
    if lam_latency <= 0.0 or tau_ssd_ms <= 0.0 or byte_ratio >= 1.0: return False
    return (float(tau_deq_ms) + float(q_layer) / float(lam_latency)) < ((1.0 - float(byte_ratio)) * float(tau_ssd_ms))


class TieredPrecisionAllocator:
    def __init__(self, cfg: TieredAllocatorConfig) -> None: self.cfg = cfg
    @staticmethod
    def compute_layer_quant_coeffs(layer_sensitivity: np.ndarray, quant_nll_total: float) -> np.ndarray:
        sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
        return float(quant_nll_total) * (sens / float(np.sum(sens)))
    @staticmethod
    def _invert_decreasing_density(probs: np.ndarray, threshold: float, lo: int, hi: int) -> int:
        return hi if threshold <= 0.0 else int(min(max(int(np.sum(probs >= threshold)), lo), hi))
    def _layer_objective_from_uv(self, cdf: np.ndarray, q_layer: float, u: int, v: int) -> Tuple[float, float, float, float]:
        p0, p1 = float(cdf[u]), float(cdf[v] - cdf[u]); p2 = float(1.0 - cdf[v])
        return q_layer * p1 + self.cfg.lam_latency * (self.cfg.tau_deq_ms * p1 + self.cfg.tau_ssd_ms * p2), p0, p1, p2

    def solve(self, layer_expert_probs: np.ndarray, layer_sensitivity: Optional[np.ndarray] = None, layer_margins: Optional[np.ndarray] = None, decoder_block_indices: Optional[Sequence[int]] = None, n_decoder_blocks: Optional[int] = None, n_bisect: int = 64, routing_penalty_scale: float = 1.0) -> TierAllocationPlan:
        cfg, b4, b2, budget = self.cfg, int(self.cfg.bytes_per_expert_4bit), int(self.cfg.bytes_per_expert_2bit), int(self.cfg.ram_budget_bytes)
        probs = np.asarray(layer_expert_probs, dtype=np.float64)
        if probs.shape != (cfg.n_layers, cfg.n_experts): raise ValueError(f"Expected shape {(cfg.n_layers, cfg.n_experts)}, got {probs.shape}")
        ps = np.sort(np.maximum(probs, 0.0), axis=-1)[:, ::-1]
        ps = ps / np.maximum(np.sum(ps, axis=-1, keepdims=True), 1e-15)
        cdfs = np.zeros((cfg.n_layers, cfg.n_experts + 1), dtype=np.float64); cdfs[:, 1:] = np.cumsum(ps, axis=-1); cdfs[:, -1] = 1.0
        if layer_sensitivity is None:
            sens = ZeroShotSensitivityProxy(cfg.n_layers, decoder_block_indices=decoder_block_indices, n_decoder_blocks=n_decoder_blocks, cfg=ZeroShotSensitivityConfig()).estimate_sensitivity(normalize=True)
        else:
            sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
            if sens.shape != (cfg.n_layers,): raise ValueError("Invalid layer_sensitivity shape")
            sens = sens / float(np.mean(sens))
        q_coeffs = self.compute_layer_quant_coeffs(sens, cfg.quant_nll_total)
        lo, hi = cfg.min_4bit_per_layer, cfg.max_per_layer
        beta = np.full(cfg.n_layers, cfg.lam_latency * cfg.tau_ssd_ms, dtype=np.float64)
        alpha = q_coeffs + cfg.lam_latency * cfg.tau_deq_ms
        active = np.array([cfg.allow_2bit and breakeven_condition_holds(q_coeffs[l], cfg.tau_deq_ms, cfg.tau_ssd_ms, cfg.byte_ratio, cfg.lam_latency) and beta[l] > alpha[l] for l in range(cfg.n_layers)], dtype=bool)
        def _eval_mu(mu_val: float):
            if not np.any(active):
                u = np.clip(np.sum(ps >= (mu_val * b4) / np.maximum(beta, 1e-18)[:, None], axis=1), lo, hi).astype(int)
                return u.tolist(), u.tolist(), [False] * cfg.n_layers, int(np.sum(b4 * u))
            tu = (mu_val * (b4 - b2)) / np.maximum(alpha, 1e-18)
            tv = (mu_val * b2) / np.maximum(beta - alpha, 1e-18)
            u = np.clip(np.sum(ps >= tu[:, None], axis=1), lo, hi).astype(int)
            v = np.maximum(u, np.minimum(hi, np.sum(ps >= tv[:, None], axis=1).astype(int)))
            u_alt = np.clip(np.sum(ps >= (mu_val * b4) / np.maximum(beta, 1e-18)[:, None], axis=1), lo, hi).astype(int)
            u = np.where(active, u, u_alt)
            v = np.where(active, v, u)
            return u.tolist(), v.tolist(), active.tolist(), int(np.sum(b4 * u + b2 * (v - u)))
        u_sol, v_sol, act_sol, used_zero = _eval_mu(0.0); mu_star = 0.0
        if used_zero > budget:
            mu_lo, mu_hi = 0.0, (max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9) * float(np.max(ps[:, 0])) / max(float(b2), 1.0)) * 2.0
            for _ in range(48):
                if _eval_mu(mu_hi)[3] <= budget: break
                mu_hi *= 2.0
            best_u, best_v, best_act, mu_star = _eval_mu(mu_hi)[:3] + (mu_hi,)
            for _ in range(n_bisect):
                mu_mid = 0.5 * (mu_lo + mu_hi); u_m, v_m, act_m, used_m = _eval_mu(mu_mid)
                if used_m <= budget: best_u, best_v, best_act, mu_star, mu_hi = u_m, v_m, act_m, mu_mid, mu_mid
                else: mu_lo = mu_mid
            u_sol, v_sol, act_sol = best_u, best_v, best_act
        u_arr, v_arr = list(u_sol), list(v_sol)
        used_bytes = sum(b4 * u_arr[l] + b2 * (v_arr[l] - u_arr[l]) for l in range(cfg.n_layers))
        while used_bytes > budget:
            best_c, move = float("inf"), None
            for l in range(cfg.n_layers):
                co = self._layer_objective_from_uv(cdfs[l], q_coeffs[l], u_arr[l], v_arr[l])[0]
                if v_arr[l] > u_arr[l]:
                    c = (self._layer_objective_from_uv(cdfs[l], q_coeffs[l], u_arr[l], v_arr[l] - 1)[0] - co) / b2
                    if c < best_c: best_c, move = c, (l, "d1", b2)
                if u_arr[l] > lo:
                    no = self._layer_objective_from_uv(cdfs[l], q_coeffs[l], u_arr[l] - 1, v_arr[l] if cfg.allow_2bit else u_arr[l] - 1)[0]
                    db = (b4 - b2) if cfg.allow_2bit else b4
                    if (no - co) / db < best_c: best_c, move = (no - co) / db, (l, "d0", db)
            if move is None: break
            l, k, f = move
            if k == "d1": v_arr[l] -= 1
            elif cfg.allow_2bit: u_arr[l] -= 1
            else: u_arr[l] -= 1; v_arr[l] -= 1
            used_bytes -= f
        for _ in range(cfg.n_layers * 8):
            rem = budget - used_bytes
            if rem < min(b2, b4 - b2): break
            best_b, move = 0.0, None
            for l in range(cfg.n_layers):
                ul, vl = u_arr[l], v_arr[l]; co = self._layer_objective_from_uv(cdfs[l], q_coeffs[l], ul, vl)[0]
                if vl > ul and rem >= (b4 - b2):
                    bpb = (co - self._layer_objective_from_uv(cdfs[l], q_coeffs[l], ul + 1, vl)[0]) / (b4 - b2)
                    if bpb > best_b: best_b, move = bpb, (l, "u", b4 - b2)
                if cfg.allow_2bit and vl < hi and rem >= b2:
                    bpb = (co - self._layer_objective_from_uv(cdfs[l], q_coeffs[l], ul, vl + 1)[0]) / b2
                    if bpb > best_b: best_b, move = bpb, (l, "a1", b2)
                if vl == ul and ul < hi and rem >= b4:
                    bpb = (co - self._layer_objective_from_uv(cdfs[l], q_coeffs[l], ul + 1, vl + 1)[0]) / b4
                    if bpb > best_b: best_b, move = bpb, (l, "a0", b4)
            if move is None or best_b <= 1e-18: break
            l, k, cb = move
            if k == "u": u_arr[l] += 1
            elif k == "a1": v_arr[l] += 1
            else: u_arr[l] += 1; v_arr[l] += 1
            used_bytes += cb
        cap_4, cap_2 = tuple(int(u) for u in u_arr), tuple(int(v - u) for u, v in zip(u_arr, v_arr))
        cap_ssd = tuple(int(cfg.n_experts - v) for v in v_arr)
        margins = np.full(cfg.n_layers, 0.05, dtype=np.float64) if layer_margins is None else np.maximum(np.asarray(layer_margins, dtype=np.float64), 1e-4)
        inv_exp = 1.0 / max(cfg.kl_power - 1.0, 0.25); d2_list, dssd_list = [], []
        for l in range(cfg.n_layers):
            if routing_penalty_scale <= 0.0: d2_list.append(0.0); dssd_list.append(0.0); continue
            a_l, m_l = float(sens[l]), float(margins[l])
            d_ssd = 0.0 if cap_ssd[l] == 0 else float(routing_penalty_scale) * m_l * float(np.clip(((cfg.lam_latency * cfg.tau_ssd_ms) / max(a_l * 0.004, 1e-6)) ** (0.40 * inv_exp), 0.0, 2.8))
            if cap_2[l] == 0: d_2 = 0.0
            else:
                t1_frac = float(np.clip((q_coeffs[l] + cfg.lam_latency * cfg.tau_deq_ms) / max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9), 0.0, 0.50))
                d_2 = float(routing_penalty_scale) * m_l * min(0.30, 0.45 * t1_frac) if d_ssd == 0.0 else float(min(d_ssd, d_ssd * t1_frac))
            if cap_ssd[l] > 0: d_2 = min(d_2, d_ssd)
            d2_list.append(max(0.0, d_2)); dssd_list.append(max(0.0, d_ssd))
        tot_obj = tot_p0 = tot_p1 = tot_p2 = tot_q = tot_lat = 0.0
        for l in range(cfg.n_layers):
            ol, p0l, p1l, p2l = self._layer_objective_from_uv(cdfs[l], q_coeffs[l], u_arr[l], v_arr[l])
            tot_obj += ol; tot_p0 += p0l; tot_p1 += p1l; tot_p2 += p2l; tot_q += float(q_coeffs[l]) * p1l; tot_lat += float(cfg.tau_deq_ms) * p1l + float(cfg.tau_ssd_ms) * p2l
        assert used_bytes <= budget
        inv_n = 1.0 / float(cfg.n_layers)
        return TierAllocationPlan(cap_4, cap_2, cap_ssd, tuple(d2_list), tuple(dssd_list), tuple(float(x) for x in q_coeffs), tuple(bool(x) for x in act_sol), int(used_bytes), budget, float(mu_star), float(tot_p0 * inv_n), float(tot_p1 * inv_n), float(tot_p2 * inv_n), float(tot_q), float(tot_lat), float(tot_obj))
