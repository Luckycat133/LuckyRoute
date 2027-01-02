"""LuckyRoute v2 Pillar B: Joint Unified-Memory KV + Expert Slot Elastic Partitioner."""
from __future__ import annotations
import ctypes, math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from . import _fastcore

GIB_TO_MIB, GIB_TO_KIB = 1024.0, 1024.0 * 1024.0

@dataclass(frozen=True)
class ElasticMemoryProfile:
    profile_key: str; hardware_name: str; model_name: str; total_ram_gib: float
    wired_budget_gib: float; headroom_gib: float; dense_spine_gib: float
    n_layers: int; n_experts: int; topk: int; slot_mib: float
    base_resident_fraction: float; kv_kib_per_token: float; depth_decay_ratio: float
    shallow_min_frac: float = 0.30; deep_min_frac: float = 0.08
    kl_scale: float = 0.012; kl_convex_power: float = 1.65

    def __post_init__(self) -> None:
        if self.wired_budget_gib <= self.headroom_gib + self.dense_spine_gib:
            raise ValueError("wired_budget_gib cannot cover dense_spine_gib + headroom_gib")
        if self.n_layers < 1 or self.n_experts < 1 or not (1 <= self.topk <= self.n_experts):
            raise ValueError("Invalid MoE geometry")
        if self.slot_mib <= 0.0 or self.kv_kib_per_token <= 0.0 or not (0.0 < self.base_resident_fraction <= 1.0):
            raise ValueError("Invalid memory/residency parameters")
        if not (0.0 <= self.deep_min_frac <= self.shallow_min_frac <= self.base_resident_fraction):
            raise ValueError("Invalid floor fractions")

    @property
    def slot_gib(self) -> float: return self.slot_mib / GIB_TO_MIB
    @property
    def kv_gib_per_token(self) -> float: return self.kv_kib_per_token / GIB_TO_KIB
    @property
    def usable_dynamic_gib(self) -> float: return self.wired_budget_gib - self.headroom_gib - self.dense_spine_gib

    def base_capacities(self) -> np.ndarray:
        c0 = max(self.topk, min(self.n_experts, int(round(self.n_experts * self.base_resident_fraction))))
        caps = np.full(self.n_layers, c0, dtype=np.int64)
        max_slots = int(math.floor(self.usable_dynamic_gib / self.slot_gib))
        if int(np.sum(caps)) > max_slots:
            caps[:] = min(self.n_experts, max(self.topk, max_slots // self.n_layers))
        return caps

    def min_capacities(self) -> np.ndarray:
        u = np.linspace(0.0, 1.0, self.n_layers) if self.n_layers > 1 else np.zeros(1)
        floors = np.maximum(self.topk, np.ceil((self.shallow_min_frac * (1.0 - u) + self.deep_min_frac * u) * self.n_experts).astype(np.int64))
        return np.minimum(floors, self.base_capacities())

    def layer_sensitivity_weights(self) -> np.ndarray:
        if self.n_layers == 1: return np.ones(1, dtype=np.float64)
        raw = np.exp(-math.log(max(self.depth_decay_ratio, 1.001)) * np.linspace(0.0, 1.0, self.n_layers))
        return raw / float(np.sum(raw))

ELASTIC_MEMORY_PROFILES: Dict[str, ElasticMemoryProfile] = {
    "m2u_192g_dsv41": ElasticMemoryProfile("m2u_192g_dsv41", "M2 Ultra 192GB", "DeepSeek-V4.1-Flash-1214", 192.0, 172.0, 6.0, 34.0, 40, 384, 6, 17.18, 0.48, 128.0, 120.0, 0.32, 0.08, 0.011),
    "m2u_192g_glm53": ElasticMemoryProfile("m2u_192g_glm53", "M2 Ultra 192GB", "GLM-5.3-Flash-oQ4e-mtp", 192.0, 172.0, 6.0, 24.0, 42, 288, 8, 13.50, 0.72, 224.0, 98.5, 0.32, 0.10, 0.014),
    "m5pro_64g_qwen4_35b": ElasticMemoryProfile("m5pro_64g_qwen4_35b", "M5 Pro 64GB", "Qwen4-35B-A3B-oQ4e-mtp", 64.0, 48.0, 3.0, 15.9, 40, 256, 8, 1.69, 1.00, 128.0, 238.0, 0.40, 0.12, 0.009),
    "m5pro_64g_nano95": ElasticMemoryProfile("m5pro_64g_nano95", "M5 Pro 64GB", "Mistral-5-Nano-95B-oQ4e-mtp", 64.0, 48.0, 3.0, 9.80, 28, 512, 10, 3.19, 0.65, 112.0, 108.86, 0.32, 0.10, 0.010),
}

@dataclass(frozen=True)
class HysteresisConfig:
    reclaim_band_tokens: int = 4096; restore_band_tokens: int = 8192
    def __post_init__(self) -> None:
        if self.reclaim_band_tokens < 1 or self.restore_band_tokens < self.reclaim_band_tokens:
            raise ValueError("Require 1 <= reclaim_band_tokens <= restore_band_tokens")

@dataclass(frozen=True)
class PartitionSnapshot:
    context_tokens: int; kv_gib: float; expert_gib: float; fixed_plus_headroom_gib: float; total_used_gib: float; wired_budget_gib: float
    reclaimed_slots: int; reclaimed_gib: float; predicted_kl_cost: float; caps: Tuple[int, ...]; action: str; conservation_satisfied: bool

class ElasticMemoryPartitioner:
    def __init__(self, profile: ElasticMemoryProfile, hysteresis: Optional[HysteresisConfig] = None) -> None:
        self.profile, self.hysteresis = profile, hysteresis or HysteresisConfig()
        self.base_caps, self.min_caps, self.layer_sens = profile.base_capacities(), profile.min_capacities(), profile.layer_sensitivity_weights()
        self.caps: np.ndarray = self.base_caps.copy()
        self._high_water_tokens = self._last_rebalance_tokens = self.rebalance_count = self.reclaim_events = self.restore_events = 0
    def kv_memory_gib(self, context_tokens: int, batch_size: int = 1) -> float: return max(0, int(context_tokens)) * max(1, int(batch_size)) * self.profile.kv_gib_per_token
    def expert_memory_gib(self, caps: Optional[np.ndarray] = None) -> float: return float(np.sum(self.caps if caps is None else caps)) * self.profile.slot_gib
    def layer_kl_cost(self, layer_idx: int, cap: int) -> float:
        base_c = int(self.base_caps[layer_idx])
        return 0.0 if cap >= base_c else float(self.profile.kl_scale * self.layer_sens[layer_idx] * ((float(base_c - cap) / float(max(base_c, 1))) ** self.profile.kl_convex_power))
    def total_kl_cost(self, caps: Optional[np.ndarray] = None) -> float:
        arr = self.caps if caps is None else caps; base = np.maximum(self.base_caps, 1).astype(np.float64)
        diff = np.maximum(0.0, (self.base_caps - arr).astype(np.float64) / base)
        return float(np.sum(self.profile.kl_scale * self.layer_sens * (diff ** self.profile.kl_convex_power)))
    def marginal_reclaim_kl(self, layer_idx: int, cap: int) -> float: return math.inf if cap <= int(self.min_caps[layer_idx]) else self.layer_kl_cost(layer_idx, cap - 1) - self.layer_kl_cost(layer_idx, cap)
    def marginal_restore_kl_gain(self, layer_idx: int, cap: int) -> float: return -math.inf if cap >= int(self.base_caps[layer_idx]) else self.layer_kl_cost(layer_idx, cap) - self.layer_kl_cost(layer_idx, cap + 1)
    def static_max_context_tokens(self, batch_size: int = 1) -> int:
        rem = self.profile.usable_dynamic_gib - self.expert_memory_gib(self.base_caps); return 0 if rem <= 0.0 else int(math.floor(rem / (self.profile.kv_gib_per_token * max(1, int(batch_size)))))
    def elastic_max_context_tokens(self, batch_size: int = 1) -> int:
        rem = self.profile.usable_dynamic_gib - self.expert_memory_gib(self.min_caps); return 0 if rem <= 0.0 else int(math.floor(rem / (self.profile.kv_gib_per_token * max(1, int(batch_size)))))
    def _adjust_slots(self, n_slots: int, *, reclaim: bool) -> int:
        n = max(0, int(n_slots))
        if n == 0: return 0
        lib = _fastcore.LIB
        if lib is not None:
            caps_c = np.ascontiguousarray(self.caps, dtype=np.int64); base_c = np.ascontiguousarray(self.base_caps, dtype=np.int64)
            min_c = np.ascontiguousarray(self.min_caps, dtype=np.int64); sens_c = np.ascontiguousarray(self.layer_sens, dtype=np.float64)
            moved = int(lib.fast_elastic_reclaim(self.profile.n_layers, n, 1 if reclaim else 0, base_c.ctypes.data, min_c.ctypes.data, sens_c.ctypes.data, float(self.profile.kl_scale), float(self.profile.kl_convex_power), caps_c.ctypes.data))
            self.caps = caps_c; return moved
        moved = 0
        for _ in range(n):
            best_l, best_v = -1, (math.inf if reclaim else -math.inf)
            for l in range(self.profile.n_layers):
                c = int(self.caps[l])
                if reclaim and c > int(self.min_caps[l]):
                    v = self.marginal_reclaim_kl(l, c)
                    if v < best_v - 1e-15 or (abs(v - best_v) <= 1e-15 and l > best_l): best_v, best_l = v, l
                elif not reclaim and c < int(self.base_caps[l]):
                    v = self.marginal_restore_kl_gain(l, c)
                    if v > best_v + 1e-15 or (abs(v - best_v) <= 1e-15 and (best_l < 0 or l < best_l)): best_v, best_l = v, l
            if best_l < 0: break
            self.caps[best_l] += -1 if reclaim else 1; moved += 1
        return moved
    def update(self, context_tokens: int, batch_size: int = 1) -> PartitionSnapshot:
        ctx, bsz = max(0, int(context_tokens)), max(1, int(batch_size)); total_kv = ctx * bsz
        kv_gib, cur_exp_gib, usable = self.kv_memory_gib(ctx, bsz), self.expert_memory_gib(), self.profile.usable_dynamic_gib; action = "noop"
        if kv_gib + cur_exp_gib > usable + 1e-12:
            target_kv = max(kv_gib, min(usable - self.expert_memory_gib(self.min_caps), (total_kv + self.hysteresis.reclaim_band_tokens) * self.profile.kv_gib_per_token))
            slots_needed = int(math.ceil(max(0.0, (target_kv + cur_exp_gib) - usable) / self.profile.slot_gib))
            if self._adjust_slots(slots_needed, reclaim=True) > 0:
                self.rebalance_count += 1; self.reclaim_events += 1
                self._high_water_tokens = max(self._high_water_tokens, total_kv); self._last_rebalance_tokens = total_kv; action = "reclaim"
            if kv_gib + self.expert_memory_gib() > usable + 1e-12: action = "floor_saturated"
        else:
            self._high_water_tokens = max(self._high_water_tokens, total_kv)
            if int(np.sum(self.base_caps - self.caps)) > 0 and (total_kv == 0 or (self._high_water_tokens - total_kv) >= self.hysteresis.restore_band_tokens):
                cushioned_kv = 0.0 if total_kv == 0 else (total_kv + self.hysteresis.reclaim_band_tokens) * self.profile.kv_gib_per_token; surplus_gib = usable - (cushioned_kv + cur_exp_gib)
                if surplus_gib >= self.profile.slot_gib - 1e-12 and self._adjust_slots(int(math.floor((surplus_gib + 1e-12) / self.profile.slot_gib)), reclaim=False) > 0:
                    self.rebalance_count += 1; self.restore_events += 1
                    self._high_water_tokens = self._last_rebalance_tokens = total_kv; action = "restore"
        exp_gib, fixed_hr = self.expert_memory_gib(), self.profile.dense_spine_gib + self.profile.headroom_gib; total_used, reclaimed = kv_gib + exp_gib + fixed_hr, int(np.sum(self.base_caps - self.caps))
        return PartitionSnapshot(ctx, kv_gib, exp_gib, fixed_hr, total_used, self.profile.wired_budget_gib, reclaimed, reclaimed * self.profile.slot_gib, self.total_kl_cost(), self.caps.tolist(), action, total_used <= self.profile.wired_budget_gib + 1e-9)

def simulate_elastic_context_scaling(profile_key: str, *, hysteresis: Optional[HysteresisConfig] = None, batch_size: int = 1) -> Dict[str, object]:
    if profile_key not in ELASTIC_MEMORY_PROFILES: raise KeyError(f"Unknown elastic memory profile {profile_key!r}")
    prof, hyst = ELASTIC_MEMORY_PROFILES[profile_key], hysteresis or HysteresisConfig(); part = ElasticMemoryPartitioner(prof, hysteresis=hyst)
    static_max, elastic_max = part.static_max_context_tokens(batch_size), part.elastic_max_context_tokens(batch_size); step = max(1024, hyst.reclaim_band_tokens)
    grid = list(range(0, elastic_max + 1, step))
    if not grid or grid[-1] != elastic_max: grid.append(elastic_max)
    lib = _fastcore.LIB
    if lib is not None and hasattr(lib, "fast_elastic_sim_profile"):
        grid_c = np.ascontiguousarray(grid, dtype=np.int32); base_c = np.ascontiguousarray(part.base_caps, dtype=np.int64)
        min_c = np.ascontiguousarray(part.min_caps, dtype=np.int64); sens_c = np.ascontiguousarray(part.layer_sens, dtype=np.float64)
        out_caps = np.empty(prof.n_layers, dtype=np.int64); out_rebal = ctypes.c_int32(0); out_cons = ctypes.c_int32(1)
        lib.fast_elastic_sim_profile(prof.n_layers, len(grid), int(batch_size), int(hyst.reclaim_band_tokens), int(hyst.restore_band_tokens), float(prof.slot_gib), float(prof.kv_gib_per_token), float(prof.usable_dynamic_gib), float(prof.kl_scale), float(prof.kl_convex_power), grid_c.ctypes.data, base_c.ctypes.data, min_c.ctypes.data, sens_c.ctypes.data, out_caps.ctypes.data, ctypes.byref(out_rebal), ctypes.byref(out_cons))
        part.caps = out_caps; part.rebalance_count = int(out_rebal.value); all_conserved = bool(out_cons.value); final_caps = out_caps.tolist()
    else:
        snaps = [part.update(c, batch_size=batch_size) for c in grid]; all_conserved = all(s.conservation_satisfied for s in snaps); final_caps = snaps[-1].caps
    reclaimed_total = int(np.sum(part.base_caps - part.caps)); final_kl = part.total_kl_cost(part.caps)
    mid_ctx = (static_max + elastic_max) // 2; mid_part = ElasticMemoryPartitioner(prof, hysteresis=hyst); mid_snap = mid_part.update(mid_ctx, batch_size=batch_size)
    u_caps = mid_part.base_caps.copy(); u_caps -= np.minimum(np.maximum(0, u_caps - mid_part.min_caps), mid_snap.reclaimed_slots); uniform_kl = mid_part.total_kl_cost(u_caps)
    kl_red = 100.0 * (1.0 - mid_snap.predicted_kl_cost / uniform_kl) if uniform_kl > 1e-12 else 0.0
    osc = ElasticMemoryPartitioner(prof, hysteresis=hyst); osc.update(mid_ctx, batch_size=batch_size); before_osc, delta = osc.rebalance_count, max(512, hyst.reclaim_band_tokens // 2)
    for _ in range(10): osc.update(max(0, mid_ctx - delta), batch_size=batch_size); osc.update(min(elastic_max, mid_ctx + delta // 2), batch_size=batch_size)
    q = max(1, prof.n_layers // 4); sh_pct = 100.0 * float(np.sum(mid_part.base_caps[:q] - mid_part.caps[:q])) / max(1, int(np.sum(mid_part.base_caps[:q])))
    dp_pct = 100.0 * float(np.sum(mid_part.base_caps[-q:] - mid_part.caps[-q:])) / max(1, int(np.sum(mid_part.base_caps[-q:])))
    return {"profile_key": prof.profile_key, "hardware_name": prof.hardware_name, "model_name": prof.model_name, "wired_budget_gib": prof.wired_budget_gib, "static_max_context_tokens": static_max, "mid_elastic_context_tokens": mid_ctx, "elastic_max_context_tokens": elastic_max, "context_extension_factor": round(elastic_max / float(max(static_max, 1)), 3), "reclaimed_slots_total": reclaimed_total, "reclaimed_gib": round(reclaimed_total * prof.slot_gib, 3), "mid_reclaimed_gib": round(mid_snap.reclaimed_gib, 3), "predicted_kl_cost": round(mid_snap.predicted_kl_cost, 6), "predicted_kl_cost_at_max": round(final_kl, 6), "uniform_reclaim_kl_cost": round(uniform_kl, 6), "kl_reduction_vs_uniform_pct": round(kl_red, 2), "shallow_quarter_reclaimed_pct": round(sh_pct, 2), "deep_quarter_reclaimed_pct": round(dp_pct, 2), "all_steps_conserved": all_conserved, "oscillation_rebalances": osc.rebalance_count - before_osc, "initial_caps": tuple(int(c) for c in part.base_caps), "final_caps": final_caps}

def simulate_all_elastic_profiles(hysteresis: Optional[HysteresisConfig] = None, batch_size: int = 1) -> Dict[str, Dict[str, object]]:
    return {k: simulate_elastic_context_scaling(k, hysteresis=hysteresis, batch_size=batch_size) for k in ELASTIC_MEMORY_PROFILES}

__all__ = ["ELASTIC_MEMORY_PROFILES", "ElasticMemoryPartitioner", "ElasticMemoryProfile", "HysteresisConfig", "PartitionSnapshot", "simulate_all_elastic_profiles", "simulate_elastic_context_scaling"]
