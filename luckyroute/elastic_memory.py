"""LuckyRoute v2 Pillar B: Joint Unified-Memory KV + Expert Slot Elastic Partitioner.

Enforces the unified-memory conservation constraint on Apple Silicon (and any
shared-RAM / wired-memory accelerator):

    M_KV(t) + sum_{L=0}^{N-1} S_E * C_L(t) + M_fixed <= C_wired - M_headroom,

by dynamically reclaiming resident MoE expert slots in ascending order of
calibrated marginal KL sensitivity ``argmin_L |dK_L / dC_L|`` (draining deep,
low-sensitivity layers first while protecting shallow high-sensitivity layers
and per-layer minimum floors ``C_L >= C_min(L)``).

Hysteresis bands (default 4,096-token reclaim quantum / 8,192-token restore
hysteresis) eliminate slot-table thrashing under oscillating prompt/context
workloads while preserving strict zero-swap memory conservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


GIB_TO_MIB = 1024.0
GIB_TO_KIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class ElasticMemoryProfile:
    """Calibrated hardware + MoE model unified-memory profile."""

    profile_key: str
    hardware_name: str
    model_name: str
    total_ram_gib: float
    wired_budget_gib: float
    headroom_gib: float
    dense_spine_gib: float
    n_layers: int
    n_experts: int
    topk: int
    slot_mib: float  # Physical wired footprint per resident expert slot (MiB)
    base_resident_fraction: float
    kv_kib_per_token: float  # Total KV cache footprint across all layers per token (KiB)
    depth_decay_ratio: float  # Calibrated shallow-to-deep KL sensitivity ratio
    shallow_min_frac: float = 0.30  # Floor fraction for L=0 (high-sensitivity shallow layer)
    deep_min_frac: float = 0.08  # Floor fraction for L=N-1 (low-sensitivity deep layer)
    kl_scale: float = 0.012  # Calibrated KL scale at full deep-layer drain (nats/tok)
    kl_convex_power: float = 1.65  # Convexity exponent of KL vs missing-slot fraction

    def __post_init__(self) -> None:
        if self.wired_budget_gib <= self.headroom_gib + self.dense_spine_gib:
            raise ValueError(
                f"wired_budget_gib={self.wired_budget_gib} cannot cover "
                f"dense_spine_gib={self.dense_spine_gib} + headroom_gib={self.headroom_gib}"
            )
        if self.n_layers < 1 or self.n_experts < 1 or self.topk < 1 or self.topk > self.n_experts:
            raise ValueError("Invalid MoE geometry in ElasticMemoryProfile")
        if self.slot_mib <= 0.0 or self.kv_kib_per_token <= 0.0:
            raise ValueError("slot_mib and kv_kib_per_token must be positive")
        if not (0.0 < self.base_resident_fraction <= 1.0):
            raise ValueError("base_resident_fraction must be in (0, 1]")
        if not (0.0 <= self.deep_min_frac <= self.shallow_min_frac <= self.base_resident_fraction):
            raise ValueError("Floor fractions must satisfy 0 <= deep_min_frac <= shallow_min_frac <= base_resident_fraction")

    @property
    def slot_gib(self) -> float:
        return self.slot_mib / GIB_TO_MIB

    @property
    def kv_gib_per_token(self) -> float:
        return self.kv_kib_per_token / GIB_TO_KIB

    @property
    def usable_dynamic_gib(self) -> float:
        """Total wired GiB available for KV cache + resident MoE expert slots."""
        return self.wired_budget_gib - self.headroom_gib - self.dense_spine_gib

    def base_capacities(self) -> np.ndarray:
        """Initial per-layer resident slot counts at ``base_resident_fraction``."""
        c0 = max(self.topk, min(self.n_experts, int(round(self.n_experts * self.base_resident_fraction))))
        caps = np.full(self.n_layers, c0, dtype=np.int64)
        # Ensure base allocation itself satisfies the conservation constraint
        max_slots = int(math.floor(self.usable_dynamic_gib / self.slot_gib))
        if int(np.sum(caps)) > max_slots:
            per_l = max(self.topk, max_slots // self.n_layers)
            caps[:] = min(self.n_experts, per_l)
        return caps

    def min_capacities(self) -> np.ndarray:
        """Depth-tapered per-layer floor C_min(L): stricter in shallow layers, looser in deep layers."""
        u = np.linspace(0.0, 1.0, self.n_layers) if self.n_layers > 1 else np.zeros(1)
        fracs = self.shallow_min_frac * (1.0 - u) + self.deep_min_frac * u
        floors = np.maximum(self.topk, np.ceil(fracs * self.n_experts).astype(np.int64))
        base = self.base_capacities()
        return np.minimum(floors, base)

    def layer_sensitivity_weights(self) -> np.ndarray:
        """Normalized per-layer KL sensitivity weights matching LuckyRoute's depth-decay law."""
        if self.n_layers == 1:
            return np.ones(1, dtype=np.float64)
        u = np.linspace(0.0, 1.0, self.n_layers)
        k_decay = math.log(max(self.depth_decay_ratio, 1.001))
        raw = np.exp(-k_decay * u)
        return raw / float(np.sum(raw))


# Calibrated hardware/model profiles grounded in repo quantization & hardware measurements
ELASTIC_MEMORY_PROFILES: Dict[str, ElasticMemoryProfile] = {
    "m2u_192g_dsv41": ElasticMemoryProfile(
        profile_key="m2u_192g_dsv41",
        hardware_name="M2 Ultra 192GB",
        model_name="DeepSeek-V4.1-Flash-1214",
        total_ram_gib=192.0,
        wired_budget_gib=172.0,
        headroom_gib=6.0,
        dense_spine_gib=34.0,
        n_layers=40,
        n_experts=384,
        topk=6,
        slot_mib=17.18,  # 7,680 slots (r=0.50) = 128.87 GiB MoE RAM
        base_resident_fraction=0.48,
        kv_kib_per_token=128.0,  # MLA + CSA2/DSA KV & indexer state
        depth_decay_ratio=120.0,
        shallow_min_frac=0.32,
        deep_min_frac=0.08,
        kl_scale=0.011,
    ),
    "m2u_192g_glm53": ElasticMemoryProfile(
        profile_key="m2u_192g_glm53",
        hardware_name="M2 Ultra 192GB",
        model_name="GLM-5.3-Flash-oQ4e-mtp",
        total_ram_gib=192.0,
        wired_budget_gib=172.0,
        headroom_gib=6.0,
        dense_spine_gib=24.0,
        n_layers=42,
        n_experts=288,
        topk=8,
        slot_mib=13.50,  # 14.16 MB/expert -> 159.5 GiB full routed
        base_resident_fraction=0.72,  # High-residency start before long-context reclaim
        kv_kib_per_token=224.0,  # Hybrid KDA + GQA 45-layer KV state
        depth_decay_ratio=98.5,
        shallow_min_frac=0.32,
        deep_min_frac=0.10,
        kl_scale=0.014,
    ),
    "m5pro_64g_qwen4_35b": ElasticMemoryProfile(
        profile_key="m5pro_64g_qwen4_35b",
        hardware_name="M5 Pro 64GB",
        model_name="Qwen4-35B-A3B-oQ4e-mtp",
        total_ram_gib=64.0,
        wired_budget_gib=48.0,
        headroom_gib=3.0,
        dense_spine_gib=15.9,  # 32.80 GiB disk - 16.90 GiB routed experts
        n_layers=40,
        n_experts=256,
        topk=8,
        slot_mib=1.69,  # 1.77 MB/expert
        base_resident_fraction=1.00,
        kv_kib_per_token=128.0,  # Hybrid DeltaNet + GQA KV
        depth_decay_ratio=238.0,
        shallow_min_frac=0.40,
        deep_min_frac=0.12,
        kl_scale=0.009,
    ),
    "m5pro_64g_nano95": ElasticMemoryProfile(
        profile_key="m5pro_64g_nano95",
        hardware_name="M5 Pro 64GB",
        model_name="Mistral-5-Nano-95B-oQ4e-mtp",
        total_ram_gib=64.0,
        wired_budget_gib=48.0,
        headroom_gib=3.0,
        dense_spine_gib=9.80,  # 54.46 GiB disk - 44.66 GiB routed experts
        n_layers=28,
        n_experts=512,
        topk=10,
        slot_mib=3.19,  # 3.34 MB/expert
        base_resident_fraction=0.65,  # M5 Pro 48 GiB runbook baseline
        kv_kib_per_token=112.0,  # Hybrid Mamba2-GDP + GQA KV
        depth_decay_ratio=108.86,
        shallow_min_frac=0.32,
        deep_min_frac=0.10,
        kl_scale=0.010,
    ),
}


@dataclass(frozen=True)
class HysteresisConfig:
    """Hysteresis band configuration preventing slot-table thrashing."""

    reclaim_band_tokens: int = 4096  # Quantize reclamation in >= 4k-token bands
    restore_band_tokens: int = 8192  # Require >= 8k-token KV drop before restoring slots

    def __post_init__(self) -> None:
        if self.reclaim_band_tokens < 1 or self.restore_band_tokens < self.reclaim_band_tokens:
            raise ValueError(
                f"Require 1 <= reclaim_band_tokens <= restore_band_tokens, "
                f"got ({self.reclaim_band_tokens}, {self.restore_band_tokens})"
            )


@dataclass(frozen=True)
class PartitionSnapshot:
    """State of the joint KV + Expert Slot partition at one context demand level."""

    context_tokens: int
    kv_gib: float
    expert_gib: float
    fixed_plus_headroom_gib: float
    total_used_gib: float
    wired_budget_gib: float
    reclaimed_slots: int
    reclaimed_gib: float
    predicted_kl_cost: float
    caps: Tuple[int, ...]
    action: str  # "noop" | "reclaim" | "restore" | "floor_saturated"
    conservation_satisfied: bool


class ElasticMemoryPartitioner:
    """Sensitivity-ordered joint unified-memory KV + MoE expert slot partitioner."""

    def __init__(
        self,
        profile: ElasticMemoryProfile,
        hysteresis: Optional[HysteresisConfig] = None,
    ) -> None:
        self.profile = profile
        self.hysteresis = hysteresis or HysteresisConfig()
        self.base_caps = profile.base_capacities()
        self.min_caps = profile.min_capacities()
        self.layer_sens = profile.layer_sensitivity_weights()

        self.caps: np.ndarray = self.base_caps.copy()
        self._high_water_tokens: int = 0
        self._last_rebalance_tokens: int = 0
        self.rebalance_count: int = 0
        self.reclaim_events: int = 0
        self.restore_events: int = 0

    def kv_memory_gib(self, context_tokens: int, batch_size: int = 1) -> float:
        return max(0, int(context_tokens)) * max(1, int(batch_size)) * self.profile.kv_gib_per_token

    def expert_memory_gib(self, caps: Optional[np.ndarray] = None) -> float:
        arr = self.caps if caps is None else caps
        return float(np.sum(arr)) * self.profile.slot_gib

    def layer_kl_cost(self, layer_idx: int, cap: int) -> float:
        """Convex predicted KL cost K_L(C_L) incurred by reducing layer L below base_caps[L]."""
        base_c = int(self.base_caps[layer_idx])
        if cap >= base_c:
            return 0.0
        reclaim_frac = float(base_c - cap) / float(max(base_c, 1))
        # Relative Zipf tail pressure grows convexly as C_L shrinks toward C_min(L)
        return float(self.profile.kl_scale * self.layer_sens[layer_idx] * (reclaim_frac ** self.profile.kl_convex_power))

    def total_kl_cost(self, caps: Optional[np.ndarray] = None) -> float:
        arr = self.caps if caps is None else caps
        return float(sum(self.layer_kl_cost(l_idx, int(arr[l_idx])) for l_idx in range(self.profile.n_layers)))

    def marginal_reclaim_kl(self, layer_idx: int, cap: int) -> float:
        """Exact discrete sensitivity |dK_L / dC_L| of reclaiming 1 slot (cap -> cap - 1)."""
        if cap <= int(self.min_caps[layer_idx]):
            return math.inf
        return self.layer_kl_cost(layer_idx, cap - 1) - self.layer_kl_cost(layer_idx, cap)

    def marginal_restore_kl_gain(self, layer_idx: int, cap: int) -> float:
        """Exact discrete KL reduction |dK_L / dC_L| of restoring 1 slot (cap -> cap + 1)."""
        if cap >= int(self.base_caps[layer_idx]):
            return -math.inf
        return self.layer_kl_cost(layer_idx, cap) - self.layer_kl_cost(layer_idx, cap + 1)

    def static_max_context_tokens(self, batch_size: int = 1) -> int:
        """Maximum zero-swap context length under fixed base expert residency."""
        rem_gib = self.profile.usable_dynamic_gib - self.expert_memory_gib(self.base_caps)
        if rem_gib <= 0.0:
            return 0
        return int(math.floor(rem_gib / (self.profile.kv_gib_per_token * max(1, int(batch_size)))))

    def elastic_max_context_tokens(self, batch_size: int = 1) -> int:
        """Maximum zero-swap context length when all layers reach floor C_min(L)."""
        rem_gib = self.profile.usable_dynamic_gib - self.expert_memory_gib(self.min_caps)
        if rem_gib <= 0.0:
            return 0
        return int(math.floor(rem_gib / (self.profile.kv_gib_per_token * max(1, int(batch_size)))))

    def _reclaim_slots(self, n_slots_to_reclaim: int) -> int:
        """Greedily reclaim ``n_slots_to_reclaim`` slots in ascending |dK_L / dC_L| order."""
        reclaimed = 0
        n_l = self.profile.n_layers
        for _ in range(max(0, int(n_slots_to_reclaim))):
            best_l = -1
            best_cost = math.inf
            for l_idx in range(n_l):
                c = int(self.caps[l_idx])
                if c <= int(self.min_caps[l_idx]):
                    continue
                cost = self.marginal_reclaim_kl(l_idx, c)
                # Break ties in favor of deeper layers (higher l_idx)
                if cost < best_cost - 1e-15 or (abs(cost - best_cost) <= 1e-15 and l_idx > best_l):
                    best_cost = cost
                    best_l = l_idx
            if best_l < 0:
                break
            self.caps[best_l] -= 1
            reclaimed += 1
        return reclaimed

    def _restore_slots(self, n_slots_to_restore: int) -> int:
        """Greedily restore up to ``n_slots_to_restore`` slots in descending |dK_L / dC_L| order."""
        restored = 0
        n_l = self.profile.n_layers
        for _ in range(max(0, int(n_slots_to_restore))):
            best_l = -1
            best_gain = -math.inf
            for l_idx in range(n_l):
                c = int(self.caps[l_idx])
                if c >= int(self.base_caps[l_idx]):
                    continue
                gain = self.marginal_restore_kl_gain(l_idx, c)
                # Break ties in favor of shallower layers (lower l_idx)
                if gain > best_gain + 1e-15 or (abs(gain - best_gain) <= 1e-15 and (best_l < 0 or l_idx < best_l)):
                    best_gain = gain
                    best_l = l_idx
            if best_l < 0:
                break
            self.caps[best_l] += 1
            restored += 1
        return restored

    def update(self, context_tokens: int, batch_size: int = 1) -> PartitionSnapshot:
        """Update elastic slot allocation for active ``context_tokens`` (with hysteresis)."""
        ctx = max(0, int(context_tokens))
        bsz = max(1, int(batch_size))
        kv_gib = self.kv_memory_gib(ctx, batch_size=bsz)
        cur_exp_gib = self.expert_memory_gib()
        usable = self.profile.usable_dynamic_gib
        action = "noop"

        if kv_gib + cur_exp_gib > usable + 1e-12:
            # Strict conservation required: reclaim enough slots for current KV plus 1 reclaim hysteresis band
            # so small subsequent growth within the 4k band triggers zero additional re-allocations!
            target_ctx = ctx + self.hysteresis.reclaim_band_tokens
            target_kv_gib = min(usable - self.expert_memory_gib(self.min_caps), self.kv_memory_gib(target_ctx, bsz))
            target_kv_gib = max(kv_gib, target_kv_gib)
            deficit_gib = (target_kv_gib + cur_exp_gib) - usable
            slots_needed = int(math.ceil(max(0.0, deficit_gib) / self.profile.slot_gib))
            moved = self._reclaim_slots(slots_needed)
            if moved > 0:
                self.rebalance_count += 1
                self.reclaim_events += 1
                self._high_water_tokens = max(self._high_water_tokens, ctx)
                self._last_rebalance_tokens = ctx
                action = "reclaim"
            if kv_gib + self.expert_memory_gib() > usable + 1e-12:
                action = "floor_saturated"
        else:
            # Check if we can safely restore slots after dropping by >= restore_band_tokens
            reclaimed_now = int(np.sum(self.base_caps - self.caps))
            if reclaimed_now > 0 and (self._high_water_tokens - ctx) >= self.hysteresis.restore_band_tokens:
                # Keep one reclaim_band_tokens cushion above positive context so small rebounds
                # don't re-reclaim; allow full restoration back to base_caps when idle (ctx == 0).
                cushioned_kv = 0.0 if ctx == 0 else self.kv_memory_gib(ctx + self.hysteresis.reclaim_band_tokens, bsz)
                surplus_gib = usable - (cushioned_kv + cur_exp_gib)
                if surplus_gib >= self.profile.slot_gib:
                    slots_avail = int(math.floor(surplus_gib / self.profile.slot_gib))
                    moved = self._restore_slots(slots_avail)
                    if moved > 0:
                        self.rebalance_count += 1
                        self.restore_events += 1
                        self._high_water_tokens = ctx
                        self._last_rebalance_tokens = ctx
                        action = "restore"

        exp_gib = self.expert_memory_gib()
        fixed_headroom = self.profile.dense_spine_gib + self.profile.headroom_gib
        total_used = kv_gib + exp_gib + fixed_headroom
        reclaimed_slots = int(np.sum(self.base_caps - self.caps))
        return PartitionSnapshot(
            context_tokens=ctx,
            kv_gib=kv_gib,
            expert_gib=exp_gib,
            fixed_plus_headroom_gib=fixed_headroom,
            total_used_gib=total_used,
            wired_budget_gib=self.profile.wired_budget_gib,
            reclaimed_slots=reclaimed_slots,
            reclaimed_gib=reclaimed_slots * self.profile.slot_gib,
            predicted_kl_cost=self.total_kl_cost(),
            caps=tuple(int(c) for c in self.caps),
            action=action,
            conservation_satisfied=(total_used <= self.profile.wired_budget_gib + 1e-9),
        )


def simulate_elastic_context_scaling(
    profile_key: str,
    *,
    hysteresis: Optional[HysteresisConfig] = None,
    batch_size: int = 1,
) -> Dict[str, object]:
    """Simulate elastic unified-memory partitioning across context growth & oscillation.

    Returns exact reclaimed GiB, static vs elastic zero-swap context lengths,
    predicted KL cost vs naive uniform reclamation, and hysteresis stability.
    """
    if profile_key not in ELASTIC_MEMORY_PROFILES:
        raise KeyError(
            f"Unknown elastic memory profile {profile_key!r}. "
            f"Available: {sorted(ELASTIC_MEMORY_PROFILES.keys())}"
        )
    profile = ELASTIC_MEMORY_PROFILES[profile_key]
    hyst = hysteresis or HysteresisConfig()
    part = ElasticMemoryPartitioner(profile, hysteresis=hyst)

    static_max = part.static_max_context_tokens(batch_size=batch_size)
    elastic_max = part.elastic_max_context_tokens(batch_size=batch_size)

    # Sweep context from 0 up to elastic_max in 4,096-token increments
    step_tok = max(1024, hyst.reclaim_band_tokens)
    snaps: List[PartitionSnapshot] = []
    ctx_grid = list(range(0, elastic_max + 1, step_tok))
    if not ctx_grid or ctx_grid[-1] != elastic_max:
        ctx_grid.append(elastic_max)
    for ctx in ctx_grid:
        snaps.append(part.update(ctx, batch_size=batch_size))

    final_snap = snaps[-1]

    # Compare predicted KL vs naive uniform reclamation at the realistic 50%-reclaim midpoint
    # (at 100% floor saturation every layer hits C_min(L), so all policies coincide)
    mid_ctx = (static_max + elastic_max) // 2
    mid_part = ElasticMemoryPartitioner(profile, hysteresis=hyst)
    mid_snap = mid_part.update(mid_ctx, batch_size=batch_size)
    mid_reclaimed = mid_snap.reclaimed_slots
    uniform_caps = mid_part.base_caps.copy()
    if mid_reclaimed > 0:
        per_l = mid_reclaimed // profile.n_layers
        rem = mid_reclaimed % profile.n_layers
        for l_idx in range(profile.n_layers):
            drop = per_l + (1 if l_idx < rem else 0)
            uniform_caps[l_idx] = max(int(mid_part.min_caps[l_idx]), int(uniform_caps[l_idx]) - drop)
        leftover = int(np.sum(mid_part.base_caps - uniform_caps))
        while leftover < mid_reclaimed:
            progressed = False
            for l_idx in range(profile.n_layers):
                if uniform_caps[l_idx] > mid_part.min_caps[l_idx] and leftover < mid_reclaimed:
                    uniform_caps[l_idx] -= 1
                    leftover += 1
                    progressed = True
            if not progressed:
                break
    uniform_kl = mid_part.total_kl_cost(uniform_caps)
    kl_reduction_pct = (
        100.0 * (1.0 - mid_snap.predicted_kl_cost / uniform_kl) if uniform_kl > 1e-12 else 0.0
    )

    # Test hysteresis stability under +/- 2k-token oscillation around mid-elastic context
    osc_part = ElasticMemoryPartitioner(profile, hysteresis=hyst)
    osc_part.update(mid_ctx, batch_size=batch_size)
    rebalances_before_osc = osc_part.rebalance_count
    osc_delta = max(512, hyst.reclaim_band_tokens // 2)
    for _ in range(10):
        osc_part.update(max(0, mid_ctx - osc_delta), batch_size=batch_size)
        osc_part.update(min(elastic_max, mid_ctx + (osc_delta // 2)), batch_size=batch_size)
    osc_rebalances = osc_part.rebalance_count - rebalances_before_osc

    shallow_q = max(1, profile.n_layers // 4)
    deep_q = profile.n_layers - shallow_q
    shallow_reclaimed_pct = float(
        100.0 * np.sum(mid_part.base_caps[:shallow_q] - mid_part.caps[:shallow_q]) / max(1, int(np.sum(mid_part.base_caps[:shallow_q])))
    )
    deep_reclaimed_pct = float(
        100.0 * np.sum(mid_part.base_caps[deep_q:] - mid_part.caps[deep_q:]) / max(1, int(np.sum(mid_part.base_caps[deep_q:])))
    )

    return {
        "profile_key": profile.profile_key,
        "hardware_name": profile.hardware_name,
        "model_name": profile.model_name,
        "wired_budget_gib": profile.wired_budget_gib,
        "static_max_context_tokens": static_max,
        "mid_elastic_context_tokens": mid_ctx,
        "elastic_max_context_tokens": elastic_max,
        "context_extension_factor": round(elastic_max / float(max(static_max, 1)), 3),
        "reclaimed_slots_total": final_snap.reclaimed_slots,
        "reclaimed_gib": round(final_snap.reclaimed_gib, 3),
        "mid_reclaimed_gib": round(mid_snap.reclaimed_gib, 3),
        "predicted_kl_cost": round(mid_snap.predicted_kl_cost, 6),
        "predicted_kl_cost_at_max": round(final_snap.predicted_kl_cost, 6),
        "uniform_reclaim_kl_cost": round(uniform_kl, 6),
        "kl_reduction_vs_uniform_pct": round(kl_reduction_pct, 2),
        "shallow_quarter_reclaimed_pct": round(shallow_reclaimed_pct, 2),
        "deep_quarter_reclaimed_pct": round(deep_reclaimed_pct, 2),
        "all_steps_conserved": all(s.conservation_satisfied for s in snaps),
        "oscillation_rebalances": osc_rebalances,
        "initial_caps": tuple(int(c) for c in part.base_caps),
        "final_caps": final_snap.caps,
    }


def simulate_all_elastic_profiles(
    hysteresis: Optional[HysteresisConfig] = None,
    batch_size: int = 1,
) -> Dict[str, Dict[str, object]]:
    """Run ``simulate_elastic_context_scaling`` across all calibrated hardware/model profiles."""
    return {
        key: simulate_elastic_context_scaling(key, hysteresis=hysteresis, batch_size=batch_size)
        for key in ELASTIC_MEMORY_PROFILES
    }


__all__ = [
    "ELASTIC_MEMORY_PROFILES",
    "ElasticMemoryPartitioner",
    "ElasticMemoryProfile",
    "HysteresisConfig",
    "PartitionSnapshot",
    "simulate_all_elastic_profiles",
    "simulate_elastic_context_scaling",
]
