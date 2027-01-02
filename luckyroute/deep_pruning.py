"""Opt-in Deep-Layer MoE Top-K Pruning & Real Metal-Skipping Hook for DeepSeek-V4.1.

Why this module exists
----------------------
In oMLX 0.8.10rc1 (`deepseek_v41/decode_moe.py`) and `luckyroute/omlx_accel_0810.py`,
the fused decode MoE Metal kernels (`_UP_NB`, `_UP_NB_MMA`, `_UP_NB_ROUTED`,
`_DOWN_R_NB`, `_UP`, `_DOWN`, `_EXPERTS_UP`, `_EXPERTS_DOWN`) launch a grid sized by
compile-time template parameter ``TOPK``:

- Up kernel grid: ``((NB * TOPK + 1) * 256, INTER // 32, 1)``
- Routed down kernel grid: ``(NB * TOPK * 32, DIM // 4, 1)`` with ``TOPK`` simdgroups.

Zeroing a dropped slot's routing weight (`w = 0.0`, pointing to rank-0) inside a
fixed ``TOPK = 6`` dispatch STILL executes all 6 MXFP4 GEMVs for ``w1``, ``w3``,
and ``w2`` — saving only ~1% GPU time at ``NB = 8``.

However, because ``decode_moe.py`` ALREADY templates ``TOPK`` dynamically from
``config.n_activated_experts``, passing a reduced ``k_eff < 6`` (e.g. ``k_eff = 5``
or ``4``) on low-sensitivity deep layers compiles and dispatches genuinely smaller
Metal grids and fewer simdgroups, cutting per-layer MoE latency by ~12.6% (``K=5``)
to ~26.1% (``K=4``) at ``NB = 8`` on M2 Ultra while renormalizing surviving weights
to preserve exact ``route_scale``.

Modes supported (strictly OFF by default)
-----------------------------------------
1. Fixed-K / multi-stage depth taper (ZERO CPU-GPU sync):
   - ``OMLX_LR_PRUNE_FROM_LAYER=24`` + ``OMLX_LR_PRUNE_K_DEEP=4`` (or ``5``)
   - ``OMLX_LR_PRUNE_SCHEDULE="20:5,28:4"`` (two-stage taper)
   - ``OMLX_LR_PRUNE_TIER=conservative|balanced|moderate|tapered|aggressive``
2. Adaptive weight-ratio tail pruning (exact renormalization + batch-max Metal skip):
   - ``OMLX_LR_PRUNE_MIN_WEIGHT_RATIO=0.12`` (drops tail rank ``r >= k_min`` when
     ``w_r / w_0 < min_weight_ratio`` and dispatches Metal with ``k_batch = max_b(k_b)``).

CLI wrapper (composes with ``omlx_accel_0810`` without modifying it):
    python3 -m luckyroute.deep_pruning serve --model-dir ... --base-path ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
import importlib
import logging
import os
import re
import sys
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_LAYER_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

# Canonical 5-tier DeepSeek-V4.1 (40-layer, base K=6) pruning schedules.
# Each entry maps tier name -> tuple of (from_layer, k_eff) sorted ascending.
PRUNING_TIERS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "conservative": ((28, 5),),
    "balanced": ((24, 5),),
    "moderate": ((24, 4),),
    "tapered": ((20, 5), (28, 4)),
    "aggressive": ((16, 4),),
}

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _parse_bool(raw: Optional[str], default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in _TRUTHY:
        return True
    if low in _FALSY:
        return False
    return default


def parse_stage_schedule(spec: str, base_topk: int = 6) -> Tuple[Tuple[int, int], ...]:
    """Parse ``"20:5,28:4"`` into validated ascending ``((20, 5), (28, 4))`` stages."""
    stages: list[Tuple[int, int]] = []
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid schedule entry {tok!r}; expected LAYER:K (e.g. '20:5,28:4')")
        layer_s, k_s = tok.split(":", 1)
        layer_i = int(layer_s.strip())
        k_i = int(k_s.strip())
        if layer_i < 0:
            raise ValueError(f"Layer index must be >= 0, got {layer_i}")
        if not (1 <= k_i <= base_topk):
            raise ValueError(f"Pruned k must be in [1, {base_topk}], got {k_i}")
        stages.append((layer_i, k_i))
    stages.sort(key=lambda pair: pair[0])
    # Deduplicate identical layer thresholds keeping the last specified entry
    dedup: Dict[int, int] = {}
    for layer_i, k_i in stages:
        dedup[layer_i] = k_i
    return tuple(sorted(dedup.items()))


@dataclass(frozen=True)
class DeepPruningConfig:
    """Configuration for deep-layer MoE top-k pruning (safe default: OFF)."""

    enabled: bool = False
    base_topk: int = 6
    stages: Tuple[Tuple[int, int], ...] = ()
    min_weight_ratio: Optional[float] = None
    adaptive_from_layer: int = 24
    adaptive_k_min: int = 4
    preserve_prefill: bool = True
    prefill_max_nb: int = 16
    tier_name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.base_topk < 1:
            raise ValueError(f"base_topk must be >= 1, got {self.base_topk}")
        for lid, k_val in self.stages:
            if lid < 0:
                raise ValueError(f"Stage layer must be >= 0, got {lid}")
            if not (1 <= k_val <= self.base_topk):
                raise ValueError(f"Stage k={k_val} out of [1, {self.base_topk}]")
        if self.min_weight_ratio is not None:
            if not (0.0 < float(self.min_weight_ratio) < 1.0):
                raise ValueError(
                    f"min_weight_ratio must be in (0, 1), got {self.min_weight_ratio}"
                )
        if not (1 <= self.adaptive_k_min <= self.base_topk):
            raise ValueError(
                f"adaptive_k_min must be in [1, {self.base_topk}], got {self.adaptive_k_min}"
            )

    @classmethod
    def from_tier(
        cls,
        tier: str,
        *,
        base_topk: int = 6,
        preserve_prefill: bool = True,
        prefill_max_nb: int = 16,
        min_weight_ratio: Optional[float] = None,
    ) -> "DeepPruningConfig":
        """Build a validated config from one of the 5 canonical pruning tiers."""
        key = tier.strip().lower()
        if key not in PRUNING_TIERS:
            valid = ", ".join(sorted(PRUNING_TIERS))
            raise ValueError(f"Unknown pruning tier {tier!r}; choose one of: {valid}")
        stages = PRUNING_TIERS[key]
        k_min = min(k for _, k in stages)
        from_l = min(l for l, _ in stages)
        return cls(
            enabled=True,
            base_topk=base_topk,
            stages=stages,
            min_weight_ratio=min_weight_ratio,
            adaptive_from_layer=from_l,
            adaptive_k_min=k_min,
            preserve_prefill=preserve_prefill,
            prefill_max_nb=prefill_max_nb,
            tier_name=key,
        )

    @classmethod
    def from_env(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        base_topk: int = 6,
    ) -> "DeepPruningConfig":
        """Parse pruning configuration from environment variables (OFF by default)."""
        env = os.environ if environ is None else environ
        raw_enabled = env.get("OMLX_LR_PRUNE_ENABLED", "").strip()
        if raw_enabled and not _parse_bool(raw_enabled, False):
            return cls(enabled=False, base_topk=base_topk)

        tier = env.get("OMLX_LR_PRUNE_TIER", "").strip().lower()
        schedule_raw = env.get("OMLX_LR_PRUNE_SCHEDULE", "").strip()
        from_layer_raw = env.get("OMLX_LR_PRUNE_FROM_LAYER", "").strip()
        k_deep_raw = env.get("OMLX_LR_PRUNE_K_DEEP", "").strip()
        ratio_raw = env.get("OMLX_LR_PRUNE_MIN_WEIGHT_RATIO", "").strip()
        preserve_prefill = _parse_bool(env.get("OMLX_LR_PRUNE_PRESERVE_PREFILL"), True)
        prefill_max_nb = int(env.get("OMLX_LR_PRUNE_PREFILL_MAX_NB", "16").strip() or "16")

        has_any_knob = bool(tier or schedule_raw or k_deep_raw or ratio_raw)
        explicit_on = bool(raw_enabled and _parse_bool(raw_enabled, False))
        if not has_any_knob and not explicit_on:
            return cls(enabled=False, base_topk=base_topk)

        min_weight_ratio: Optional[float] = float(ratio_raw) if ratio_raw else None
        from_layer = int(from_layer_raw) if from_layer_raw else 24

        stages: Tuple[Tuple[int, int], ...] = ()
        tier_name: Optional[str] = None
        if schedule_raw:
            stages = parse_stage_schedule(schedule_raw, base_topk=base_topk)
        elif tier:
            base = cls.from_tier(
                tier,
                base_topk=base_topk,
                preserve_prefill=preserve_prefill,
                prefill_max_nb=prefill_max_nb,
                min_weight_ratio=min_weight_ratio,
            )
            return base
        elif k_deep_raw:
            k_deep = int(k_deep_raw)
            if not (1 <= k_deep <= base_topk):
                raise ValueError(f"OMLX_LR_PRUNE_K_DEEP must be in [1, {base_topk}], got {k_deep}")
            if k_deep < base_topk and min_weight_ratio is None:
                stages = ((from_layer, k_deep),)
        elif explicit_on and min_weight_ratio is None:
            # Explicit OMLX_LR_PRUNE_ENABLED=1 with no other knob defaults to balanced (L>=24, k=5)
            stages = ((from_layer, max(1, base_topk - 1)),)

        adaptive_k_min = (
            int(k_deep_raw)
            if k_deep_raw
            else (min((k for _, k in stages), default=max(1, base_topk - 2)))
        )
        adaptive_from = int(from_layer_raw) if from_layer_raw else (
            min((l for l, _ in stages), default=24)
        )

        # If neither fixed stages nor adaptive ratio actually prunes anything, stay disabled
        effective_prune = any(k < base_topk for _, k in stages) or (
            min_weight_ratio is not None and adaptive_k_min < base_topk
        )
        return cls(
            enabled=effective_prune,
            base_topk=base_topk,
            stages=stages,
            min_weight_ratio=min_weight_ratio,
            adaptive_from_layer=adaptive_from,
            adaptive_k_min=adaptive_k_min,
            preserve_prefill=preserve_prefill,
            prefill_max_nb=prefill_max_nb,
            tier_name=tier_name,
        )

    def k_for_layer(self, lid: Optional[int], base_topk: Optional[int] = None) -> int:
        """Return target fixed top-k for layer ``lid`` (returns ``base_topk`` if unpruned)."""
        k_base = int(self.base_topk if base_topk is None else base_topk)
        if not self.enabled or lid is None:
            return k_base
        k_eff = k_base
        for from_l, k_stage in self.stages:
            if lid >= from_l:
                k_eff = min(k_base, int(k_stage))
        return max(1, k_eff)

    def is_adaptive_layer(self, lid: Optional[int]) -> bool:
        """Return True if adaptive weight-ratio tail pruning applies to layer ``lid``."""
        return (
            self.enabled
            and self.min_weight_ratio is not None
            and lid is not None
            and int(lid) >= int(self.adaptive_from_layer)
        )

    def k_min_for_layer(self, lid: Optional[int], base_topk: Optional[int] = None) -> int:
        """Return minimum active experts permitted on layer ``lid``."""
        k_base = int(self.base_topk if base_topk is None else base_topk)
        if not self.enabled or lid is None:
            return k_base
        fixed_k = self.k_for_layer(lid, k_base)
        if self.is_adaptive_layer(lid):
            return min(fixed_k, max(1, int(self.adaptive_k_min)))
        return fixed_k

    def schedule_by_layer(self, n_layers: int = 40) -> list[int]:
        """Return per-layer effective k_target vector of length ``n_layers``."""
        return [self.k_for_layer(lid) for lid in range(n_layers)]

    def describe(self) -> str:
        if not self.enabled:
            return "disabled"
        parts = []
        if self.tier_name:
            parts.append(f"tier={self.tier_name}")
        if self.stages:
            s_txt = ",".join(f"L>={l}:k={k}" for l, k in self.stages)
            parts.append(f"stages=[{s_txt}]")
        if self.min_weight_ratio is not None:
            parts.append(
                f"adaptive(L>={self.adaptive_from_layer},k_min={self.adaptive_k_min},ratio<{self.min_weight_ratio:.3f})"
            )
        parts.append(f"preserve_prefill={self.preserve_prefill}")
        return " ".join(parts)


@dataclass
class DeepPruningStats:
    """Thread-safe lightweight telemetry for live pruning verification."""

    total_calls: int = 0
    pruned_calls: int = 0
    total_baseline_slots: int = 0
    total_executed_slots: int = 0
    k_histogram: Dict[int, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, nb: int, base_topk: int, k_executed: int) -> None:
        with self._lock:
            self.total_calls += 1
            if k_executed < base_topk:
                self.pruned_calls += 1
            self.total_baseline_slots += int(nb) * int(base_topk)
            self.total_executed_slots += int(nb) * int(k_executed)
            self.k_histogram[int(k_executed)] = self.k_histogram.get(int(k_executed), 0) + 1

    def reset(self) -> None:
        with self._lock:
            self.total_calls = 0
            self.pruned_calls = 0
            self.total_baseline_slots = 0
            self.total_executed_slots = 0
            self.k_histogram.clear()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            skipped = max(0, self.total_baseline_slots - self.total_executed_slots)
            skip_pct = (
                (skipped / self.total_baseline_slots * 100.0)
                if self.total_baseline_slots > 0
                else 0.0
            )
            return {
                "total_calls": self.total_calls,
                "pruned_calls": self.pruned_calls,
                "total_baseline_slots": self.total_baseline_slots,
                "total_executed_slots": self.total_executed_slots,
                "skipped_slots": skipped,
                "slot_skip_pct": round(skip_pct, 3),
                "k_histogram": dict(sorted(self.k_histogram.items())),
            }


class _PrunedConfigProxy:
    """Zero-copy proxy overriding ``n_activated_experts`` for Metal ``TOPK`` specialization."""

    __slots__ = ("_base", "n_activated_experts")

    def __init__(self, base: Any, k_eff: int) -> None:
        self._base = base
        self.n_activated_experts = int(k_eff)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


_PROXY_CACHE: Dict[Tuple[int, int], Tuple[Any, _PrunedConfigProxy]] = {}


def _get_config_proxy(config: Any, k_eff: int) -> _PrunedConfigProxy:
    key = (id(config), int(k_eff))
    hit = _PROXY_CACHE.get(key)
    if hit is not None and hit[0] is config:
        return hit[1]
    proxy = _PrunedConfigProxy(config, k_eff)
    if len(_PROXY_CACHE) > 256:
        _PROXY_CACHE.clear()
    _PROXY_CACHE[key] = (config, proxy)
    return proxy


def resolve_moe_layer_id(moe: Any) -> Optional[int]:
    """Extract 0-indexed layer id from an oMLX ``MoE`` or ``Gate`` module."""
    for attr in ("_lr_layer_id", "_layer", "_hr_lid", "_layer_id"):
        val = getattr(moe, attr, None)
        if isinstance(val, int):
            return val
    gate = getattr(moe, "gate", None)
    if gate is not None:
        for attr in ("_lr_layer_id", "_hr_lid", "_layer", "_layer_id"):
            val = getattr(gate, attr, None)
            if isinstance(val, int):
                return val
    experts = getattr(moe, "experts", None)
    slots = getattr(experts, "slots", None) if experts is not None else None
    if slots is not None:
        lid = getattr(slots, "_layer_id", None)
        if isinstance(lid, int):
            return lid
        prefix = getattr(slots, "prefix", None)
        if isinstance(prefix, str):
            m = _LAYER_PREFIX_RE.search(prefix)
            if m:
                return int(m.group(1))
    return None


def prune_topk_weights_numpy(
    scores: np.ndarray,
    bias: Optional[np.ndarray],
    *,
    topk: int = 6,
    k_target: int = 6,
    route_scale: float = 2.5,
    min_weight_ratio: Optional[float] = None,
    k_min: int = 4,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Reference NumPy deep-layer pruning with exact weight renormalization.

    Args:
        scores: Unbiased gate scores ``[..., NE]`` float32.
        bias: Optional routing bias ``[NE]`` or broadcastable float32.
        topk: Model baseline ``n_activated_experts`` (6 for DeepSeek-V4.1).
        k_target: Upper cap on active experts for this layer (``<= topk``).
        route_scale: Scaling factor preserved after renormalization.
        min_weight_ratio: Optional adaptive tail ratio ``w_r / w_0`` below which
            tail ranks ``r >= k_min`` are dropped.
        k_min: Minimum surviving experts per token in adaptive mode.
        norm_topk_prob: Whether to renormalize active weights to sum to ``route_scale``.

    Returns:
        ``(indices [..., k_dispatch] uint32, weights [..., k_dispatch] float32, k_dispatch)``
        where ``k_dispatch <= k_target <= topk`` is the exact Metal dispatch width.
    """
    sc = np.asarray(scores, dtype=np.float32)
    orig_prefix = sc.shape[:-1]
    ne = int(sc.shape[-1])
    sc_2d = sc.reshape(-1, ne)
    nb = int(sc_2d.shape[0])

    eff = sc_2d if bias is None else (sc_2d + np.asarray(bias, dtype=np.float32))
    k_cap = max(1, min(int(k_target), int(topk), ne))
    k_floor = max(1, min(int(k_min), k_cap))

    # Stable descending order matches decode_moe topk_select (ties -> lower index)
    order = np.argsort(-eff, axis=-1, kind="stable")[:, :k_cap].astype(np.uint32)
    raw_w = np.take_along_axis(sc_2d, order.astype(np.int64), axis=-1)

    if min_weight_ratio is None or k_floor >= k_cap:
        if norm_topk_prob and k_cap > 1:
            denom = np.sum(raw_w, axis=-1, keepdims=True) + np.float32(1e-20)
            weights = (raw_w / denom * np.float32(route_scale)).astype(np.float32)
        else:
            weights = (raw_w * np.float32(route_scale)).astype(np.float32)
        return order.reshape(*orig_prefix, k_cap), weights.reshape(*orig_prefix, k_cap), k_cap

    # Adaptive tail pruning: drop ranks r >= k_floor whose w_r / w_0 < min_weight_ratio.
    # Ranks are checked sequentially from the tail (or any rank >= k_floor) and compacted
    # to the left so k_dispatch = max_b(active_count[b]) shrinks the Metal grid cleanly.
    w0 = np.maximum(raw_w[:, 0:1], np.float32(1e-20))
    ratios = raw_w / w0
    keep = np.ones((nb, k_cap), dtype=bool)
    keep[:, k_floor:] = ratios[:, k_floor:] >= np.float32(min_weight_ratio)

    active_counts = np.sum(keep, axis=-1)
    k_dispatch = max(k_floor, int(np.max(active_counts)))

    out_idx = np.empty((nb, k_dispatch), dtype=np.uint32)
    out_raw = np.zeros((nb, k_dispatch), dtype=np.float32)
    for b in range(nb):
        kept_pos = np.flatnonzero(keep[b])
        n_keep = int(kept_pos.size)
        out_idx[b, :n_keep] = order[b, kept_pos]
        out_raw[b, :n_keep] = raw_w[b, kept_pos]
        if n_keep < k_dispatch:
            # Point padded slots to rank-0 (already active/resident) with weight 0.0
            out_idx[b, n_keep:] = out_idx[b, 0]
            out_raw[b, n_keep:] = np.float32(0.0)

    if norm_topk_prob and k_dispatch > 1:
        denom = np.sum(out_raw, axis=-1, keepdims=True) + np.float32(1e-20)
        out_w = (out_raw / denom * np.float32(route_scale)).astype(np.float32)
    else:
        out_w = (out_raw * np.float32(route_scale)).astype(np.float32)

    return out_idx.reshape(*orig_prefix, k_dispatch), out_w.reshape(*orig_prefix, k_dispatch), k_dispatch


def prune_topk_weights_mlx(
    mx: Any,
    scores: Any,
    bias: Optional[Any],
    *,
    topk: int = 6,
    k_target: int = 6,
    route_scale: float = 2.5,
    min_weight_ratio: Optional[float] = None,
    k_min: int = 4,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any, int]:
    """MLX GPU deep-layer pruning with exact weight renormalization & real ``k_dispatch``."""
    orig_prefix = tuple(scores.shape[:-1])
    ne = int(scores.shape[-1])
    sc_2d = scores.astype(mx.float32).reshape(-1, ne)
    eff = sc_2d if bias is None else (sc_2d + bias.astype(mx.float32))

    k_cap = max(1, min(int(k_target), int(topk), ne))
    k_floor = max(1, min(int(k_min), k_cap))

    idx_top = mx.argsort(-eff, axis=-1)[..., :k_cap].astype(mx.uint32)
    raw_w = mx.take_along_axis(sc_2d, idx_top.astype(mx.int32), axis=-1)

    if min_weight_ratio is None or k_floor >= k_cap:
        if norm_topk_prob and k_cap > 1:
            w = raw_w / (mx.sum(raw_w, axis=-1, keepdims=True) + 1e-20) * float(route_scale)
        else:
            w = raw_w * float(route_scale)
        return (
            idx_top.reshape(*orig_prefix, k_cap),
            w.astype(mx.float32).reshape(*orig_prefix, k_cap),
            k_cap,
        )

    # Adaptive tail pruning with left-compaction and batch-max Metal dispatch width.
    w0 = mx.maximum(raw_w[:, 0:1], mx.array(1e-20, dtype=mx.float32))
    ratios = raw_w / w0
    rank_idx = mx.arange(k_cap, dtype=mx.int32)[None, :]
    keep = (rank_idx < k_floor) | (ratios >= float(min_weight_ratio))

    active_counts = mx.sum(keep.astype(mx.int32), axis=-1)
    k_dispatch = max(k_floor, int(mx.max(active_counts).item()))

    # Compact kept experts to the left while preserving original rank order:
    # sort key = (0 if kept else 1) * k_cap + rank_idx.
    compact_key = mx.where(keep, rank_idx, rank_idx + k_cap)
    perm = mx.argsort(compact_key, axis=-1)[:, :k_dispatch]

    comp_idx = mx.take_along_axis(idx_top, perm, axis=-1)
    comp_keep = mx.take_along_axis(keep, perm, axis=-1)
    comp_raw = mx.where(comp_keep, mx.take_along_axis(raw_w, perm, axis=-1), mx.array(0.0, dtype=mx.float32))

    # Point padded inactive slots (when batch has mixed active_counts) to rank-0 with w=0.0
    rank0_idx = comp_idx[:, 0:1]
    out_idx = mx.where(comp_keep, comp_idx, mx.broadcast_to(rank0_idx, comp_idx.shape))

    if norm_topk_prob and k_dispatch > 1:
        out_w = comp_raw / (mx.sum(comp_raw, axis=-1, keepdims=True) + 1e-20) * float(route_scale)
    else:
        out_w = comp_raw * float(route_scale)

    return (
        out_idx.astype(mx.uint32).reshape(*orig_prefix, k_dispatch),
        out_w.astype(mx.float32).reshape(*orig_prefix, k_dispatch),
        k_dispatch,
    )


def _build_slot_up_source_local(src: str) -> str:
    """Convert oMLX ``_UP_NB`` / ``_UP_NB_MMA`` / ``_UP_NB_ROUTED`` to accept pre-routed slots & weights."""
    out = []
    replaced = False
    skipping_topk = False
    for line in src.splitlines():
        stripped = line.strip()
        if not replaced and stripped.startswith("const device float* sc_b = scores + b * NE;"):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}const uint e = uint(in_slots[b * TOPK + slot]);")
            out.append(f"{indent}const float rw = in_w[b * TOPK + slot];")
            replaced = True
            skipping_topk = True
            continue
        if skipping_topk:
            if stripped == "const uint e = uint(chosen[slot]);":
                skipping_topk = False
            continue
        out.append(line)
    if not replaced or skipping_topk:
        raise RuntimeError("Unexpected decode_moe _UP kernel source layout")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Global Runtime Patch State & Hook Installer
# ---------------------------------------------------------------------------

_ACTIVE_CONFIG: DeepPruningConfig = DeepPruningConfig(enabled=False)
_STATS = DeepPruningStats()
_PATCH_ORIGINALS: Dict[str, Any] = {}
_PATCH_LOCK = threading.Lock()


def get_active_pruning_config() -> DeepPruningConfig:
    return _ACTIVE_CONFIG


def set_active_pruning_config(cfg: Optional[DeepPruningConfig]) -> DeepPruningConfig:
    """Update the live pruning config (useful for single-load multi-tier evaluation)."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg if cfg is not None else DeepPruningConfig(enabled=False)
    return _ACTIVE_CONFIG


def get_pruning_stats() -> DeepPruningStats:
    return _STATS


def _load_omlx_v41_modules(
    decode_moe_mod: Optional[Any] = None,
    language_mod: Optional[Any] = None,
) -> Tuple[Optional[Any], Optional[Any]]:
    dm = decode_moe_mod
    lm = language_mod
    if dm is None:
        for name in ("omlx.patches.deepseek_v41.decode_moe", "deepseek_v41.decode_moe"):
            try:
                dm = importlib.import_module(name)
                break
            except Exception:
                continue
    if lm is None:
        for name in ("omlx.patches.deepseek_v41.language", "deepseek_v41.language"):
            try:
                lm = importlib.import_module(name)
                break
            except Exception:
                continue
    return dm, lm


def _dispatch_adaptive_decode_moe_parts(
    decode_moe: Any,
    moe: Any,
    x: Any,
    config: Any,
    cfg: DeepPruningConfig,
    lid: int,
    *,
    mma: Any = None,
    xq: Any = None,
    normed: Any = None,
    own_xq: Any = None,
    beside: Any = (),
    orig_parts: Any,
) -> Any:
    """Adaptive weight-ratio pruning with true ``TOPK = k_batch`` Metal dispatch."""
    mx = getattr(decode_moe, "mx", None)
    if mx is None:
        return orig_parts(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

    nb = int(x.shape[0])
    dim = int(config.dim)
    inter = int(config.moe_inter_dim)
    ne = int(config.n_routed_experts)
    base_topk = int(config.n_activated_experts)
    k_target = cfg.k_for_layer(lid, base_topk)
    k_min = cfg.k_min_for_layer(lid, base_topk)

    # Check if we have decode_moe's Metal building blocks; if not (e.g. mock/non-GPU),
    # fall back cleanly to proxied orig_parts at k_target.
    if not all(hasattr(decode_moe, a) for a in ("_gate", "_formats", "_kernels_nb", "_UP_NB", "_UP_NB_MMA")):
        proxy = _get_config_proxy(config, k_target)
        _STATS.record(nb, base_topk, k_target)
        return orig_parts(moe, x, proxy, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

    slots = getattr(getattr(moe, "experts", None), "slots", None)
    e = slots.expert if slots is not None else moe.experts
    s = moe.shared_experts
    formats = decode_moe._formats(moe)
    use_mma_flag = (decode_moe.use_mma(nb) if mma is None else bool(mma)) and all(
        f is not None and f[0] in ("mxfp8", "affine") for f in formats[3:]
    )
    rot_x, rot_h = decode_moe._oqh_io(formats)

    scores, xq_all = decode_moe._gate(moe, x, config)
    bias = moe.gate.routing_bias() if hasattr(moe.gate, "routing_bias") else getattr(moe.gate, "bias", None)
    idx_2d, w_2d, k_batch = prune_topk_weights_mlx(
        mx,
        scores.reshape(nb, ne),
        bias,
        topk=base_topk,
        k_target=k_target,
        route_scale=float(getattr(config, "route_scale", 2.5)),
        min_weight_ratio=cfg.min_weight_ratio,
        k_min=k_min,
        norm_topk_prob=bool(getattr(config, "norm_topk_prob", True)),
    )
    _STATS.record(nb, base_topk, k_batch)

    slot_idx = (
        slots.route(idx_2d).reshape(-1).astype(mx.int32)
        if slots is not None
        else idx_2d.reshape(-1).astype(mx.int32)
    )
    w_flat = w_2d.reshape(-1).astype(mx.float32)
    lim = decode_moe._const((float(getattr(config, "swiglu_limit", 0.0)),))

    @cache
    def _adaptive_up_kernel(use_mma_k: bool, fmts: Any) -> Any:
        raw_src = decode_moe._UP_NB_MMA if use_mma_k else decode_moe._UP_NB
        slot_src = _build_slot_up_source_local(raw_src)
        header = decode_moe.format_macros(zip(decode_moe._ROLES, fmts)) + decode_moe._HEADER
        tag = decode_moe.format_tag(fmts)
        rx, rh = decode_moe._oqh_io(fmts)
        up_inputs = [
            "in_slots", "in_w", "limit", "xq",
            "w1", "s1p", "b1p", "w3", "s3p", "b3p",
            "sw1", "ss1", "sb1", "sw3", "ss3", "sb3",
        ] + ["xr"] * rx
        up_outputs = ["hq", "hqs"] + ["hb"] * rh
        return mx.fast.metal_kernel(
            name=f"lr_prune_up_nb_{'mma_' if use_mma_k else ''}{tag}",
            input_names=up_inputs,
            output_names=up_outputs,
            source=slot_src,
            header=header,
        )

    # Cache kernel factory on decode_moe so it isn't recompiled across calls
    factory = getattr(decode_moe, "_lr_prune_adaptive_up_factory", None)
    if factory is None:
        factory = _adaptive_up_kernel
        setattr(decode_moe, "_lr_prune_adaptive_up_factory", factory)

    _, down_r, down_s = decode_moe._kernels_nb(use_mma_flag, formats)
    up_k = factory(use_mma_flag, formats)

    hq, hqs, *hb = up_k(
        inputs=[
            slot_idx, w_flat, lim, xq_all,
            *decode_moe._parts(e.w1), *decode_moe._parts(e.w3),
            *decode_moe._parts(s.w1), *decode_moe._parts(s.w3),
        ] + ([e.w1.rotate(x)] if rot_x else []),
        template=[("TOPK", k_batch), ("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=((nb * k_batch + 1) * 256, inter // 32, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * k_batch * inter,), (nb * inter,)] + [(nb * k_batch * inter,)] * rot_h,
        output_dtypes=[mx.float32, mx.float32] + [mx.bfloat16] * rot_h,
    )
    partial = down_r(
        inputs=[hq, slot_idx, *decode_moe._parts(e.w2)]
        + [e.w2.rotate(h.reshape(nb * k_batch, inter)) for h in hb],
        template=[("TOPK", k_batch), ("DIM", dim), ("INTER", inter)],
        grid=(nb * k_batch * 32, dim // 4, 1),
        threadgroup=(k_batch * 32, 1, 1),
        output_shapes=[(nb * dim,)],
        output_dtypes=[mx.float32],
    )[0]
    out = down_s(
        inputs=[hqs, partial, *decode_moe._parts(s.w2)],
        template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=(dim // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nb, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(nb, dim), None, idx_2d.reshape(nb, k_batch), w_2d.reshape(nb, k_batch)


def install_deep_pruning_patch(
    cfg: Optional[DeepPruningConfig] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    decode_moe_mod: Optional[Any] = None,
    language_mod: Optional[Any] = None,
    force_install_hooks: bool = False,
) -> Dict[str, Any]:
    """Install opt-in deep-layer top-k pruning hooks into oMLX 0.8.10rc1.

    Safe default: if ``cfg`` is omitted and no ``OMLX_LR_PRUNE_*`` env vars are
    active, returns immediately with ``{"installed": False, "enabled": False}``
    without mutating any oMLX module.

    Pass ``force_install_hooks=True`` only for single-load multi-tier benchmark
    harnesses that toggle ``set_active_pruning_config()`` dynamically.
    """
    resolved = cfg if cfg is not None else DeepPruningConfig.from_env(environ)
    if not resolved.enabled and not force_install_hooks:
        return {
            "installed": False,
            "enabled": False,
            "description": "disabled",
            "hooks": [],
        }

    with _PATCH_LOCK:
        set_active_pruning_config(resolved)
        dm, lm = _load_omlx_v41_modules(decode_moe_mod, language_mod)
        hooks: list[str] = []

        # 1. Stamp layer IDs on MoE and Gate during init (for full-RAM models)
        #    and on MoE.__call__ (for already-loaded offloaded models)
        if lm is not None:
            moe_cls = getattr(lm, "MoE", None)
            if moe_cls is not None:
                orig_moe_init = getattr(moe_cls, "__init__", None)
                if callable(orig_moe_init) and not getattr(orig_moe_init, "_lr_prune_wrapped", False):
                    _PATCH_ORIGINALS["moe_init"] = (moe_cls, orig_moe_init)

                    def _wrapped_moe_init(self: Any, c: Any, layer: Any = None, *args: Any, **kwargs: Any) -> None:
                        orig_moe_init(self, c, layer, *args, **kwargs)
                        if isinstance(layer, int):
                            object.__setattr__(self, "_lr_layer_id", layer)
                            gate = getattr(self, "gate", None)
                            if gate is not None:
                                object.__setattr__(gate, "_lr_layer_id", layer)

                    setattr(_wrapped_moe_init, "_lr_prune_wrapped", True)
                    moe_cls.__init__ = _wrapped_moe_init
                hooks.append("MoE.__init__")

                orig_moe_call = getattr(moe_cls, "__call__", None)
                if callable(orig_moe_call) and not getattr(orig_moe_call, "_lr_prune_wrapped", False):
                    _PATCH_ORIGINALS["moe_call"] = (moe_cls, orig_moe_call)

                    def _wrapped_moe_call(self: Any, *args: Any, **kwargs: Any) -> Any:
                        gate = getattr(self, "gate", None)
                        if gate is not None and getattr(gate, "_lr_layer_id", None) is None:
                            lid = resolve_moe_layer_id(self)
                            if lid is not None:
                                object.__setattr__(self, "_lr_layer_id", lid)
                                object.__setattr__(gate, "_lr_layer_id", lid)
                        return orig_moe_call(self, *args, **kwargs)

                    setattr(_wrapped_moe_call, "_lr_prune_wrapped", True)
                    moe_cls.__call__ = _wrapped_moe_call
                    hooks.append("MoE.__call__")

            # 2. Wrap Gate.__call__ (prefill / fallback / teacher-forcing PPL path)
            gate_cls = getattr(lm, "Gate", None)
            if gate_cls is not None:
                orig_gate_call = getattr(gate_cls, "__call__", None)
                if callable(orig_gate_call) and not getattr(orig_gate_call, "_lr_prune_wrapped", False):
                    _PATCH_ORIGINALS["gate_call"] = (gate_cls, orig_gate_call)

                    def _wrapped_gate_call(
                        self: Any,
                        x: Any,
                        image_mask: Any = None,
                        sequence_start: bool = False,
                    ) -> Tuple[Any, Any]:
                        cur = _ACTIVE_CONFIG
                        if not cur.enabled:
                            return orig_gate_call(self, x, image_mask, sequence_start)
                        lid = resolve_moe_layer_id(self)
                        c = getattr(self, "_config", None)
                        if lid is None or c is None:
                            return orig_gate_call(self, x, image_mask, sequence_start)
                        base_k = int(getattr(c, "n_activated_experts", cur.base_topk))
                        k_target = cur.k_for_layer(lid, base_k)
                        is_adapt = cur.is_adaptive_layer(lid)
                        if k_target >= base_k and not is_adapt:
                            return orig_gate_call(self, x, image_mask, sequence_start)

                        # Respect prefill preservation when configured
                        n_tok = int(x.size // x.shape[-1]) if getattr(x, "ndim", 0) >= 2 else 1
                        if cur.preserve_prefill and n_tok > cur.prefill_max_nb:
                            return orig_gate_call(self, x, image_mask, sequence_start)

                        idx_full, w_full = orig_gate_call(self, x, image_mask, sequence_start)
                        # orig_gate_call returns idx_full sorted descending by (scores + bias)
                        # and w_full = raw_scores / sum(raw_scores) * route_scale.
                        # Reconstruct relative weights directly from w_full (exact up to float32 scaling)!
                        import mlx.core as mx  # lazy import

                        r_scale = float(getattr(c, "route_scale", 2.5))
                        norm_topk = bool(getattr(c, "norm_topk_prob", True))

                        if not is_adapt:
                            idx_p = idx_full[..., :k_target]
                            w_p = w_full[..., :k_target].astype(mx.float32)
                            if norm_topk and k_target > 1:
                                w_p = w_p / (mx.sum(w_p, axis=-1, keepdims=True) + 1e-20) * r_scale
                            _STATS.record(n_tok, base_k, k_target)
                            return idx_p, w_p

                        # Adaptive tail pruning directly on the sorted top-k_target weights
                        idx_cap = idx_full[..., :k_target]
                        w_cap = w_full[..., :k_target].astype(mx.float32)
                        orig_prefix = tuple(idx_cap.shape[:-1])
                        idx_2d = idx_cap.reshape(-1, k_target)
                        w_2d = w_cap.reshape(-1, k_target)
                        k_floor = cur.k_min_for_layer(lid, base_k)
                        w0 = mx.maximum(w_2d[:, 0:1], mx.array(1e-20, dtype=mx.float32))
                        ratios = w_2d / w0
                        rank_idx = mx.arange(k_target, dtype=mx.int32)[None, :]
                        keep = (rank_idx < k_floor) | (ratios >= float(cur.min_weight_ratio))
                        k_disp = max(k_floor, int(mx.max(mx.sum(keep.astype(mx.int32), axis=-1)).item()))
                        compact_key = mx.where(keep, rank_idx, rank_idx + k_target)
                        perm = mx.argsort(compact_key, axis=-1)[:, :k_disp]
                        comp_idx = mx.take_along_axis(idx_2d, perm, axis=-1)
                        comp_keep = mx.take_along_axis(keep, perm, axis=-1)
                        comp_w = mx.where(comp_keep, mx.take_along_axis(w_2d, perm, axis=-1), mx.array(0.0, dtype=mx.float32))
                        rank0 = comp_idx[:, 0:1]
                        out_idx = mx.where(comp_keep, comp_idx, mx.broadcast_to(rank0, comp_idx.shape))
                        if norm_topk and k_disp > 1:
                            out_w = comp_w / (mx.sum(comp_w, axis=-1, keepdims=True) + 1e-20) * r_scale
                        else:
                            out_w = comp_w
                        _STATS.record(n_tok, base_k, k_disp)
                        return (
                            out_idx.reshape(*orig_prefix, k_disp),
                            out_w.astype(mx.float32).reshape(*orig_prefix, k_disp),
                        )

                    setattr(_wrapped_gate_call, "_lr_prune_wrapped", True)
                    gate_cls.__call__ = _wrapped_gate_call
                hooks.append("Gate.__call__")

        # 3. Wrap decode_moe.decode_moe_parts and fused_decode_moe (true Metal TOPK skipping!)
        if dm is not None:
            orig_parts = getattr(dm, "decode_moe_parts", None)
            if callable(orig_parts) and not getattr(orig_parts, "_lr_prune_wrapped", False):
                _PATCH_ORIGINALS["decode_moe_parts"] = (dm, orig_parts)

                def _wrapped_decode_moe_parts(
                    moe: Any,
                    x: Any,
                    config: Any,
                    mma: Any = None,
                    xq: Any = None,
                    normed: Any = None,
                    own_xq: Any = None,
                    beside: Any = (),
                ) -> Any:
                    cur = _ACTIVE_CONFIG
                    if not cur.enabled:
                        return orig_parts(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

                    nb = int(x.shape[0])
                    base_k = int(getattr(config, "n_activated_experts", cur.base_topk))
                    lid = resolve_moe_layer_id(moe)
                    if lid is not None:
                        if getattr(moe, "_lr_layer_id", None) is None:
                            try:
                                object.__setattr__(moe, "_lr_layer_id", lid)
                            except Exception:
                                pass
                        gate = getattr(moe, "gate", None)
                        if gate is not None and getattr(gate, "_lr_layer_id", None) is None:
                            try:
                                object.__setattr__(gate, "_lr_layer_id", lid)
                            except Exception:
                                pass
                    if lid is None or (cur.preserve_prefill and nb > cur.prefill_max_nb):
                        _STATS.record(nb, base_k, base_k)
                        return orig_parts(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

                    if cur.is_adaptive_layer(lid):
                        return _dispatch_adaptive_decode_moe_parts(
                            dm,
                            moe,
                            x,
                            config,
                            cur,
                            lid,
                            mma=mma,
                            xq=xq,
                            normed=normed,
                            own_xq=own_xq,
                            beside=beside,
                            orig_parts=orig_parts,
                        )

                    k_eff = cur.k_for_layer(lid, base_k)
                    _STATS.record(nb, base_k, k_eff)
                    if k_eff < base_k:
                        proxy_cfg = _get_config_proxy(config, k_eff)
                        return orig_parts(
                            moe, x, proxy_cfg, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside
                        )
                    return orig_parts(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

                setattr(_wrapped_decode_moe_parts, "_lr_prune_wrapped", True)
                dm.decode_moe_parts = _wrapped_decode_moe_parts
            hooks.append("decode_moe.decode_moe_parts")

            orig_fused = getattr(dm, "fused_decode_moe", None)
            if callable(orig_fused) and not getattr(orig_fused, "_lr_prune_wrapped", False):
                _PATCH_ORIGINALS["fused_decode_moe"] = (dm, orig_fused)

                def _wrapped_fused_decode_moe(moe: Any, x: Any, config: Any) -> Any:
                    cur = _ACTIVE_CONFIG
                    if not cur.enabled:
                        return orig_fused(moe, x, config)
                    base_k = int(getattr(config, "n_activated_experts", cur.base_topk))
                    lid = resolve_moe_layer_id(moe)
                    if lid is None:
                        _STATS.record(1, base_k, base_k)
                        return orig_fused(moe, x, config)
                    if cur.is_adaptive_layer(lid):
                        out, routed, idx, w = dm.decode_moe_parts(moe, x.reshape(1, -1), config, mma=False)
                        combined = dm.whole_output(out, routed) if hasattr(dm, "whole_output") else out
                        return combined.reshape(x.shape), idx.reshape(-1), w.reshape(-1)
                    k_eff = cur.k_for_layer(lid, base_k)
                    _STATS.record(1, base_k, k_eff)
                    if k_eff < base_k:
                        return orig_fused(moe, x, _get_config_proxy(config, k_eff))
                    return orig_fused(moe, x, config)

                setattr(_wrapped_fused_decode_moe, "_lr_prune_wrapped", True)
                dm.fused_decode_moe = _wrapped_fused_decode_moe
            hooks.append("decode_moe.fused_decode_moe")

        if resolved.enabled:
            logger.info("DEEP_PRUNING_PATCH_ACTIVE: %s hooks=%s", resolved.describe(), hooks)
        return {
            "installed": bool(hooks),
            "enabled": resolved.enabled,
            "description": resolved.describe(),
            "hooks": hooks,
        }


def uninstall_deep_pruning_patch() -> None:
    """Restore any patched oMLX attributes and disable deep pruning."""
    with _PATCH_LOCK:
        set_active_pruning_config(DeepPruningConfig(enabled=False))
        if "moe_init" in _PATCH_ORIGINALS:
            cls, orig = _PATCH_ORIGINALS.pop("moe_init")
            cls.__init__ = orig
        if "moe_call" in _PATCH_ORIGINALS:
            cls, orig = _PATCH_ORIGINALS.pop("moe_call")
            cls.__call__ = orig
        if "gate_call" in _PATCH_ORIGINALS:
            cls, orig = _PATCH_ORIGINALS.pop("gate_call")
            cls.__call__ = orig
        if "decode_moe_parts" in _PATCH_ORIGINALS:
            mod, orig = _PATCH_ORIGINALS.pop("decode_moe_parts")
            mod.decode_moe_parts = orig
        if "fused_decode_moe" in _PATCH_ORIGINALS:
            mod, orig = _PATCH_ORIGINALS.pop("fused_decode_moe")
            mod.fused_decode_moe = orig
        _PROXY_CACHE.clear()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Composable CLI launcher: installs omlx_accel_0810 + opt-in deep pruning, then serves."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--check-config":
        cfg = DeepPruningConfig.from_env()
        print(f"deep_pruning: enabled={cfg.enabled} {cfg.describe()}")
        if cfg.enabled:
            print(f"schedule_40L: {cfg.schedule_by_layer(40)}")
        return 0

    from luckyroute import omlx_accel_0810

    omlx_accel_0810.install_patches()
    status = install_deep_pruning_patch()
    logger.info("deep_pruning startup status: %s", status)
    return int(omlx_accel_0810.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
