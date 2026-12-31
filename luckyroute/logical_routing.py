"""Optional immutable decision masks. Physical cache contents remain authoritative for I/O."""
from __future__ import annotations

import threading

import numpy as np

from ._omlx_config import _get_mx, _is_mx_array
from ._omlx_runtime import HotRouteRuntime
from .mass_runtime import MassGuardRuntime

FROZEN_LOGICAL_RESIDENTS_BANNER = "[LuckyRoute] frozen logical residents active"


def _make_masks(residents, caps, layers, experts):
    if not isinstance(residents, list) or len(residents) != layers or not caps or len(caps) != layers:
        raise ValueError("logical_residents requires one list and capacity per layer")
    result = np.full((layers, experts), -1, dtype=np.int32)
    for lid, (ids, cap) in enumerate(zip(residents, caps)):
        if type(cap) is not int or not isinstance(ids, list) or len(ids) != cap:
            raise ValueError(f"logical_residents[{lid}] does not match capacity")
        if any(type(e) is not int or not 0 <= e < experts for e in ids):
            raise ValueError(f"logical_residents[{lid}] expert ID not an integer or out of range")
        if len(set(ids)) != cap:
            raise ValueError(f"logical_residents[{lid}] contains duplicate expert ID")
        result[lid, ids] = np.arange(cap, dtype=np.int32)
    result.flags.writeable = False
    return tuple(result)


class _FrozenRouting:
    """Substitute the decision mask in both batched and singleton score hooks.

    oMLX resolves the returned IDs through its own live slot table. No index
    in these masks may be used to access a physical weight buffer.
    """

    def __init__(self, cfg, n_layers, residents, **kwargs):
        if (cfg.mode != "calibrated" or cfg.model_type != "deepseek_v41"
                or cfg.penalty_space != "score" or cfg.score_func != "sqrtsoftplus"
                or not 1 <= cfg.topk <= cfg.n_experts or n_layers <= 0
                or not (cfg.batch_union or cfg.rank_scales or cfg.rank0_scales)
                or (cfg.batch_union and not cfg.causal_batch_union)):
            raise ValueError("logical_residents requires a prefix-safe DeepSeek score profile")
        super().__init__(cfg, n_layers=n_layers, **kwargs)
        if (cfg.adaptive_shift_boost or self.zero_shot_online_enabled or self.entropy_gate_enabled
                or self.elastic_k_enabled or self.clique_prefetch_enabled):
            raise ValueError("logical_residents cannot be combined with dynamic, adaptive, or elastic flags")
        self._logical_slots = _make_masks(residents, self.caps, n_layers, self.n_experts)
        self._logical_local = threading.local()
        self._logical_started = threading.Event()

    def _logical_mask(self, lid, values):
        if not 0 <= lid < self.n_layers:
            raise ValueError("unknown layer")
        if not self._logical_started.is_set():
            self._logical_started.set()
            print(FROZEN_LOGICAL_RESIDENTS_BANNER, flush=True)
        slots = self._logical_slots[lid]
        if not _is_mx_array(values):
            return slots
        local = self._logical_local
        if not hasattr(local, "masks"):
            local.masks = {}
        if lid not in local.masks:
            local.masks[lid] = _get_mx().array(slots)
        return local.masks[lid]

    def effective_bias(self, lid, base_bias, slots_obj):
        return super().effective_bias(lid, base_bias, self._logical_mask(lid, base_bias))

    def route_speculative_batch_union(
        self, lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None
    ):
        if not hasattr(scores, "shape"):
            scores = np.asarray(scores)
        width = (scores.shape[-2] if self._separate_prefixes(scores)
                 else scores.size // self.n_experts)
        threshold = self.cfg.prefill_bypass_threshold
        if width and (not threshold or width <= threshold):
            slot_table = in_ram = self._logical_mask(lid, scores)
            cache_ver = 0  # Immutable for the lifetime of this runtime.
        return super().route_speculative_batch_union(
            lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table
        )


class FrozenHotRuntime(_FrozenRouting, HotRouteRuntime):
    """Score penalty with a fixed set of logical residents."""


class FrozenMassRuntime(_FrozenRouting, MassGuardRuntime):
    """Local TV ceiling with a fixed set of logical residents."""
