"""Opt-in TV-limited routing for DeepSeek score gates on ordered streams."""
from __future__ import annotations

import math
import threading

import numpy as np

from . import mass_guard
from ._omlx_config import _get_mx, _is_mx_array
from ._omlx_runtime import HotRouteRuntime


class MassGuardRuntime(HotRouteRuntime):
    """Replace the proposal rule. The regular penalties never compose with TV."""

    def __init__(self, cfg, n_layers, threshold, *, paid=False, uniform=False):
        if type(paid) is not bool:
            raise ValueError("expected a boolean for credit_paid")
        if type(uniform) is not bool or (uniform and paid):
            raise ValueError("uniform recovery cannot be combined with credit_paid")
        self.uniform = uniform
        self.paid = paid
        limits = threshold if isinstance(threshold, (tuple, list)) else [threshold] * n_layers
        if (len(limits) != n_layers or n_layers <= 0
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       or v < 0 or (not uniform and v >= 1) for v in limits)):
            if uniform:
                raise ValueError("expected a nonnegative uniform penalty per layer")
            raise ValueError("expected a TV ceiling in [0,1) for each layer")
        if (cfg.mode != "calibrated" or cfg.model_type != "deepseek_v41"
                or cfg.penalty_space != "score" or cfg.score_func != "sqrtsoftplus"
                or not 1 <= cfg.topk <= min(16, cfg.n_experts) or cfg.n_experts > 1024
                or not cfg.batch_union or not cfg.causal_batch_union
                or not 1 <= cfg.prefill_bypass_threshold <= 16
                or any(cfg.deltas or ()) or cfg.redundancy_alpha != 0
                or cfg.rank_scales or cfg.rank0_scales or cfg.adaptive_shift_boost):
            raise ValueError("requires a causal score-based profile without other penalties")
        self.limits = tuple(float(v) for v in limits)
        self._params = {}
        super().__init__(cfg, n_layers=n_layers)
        if self.elastic_k_enabled or self.entropy_gate_enabled or self.zero_shot_online_enabled:
            raise ValueError("restricted recovery cannot be combined with other routing rules")

    def route_speculative_batch_union(
        self, lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None
    ):
        if not 0 <= lid < self.n_layers or topk != self.topk:
            raise ValueError("unexpected layer or number of experts")
        if self._separate_prefixes(scores):
            return self._route_sequences(
                scores, lambda seq: self.route_speculative_batch_union(
                    lid, seq, base_bias, in_ram, topk, route_scale, cache_ver, slot_table
                ), (-1, topk),
            )
        n = self.n_experts
        if (base_bias.shape != (n,) or not scores.ndim
                or (scores.ndim > 1 and scores.shape[-1] != n) or scores.size % n):
            raise ValueError("gate scores and bias must cover the configured experts")
        xp = _get_mx() if _is_mx_array(scores) else np
        g = scores.astype(xp.float32).reshape(-1, n)
        width = g.shape[0]
        bypass = not width or width > self.cfg.prefill_bypass_threshold
        if not bypass:
            slots = self._get_slot_table(slot_table if slot_table is not None else in_ram)
            if slots is None or slots.shape != (n,):
                raise ValueError("one slot table or resident mask required")
            if xp is not np and not _is_mx_array(slots):
                slots = xp.array(slots)
            if slots.dtype == xp.bool_:
                slots = slots.astype(xp.int32) - 1
            elif slots.dtype != xp.int32:
                if xp is not np or slots.dtype.kind != "i":
                    raise TypeError("expected signed slot IDs or a boolean mask")
            if xp is not np and xp.default_device() == xp.gpu:
                from .mass_metal import route_mass_metal
                key = (threading.get_ident(), route_scale, self.limits[lid])
                if key not in self._params:
                    if not self._params:
                        banner = "uniform reuse" if self.uniform else "gate TV ceiling"
                        print(f"[LuckyRoute] {banner} active on Metal", flush=True)
                        if self.paid:
                            print("[LuckyRoute] paid-prefix selection active", flush=True)
                    self._params[key] = xp.array([route_scale, self.limits[lid]], dtype=xp.float32)
                bias = (base_bias.astype(xp.float32) if _is_mx_array(base_bias)
                        else xp.array(base_bias, dtype=xp.float32))
                return route_mass_metal(g, bias, slots, self._params[key], topk, paid=self.paid, uniform=self.uniform)

        z = g + base_bias.astype(xp.float32)
        if bypass:
            ids = mass_guard._top(xp, z, topk)
        elif self.uniform:
            from .uniform_reuse import select_uniform
            ids = select_uniform(z, slots >= 0, topk, self.limits[lid], width, xp=xp)
        elif self.paid:
            from .paid_guard import select_paid
            ids = select_paid(z, g, slots >= 0, topk, self.limits[lid], width, xp=xp)
        else:
            curve = mass_guard.frontier(z, g, slots >= 0, topk, xp=xp)
            ids = mass_guard.select(z, curve, self.limits[lid], width, xp=xp)
        w = xp.take_along_axis(g, ids, axis=-1)
        return ids.astype(xp.uint32), w / (xp.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
