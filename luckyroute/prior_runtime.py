"""In-process fixed-mask control for the range-based first pass."""
from __future__ import annotations

from functools import wraps
import math
import threading

from . import epoch_metal, epoch_runtime, prior_metal


class PriorAdapter(epoch_runtime.VerifierAdapter):
    """Keep ordinary prefill and physical replacement untouched.

    All modes use the same selected-key order. On verifier calls the
    baseline is the fixed Cache-Prior adaptation. The other modes add
    recovery either in the current call or per committed group of eight.
    """

    def __init__(self, runtime, generator, mx, *, mode, boosts, observe):
        if (mode not in ("prior", "reset", "carry") or not isinstance(boosts, (tuple, list))
                or len(boosts) != len(runtime.limits)
                or any(type(x) is not float or not math.isfinite(x) or x < 0 for x in boosts)):
            raise ValueError("expected a prior mode and nonnegative per-layer boosts")
        super().__init__(runtime, generator, mx, carry=mode == "carry", observe=observe)
        self._recover = mode != "prior"
        self._boosts = tuple(boosts)

    def _gate(self, method):
        @wraps(method)
        def route(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if not self._inside:
                return method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            width, experts = self._width, self.rt.n_experts
            if (self._owner != threading.get_ident() or lid != len(self._pending)
                    or not 0 <= lid < len(self._boosts) or topk != self.rt.cfg.topk
                    or base_bias.shape != (experts,)
                    or scores.shape not in ((width*experts,), (width, experts), (1, width, experts))):
                raise RuntimeError("unexpected verifier gate or thread")
            if self._snapshot is None:
                self._snapshot = epoch_metal.EpochState.empty(len(self._boosts), topk)
            mx = self.mx
            key = (self._owner, route_scale, self._boosts[lid])
            if key not in self._params:
                self._params[key] = mx.array(key[1:], dtype=mx.float32)
            ids, weights, proposals = prior_metal.route(
                scores.astype(mx.float32).reshape(width, experts), base_bias.astype(mx.float32),
                self.rt._logical_mask(lid, scores), self._params[key], topk,
                self._snapshot.history[lid], recover=self._recover)
            self._pending.append(proposals)
            return ids, weights
        return route

