"""Entry-frozen verifier gating adapter; scope is strictly verifier mask selection."""
from __future__ import annotations

from functools import wraps
import threading

from . import epoch_metal as metal
from .epoch_runtime import VerifierAdapter

_MODES = ("live", "static", "entry")


def _validate_slot_table(slot_table, n_experts: int, mx):
    if slot_table is None:
        raise ValueError("missing slot_table")
    shape = getattr(slot_table, "shape", None)
    dtype = getattr(slot_table, "dtype", None)
    if shape != (n_experts,) or dtype != mx.int32:
        raise ValueError(f"invalid slot_table shape={shape} dtype={dtype}")
    return slot_table


class EntryAdapter(VerifierAdapter):
    """VerifierAdapter contrasting live, static, and entry masks without host sync."""

    def __init__(self, runtime, batch_generator, mx, *, mode, short=False, observe=None):
        if mode not in _MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        if observe is not None and not callable(observe):
            raise TypeError("observe must be callable or None")
        self._mode = mode
        self._user_observe = observe
        self._entry_masks = None
        self._staged = None

        def _finalize(step, width, kept):
            if step == 0:
                if self._staged is None or len(self._staged) != len(self.rt.limits):
                    raise RuntimeError("incomplete staged entry masks at step 0")
                self._entry_masks = tuple(self._staged)
                self._staged = None
            if self._user_observe is not None:
                self._user_observe(step, width, kept)

        super().__init__(runtime, batch_generator, mx, carry=mode != "live", short=short, observe=_finalize)

    @property
    def mode(self):
        return self._mode

    @property
    def entry_masks(self):
        return self._entry_masks

    def _entry_score_mask(self, lid, mask):
        """Return scoring mask for entry mode; diagnostic subclasses may override."""
        if self._mode != "entry":
            raise RuntimeError("_entry_score_mask is only valid in entry mode")
        return mask

    def _gate(self, method):
        @wraps(method)
        def route(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if not self._inside:
                return method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            layers, experts = len(self.rt.limits), self.rt.n_experts
            width = self._width
            if (self._owner != threading.get_ident() or lid != len(self._pending) or not 0 <= lid < layers
                    or topk != self.rt.cfg.topk or base_bias.shape != (experts,)
                    or scores.shape not in ((width * experts,), (width, experts), (1, width, experts))):
                raise RuntimeError(f"unexpected gate size, order or thread at layer {lid}")
            if self._snapshot is None:
                self._snapshot = metal.EpochState.empty(layers, topk)
                if lid == 0:
                    self._entry_masks = None
                    self._staged = []
            if topk != self._snapshot.k:
                raise RuntimeError("inconsistent k")
            slots = _validate_slot_table(slot_table, experts, self.mx)
            if self._staged is not None:
                if len(self._staged) != lid:
                    raise RuntimeError("out-of-order entry staging")
                snap = self.mx.where(
                    slots >= 0,
                    self.mx.array(0, dtype=self.mx.int32),
                    self.mx.array(-1, dtype=self.mx.int32),
                )
                self._staged.append(snap)
            if self._mode == "static":
                mask = self.rt._logical_mask(lid, scores)
            elif self._mode == "entry":
                if self._staged is not None:
                    mask = self._staged[lid]
                else:
                    if self._entry_masks is None or len(self._entry_masks) != layers:
                        raise RuntimeError("missing frozen entry masks")
                    mask = self._entry_masks[lid]
                mask = self._entry_score_mask(lid, mask)
            else:
                mask = slots
            mx = self.mx
            key = (self._owner, route_scale, self.rt.limits[lid])
            if key not in self._params:
                self._params[key] = mx.array(key[1:], dtype=mx.float32)
            args = (scores.astype(mx.float32).reshape(width, experts), base_bias.astype(mx.float32),
                    mask, self._params[key], topk, self._snapshot.history[lid])
            ids, weights = metal.route_epoch(*args, uniform=self.rt.uniform)
            self._pending.append(ids)
            return ids, weights
        return route

    def close(self):
        res = super().close()
        self._staged = None
        self._entry_masks = None
        return res
