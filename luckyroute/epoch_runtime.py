"""Opt-in, single-stream binding for the committed-prefix kernel.

Use only inside a dedicated, quiescent oMLX worker. Install before generation
and close after the worker is idle. The caller owns process isolation and
the frozen routing configuration. The binding never changes the loader or
the system installation. No expert IDs or gate values move to the host.
"""
from __future__ import annotations

from functools import wraps
import threading
import weakref

from . import epoch_metal as metal


def _stats(state):
    s = state.stats
    return int(s.cycles), int(s.accepts)+int(s.copy_accepted), int(s.rejects)


class VerifierAdapter:
    """Uniform or parallel-TV recovery, with a fixed logical mask.

    The server's in-process API is private and version-specific. Only one
    immediate greedy confirmation chain is supported. A callback can observe
    (zero-based step, proposed input count, committed input count) after
    commit. Neither the callback nor this adapter owns KV rollback.
    Supplying per-layer horizons enables the experimental rolling rule
    instead of the fixed eight-row grouping. Physical replacement stays
    with the server in both cases. The optional on_proposal observer
    sees (step, original width including the anchor, context copy)
    after the server commits a valid cycle.
    """

    def __init__(self, runtime, generator, mx, *, carry=True, short=False, observe=None, horizons=None):
        from .logical_routing import FrozenMassRuntime

        if (not isinstance(runtime, FrozenMassRuntime) or runtime.paid or not runtime.limits
                or type(carry) is not bool or type(short) is not bool
                or (observe is not None and not callable(observe))):
            raise ValueError("expected a frozen parallel rule, boolean controls and optional callback")
        self.rt, self.bg, self.mx = runtime, generator, mx
        self.carry, self.short, self.observe = carry, short, observe
        self.on_proposal = None
        self._rolling = None
        if horizons is not None:
            from .rolling_reuse import RollingState

            if not carry or not isinstance(horizons, (tuple, list)) or len(horizons) != len(runtime.limits):
                raise ValueError("rolling reuse requires carry and one horizon per layer")
            self._rolling = RollingState.empty(horizons, runtime.cfg.topk)
        self._lock = threading.Lock()
        self._bindings = []
        self._params = {}
        self._snapshot = self._state = self._step = None
        self._owner = self._pending = self._width = None
        self._inside = False

    def start(self):
        """Attach all three hooks together. Return self for explicit close()."""
        if (self._bindings or getattr(self.bg._run_verify_cycle_chain, "_luckyroute_observer", False)):
            raise RuntimeError("verification already has a LuckyRoute binding")
        bindings = (
            (self.bg, "_call_backbone_captured", self._backbone),
            (self.rt, "route_speculative_batch_union", self._gate),
            (self.bg, "_run_verify_cycle_chain", self._cycle),
        )
        try:
            for obj, name, wrap in bindings:
                present = name in vars(obj)
                prior = getattr(obj, name)
                handler = wrap(prior)
                handler._luckyroute_observer = True
                setattr(obj, name, handler)
                self._bindings.append((obj, name, present, prior, handler))
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        """Preserve any external replacements. Never detach mid-cycle."""
        if self._lock.locked():
            raise RuntimeError("verifier still active")
        changed = False
        while self._bindings:
            obj, name, present, prior, handler = self._bindings.pop()
            if getattr(obj, name, None) is not handler:
                changed = True
            elif present:
                setattr(obj, name, prior)
            else:
                delattr(obj, name)
        self._state = self._snapshot = self._step = None
        self._params.clear()
        if changed:
            raise RuntimeError("another component replaced a verification hook")

    def _cycle(self, method):
        @wraps(method)
        def run(gen_batch, state, **kwargs):
            if not self._lock.acquire(blocking=False):
                raise RuntimeError("overlapping verifier cycles")
            try:
                if (any(kwargs.get(k) is not None for k in
                        ("verify_result", "commit_cache", "greedy_result", "stochastic_result"))
                        or kwargs.get("defer_commit") or list(gen_batch.uids) != [state.uid]
                        or not self.bg._is_greedy(gen_batch)):
                    raise RuntimeError("requires one immediate greedy stream")
                step, old_accepts, old_rejections = _stats(state)
                if step == 0:
                    self._state, self._step, self._snapshot = weakref.ref(state), 0, None
                    self._params.clear()
                if self._step != step or self._state() is not state:
                    raise RuntimeError("interleaved sequence or stale step")
                self._step = None  # A failed verification cannot be continued.
                # The head depth is not a bound on context-copy proposals.
                # Clip the proposal and its probability records together,
                # before the server builds positions or updates any cache.
                drafts = getattr(state, "drafts", None)
                offered = 1+int(drafts.shape[0]) if drafts is not None else None
                copied = bool(getattr(state, "copy_drafts", False))
                limit = 1 if self.short else metal.WIDTH-1
                if self.short or (offered is not None and offered-1 > limit):
                    self.bg._clip_block_drafts(state, limit)
                if self.on_proposal is not None and offered is None:
                    raise RuntimeError("missing draft count for proposal observer")
                self._owner = threading.get_ident()
                self._pending = []
                cache = gen_batch.prompt_cache[0]
                before = cache.size()
                result = method(gen_batch, state, **kwargs)
                end, new_accepts, new_rejections = _stats(state)
                kept = 1 + new_accepts - old_accepts
                if (not self._width or not 1 <= kept <= self._width or end != step+1
                        or new_rejections-old_rejections != int(kept < self._width)
                        or state.live_depth is not None
                        or gen_batch.prompt_cache[0].size()-before != kept
                        or len(self._pending) != len(self.rt.limits)):
                    raise RuntimeError("inconsistent verifier commit")
                if self.carry:
                    self._snapshot = self._snapshot.advance(self._pending, kept, xp=self.mx)
                if self.on_proposal is not None:
                    self.on_proposal(step, offered, copied)
                if self.observe is not None:
                    self.observe(step, self._width, kept)
                self._step = end
                return result
            finally:
                self._owner = self._width = self._pending = None
                self._lock.release()
        return run

    def _backbone(self, method):
        @wraps(method)
        def run(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
            track = bool(n_confirmed and self._owner is not None)
            if track:
                if (self._owner != threading.get_ident() or self._width is not None or n_confirmed != 1
                        or len(inputs.shape) != 2 or inputs.shape[0] != 1
                        or not 1 <= inputs.shape[1] <= (2 if self.short else metal.WIDTH)):
                    raise RuntimeError(
                        f"unexpected verifier geometry or execution thread: input={inputs.shape}, "
                        f"confirmed={n_confirmed}, previous={self._width}, "
                        f"owner={self._owner == threading.get_ident()}")
                self._width = inputs.shape[1]
                self._inside = True
            try:
                return method(model, inputs, cache, n_confirmed=n_confirmed,
                              capture_layer_ids=capture_layer_ids)
            finally:
                if track:
                    self._inside = False
        return run

    def _gate(self, method):
        @wraps(method)
        def route(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver=-1, slot_table=None):
            if not self._inside:
                return method(lid, scores, base_bias, in_ram, topk, route_scale, cache_ver, slot_table)
            layers, experts = len(self.rt.limits), self.rt.n_experts
            # Both fused gates return a flat [width * experts] array. Also
            # accept a single explicit sequence, never a second batch row.
            width = self._width
            if (self._owner != threading.get_ident() or lid != len(self._pending) or not 0 <= lid < layers
                    or topk != self.rt.cfg.topk or base_bias.shape != (experts,)
                    or scores.shape not in ((width*experts,), (width, experts), (1, width, experts))):
                raise RuntimeError(f"unexpected gate size, order or thread at layer {lid}, "
                                   f"width {width}, shape {scores.shape}, k {topk}")
            if self._snapshot is None:
                self._snapshot = self._rolling or metal.EpochState.empty(layers, topk)
            if topk != self._snapshot.k:
                raise RuntimeError("inconsistent k")
            mx = self.mx
            slots = self.rt._logical_mask(lid, scores)
            key = (self._owner, route_scale, self.rt.limits[lid])
            if key not in self._params:
                self._params[key] = mx.array(key[1:], dtype=mx.float32)
            args = (scores.astype(mx.float32).reshape(self._width, experts), base_bias.astype(mx.float32),
                    slots, self._params[key], topk, self._snapshot.history[lid])
            if self._rolling is None:
                ids, weights = metal.route_epoch(*args, uniform=self.rt.uniform)
            else:
                from .rolling_reuse import route_rolling

                ids, weights = route_rolling(*args, self._rolling.horizons[lid], uniform=self.rt.uniform)
            self._pending.append(ids)
            return ids, weights
        return route
