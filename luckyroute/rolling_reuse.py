"""Reuse a cold expert for h rows since its last selection, renewing on use.

Assume a fixed logical roster, with every resident native and some cold
natives in each first pass. Fill remaining places with resident substitutes
in original key order. A rejected suffix never advances the history.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import mass_guard, mass_metal
from .epoch_metal import WIDTH
from .rejection_audit import _ids


def _limits(horizon, layers):
    h = np.asarray(horizon)
    if (h.shape not in ((), (layers,)) or h.dtype.kind not in "iu"
            or np.any(h < WIDTH-1) or np.any(h > 1024)):
        raise ValueError("expected one horizon in [7, 1024] per layer")
    return np.broadcast_to(h, (layers,)).astype(np.int64)


def recover(native, proposed, hot, horizon, history=None):
    """Return ordered selections for one call of at most eight inputs.

    native and proposed are [positions, layers, k] IDs in original key
    order. history contains prior selections on retained inputs, oldest
    first. Only their latest occurrence matters. The horizon is at least
    width-1, so a selection made now cannot expire within this call.
    """
    _ids(native)
    _ids(proposed)
    width, layers, k = native.shape
    if (width > WIDTH or proposed.shape != native.shape or native.dtype != proposed.dtype
            or not isinstance(hot, np.ndarray) or hot.ndim != 2 or hot.dtype != np.bool_
            or len(hot) != layers or max(native.max(), proposed.max()) >= hot.shape[1]):
        raise ValueError("invalid verify rows or logical mask")
    h = _limits(horizon, layers)
    row = np.arange(layers)[:, None]
    same = native[..., None] == proposed[..., None, :]
    bought = same.any(-1)
    substitutes = ~same.any(-2)
    if np.any(hot[row, native] & ~bought) or np.any(substitutes & ~hot[row, proposed]):
        raise ValueError("require every resident native and only resident substitutes")

    # Last valid offset in this call, with -1 meaning already expired.
    until = np.full(hot.shape, -1, dtype=np.int64)
    if history is not None:
        _ids(history)
        if history.shape[1:] != (layers, k) or history.max() >= hot.shape[1]:
            raise ValueError("incompatible history")
        ages = np.arange(len(history), 0, -1)[:, None, None]
        np.maximum.at(until, (row, history), h[None, :, None]-ages)

    t = np.arange(width)[:, None, None]
    start = np.zeros((width, *hot.shape), dtype=bool)
    start[t, row, native] = bought | (until[row, native] >= t)
    # Credit begins with a purchase, or a native appearance before expiry.
    allowed = np.logical_or.accumulate(start, axis=0)[t, row, native]
    candidates = np.concatenate([native, proposed], axis=2)
    valid = np.concatenate([allowed, substitutes], axis=2)
    return candidates[valid & (np.cumsum(valid, axis=2) <= k)].reshape(native.shape)


def scan(keys, native, proposed, horizon, *, xp=np):
    """Whole-sequence teacher-forcing version for one layer with no drops.

    A native ID's appearances form runs with consecutive gaps <= horizon.
    It is selected in such a run from the first purchase onwards. The
    first pass must preserve all resident natives, and all substitutes
    must be resident. This uses prefix scans, with no row-by-row loop.
    """
    if (keys.ndim != 2 or native.ndim != 2 or not all(native.shape) or keys.shape[0] != native.shape[0]
            or proposed.shape != native.shape or native.shape[1] > keys.shape[1]
            or type(horizon) is not int or not 0 <= horizon <= 1024):
        raise ValueError("invalid horizon, key shape or shortlists")
    if xp is np:
        for ids in (native, proposed):
            _ids(ids[:, None])
            if ids.max() >= keys.shape[1]:
                raise ValueError("shortlist contains invalid expert")
        if not np.isfinite(keys).all():
            raise ValueError("nonfinite selection key")

    def latest(mask):
        positions = xp.where(mask, t, 0)
        return (np.maximum.accumulate(positions, axis=0) if xp is np
                else xp.cummax(positions, axis=0))

    total, experts = keys.shape
    t = xp.arange(1, total+1, dtype=xp.int32)[:, None]
    original = mass_guard.membership(native, experts, xp=xp)
    first = mass_guard.membership(proposed, experts, xp=xp)
    last = latest(original)
    prior = xp.concatenate([xp.zeros_like(last[:1]), last[:-1]], axis=0)
    start = latest(original & ((prior == 0) | (t-prior > horizon)))
    paid = latest(original & first)
    eligible = first | (original & (paid >= start))
    return mass_guard._top(xp, xp.where(eligible, keys, -float("inf")), native.shape[1])


@dataclass(frozen=True, eq=False)
class RollingState:
    """Immutable, single-stream snapshot. One shared retained length per step."""
    position: int
    history: tuple
    k: int
    horizons: tuple

    @classmethod
    def empty(cls, horizons, k):
        if (not isinstance(horizons, (list, tuple)) or not horizons
                or type(k) is not int or not 1 <= k <= 16):
            raise ValueError("expected a nonempty sequence of horizons and k in [1, 16]")
        limits = tuple(_limits(horizons, len(horizons)).tolist())
        return cls(0, (None,)*len(limits), k, limits)

    def advance(self, rows, kept, *, xp=np):
        if type(kept) is not int or not 0 <= kept <= WIDTH:
            raise ValueError("invalid committed count")
        if not kept:
            return self
        if not len(rows) or len(rows) != len(self.history) or rows[0].ndim != 2:
            raise ValueError("expected one selection matrix per layer")
        width = rows[0].shape[0]
        if (not kept <= width <= WIDTH
                or any(x.shape != (width, self.k) or x.dtype != xp.uint32 for x in rows)):
            raise ValueError("inconsistent width, k or selection dtype")
        saved = []
        for old, ids, cap in zip(self.history, rows, self.horizons):
            segment = ids[:kept]
            if old is not None:
                segment = xp.concatenate([old, segment], axis=0)
            updated = segment[-cap:]
            if xp is np:
                updated = updated.copy()
                updated.setflags(write=False)
            saved.append(updated)
        return RollingState(self.position+kept, tuple(saved), self.k, self.horizons)


# One 32-bit word per expert. Bits 0..7 mark purchases, 8..15 mark
# native appearances, 16..23 mark offsets covered by prior uses. All
# writes are ORs. No row reads any of these bits until the final barrier.
_HISTORY = r"""
    const uint past = prior_shape[0];
    for (uint i=tid; i<past*TOPK; i+=threads_per_threadgroup.x) {
        const uint e = prior[i];
        const uint age = past - i/TOPK;
        if (e < uint(NE) && slots[e] < 0) {
            const uint length = min(8u, uint(HORIZON)+1u-age);
            atomic_fetch_or_explicit(&first[e], ((1u<<length)-1u)<<16u, memory_order_relaxed);
        }
    }
"""
_RECORD = r"""
        if (lane == 0) {
            int need = keep;
            for (int j=0; j<TOPK; ++j) {
                const int e = orig[j];
                if (slots[e] < 0) {
                    uint bits = 1u<<(8u+t);
                    if (need > 0) {
                        bits |= 1u<<t;
                        --need;
                    }
                    atomic_fetch_or_explicit(&first[e], bits, memory_order_relaxed);
                }
            }
        }
"""
_TEST = r"""const uint bits = atomic_load_explicit(&first[e], memory_order_relaxed);
                const uint starts = bits | ((bits>>8u) & (bits>>16u));
                if (slots[e] >= 0 || (starts & ((2u<<t)-1u)) != 0u)"""


def _source():
    """Preserve the validated proposal, top-k and normalization operations."""
    src = mass_metal._SOURCE
    init = "atomic_store_explicit(&first[e], 0xFFFFFFFFu, memory_order_relaxed);"
    start = "    const auto sc = scores + t*NE;"
    body = "        if (lane == 0) {\n            int need = keep;"
    finish = "        threadgroup_barrier(mem_flags::mem_threadgroup);"
    test = "if (slots[e] >= 0 || atomic_load_explicit(&first[e], memory_order_relaxed) <= t)"
    if (any(src.count(tag) != 1 for tag in (init, start, body, test))
            or not src.index(init) < src.index(start) < src.index(body) < src.index(test)):
        raise RuntimeError("review rolling eligibility against the current proposal kernel")
    end = src.index(finish, src.index(body))
    src = src[:src.index(body)] + _RECORD + src[end:]
    return (src.replace(init, init.replace("0xFFFFFFFFu", "0u"))
            .replace(start, _HISTORY+start).replace(test, _TEST))


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(
        name="luckyroute_rolling_reuse",
        input_names=["scores", "bias", "slots", "params", "prior"],
        output_names=["out_idx", "out_w"], source=_source(),
    )


def route_rolling(scores, bias, slots, params, k, prior, horizon, *, uniform=False):
    """Apply uniform or parallel-TV proposals, renewing accepted cold IDs."""
    import mlx.core as mx
    if (scores.ndim != 2 or not 1 <= scores.shape[0] <= WIDTH
            or type(k) is not int or not 1 <= k <= min(scores.shape[1], 16)
            or scores.shape[1] > 1024 or bias.shape != (scores.shape[1],)
            or slots.shape != bias.shape or params.shape != (2,) or type(uniform) is not bool
            or type(horizon) is not int or not WIDTH-1 <= horizon <= 1024):
        raise ValueError("invalid gate geometry, parameters or history horizon")
    if (slots.dtype != mx.int32 or any(x.dtype != mx.float32 for x in (scores, bias, params))):
        raise TypeError("expected int32 slots and float32 gate arrays")
    if prior is None:
        return mass_metal.route_mass_metal(scores, bias, slots, params, k, uniform=uniform)
    if (prior.ndim != 2 or prior.shape[1] != k or not 1 <= prior.shape[0] <= horizon
            or prior.dtype != mx.uint32):
        raise ValueError("expected at most horizon rows of k uint32 IDs")
    width, experts = scores.shape
    return _kernel()(
        inputs=[scores, bias, slots, params, prior],
        template=[("NE", experts), ("TOPK", k), ("PAID", 0),
                  ("UNIFORM", int(uniform)), ("HORIZON", horizon)],
        grid=(width*32, 1, 1), threadgroup=(width*32, 1, 1),
        output_shapes=[(width, k), (width, k)], output_dtypes=[mx.uint32, mx.float32],
    )
