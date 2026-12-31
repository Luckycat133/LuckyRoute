"""Restricted recovery over fixed groups of eight *committed* verifier inputs.

One immutable snapshot per sequence. Keep the selection rule, weights, scale
and logical mask fixed. The physical cache still resolves every chosen ID.
A step spans at most two groups. No rejected input is published.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import mass_metal

WIDTH = 8


@dataclass(frozen=True, eq=False)
class EpochState:
    """The preceding IDs in a partial epoch for each layer, in forward order.

    Rows must be the output of this router. IDs are stored on the input
    device. Construction does not force a readback. Use a fresh state for
    each request, regardless of any physical cache sharing.
    """

    position: int
    history: tuple
    k: int

    @classmethod
    def empty(cls, layers, k):
        if type(layers) is not int or layers < 1 or type(k) is not int or not 1 <= k <= 16:
            raise ValueError("invalid layer count or k")
        return cls(0, (None,) * layers, k)

    def advance(self, rows, kept, *, xp=np):
        """Build the successor after accepting one common prefix across all layers.

        The caller publishes the return value only after accepting that
        prefix in the verifier. If a call fails, keep the old snapshot.
        """
        if type(kept) is not int or not 0 <= kept <= WIDTH:
            raise ValueError("invalid number of retained rows")
        if not kept:
            return self
        if len(rows) != len(self.history) or not len(rows):
            raise ValueError("one decision array per layer required")
        width = rows[0].shape[0] if rows[0].ndim == 2 else 0
        if (not kept <= width <= WIDTH
                or any(x.shape != (width, self.k) or x.dtype != xp.uint32 for x in rows)):
            raise ValueError("expected matching uint32 matrices and a common valid prefix")

        def extend(old, ids):
            remain = (self.position + kept) % WIDTH
            if not remain:
                return None
            if remain > kept:
                return xp.concatenate([old, ids[:kept]], axis=0)
            part = ids[kept-remain:kept]
            return part.copy() if xp is np else part

        history = tuple(extend(old, ids) for old, ids in zip(self.history, rows))
        if xp is np:
            for array in history:
                if array is not None:
                    array.setflags(write=False)
        return EpochState(self.position + kept, history, self.k)


# Only the prefix bookkeeping changes. Reuse the exact selection and
# normalization code tested by check_mass_metal. One SIMDGROUP per row,
# with disjoint tables on opposite sides of the epoch boundary. Seed the
# first table with committed IDs. Both the seeds and this call's proposals
# use atomic min, before the existing barrier that precedes all reads.
_INIT = r"""
    threadgroup atomic_uint banks[2*NE];
    for (uint e=tid; e<uint(2*NE); e+=threads_per_threadgroup.x)
        atomic_store_explicit(&banks[e], 0xFFFFFFFFu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint past = prior_shape[0];
    for (uint i=tid; i<past*TOPK; i+=threads_per_threadgroup.x) {
        const uint e = prior[i];
        if (e < uint(NE) && slots[e] < 0)
            atomic_fetch_min_explicit(&banks[e], 0u, memory_order_relaxed);
    }
    threadgroup atomic_uint* first = banks + (past + t >= 8u ? NE : 0);
"""


def _source():
    begin = "    threadgroup atomic_uint first[NE];"
    end = "    const auto sc = scores + t*NE;"
    src = mass_metal._SOURCE
    if src.count(begin) != 1 or src.count(end) != 1 or src.index(end) < src.index(begin):
        raise RuntimeError("review prefix initialization against the current selection kernel")
    return src[:src.index(begin)] + _INIT + src[src.index(end):]


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(
        name="luckyroute_committed_prefix",
        input_names=["scores", "bias", "slots", "params", "prior"],
        output_names=["out_idx", "out_w"], source=_source(),
    )


def route_epoch(scores, bias, slots, params, k, prior, *, uniform=False):
    """Use earlier accepted IDs only within the current eight-input group.

    A single ordered stream, constant layer-specific slots and no paid-first
    policy. Prior is None at a boundary or the corresponding history array.
    """
    import mlx.core as mx
    if (scores.ndim != 2 or not 1 <= scores.shape[0] <= WIDTH
            or type(k) is not int or not 1 <= k <= min(scores.shape[1], 16)
            or scores.shape[1] > 1024 or bias.shape != (scores.shape[1],)
            or slots.shape != bias.shape or params.shape != (2,) or type(uniform) is not bool):
        raise ValueError("bad verify block, bias, slots, parameters or k")
    if prior is None:
        return mass_metal.route_mass_metal(scores, bias, slots, params, k, uniform=uniform)
    if prior.ndim != 2 or prior.shape[1] != k or not 0 < prior.shape[0] < WIDTH:
        raise ValueError("history must contain one to seven selections of k IDs")
    if (prior.dtype != mx.uint32 or slots.dtype != mx.int32
            or any(x.dtype != mx.float32 for x in (scores, bias, params))):
        raise TypeError("expected uint32 prior IDs, int32 slots and float32 gate arrays")
    width, experts = scores.shape
    return _kernel()(
        inputs=[scores, bias, slots, params, prior],
        template=[("NE", experts), ("TOPK", k), ("PAID", 0), ("UNIFORM", int(uniform))],
        grid=(width*32, 1, 1), threadgroup=(width*32, 1, 1),
        output_shapes=[(width, k), (width, k)], output_dtypes=[mx.uint32, mx.float32],
    )
