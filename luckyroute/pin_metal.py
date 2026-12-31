"""Bounded cold-ID reuse on Metal. No host access to gate or rank values.

The proposal kernel emits a log of simultaneous moves. Resolve only k
candidate ranks per row here. After speculative acceptance, replay just
the retained log across all layers with one thread per expert.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import mass_metal


# A zero word means no move. Otherwise low 16 bits store expert+1, high
# 16 store its rank before this row (zero for a new credit). The relative
# order of nonzero words is the native order, even for a hit after a miss.
_SHIFT = r"""
        uint count = 0u, front = 0u, offset = 0u;
        for (uint j=0; j<uint(TOPK); ++j) {
            const uint word = steps[base+j];
            if (!word) continue;
            count++;
            if ((word & 65535u) == id+1u) front = count;
            const uint old = word >> 16;
            offset += uint(old == 0u || old > r);
        }
        if (front) r = front;
        else if (r) r += offset;
        if (r > cap) r = 0;
"""

_RESOLVE = r"""
    const uint cap = limit[0];
    const bool active = lane < uint(c);
    const uint id = active ? uint(cold[lane]) : 0u;
    uint r = active ? prior[id] : 0u;
    threadgroup uint steps[8*TOPK];
    for (uint pos=0; pos<threads_per_threadgroup.x/32u; ++pos) {
        const uint base = pos*TOPK;
        if (t == pos && lane < uint(TOPK)) {
            const bool take = active && (lane < uint(keep) || r != 0u);
            const uint word = take ? ((r << 16) | (id+1u)) : 0u;
            steps[base+lane] = word;
            moves[base+lane] = word;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t > pos && active) {
""" + _SHIFT + r"""
        }
    }
    if (lane == 0) {
        int d = 0;
        for (int j=0; j<TOPK; ++j) {
            const int e = orig[j];
            if (slots[e] < 0) {
                const uint word = steps[t*TOPK+d];
                ++d;
                if (!word) continue;
            }
            chosen[n++] = e;
        }
        for (int j=0; n<TOPK; ++j) chosen[n++] = spare[j];
    }
"""

_COMMIT = r"""
    const uint i = thread_position_in_grid.x;
    const uint layer = i / NE;
    const uint id = i % NE;
    const uint cap = limits[layer];
    uint r = prior[i];
    for (uint t=0; t<kept[0]; ++t) {
        const uint base = (layer*WIDTH+t)*TOPK;
""" + _SHIFT + r"""
    }
    updated[i] = r;
"""


def _source():
    """Retain the common selector and exact serving normalization."""
    src = mass_metal._SOURCE
    tags = ("    threadgroup atomic_uint first[NE];", "    const auto sc = scores + t*NE;",
            "    if (PAID) {", "    if (lane == 0) {\n        float wsum")
    if any(src.count(k) != 1 for k in tags):
        raise RuntimeError("review rank resolution against current proposal kernel")
    a, b, c, d = map(src.index, tags)
    if not a < b < c < d:
        raise RuntimeError("unexpected proposal kernel order")
    return src[:a]+src[b:c]+_RESOLVE+src[d:]


@lru_cache(maxsize=1)
def _kernels():
    import mlx.core as mx
    return (
        mx.fast.metal_kernel(name="luckyroute_pin_proposals", source=_source(),
                             input_names=["scores", "bias", "slots", "params", "prior", "limit"],
                             output_names=["out_idx", "out_w", "moves"]),
        mx.fast.metal_kernel(name="luckyroute_pin_commit", source=_COMMIT,
                             input_names=["prior", "steps", "limits", "kept"],
                             output_names=["updated"]),
    )


@dataclass(frozen=True, eq=False)
class PinState:
    """Single-sequence snapshot. Keep limits and logical placement fixed."""
    ranks: object
    limits: object
    k: int
    position: int

    @classmethod
    def empty(cls, limits, experts, k):
        import mlx.core as mx
        if (type(experts) is not int or not 1 <= experts <= 1024 or type(k) is not int
                or not 1 <= k <= min(experts, 16) or not isinstance(limits, (tuple, list))
                or not limits or any(type(p) is not int or not 0 <= p <= experts for p in limits)):
            raise ValueError("invalid pin capacities, expert count or k")
        return cls(mx.zeros((len(limits), experts), mx.uint32), mx.array(limits, mx.uint32), k, 0)

    def route(self, layer, scores, bias, slots, params, *, uniform=False):
        """Return ordered IDs, normalized weights and the tentative log."""
        import mlx.core as mx
        layers, experts = self.ranks.shape
        if (type(layer) is not int or not 0 <= layer < layers or type(uniform) is not bool
                or scores.ndim != 2 or scores.shape[1] != experts or not 1 <= scores.shape[0] <= 8
                or bias.shape != (experts,) or slots.shape != bias.shape or params.shape != (2,)):
            raise ValueError("invalid layer, gate geometry or parameters")
        if slots.dtype != mx.int32 or any(x.dtype != mx.float32 for x in (scores, bias, params)):
            raise TypeError("expected int32 slots and float32 gate arrays")
        width = scores.shape[0]
        return _kernels()[0](
            inputs=[scores, bias, slots, params, self.ranks[layer], self.limits[layer:layer+1]],
            template=[("NE", experts), ("TOPK", self.k), ("PAID", 0), ("UNIFORM", int(uniform))],
            grid=(width*32, 1, 1), threadgroup=(width*32, 1, 1),
            output_shapes=[(width, self.k)]*3, output_dtypes=[mx.uint32, mx.float32, mx.uint32],
        )

    def advance(self, logs, kept):
        """Commit the same prefix in every layer. Rejected entries have no effect."""
        import mlx.core as mx
        layers, experts = self.ranks.shape
        if type(kept) is not int or not 0 <= kept <= 8:
            raise ValueError("invalid retained count")
        if not kept:
            return self
        if len(logs) != layers or logs[0].ndim != 2:
            raise ValueError("expected one move log per layer")
        width = logs[0].shape[0]
        if not kept <= width <= 8 or any(
                x.shape != (width, self.k) or x.dtype != mx.uint32 for x in logs):
            raise ValueError("inconsistent log geometry or type")
        updated, = _kernels()[1](
            inputs=[self.ranks, mx.stack(logs), self.limits, mx.array([kept], dtype=mx.uint32)],
            template=[("NE", experts), ("WIDTH", width), ("TOPK", self.k)],
            grid=(layers*experts, 1, 1), threadgroup=(min(layers*experts, 256), 1, 1),
            output_shapes=[self.ranks.shape], output_dtypes=[mx.uint32],
        )
        return PinState(updated, self.limits, self.k, self.position+kept)

