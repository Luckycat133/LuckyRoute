"""Fused prefix recovery with a gate TV ceiling for one ordered stream.

The score and bias are separate, as in the oMLX DeepSeek gate. The data flow
does not materialize a [positions, k, experts] candidate-membership tensor.
"""
from __future__ import annotations

from functools import lru_cache

# Each SIMD group runs two selection loops. Turn off selection of cold IDs
# after the first loop, leaving exactly the resident substitutes in key order.
_PICK = r"""
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32*i;
            if (values[i] > best || (values[i] == best && e < bi)) {
                best = values[i];
                bi = e;
            }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32*i == bi) values[i] = -INFINITY;
        }
"""

_SOURCE = r"""
    constexpr int PER = (NE+31)/32;
    const uint lane = thread_index_in_simdgroup;
    const uint t = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    threadgroup atomic_uint first[NE];
    for (uint e=tid; e<uint(NE); e+=threads_per_threadgroup.x)
        atomic_store_explicit(&first[e], 0xFFFFFFFFu, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const auto sc = scores + t*NE;
    float values[PER];
    #pragma clang loop unroll(full)
    for (int i=0; i<PER; ++i) {
        const int e = int(lane)+32*i;
        values[i] = e<NE ? sc[e]+bias[e] : -INFINITY;
    }
    int orig[TOPK], spare[TOPK], cold[TOPK];
    float prefix[TOPK+1];
    prefix[0] = 0.f;
    float h = 0.f;
    int c = 0;
    for (int j=0; j<TOPK; ++j) {
""" + _PICK + r"""
        orig[j] = bi;
        if (slots[bi] < 0) {
            cold[c] = bi;
            prefix[c+1] = prefix[c] + sc[bi];
            c++;
        } else {
            h += sc[bi];
        }
    }
    const float total = h + prefix[c];
    int keep = c;
    int nspare = 0;
    if (c > 0 && (UNIFORM || total > 0.f)) {
        #pragma clang loop unroll(full)
        for (int i=0; i<PER; ++i) {
            const int e = int(lane)+32*i;
            if (e>=NE || slots[e]<0) values[i] = -INFINITY;
        }
        // Replace the lowest-ranked remaining cold ID. Distance is
        // nondecreasing in the number replaced, so we can stop early.
        float residents = h;
        for (int j=0; j<c; ++j) {
""" + _PICK + r"""
            if (best == -INFINITY) break;
            residents += sc[bi];
            const float shared = h + prefix[c-1-j];
            const float denom = max(total, residents + prefix[c-1-j]);
            const float tv = 1.f - shared / denom;
            if (UNIFORM) {
                // Uniform penalties preserve the order within each class.
                // Test the best spare against the weakest remaining cold ID.
                const int cid = cold[c-1-j];
                const float adjusted = (sc[cid] + bias[cid]) - params[1];
                if (best < adjusted || (best == adjusted && bi > cid)) break;
            } else if (!PAID && tv > params[1]) break;
            spare[nspare++] = bi;
            if (!PAID) --keep;
        }
    }

    int chosen[TOPK];
    int n = 0;
    if (PAID) {
        // All groups have found their original IDs and ranked substitutes.
        // Only the commit of each row must observe earlier decisions.
        for (uint pos = 0; pos < threads_per_threadgroup.x / 32; ++pos) {
            if (t == pos && lane == 0) {
                uint removed = 0;
                int d = 0;
                float missing = 0.f, extra = 0.f;
                for (int j = TOPK-1; j >= 0 && d < nspare; --j) {
                    const int e = orig[j];
                    if (slots[e] >= 0 ||
                        atomic_load_explicit(&first[e], memory_order_relaxed) < t) continue;
                    missing += sc[e];
                    extra += sc[spare[d]];
                    const float shared = max(0.f, total - missing);
                    const float tv = 1.f - shared / max(total, shared + extra);
                    if (tv > params[1]) break;
                    removed |= (1u << j);
                    ++d;
                }
                for (int j=0; j<TOPK; ++j) {
                    if (removed & (1u << j)) continue;
                    const int e = orig[j];
                    chosen[n++] = e;
                    if (slots[e] < 0)
                        atomic_store_explicit(&first[e], t, memory_order_relaxed);
                }
                for (int j=0; j<d; ++j) chosen[n++] = spare[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (lane == 0) {
            int need = keep;
            for (int j=0; j<TOPK && need>0; ++j) {
                const int e = orig[j];
                if (slots[e] < 0) {
                    atomic_fetch_min_explicit(&first[e], t, memory_order_relaxed);
                    --need;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            // All paid original IDs outrank every spare. At least k-nspare
            // originals survive, since a row always sees its own requests.
            for (int j=0; j<TOPK; ++j) {
                const int e = orig[j];
                if (slots[e] >= 0 || atomic_load_explicit(&first[e], memory_order_relaxed) <= t)
                    chosen[n++] = e;
            }
            for (int j=0; n<TOPK; ++j) chosen[n++] = spare[j];
        }
    }
    if (lane == 0) {
        float wsum = 0.0f;
        for (int j=0; j<TOPK; ++j) wsum += sc[chosen[j]];
        const float inv = params[0] / (wsum + 1e-20f);
        for (int j=0; j<TOPK; ++j) {
            out_idx[t*TOPK+j] = uint(chosen[j]);
            out_w[t*TOPK+j] = sc[chosen[j]] * inv;
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(
        name="luckyroute_mass_prefix",
        input_names=["scores", "bias", "slots", "params"],
        output_names=["out_idx", "out_w"], source=_SOURCE,
    )


def route_mass_metal(scores, bias, slots, params, k, *, paid=False, uniform=False):
    """Route positive scores with fixed slot IDs. params holds scale and TV limit or penalty."""
    import mlx.core as mx
    if (type(paid) is not bool or type(uniform) is not bool or (paid and uniform)
            or scores.ndim != 2 or not 1 <= scores.shape[0] <= 16
            or type(k) is not int or not 1 <= k <= min(scores.shape[1], 16)
            or scores.shape[1] > 1024 or bias.shape != (scores.shape[1],)
            or slots.shape != bias.shape or params.shape != (2,)):
        raise ValueError("bad verify block, bias, slots, parameters or k")
    if (slots.dtype != mx.int32 or any(x.dtype != mx.float32 for x in (scores, bias, params))):
        raise TypeError("expected int32 slot table and float32 gate arrays")
    width, experts = scores.shape
    return _kernel()(
        inputs=[scores, bias, slots, params],
        template=[("NE", experts), ("TOPK", k), ("PAID", int(paid)), ("UNIFORM", int(uniform))],
        grid=(width * 32, 1, 1), threadgroup=(width * 32, 1, 1),
        output_shapes=[(width, k), (width, k)], output_dtypes=[mx.uint32, mx.float32],
    )
