"""Opt-in deep-layer MoE top-k pruning & real Metal-skipping hook for DeepSeek-V4.1.

oMLX 0.8.10rc1 ``decode_moe.py`` templates ``TOPK`` from ``config.n_activated_experts``.
Passing ``k_eff < 6`` shrinks Metal grids/simdgroups directly while renormalizing to exact ``route_scale``.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import cache, update_wrapper
import importlib, logging, os, re, sys, threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import numpy as np

logger = logging.getLogger(__name__)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_TRUTHY, _FALSY = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}
PRUNING_TIERS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "conservative": ((28, 5),), "balanced": ((24, 5),), "moderate": ((24, 4),),
    "tapered": ((20, 5), (28, 4)), "aggressive": ((16, 4),),
}

def parse_stage_schedule(spec: str, base_topk: int = 6) -> Tuple[Tuple[int, int], ...]:
    dedup: Dict[int, int] = {}
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        if ":" not in tok:
            raise ValueError(f"Invalid schedule entry {tok!r}; expected LAYER:K")
        lid, kval = (int(x.strip()) for x in tok.split(":", 1))
        if lid < 0 or not (1 <= kval <= base_topk):
            raise ValueError(f"Invalid stage ({lid}, {kval}) for base_topk={base_topk}")
        dedup[lid] = kval
    return tuple(sorted(dedup.items()))

@dataclass(frozen=True)
class DeepPruningConfig:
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
        if self.base_topk < 1 or not (1 <= self.adaptive_k_min <= self.base_topk) or any(l < 0 or not (1 <= k <= self.base_topk) for l, k in self.stages):
            raise ValueError(f"Invalid config: base_topk={self.base_topk}, stages={self.stages}, adaptive_k_min={self.adaptive_k_min}")
        if self.min_weight_ratio is not None and not (0.0 < float(self.min_weight_ratio) < 1.0):
            raise ValueError(f"min_weight_ratio must be in (0, 1), got {self.min_weight_ratio}")

    @classmethod
    def from_tier(cls, tier: str, *, base_topk: int = 6, preserve_prefill: bool = True, prefill_max_nb: int = 16, min_weight_ratio: Optional[float] = None) -> "DeepPruningConfig":
        key = tier.strip().lower()
        if key not in PRUNING_TIERS:
            raise ValueError(f"Unknown pruning tier {tier!r}; valid: {', '.join(sorted(PRUNING_TIERS))}")
        st = PRUNING_TIERS[key]
        return cls(True, base_topk, st, min_weight_ratio, min(l for l, _ in st), min(k for _, k in st), preserve_prefill, prefill_max_nb, key)

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None, *, base_topk: int = 6) -> "DeepPruningConfig":
        env = os.environ if environ is None else environ
        g = lambda k: env.get(k, "").strip()
        raw_en = g("OMLX_LR_PRUNE_ENABLED").lower()
        tier, sched, from_s, k_s, rat_s = (g(k) for k in ("OMLX_LR_PRUNE_TIER", "OMLX_LR_PRUNE_SCHEDULE", "OMLX_LR_PRUNE_FROM_LAYER", "OMLX_LR_PRUNE_K_DEEP", "OMLX_LR_PRUNE_MIN_WEIGHT_RATIO"))
        if raw_en in _FALSY or not (tier or sched or k_s or rat_s or raw_en in _TRUTHY):
            return cls(enabled=False, base_topk=base_topk)
        preserve, max_nb = g("OMLX_LR_PRUNE_PRESERVE_PREFILL").lower() not in _FALSY, int(g("OMLX_LR_PRUNE_PREFILL_MAX_NB") or "16")
        ratio, from_l = (float(rat_s) if rat_s else None), (int(from_s) if from_s else 24)
        if tier and not sched:
            return cls.from_tier(tier, base_topk=base_topk, preserve_prefill=preserve, prefill_max_nb=max_nb, min_weight_ratio=ratio)
        stages = parse_stage_schedule(sched, base_topk) if sched else ()
        if not stages and k_s:
            kd = int(k_s)
            if not (1 <= kd <= base_topk):
                raise ValueError(f"OMLX_LR_PRUNE_K_DEEP out of [1, {base_topk}]: {kd}")
            stages = ((from_l, kd),) if (kd < base_topk and ratio is None) else ()
        elif not stages and raw_en in _TRUTHY and ratio is None:
            stages = ((from_l, max(1, base_topk - 1)),)
        k_min = int(k_s) if k_s else min((k for _, k in stages), default=max(1, base_topk - 2))
        a_from = int(from_s) if from_s else min((l for l, _ in stages), default=24)
        return cls(any(k < base_topk for _, k in stages) or (ratio is not None and k_min < base_topk), base_topk, stages, ratio, a_from, k_min, preserve, max_nb)

    def k_for_layer(self, lid: Optional[int], base_topk: Optional[int] = None) -> int:
        kb = int(self.base_topk if base_topk is None else base_topk)
        if not self.enabled or lid is None:
            return kb
        matches = [min(kb, int(ks)) for fl, ks in self.stages if lid >= fl]
        return max(1, matches[-1] if matches else kb)

    def is_adaptive_layer(self, lid: Optional[int]) -> bool:
        return self.enabled and self.min_weight_ratio is not None and lid is not None and int(lid) >= self.adaptive_from_layer

    def k_min_for_layer(self, lid: Optional[int], base_topk: Optional[int] = None) -> int:
        fk = self.k_for_layer(lid, base_topk)
        return min(fk, max(1, self.adaptive_k_min)) if self.is_adaptive_layer(lid) else fk

    def schedule_by_layer(self, n_layers: int = 40) -> list[int]: return [self.k_for_layer(i) for i in range(n_layers)]

    def describe(self) -> str:
        if not self.enabled:
            return "disabled"
        parts = ([f"tier={self.tier_name}"] if self.tier_name else []) + (["stages=[" + ",".join(f"L>={l}:k={k}" for l, k in self.stages) + "]"] if self.stages else [])
        if self.min_weight_ratio is not None:
            parts.append(f"adaptive(L>={self.adaptive_from_layer},k_min={self.adaptive_k_min},ratio<{self.min_weight_ratio:.3f})")
        return " ".join(parts + [f"preserve_prefill={self.preserve_prefill}"])

@dataclass
class DeepPruningStats:
    total_calls: int = 0
    pruned_calls: int = 0
    total_baseline_slots: int = 0
    total_executed_slots: int = 0
    k_histogram: Dict[int, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, nb: int, base_topk: int, k_exec: int) -> None:
        with self._lock:
            self.total_calls += 1
            self.pruned_calls += int(k_exec < base_topk)
            self.total_baseline_slots += int(nb) * int(base_topk)
            self.total_executed_slots += int(nb) * int(k_exec)
            self.k_histogram[int(k_exec)] = self.k_histogram.get(int(k_exec), 0) + 1

    def reset(self) -> None:
        with self._lock:
            self.total_calls = self.pruned_calls = self.total_baseline_slots = self.total_executed_slots = 0
            self.k_histogram.clear()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            sk = max(0, self.total_baseline_slots - self.total_executed_slots)
            pct = (sk / self.total_baseline_slots * 100.0) if self.total_baseline_slots else 0.0
            return {"total_calls": self.total_calls, "pruned_calls": self.pruned_calls, "total_baseline_slots": self.total_baseline_slots,
                    "total_executed_slots": self.total_executed_slots, "skipped_slots": sk, "slot_skip_pct": round(pct, 3), "k_histogram": dict(sorted(self.k_histogram.items()))}


class _PrunedConfigProxy:
    __slots__ = ("_base", "n_activated_experts")
    def __init__(self, base: Any, k_eff: int) -> None: self._base, self.n_activated_experts = base, int(k_eff)
    def __getattr__(self, name: str) -> Any: return getattr(self._base, name)


_PROXY_CACHE: Dict[Tuple[int, int], Tuple[Any, _PrunedConfigProxy]] = {}
_ACTIVE_CONFIG: DeepPruningConfig = DeepPruningConfig(enabled=False)
_STATS = DeepPruningStats()
_PATCH_ORIGINALS: Dict[str, Any] = {}
_PATCH_LOCK = threading.Lock()
get_active_pruning_config = lambda: _ACTIVE_CONFIG
get_pruning_stats = lambda: _STATS

def set_active_pruning_config(cfg: Optional[DeepPruningConfig]) -> DeepPruningConfig:
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg if cfg is not None else DeepPruningConfig(enabled=False)
    return _ACTIVE_CONFIG

def _get_config_proxy(config: Any, k_eff: int) -> _PrunedConfigProxy:
    key = (id(config), int(k_eff))
    hit = _PROXY_CACHE.get(key)
    if hit is None or hit[0] is not config:
        if len(_PROXY_CACHE) > 256:
            _PROXY_CACHE.clear()
        hit = (config, _PrunedConfigProxy(config, k_eff))
        _PROXY_CACHE[key] = hit
    return hit[1]

def resolve_moe_layer_id(moe: Any) -> Optional[int]:
    for obj in (moe, getattr(moe, "gate", None)):
        for attr in ("_lr_layer_id", "_layer", "_hr_lid", "_layer_id"):
            val = getattr(obj, attr, None) if obj is not None else None
            if isinstance(val, int):
                return val
    slots = getattr(getattr(moe, "experts", None), "slots", None)
    if slots is None:
        return None
    if isinstance(getattr(slots, "_layer_id", None), int):
        return int(slots._layer_id)
    m = _LAYER_RE.search(str(getattr(slots, "prefix", "") or ""))
    return int(m.group(1)) if m else None

def _stamp_layer_id(moe: Any, lid: Optional[int]) -> None:
    if lid is not None:
        for obj in (moe, getattr(moe, "gate", None)):
            if obj is not None and getattr(obj, "_lr_layer_id", None) is None:
                try: object.__setattr__(obj, "_lr_layer_id", lid)
                except Exception: pass

def prune_topk_weights_numpy(
    scores: np.ndarray, bias: Optional[np.ndarray], *, topk: int = 6, k_target: int = 6,
    route_scale: float = 2.5, min_weight_ratio: Optional[float] = None, k_min: int = 4, norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    sc = np.asarray(scores, dtype=np.float32)
    prefix, ne = sc.shape[:-1], int(sc.shape[-1])
    sc_2d = sc.reshape(-1, ne)
    eff = sc_2d if bias is None else (sc_2d + np.asarray(bias, dtype=np.float32))
    k_cap = max(1, min(int(k_target), int(topk), ne))
    k_floor = max(1, min(int(k_min), k_cap))
    order = np.argsort(-eff, axis=-1, kind="stable")[:, :k_cap].astype(np.uint32)
    raw_w = np.take_along_axis(sc_2d, order.astype(np.int64), axis=-1)
    if min_weight_ratio is None or k_floor >= k_cap:
        out_idx, out_raw, k_disp = order, raw_w, k_cap
    else:
        keep = np.ones((sc_2d.shape[0], k_cap), dtype=bool)
        keep[:, k_floor:] = (raw_w[:, k_floor:] / np.maximum(raw_w[:, 0:1], np.float32(1e-20))) >= np.float32(min_weight_ratio)
        k_disp = max(k_floor, int(np.max(np.sum(keep, axis=-1))))
        out_idx, out_raw = np.empty((sc_2d.shape[0], k_disp), dtype=np.uint32), np.zeros((sc_2d.shape[0], k_disp), dtype=np.float32)
        for b in range(sc_2d.shape[0]):
            pos = np.flatnonzero(keep[b])
            out_idx[b, :pos.size], out_raw[b, :pos.size] = order[b, pos], raw_w[b, pos]
            if pos.size < k_disp:
                out_idx[b, pos.size:] = out_idx[b, 0]
    w = (out_raw / (np.sum(out_raw, axis=-1, keepdims=True) + np.float32(1e-20))) if (norm_topk_prob and k_disp > 1) else out_raw
    return out_idx.reshape(*prefix, k_disp), (w * np.float32(route_scale)).astype(np.float32).reshape(*prefix, k_disp), k_disp

def _compact_adaptive_mlx(mx: Any, idx_2d: Any, raw_2d: Any, k_floor: int, min_ratio: float, r_scale: float, norm_p: bool) -> Tuple[Any, Any, int]:
    k_cap = int(idx_2d.shape[-1])
    r_idx = mx.arange(k_cap, dtype=mx.int32)[None, :]
    keep = (r_idx < k_floor) | ((raw_2d / mx.maximum(raw_2d[:, 0:1], mx.array(1e-20, dtype=mx.float32))) >= float(min_ratio))
    k_disp = max(k_floor, int(mx.max(mx.sum(keep.astype(mx.int32), axis=-1)).item()))
    perm = mx.argsort(mx.where(keep, r_idx, r_idx + k_cap), axis=-1)[:, :k_disp]
    c_idx, c_keep = mx.take_along_axis(idx_2d, perm, axis=-1), mx.take_along_axis(keep, perm, axis=-1)
    c_raw = mx.where(c_keep, mx.take_along_axis(raw_2d, perm, axis=-1), mx.array(0.0, dtype=mx.float32))
    out_idx = mx.where(c_keep, c_idx, mx.broadcast_to(c_idx[:, 0:1], c_idx.shape))
    out_w = (c_raw / (mx.sum(c_raw, axis=-1, keepdims=True) + 1e-20) * float(r_scale)) if (norm_p and k_disp > 1) else (c_raw * float(r_scale))
    return out_idx.astype(mx.uint32), out_w.astype(mx.float32), k_disp

def prune_topk_weights_mlx(
    mx: Any, scores: Any, bias: Optional[Any], *, topk: int = 6, k_target: int = 6,
    route_scale: float = 2.5, min_weight_ratio: Optional[float] = None, k_min: int = 4, norm_topk_prob: bool = True,
) -> Tuple[Any, Any, int]:
    prefix, ne = tuple(scores.shape[:-1]), int(scores.shape[-1])
    sc_2d = scores.astype(mx.float32).reshape(-1, ne)
    eff = sc_2d if bias is None else (sc_2d + bias.astype(mx.float32))
    k_cap, k_floor = max(1, min(int(k_target), int(topk), ne)), max(1, min(int(k_min), int(k_target), int(topk), ne))
    idx_top = mx.argsort(-eff, axis=-1)[..., :k_cap].astype(mx.uint32)
    raw_w = mx.take_along_axis(sc_2d, idx_top.astype(mx.int32), axis=-1)
    if min_weight_ratio is None or k_floor >= k_cap:
        w = (raw_w / (mx.sum(raw_w, axis=-1, keepdims=True) + 1e-20) * float(route_scale)) if (norm_topk_prob and k_cap > 1) else (raw_w * float(route_scale))
        return idx_top.reshape(*prefix, k_cap), w.astype(mx.float32).reshape(*prefix, k_cap), k_cap
    o_idx, o_w, k_disp = _compact_adaptive_mlx(mx, idx_top, raw_w, k_floor, min_weight_ratio, route_scale, norm_topk_prob)
    return o_idx.reshape(*prefix, k_disp), o_w.reshape(*prefix, k_disp), k_disp


def _dispatch_adaptive_decode_moe_parts(
    dm: Any, moe: Any, x: Any, config: Any, cfg: DeepPruningConfig, lid: int, *, mma: Any, xq: Any, normed: Any, own_xq: Any, beside: Any, orig_parts: Any,
) -> Any:
    mx, nb, base_k = getattr(dm, "mx", None), int(x.shape[0]), int(config.n_activated_experts)
    k_tgt, k_min = cfg.k_for_layer(lid, base_k), cfg.k_min_for_layer(lid, base_k)
    if mx is None or not all(hasattr(dm, a) for a in ("_gate", "_formats", "_kernels_nb", "_UP_NB", "_UP_NB_MMA")):
        _STATS.record(nb, base_k, k_tgt)
        return orig_parts(moe, x, _get_config_proxy(config, k_tgt), mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)
    dim, inter, ne = int(config.dim), int(config.moe_inter_dim), int(config.n_routed_experts)
    slots = getattr(getattr(moe, "experts", None), "slots", None)
    e, s = (slots.expert if slots is not None else moe.experts), moe.shared_experts
    fmts = tuple(dm.weight_format(getattr(m, n, None)) for m in (e, s) for n in ("w1", "w3", "w2")) if (slots is not None and hasattr(dm, "weight_format")) else tuple(dm._formats(moe))
    use_mma = (dm.use_mma(nb) if mma is None else bool(mma)) and all(f and f[0] in ("mxfp8", "affine") for f in fmts[3:])
    rot_x, rot_h = dm._oqh_io(fmts)
    scores, xq_all = dm._gate(moe, x, config)
    bias = moe.gate.routing_bias() if hasattr(moe.gate, "routing_bias") else getattr(moe.gate, "bias", None)
    zs_from, st_mx = int(os.environ.get("OMLX_LR_ZERO_SYNC_FROM_LAYER", "-1").strip() or "-1"), (getattr(slots, "_slot_table_mx", None) if slots is not None else None)
    zero_sync = slots is not None and zs_from >= 0 and lid >= zs_from and not getattr(slots, "free", True) and st_mx is not None
    if zero_sync:
        base_b = bias if bias is not None else mx.zeros((ne,), dtype=mx.float32)
        bias = mx.where(st_mx >= 0, base_b, mx.array(-1e9, dtype=base_b.dtype))
    idx_2d, w_2d, k_b = prune_topk_weights_mlx(mx, scores.reshape(nb, ne), bias, topk=base_k, k_target=k_tgt, route_scale=float(getattr(config, "route_scale", 2.5)), min_weight_ratio=cfg.min_weight_ratio, k_min=k_min, norm_topk_prob=bool(getattr(config, "norm_topk_prob", True)))
    _STATS.record(nb, base_k, k_b)
    if zero_sync:
        slots.hits = int(getattr(slots, "hits", 0)) + int(nb * k_b)
        slot_idx = mx.take(st_mx, idx_2d.reshape(-1)).astype(mx.int32)
    else:
        slot_idx = (slots.route(idx_2d) if slots is not None else idx_2d).reshape(-1).astype(mx.int32)
    lim, factory = dm._const((float(getattr(config, "swiglu_limit", 0.0)),)), getattr(dm, "_lr_prune_adaptive_up_factory", None)
    if factory is None:
        from luckyroute.omlx_accel_0810 import _build_slot_up_source
        @cache
        def _up_factory(use_m: bool, f_key: Any) -> Any:
            rx, rh = dm._oqh_io(f_key)
            return mx.fast.metal_kernel(name=f"lr_prune_up_nb_{'mma_' if use_m else ''}{dm.format_tag(f_key)}", input_names=["in_slots", "in_w", "limit", "xq", "w1", "s1p", "b1p", "w3", "s3p", "b3p", "sw1", "ss1", "sb1", "sw3", "ss3", "sb3"] + ["xr"] * rx, output_names=["hq", "hqs"] + ["hb"] * rh, source=_build_slot_up_source(dm._UP_NB_MMA if use_m else dm._UP_NB), header=dm.format_macros(zip(dm._ROLES, f_key)) + dm._HEADER)
        factory = _up_factory
        setattr(dm, "_lr_prune_adaptive_up_factory", factory)
    _, down_r, down_s = dm._kernels_nb(use_mma, fmts)
    hq, hqs, *hb = factory(use_mma, fmts)(inputs=[slot_idx, w_2d.reshape(-1).astype(mx.float32), lim, xq_all, *dm._parts(e.w1), *dm._parts(e.w3), *dm._parts(s.w1), *dm._parts(s.w3)] + ([e.w1.rotate(x)] if rot_x else []), template=[("TOPK", k_b), ("DIM", dim), ("INTER", inter), ("NB", nb)], grid=((nb * k_b + 1) * 256, inter // 32, 1), threadgroup=(256, 1, 1), output_shapes=[(nb * k_b * inter,), (nb * inter,)] + [(nb * k_b * inter,)] * rot_h, output_dtypes=[mx.float32, mx.float32] + [mx.bfloat16] * rot_h)
    partial = down_r(inputs=[hq, slot_idx, *dm._parts(e.w2)] + [e.w2.rotate(h.reshape(nb * k_b, inter)) for h in hb], template=[("TOPK", k_b), ("DIM", dim), ("INTER", inter)], grid=(nb * k_b * 32, dim // 4, 1), threadgroup=(k_b * 32, 1, 1), output_shapes=[(nb * dim,)], output_dtypes=[mx.float32])[0]
    out = down_s(inputs=[hqs, partial, *dm._parts(s.w2)], template=[("DIM", dim), ("INTER", inter), ("NB", nb)], grid=(dim // 8 * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(nb, dim)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(nb, dim), None, idx_2d.reshape(nb, k_b), w_2d.reshape(nb, k_b)


def _wrap_attr(key: str, target: Any, attr: str, make_fn: Any, hooks: list[str], label: str) -> None:
    orig = getattr(target, attr, None)
    if callable(orig):
        if not getattr(orig, "_lr_prune_wrapped", False):
            _PATCH_ORIGINALS[key] = (target, attr, orig)
            w = make_fn(orig)
            update_wrapper(w, orig)
            setattr(w, "_lr_prune_wrapped", True)
            setattr(target, attr, w)
        hooks.append(label)

def _try_import(names: Tuple[str, ...]) -> Optional[Any]:
    for n in names:
        try: return importlib.import_module(n)
        except Exception: pass
    return None

def _prune_gate(orig_g: Any, self: Any, x: Any, image_mask: Any = None, sequence_start: bool = False) -> Tuple[Any, Any]:
    cur, lid, c = _ACTIVE_CONFIG, resolve_moe_layer_id(self), getattr(self, "_config", None)
    if not cur.enabled or lid is None or c is None:
        return orig_g(self, x, image_mask, sequence_start)
    base_k, n_tok = int(getattr(c, "n_activated_experts", cur.base_topk)), (int(x.size // x.shape[-1]) if getattr(x, "ndim", 0) >= 2 else 1)
    k_tgt, is_adapt = cur.k_for_layer(lid, base_k), cur.is_adaptive_layer(lid)
    if (k_tgt >= base_k and not is_adapt) or (cur.preserve_prefill and n_tok > cur.prefill_max_nb):
        return orig_g(self, x, image_mask, sequence_start)
    idx_f, w_f = orig_g(self, x, image_mask, sequence_start)
    import mlx.core as mx
    r_scale, norm_p = float(getattr(c, "route_scale", 2.5)), bool(getattr(c, "norm_topk_prob", True))
    if not is_adapt:
        w_p = w_f[..., :k_tgt].astype(mx.float32)
        w_p = (w_p / (mx.sum(w_p, axis=-1, keepdims=True) + 1e-20) * r_scale) if (norm_p and k_tgt > 1) else w_p
        _STATS.record(n_tok, base_k, k_tgt)
        return idx_f[..., :k_tgt], w_p
    pfx = tuple(idx_f.shape[:-1])
    o_idx, o_w, k_d = _compact_adaptive_mlx(mx, idx_f[..., :k_tgt].reshape(-1, k_tgt), w_f[..., :k_tgt].astype(mx.float32).reshape(-1, k_tgt), cur.k_min_for_layer(lid, base_k), float(cur.min_weight_ratio), r_scale, norm_p)
    _STATS.record(n_tok, base_k, k_d)
    return o_idx.reshape(*pfx, k_d), o_w.reshape(*pfx, k_d)

def _prune_parts(dm: Any, orig_p: Any, moe: Any, x: Any, config: Any, mma: Any = None, xq: Any = None, normed: Any = None, own_xq: Any = None, beside: Any = ()) -> Any:
    cur, nb, base_k = _ACTIVE_CONFIG, int(x.shape[0]), int(getattr(config, "n_activated_experts", _ACTIVE_CONFIG.base_topk))
    lid = resolve_moe_layer_id(moe) if cur.enabled else None
    _stamp_layer_id(moe, lid)
    if not cur.enabled or lid is None or (cur.preserve_prefill and nb > cur.prefill_max_nb):
        if cur.enabled: _STATS.record(nb, base_k, base_k)
        return orig_p(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)
    if cur.is_adaptive_layer(lid):
        return _dispatch_adaptive_decode_moe_parts(dm, moe, x, config, cur, lid, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside, orig_parts=orig_p)
    k_eff = cur.k_for_layer(lid, base_k)
    _STATS.record(nb, base_k, k_eff)
    return orig_p(moe, x, _get_config_proxy(config, k_eff) if k_eff < base_k else config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

def _prune_fused(dm: Any, orig_f: Any, moe: Any, x: Any, config: Any) -> Any:
    cur, base_k = _ACTIVE_CONFIG, int(getattr(config, "n_activated_experts", _ACTIVE_CONFIG.base_topk))
    lid = resolve_moe_layer_id(moe) if cur.enabled else None
    _stamp_layer_id(moe, lid)
    if not cur.enabled or lid is None:
        if cur.enabled: _STATS.record(1, base_k, base_k)
        return orig_f(moe, x, config)
    if cur.is_adaptive_layer(lid):
        out, routed, idx, w = dm.decode_moe_parts(moe, x.reshape(1, -1), config, mma=False)
        return (dm.whole_output(out, routed) if hasattr(dm, "whole_output") else out).reshape(x.shape), idx.reshape(-1), w.reshape(-1)
    k_eff = cur.k_for_layer(lid, base_k)
    _STATS.record(1, base_k, k_eff)
    return orig_f(moe, x, _get_config_proxy(config, k_eff) if k_eff < base_k else config)

def install_deep_pruning_patch(
    cfg: Optional[DeepPruningConfig] = None, *, environ: Optional[Mapping[str, str]] = None,
    decode_moe_mod: Optional[Any] = None, language_mod: Optional[Any] = None, force_install_hooks: bool = False,
) -> Dict[str, Any]:
    resolved = cfg if cfg is not None else DeepPruningConfig.from_env(environ)
    if not resolved.enabled and not force_install_hooks:
        return {"installed": False, "enabled": False, "description": "disabled", "hooks": []}
    with _PATCH_LOCK:
        set_active_pruning_config(resolved)
        dm = decode_moe_mod or _try_import(("omlx.patches.deepseek_v41.decode_moe", "deepseek_v41.decode_moe"))
        lm = language_mod or _try_import(("omlx.patches.deepseek_v41.language", "deepseek_v41.language"))
        hooks: list[str] = []
        if lm is not None:
            moe_cls, gate_cls = getattr(lm, "MoE", None), getattr(lm, "Gate", None)
            if moe_cls is not None:
                _wrap_attr("moe_init", moe_cls, "__init__", lambda o: lambda s, c, layer=None, *a, **kw: (o(s, c, layer, *a, **kw), _stamp_layer_id(s, layer if isinstance(layer, int) else None))[0], hooks, "MoE.__init__")
                _wrap_attr("moe_call", moe_cls, "__call__", lambda o: lambda s, *a, **kw: (_stamp_layer_id(s, resolve_moe_layer_id(s)), o(s, *a, **kw))[1], hooks, "MoE.__call__")
            if gate_cls is not None:
                _wrap_attr("gate_call", gate_cls, "__call__", lambda o: lambda s, x, im=None, ss=False: _prune_gate(o, s, x, im, ss), hooks, "Gate.__call__")
        if dm is not None:
            _wrap_attr("decode_moe_parts", dm, "decode_moe_parts", lambda o: lambda m, x, c, mma=None, xq=None, normed=None, own_xq=None, beside=(): _prune_parts(dm, o, m, x, c, mma, xq, normed, own_xq, beside), hooks, "decode_moe.decode_moe_parts")
            _wrap_attr("fused_decode_moe", dm, "fused_decode_moe", lambda o: lambda m, x, c: _prune_fused(dm, o, m, x, c), hooks, "decode_moe.fused_decode_moe")
        if resolved.enabled:
            logger.info("DEEP_PRUNING_PATCH_ACTIVE: %s hooks=%s", resolved.describe(), hooks)
        return {"installed": bool(hooks), "enabled": resolved.enabled, "description": resolved.describe(), "hooks": hooks}

def uninstall_deep_pruning_patch() -> None:
    with _PATCH_LOCK:
        set_active_pruning_config(DeepPruningConfig(enabled=False))
        for key in list(_PATCH_ORIGINALS):
            target, attr, orig = _PATCH_ORIGINALS.pop(key)
            setattr(target, attr, orig)
        _PROXY_CACHE.clear()

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--check-config":
        cfg = DeepPruningConfig.from_env()
        print(f"deep_pruning: enabled={cfg.enabled} {cfg.describe()}")
        return 0
    from luckyroute import omlx_accel_0810
    omlx_accel_0810.install_patches()
    install_deep_pruning_patch()
    from omlx.cli import main as omlx_main  # type: ignore
    sys.argv = ["omlx", *args]
    res = omlx_main()
    return int(res) if isinstance(res, int) else 0

if __name__ == "__main__":
    raise SystemExit(main())
