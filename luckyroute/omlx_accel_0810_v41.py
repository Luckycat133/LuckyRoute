"""DeepSeek-V4.1 acceleration helpers for oMLX 0.8.10rc1."""

from __future__ import annotations

import fcntl
import functools
import importlib
import logging
import os
import threading
from typing import Any, Optional

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)

_DARWIN_F_NOCACHE = 48
_V41_FIRST_VERIFY_LOGGED = False
_VERIFY_MMA_ACTIVE = threading.local()
_V41_PATCH_STATE: dict[str, Any] = {
    "warm_depth": None,
    "verify_mma": False,
    "dspark_short_window": False,
    "dspark_short_queue": False,
    "dspark_copies_follow": False,
    "dspark_gpu_sample": False,
    "dspark_expect_l0": False,
    "dspark_head_qbits": None,
}


def _env_truthy(name: str, default: str = "0") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val in {"1", "true", "yes", "on"}


def cached_slot_table(slots: Any) -> Optional[mx.array]:
    """Return an O(1) cached MLX int32 expert-to-slot table for ``slots``."""
    if slots is None:
        return None
    slot_of = getattr(slots, "slot_of", None) or {}
    plan_count = int(getattr(getattr(slots, "plan", None), "count", 0) or 0)
    key = (
        int(getattr(slots, "misses", 0)),
        len(slot_of),
        int(getattr(slots, "capacity", 0)),
        plan_count,
    )
    cached = getattr(slots, "_slot_table_mx", None)
    if cached is not None and getattr(slots, "_slot_table_key", None) == key:
        return cached

    capacity = int(getattr(slots, "capacity", 0))
    n_exp = max([capacity, plan_count, *(int(k) + 1 for k in slot_of.keys())], default=0)
    if n_exp <= 0:
        return None

    table_np = np.full((n_exp,), -1, dtype=np.int32)
    for eid, slot_idx in slot_of.items():
        eid_i = int(eid)
        if 0 <= eid_i < n_exp:
            table_np[eid_i] = int(slot_idx)

    table_mx = mx.array(table_np, dtype=mx.int32)
    try:
        setattr(slots, "_slot_table_mx", table_mx)
        setattr(slots, "_slot_table_key", key)
    except Exception:
        pass
    return table_mx


def _apply_nocache(plan: Any) -> None:
    """Best-effort Darwin F_NOCACHE hint on open safetensors file descriptors."""
    fds = getattr(plan, "_fds", None)
    if not isinstance(fds, dict):
        return
    for fd in fds.values():
        if isinstance(fd, int) and fd >= 0:
            try:
                fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            except OSError:
                pass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _mx_clear_cache() -> None:
    clear_fn = getattr(mx, "clear_cache", None)
    if callable(clear_fn):
        try:
            clear_fn()
            return
        except Exception:
            pass
    metal_mod = getattr(mx, "metal", None)
    metal_clear = getattr(metal_mod, "clear_cache", None)
    if callable(metal_clear):
        try:
            metal_clear()
        except Exception:
            pass


def seed_slots_v41_0810(
    plan: Any,
    slots: Any,
    prefix: str,
    hot_ids: list[int] | tuple[int, ...],
    *,
    sync_k: int = 64,
    async_enabled: bool = False,
    executor: Any = None,
    chunk_size: Optional[int] = None,
) -> int:
    """Seed hot MoE expert slots synchronously via ``slots.ensure_ids`` in bounded chunks."""
    _ = (async_enabled, executor)
    if slots is None or plan is None:
        return 0
    _apply_nocache(plan)

    cap = int(getattr(slots, "capacity", 0) or 0)
    n_exp = int(getattr(plan, "count", 0) or 0)

    deduped: list[int] = []
    seen: set[int] = set()
    for e in hot_ids:
        eid = int(e)
        if n_exp > 0:
            if not (0 <= eid < n_exp):
                continue
        elif eid < 0:
            continue
        if eid not in seen:
            seen.add(eid)
            deduped.append(eid)

    raw_k = max(0, int(sync_k))
    limit = min(raw_k, cap) if cap > 0 else raw_k
    sync_ids = deduped[:limit]

    if chunk_size is not None:
        eff_chunk = max(1, int(chunk_size))
    else:
        eff_chunk = max(1, _env_int("OMLX_LR_HOT_INIT_CHUNK_SIZE", 16))

    sync_seeded = 0
    ensure_ids = getattr(slots, "ensure_ids", None)
    if sync_ids and callable(ensure_ids):
        chunked = len(sync_ids) > eff_chunk
        if not chunked:
            ensure_ids(sync_ids)
        else:
            for start_idx in range(0, len(sync_ids), eff_chunk):
                chunk = sync_ids[start_idx : start_idx + eff_chunk]
                ensure_ids(chunk)
                expert = getattr(slots, "expert", None)
                params_fn = getattr(expert, "parameters", None)
                if callable(params_fn):
                    try:
                        params = params_fn()
                        if isinstance(params, dict):
                            leaves = []
                            stack = list(params.values())
                            while stack:
                                cur = stack.pop()
                                if isinstance(cur, mx.array):
                                    leaves.append(cur)
                                elif isinstance(cur, dict):
                                    stack.extend(cur.values())
                                elif isinstance(cur, (list, tuple)):
                                    stack.extend(cur)
                            if leaves:
                                mx.eval(*leaves)
                    except Exception:
                        pass
                _mx_clear_cache()
            uses = getattr(slots, "_uses", None)
            clock = getattr(slots, "_clock", None)
            if isinstance(uses, dict) and isinstance(clock, int):
                for eid in sync_ids:
                    if eid in uses:
                        uses[eid] = (1.0, clock)
        cached_slot_table(slots)
        sync_seeded = len(sync_ids)

    _apply_nocache(plan)
    free = getattr(slots, "free", None)
    free_count = len(free) if free is not None else 0

    if prefix.endswith(".0") or prefix.endswith(".39"):
        logger.info(
            "HOT_INIT_0810 %s: sync_seeded=%d free=%d (via ensure_ids)",
            prefix,
            sync_seeded,
            free_count,
        )
    return sync_seeded


def flush_deferred_hot_init(target: Any, *, chunk_size: Optional[int] = None) -> int:
    """Flush deferred hot-init slot seeding queued during ``ExpertOffloadPlan.bind``."""
    if target is None:
        return 0
    plan = getattr(target, "_moe_offload_plan", None)
    if plan is None:
        plan = target
    pending = getattr(plan, "_lr_deferred_hot_init", None)
    if not isinstance(pending, list) or not pending:
        return 0
    entries = list(pending)
    pending.clear()

    _mx_clear_cache()
    total_seeded = 0
    for entry in entries:
        if not (isinstance(entry, tuple) and len(entry) >= 4):
            continue
        slots, prefix, hot_ids, item_sync_k = entry[:4]
        if slots is None:
            continue
        setattr(slots, "_lr_hot_init_pending", False)
        if getattr(slots, "_lr_0810_seeded", False):
            continue
        seeded = seed_slots_v41_0810(
            plan,
            slots,
            prefix,
            hot_ids,
            sync_k=item_sync_k,
            chunk_size=chunk_size,
        )
        setattr(slots, "_lr_0810_seeded", True)
        total_seeded += seeded
    _mx_clear_cache()
    logger.info("HOT_INIT_0810_DEFERRED_FLUSH: layers=%d total_seeded=%d", len(entries), total_seeded)
    return total_seeded


def _load_v41_modules() -> Optional[tuple[Any, Any, Any]]:
    """Load DeepSeek-V4.1 patch modules from oMLX 0.8.10rc1 if available."""
    candidates = (
        (
            "omlx.patches.deepseek_v41.dspark",
            "omlx.patches.deepseek_v41.mtp",
            "omlx.patches.deepseek_v41.decode_fused",
        ),
        (
            "deepseek_v41.dspark",
            "deepseek_v41.mtp",
            "deepseek_v41.decode_fused",
        ),
    )
    for d_name, m_name, f_name in candidates:
        try:
            d_mod = importlib.import_module(d_name)
            m_mod = importlib.import_module(m_name)
            f_mod = importlib.import_module(f_name)
            return d_mod, m_mod, f_mod
        except Exception:
            continue
    return None


def _heads_are_2d(model: Any) -> bool:
    """Verify confidence_head and markov_head weights are 2D (not 3D depth-indexed)."""
    mtp_stages = getattr(model, "mtp", None) or ()
    if not mtp_stages:
        return True
    final = mtp_stages[-1]
    for attr in ("confidence_head", "markov_head"):
        head = getattr(final, attr, None)
        if head is None:
            continue
        weight = getattr(head, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) >= 3:
            return False
    return True


def install_v41_warm_depth_patch() -> Optional[int]:
    """Optionally widen MTP warm draft depth via ``OMLX_LR_MTP_DEPTH``."""
    raw_env = os.environ.get("OMLX_LR_MTP_DEPTH", "").strip()
    if not raw_env:
        return None
    try:
        raw = int(raw_env)
    except ValueError:
        return None
    if raw <= 5:
        return None

    loaded = _load_v41_modules()
    if loaded is None:
        return None
    dspark_mod, mtp_mod, decode_fused_mod = loaded

    max_batch = int(getattr(decode_fused_mod, "MAX_BATCH", 8))
    max_draft = max(5, max_batch - 1)
    want = min(raw, max_draft)
    if want <= 5:
        return None

    mixin = getattr(mtp_mod, "DSparkMixin", None)
    if mixin is not None and hasattr(mixin, "configure_mtp"):
        orig_configure = mixin.configure_mtp
        if not getattr(orig_configure, "_lr_warm_depth_wrapped", False):
            def _wrapped_configure(self: Any, enabled: bool, depth: int, verify_only: bool = False) -> Any:
                cfg = getattr(self, "_config", None)
                if cfg is not None and not hasattr(self, "_lr_orig_dspark_block_size"):
                    orig_bs_init = getattr(cfg, "dspark_block_size", None)
                    if isinstance(orig_bs_init, int):
                        self._lr_orig_dspark_block_size = orig_bs_init
                orig_bs = getattr(self, "_lr_orig_dspark_block_size", getattr(cfg, "dspark_block_size", None) if cfg is not None else None)
                elevated = False
                if not enabled:
                    if cfg is not None and hasattr(self, "_lr_orig_dspark_block_size"):
                        cfg.dspark_block_size = self._lr_orig_dspark_block_size
                    return orig_configure(self, enabled, depth, verify_only=verify_only)
                if _heads_are_2d(self) and cfg is not None and isinstance(orig_bs, int) and want > orig_bs:
                    cfg.dspark_block_size = want
                    elevated = True
                res = orig_configure(self, enabled, min(max(int(depth), int(want)), max_draft) if _heads_are_2d(self) else depth, verify_only=verify_only)
                if _heads_are_2d(self):
                    cur_depth = int(getattr(self, "_omlx_mtp_depth", depth))
                    self._omlx_mtp_depth = min(max(cur_depth, want), max_draft)
                    if elevated and not getattr(self, "_lr_warm_depth_logged", False):
                        setattr(self, "_lr_warm_depth_logged", True)
                        logger.info(
                            "WARM_DEPTH_0810: elevated dspark_block_size %d -> %d (mtp_depth=%d)",
                            orig_bs,
                            want,
                            self._omlx_mtp_depth,
                        )
                return res

            setattr(_wrapped_configure, "_lr_warm_depth_wrapped", True)
            mixin.configure_mtp = _wrapped_configure

    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    if dspark_block is not None and hasattr(dspark_block, "queue_block"):
        orig_queue_block = dspark_block.queue_block
        if not getattr(orig_queue_block, "_lr_warm_depth_wrapped", False):
            @functools.wraps(orig_queue_block)
            def _wrapped_queue_block(
                self: Any,
                model: Any,
                main_hidden: Any,
                row: Any,
                anchor: Any,
                cache: Any,
                depth: int,
            ) -> Any:
                cfg = getattr(model, "_config", None)
                if cfg is None or not _heads_are_2d(model):
                    return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
                orig_block_size = getattr(cfg, "dspark_block_size", depth)
                effective_depth = min(max(int(depth), int(want)), max_draft)
                try:
                    if effective_depth > orig_block_size:
                        cfg.dspark_block_size = effective_depth
                    return orig_queue_block(
                        self, model, main_hidden, row, anchor, cache, effective_depth
                    )
                finally:
                    cfg.dspark_block_size = orig_block_size

            setattr(_wrapped_queue_block, "_lr_warm_depth_wrapped", True)
            dspark_block.queue_block = _wrapped_queue_block

    if hasattr(dspark_mod, "proposal_hidden"):
        orig_proposal_hidden = dspark_mod.proposal_hidden
        if not getattr(orig_proposal_hidden, "_lr_warm_depth_wrapped", False):
            def _wrapped_proposal_hidden(
                model: Any,
                input_ids: Any,
                cache: Any,
                draft_length: Optional[int] = None,
            ) -> Any:
                cfg = getattr(model, "_config", None)
                if cfg is None or not _heads_are_2d(model):
                    return orig_proposal_hidden(model, input_ids, cache, draft_length)
                orig_block_size = getattr(cfg, "dspark_block_size", 1)
                effective_width = min(
                    max(int(draft_length or orig_block_size), int(want)),
                    max_draft,
                )
                try:
                    if effective_width > orig_block_size:
                        cfg.dspark_block_size = effective_width
                    return orig_proposal_hidden(model, input_ids, cache, effective_width)
                finally:
                    cfg.dspark_block_size = orig_block_size

            setattr(_wrapped_proposal_hidden, "_lr_warm_depth_wrapped", True)
            dspark_mod.proposal_hidden = _wrapped_proposal_hidden

    _V41_PATCH_STATE["warm_depth"] = want
    return want


def install_v41_verify_mma_patch() -> bool:
    """Optionally enable MMA tiles on ``decode_block_verify_nb`` via ``OMLX_LR_VERIFY_MMA``."""
    if not _env_truthy("OMLX_LR_VERIFY_MMA", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    _, _, decode_fused_mod = loaded

    has_nb = callable(getattr(decode_fused_mod, "decode_block_verify_nb", None))
    target_name = "decode_block_verify_nb" if has_nb else "decode_block_verify"
    orig_verify = getattr(decode_fused_mod, target_name, None)
    if not callable(orig_verify):
        return False

    if getattr(orig_verify, "_lr_verify_mma_wrapped", False):
        _V41_PATCH_STATE["verify_mma"] = True
        return True

    dm_mod = getattr(decode_fused_mod, "DM", None)
    mma_min_batch = int(getattr(dm_mod, "MMA_MIN_BATCH", 4))

    orig_q_kv = getattr(decode_fused_mod, "_q_kv_mixes", None)
    if callable(orig_q_kv) and not getattr(orig_q_kv, "_lr_verify_mma_wrapped", False):
        def _permanent_q_kv(b: Any, x: Any, xq: Any, h_in: Any, cos: Any, sin: Any, cfg: Any, mma: Any, exact: Any = False) -> Any:
            if getattr(_VERIFY_MMA_ACTIVE, "on", False):
                mma = True
            return orig_q_kv(b, x, xq, h_in, cos, sin, cfg, mma, exact)
        setattr(_permanent_q_kv, "_lr_verify_mma_wrapped", True)
        decode_fused_mod._q_kv_mixes = _permanent_q_kv

    orig_attn_out = getattr(decode_fused_mod, "_attn_out", None)
    if callable(orig_attn_out) and not getattr(orig_attn_out, "_lr_verify_mma_wrapped", False):
        def _permanent_attn_out(b: Any, oq: Any, h_in: Any, coef: Any, cfg: Any, tiles: Any, mma: Any, exact: Any = False) -> Any:
            if getattr(_VERIFY_MMA_ACTIVE, "on", False):
                tiles = True
                mma = True
            return orig_attn_out(b, oq, h_in, coef, cfg, tiles, mma, exact)
        setattr(_permanent_attn_out, "_lr_verify_mma_wrapped", True)
        decode_fused_mod._attn_out = _permanent_attn_out

    orig_ffn_half = getattr(decode_fused_mod, "_ffn_half", None)
    if callable(orig_ffn_half) and not getattr(orig_ffn_half, "_lr_verify_mma_wrapped", False):
        def _permanent_ffn_half(b: Any, normed: Any, h_in: Any, cfg: Any, tiles: Any, shape_arg: Any, shared_arg: Any) -> Any:
            if getattr(_VERIFY_MMA_ACTIVE, "on", False):
                tiles = True
            return orig_ffn_half(b, normed, h_in, cfg, tiles, shape_arg, shared_arg)
        setattr(_permanent_ffn_half, "_lr_verify_mma_wrapped", True)
        decode_fused_mod._ffn_half = _permanent_ffn_half

    orig_decode_block = getattr(decode_fused_mod, "decode_block", None)
    if callable(orig_decode_block) and not getattr(orig_decode_block, "_lr_verify_mma_wrapped", False):
        def _wrapped_decode_block(blk: Any, *args: Any, **kwargs: Any) -> Any:
            if not kwargs.get("_omlx_verify_exact", False):
                return orig_decode_block(blk, *args, **kwargs)
            prev = getattr(_VERIFY_MMA_ACTIVE, "on", False)
            _VERIFY_MMA_ACTIVE.on = True
            try:
                return orig_decode_block(blk, *args, **kwargs)
            finally:
                _VERIFY_MMA_ACTIVE.on = prev
        setattr(_wrapped_decode_block, "_lr_verify_mma_wrapped", True)
        decode_fused_mod.decode_block = _wrapped_decode_block

    def _run_with_mma(blk: Any, h: Any, invoke_orig: Any) -> Any:
        global _V41_FIRST_VERIFY_LOGGED
        shape = getattr(h, "shape", None) or ()
        b_n = int(shape[0]) if len(shape) > 0 else 0
        r_n = int(shape[1]) if len(shape) > 1 else 0
        use_mma = (b_n * r_n) >= mma_min_batch
        layer_idx = int(getattr(blk, "_layer", getattr(getattr(blk, "attn", None), "_layer", -1)))
        fused_ok = has_nb

        if not _V41_FIRST_VERIFY_LOGGED and (layer_idx == 0 or use_mma):
            _V41_FIRST_VERIFY_LOGGED = True
            logger.info(
                "V41_DISPATCH_CHECK: layer=%d b_n=%d r_n=%d fused_decode_ok=%s verify_mma=%s attn_mma=%s",
                layer_idx,
                b_n,
                r_n,
                fused_ok,
                use_mma,
                use_mma,
            )

        if not use_mma:
            return invoke_orig()

        prev = getattr(_VERIFY_MMA_ACTIVE, "on", False)
        _VERIFY_MMA_ACTIVE.on = True
        try:
            return invoke_orig()
        finally:
            _VERIFY_MMA_ACTIVE.on = prev

    if has_nb:
        def _wrapped_verify_nb(
            blk: Any,
            h: Any,
            pre: Any,
            caches: Any,
            shareds: Any,
            starts: Any,
            c: Any,
        ) -> Any:
            return _run_with_mma(blk, h, lambda: orig_verify(blk, h, pre, caches, shareds, starts, c))

        setattr(_wrapped_verify_nb, "_lr_verify_mma_wrapped", True)
        decode_fused_mod.decode_block_verify_nb = _wrapped_verify_nb
    else:
        def _wrapped_verify(
            blk: Any,
            h: Any,
            pre: Any,
            cache: Any,
            shared: Any,
            start: int,
            c: Any,
        ) -> Any:
            return _run_with_mma(blk, h, lambda: orig_verify(blk, h, pre, cache, shared, start, c))

        setattr(_wrapped_verify, "_lr_verify_mma_wrapped", True)
        decode_fused_mod.decode_block_verify = _wrapped_verify

    _V41_PATCH_STATE["verify_mma"] = True
    return True


class _WindowConfigProxy:
    """Lightweight proxy overriding ``window_size`` for short-window DSpark blocks."""

    __slots__ = ("_base", "window_size")

    def __init__(self, base: Any, window_size: int) -> None:
        self._base = base
        self.window_size = int(window_size)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _get_or_pack_ring(item: Any, pack_fn: Any) -> Any:
    """Return cached packed ring activation for ``item``, packing ``item.keys[0, 0]`` on miss."""
    keys = item.keys
    offset = getattr(item, "offset", None)
    win_len = int(keys.shape[2])
    cached = getattr(item, "_lr_packed_ring", None)
    if (
        isinstance(cached, tuple)
        and len(cached) == 4
        and cached[0] == id(keys)
        and cached[1] == offset
        and cached[2] == win_len
    ):
        return cached[3]
    packed = pack_fn(keys[0, 0])
    try:
        setattr(item, "_lr_packed_ring", (id(keys), offset, win_len, packed))
    except Exception:
        pass
    return packed


def install_v41_dspark_short_window_patch() -> bool:
    """Optionally enable packed-ring short-window DSpark blocks via ``OMLX_LR_DSPARK_SHORT_WINDOW``."""
    if not _env_truthy("OMLX_LR_DSPARK_SHORT_WINDOW", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    dspark_mod, _, decode_fused_mod = loaded

    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    orig_call = getattr(dspark_block, "__call__", None) if dspark_block is not None else None
    draft_block_nb = getattr(decode_fused_mod, "draft_block_nb", None)
    draft_trig = getattr(decode_fused_mod, "draft_trig", None)
    supported = getattr(decode_fused_mod, "supported", None)
    max_batch = int(getattr(decode_fused_mod, "MAX_BATCH", 8))
    if not (callable(orig_call) and callable(draft_block_nb) and callable(draft_trig) and callable(supported)):
        return False

    if getattr(orig_call, "_lr_short_window_wrapped", False):
        _V41_PATCH_STATE["dspark_short_window"] = True
        return True

    def _wrapped_call(self: Any, h: Any, pre: Any, cache: Any) -> Any:
        c = getattr(self, "_config", None)
        if c is None:
            return orig_call(self, h, pre, cache)
        items = cache if isinstance(cache, list) else [cache]
        if not items or (h.shape[0] * h.shape[1]) > max_batch:
            return orig_call(self, h, pre, cache)
        if not all(getattr(item, "keys", None) is not None for item in items):
            return orig_call(self, h, pre, cache)
        lengths = {int(item.keys.shape[2]) for item in items}
        if len(lengths) != 1:
            return orig_call(self, h, pre, cache)
        win_len = next(iter(lengths))
        cfg_win = int(getattr(c, "window_size", 0))
        if not (1 <= win_len <= cfg_win) or not supported(self, c):
            return orig_call(self, h, pre, cache)

        pack_fn = getattr(dspark_mod, "pack_activation", None)
        if not callable(pack_fn):
            return orig_call(self, h, pre, cache)

        rings = [_get_or_pack_ring(item, pack_fn) for item in items]
        trig = draft_trig(c, [getattr(item, "offset", None) for item in items], h.shape[1])
        c_use = c if win_len == cfg_win else _WindowConfigProxy(c, win_len)
        return draft_block_nb(self, h, pre, rings, *trig, c_use, {})

    setattr(_wrapped_call, "_lr_short_window_wrapped", True)
    dspark_block.__call__ = _wrapped_call
    _V41_PATCH_STATE["dspark_short_window"] = True
    return True


def install_v41_dspark_short_queue_patch() -> bool:
    """Optionally enable bit-exact short-window DSparkBlock.queue_block via ``OMLX_LR_DSPARK_SHORT_QUEUE``."""
    if not _env_truthy("OMLX_LR_DSPARK_SHORT_QUEUE", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    dspark_mod, mtp_mod, decode_fused_mod = loaded

    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    orig_queue_block = getattr(dspark_block, "queue_block", None) if dspark_block is not None else None
    pack_fn = getattr(dspark_mod, "pack_activation", None)
    if not (callable(orig_queue_block) and callable(pack_fn)):
        return False

    mixin = getattr(mtp_mod, "DSparkMixin", None)
    orig_commit_block = getattr(mixin, "dspark_commit_block", None) if mixin is not None else None

    if getattr(orig_queue_block, "_lr_short_queue_wrapped", False):
        _V41_PATCH_STATE["dspark_short_queue"] = True
        return True

    def _window_attention_bq_dynamic(
        att: Any,
        q: Any,
        win: Any,
        wi: Any,
        meta: Any,
        nbmax_host: int,
        cos: Any,
        sin: Any,
        c: Any,
    ) -> Any:
        b_n = int(q.shape[0])
        h = int(c.n_heads)
        d = int(c.head_dim)
        pooled = decode_fused_mod._dummy(mx.uint8)
        ci = decode_fused_mod._dummy(mx.int32)
        scalep = decode_fused_mod._const((d**-0.5,))
        dn_mod = getattr(decode_fused_mod, "DN", None)
        dl_mod = getattr(decode_fused_mod, "DL", None)
        use_nax = bool(
            dn_mod is not None
            and callable(getattr(dn_mod, "sparse_attention_supported", None))
            and dn_mod.sparse_attention_supported(h, d)
        )
        if use_nax and callable(getattr(dn_mod, "sparse_attention_nax", None)):
            return dn_mod.sparse_attention_nax(
                q, win, pooled, wi, ci, att.attn_sink, cos, sin, meta, d, h,
                c.rope_head_dim, nbmax_host, scalep,
            )
        tmpl = [("D", d), ("H", h), ("WIS", 0)]
        grid = (h // 8 * 1024, nbmax_host, b_n)
        s, bmax = dl_mod.kernel("attn_scores_bq")(
            inputs=[q, win, pooled, wi, ci, meta, scalep],
            template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h * nbmax_host * 64,), (b_n * h * nbmax_host,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        pv, den = dl_mod.kernel("attn_pv_bq")(
            inputs=[win, pooled, wi, ci, meta, s, bmax],
            template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h * nbmax_host * d,), (b_n * h * nbmax_host,)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return dl_mod.kernel("o_merge_bq")(
            inputs=[pv, den, bmax, att.attn_sink, meta, cos, sin],
            template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
            grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h * d,)],
            output_dtypes=[decode_fused_mod._aq_dtype()],
        )[0].reshape(b_n, h * d)

    def _draft_block_short_queue(
        stage: Any,
        h: Any,
        pre: Any,
        packed_ctx: Any,
        cos: Any,
        sin: Any,
        meta: Any,
        wi: Any,
        nbmax_host: int,
        c: Any,
        shared: dict[str, Any],
    ) -> Any:
        b_n, r_n = int(h.shape[0]), int(h.shape[1])
        t_n = b_n * r_n
        att = stage.attn
        x, xq, h1 = decode_fused_mod._turn(stage.attn_norm, decode_fused_mod._residual(h, pre, shared), c)
        dm_mod = getattr(decode_fused_mod, "DM", None)
        dn_mod = getattr(decode_fused_mod, "DN", None)
        mma = bool(
            (dm_mod is not None and callable(getattr(dm_mod, "use_mma", None)) and dm_mod.use_mma(t_n))
            or (dn_mod is not None and callable(getattr(dn_mod, "nax_enabled", None)) and dn_mod.nax_enabled())
        )
        q, _, packed, coef = decode_fused_mod._q_kv_mixes(stage, x, xq, h1, cos, sin, c, mma, False)
        mx.async_eval(q, packed)
        win = mx.concatenate([packed_ctx, packed], axis=0)
        oq = _window_attention_bq_dynamic(att, q, win, wi, meta, nbmax_host, cos, sin, c)
        return decode_fused_mod._ffn_half(
            stage, *decode_fused_mod._attn_out(stage, oq, h1, coef, c, mma, mma, False), c, mma, (b_n, r_n), shared
        )

    @functools.wraps(orig_queue_block)
    def _wrapped_queue_block(
        self: Any,
        model: Any,
        main_hidden: Any,
        row: Any,
        anchor: Any,
        cache: Any,
        depth: int,
    ) -> Any:
        c = getattr(model, "_config", None)
        stages = getattr(model, "mtp", None)
        supported_fn = getattr(decode_fused_mod, "supported", None)
        draft_trig_fn = getattr(decode_fused_mod, "draft_trig", None)
        block_input_fn = getattr(dspark_mod, "_block_input", None)
        head_logits_fn = getattr(dspark_mod, "head_logits", None)
        if (
            c is None
            or not stages
            or not isinstance(cache, (list, tuple))
            or len(cache) != len(stages)
            or not callable(supported_fn)
            or not callable(draft_trig_fn)
            or not callable(block_input_fn)
            or not callable(head_logits_fn)
        ):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        if not all(getattr(item, "keys", None) is not None for item in cache):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
        if not all(supported_fn(stage, getattr(stage, "_config", c)) for stage in stages):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        lengths = {int(item.keys.shape[2]) for item in cache}
        offsets = {getattr(item, "offset", None) for item in cache}
        if len(lengths) != 1 or len(offsets) != 1:
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
        win_len = next(iter(lengths))
        start = next(iter(offsets))
        if not isinstance(start, int):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        cfg_win = int(getattr(c, "window_size", 0))
        if not (1 <= win_len < cfg_win):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        max_batch = int(getattr(decode_fused_mod, "MAX_BATCH", 8))
        cfg_block = int(getattr(c, "dspark_block_size", depth))
        depth_i = int(depth)
        if not (1 <= depth_i <= min(cfg_block, max_batch)):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        h_shape = getattr(main_hidden, "shape", None) or ()
        if len(h_shape) < 2:
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
        rows = int(h_shape[1])
        if rows < 1:
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        # Boundary-crossing guard: avoid physical ring rotation mismatch.
        if not (win_len + rows < cfg_win or (win_len + rows == cfg_win and start == win_len)):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        if row is None or anchor is None:
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        dn_mod = getattr(decode_fused_mod, "DN", None)
        dl_mod = getattr(decode_fused_mod, "DL", None)
        n_heads = int(getattr(c, "n_heads", 0))
        head_dim = int(getattr(c, "head_dim", 0))
        use_nax = bool(
            dn_mod is not None
            and callable(getattr(dn_mod, "sparse_attention_supported", None))
            and dn_mod.sparse_attention_supported(n_heads, head_dim)
        )
        if use_nax and not callable(getattr(dn_mod, "sparse_attention_nax", None)):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
        if not use_nax and (dl_mod is None or not callable(getattr(dl_mod, "kernel", None))):
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)
        bk = int(getattr(dn_mod, "ATTN_BLOCK_KEYS", 64)) if use_nax else 64
        span_max = win_len + rows + depth_i
        nbmax_host = max(1, (span_max + bk - 1) // bk)
        if use_nax and nbmax_host > 32:
            return orig_queue_block(self, model, main_hidden, row, anchor, cache, depth)

        tu_rows = getattr(decode_fused_mod, "tensor_unit_rows", None)
        projected = tu_rows(self.main_proj, main_hidden) if callable(tu_rows) else None
        projected = self.main_norm(self.main_proj(main_hidden) if projected is None else projected)

        cos, sin = draft_trig_fn(c, [start + 1], rows + depth_i - 1)
        row_i32 = row.reshape(()).astype(mx.int32)
        at = row_i32 + mx.arange(depth_i, dtype=mx.int32)
        cos_at, sin_at = cos[at], sin[at]

        context = [stage.attn.context_rows(projected, start) for stage in stages]
        mx.async_eval(context)

        packed_ctxs: list[Any] = []
        packed_olds: list[Any] = []
        packed_news: list[Any] = []
        for item, kv in zip(cache, context):
            p_old = _get_or_pack_ring(item, pack_fn)
            p_new = pack_fn(kv[0])
            packed_olds.append(p_old)
            packed_news.append(p_new)
            packed_ctxs.append(mx.concatenate([p_old, p_new], axis=0))
        mx.async_eval(packed_ctxs)

        zero = mx.array(0, dtype=mx.int32)
        one = mx.array(1, dtype=mx.int32)
        span_i32 = mx.array(span_max, dtype=mx.int32)
        nbmax_i32 = mx.array(nbmax_host, dtype=mx.int32)
        bk_i32 = mx.array(bk, dtype=mx.int32)
        w_eff = mx.array(win_len + 1 + depth_i, dtype=mx.int32) + row_i32
        nb_eff = (w_eff + (bk_i32 - one)) // bk_i32
        meta_row = mx.stack([w_eff, zero, span_i32, zero, nb_eff, zero, one, nbmax_i32, zero])
        meta = mx.repeat(meta_row[None, :], depth_i, axis=0)

        arange_fn = getattr(decode_fused_mod, "_arange_i32", None)
        idx = arange_fn(span_max) if callable(arange_fn) else mx.arange(span_max, dtype=mx.int32)
        cut = mx.array(win_len, dtype=mx.int32) + row_i32
        gap = mx.array(rows - 1, dtype=mx.int32) - row_i32
        wi = mx.where(idx < w_eff, mx.where(idx <= cut, idx, idx + gap), mx.array(-1, dtype=mx.int32))

        h, pre = block_input_fn(model, anchor.reshape(1, 1), depth_i)
        shared: dict[str, Any] = {}
        for stage, packed_ctx in zip(stages, packed_ctxs):
            h, pre = _draft_block_short_queue(
                stage, h, pre, packed_ctx, cos_at, sin_at, meta, wi, nbmax_host, stage._config, shared
            )
        expand_fn = decode_fused_mod._expand
        residual_fn = decode_fused_mod.residual_of
        norm_quant_fn = decode_fused_mod._norm_quant
        normed_fn = decode_fused_mod._normed
        _, hidden, sums = expand_fn(residual_fn(h, shared), c)
        normed = norm_quant_fn(*normed_fn(stages[-1].norm, hidden, sums, c))[0]
        confidence = stages[-1].confidence_head.split(hidden)
        mx.async_eval(confidence)

        try:
            setattr(
                model,
                "_lr_dspark_pending_packed",
                (tuple(id(item) for item in cache), start, win_len, packed_olds, packed_news),
            )
        except Exception:
            pass

        logits = head_logits_fn(model.head, normed[None], draft=True)
        if logits.ndim == 2 and logits.shape[0] == depth_i:
            logits = logits[None]
        return logits, confidence, context

    setattr(_wrapped_queue_block, "_lr_short_queue_wrapped", True)
    dspark_block.queue_block = _wrapped_queue_block

    if mixin is not None and callable(orig_commit_block) and not getattr(orig_commit_block, "_lr_short_queue_wrapped", False):
        def _wrapped_commit_block(self: Any, draft_cache: Any, count: int) -> Any:
            pending = getattr(self, "_lr_dspark_pending_packed", None)
            if hasattr(self, "_lr_dspark_pending_packed"):
                try:
                    delattr(self, "_lr_dspark_pending_packed")
                except Exception:
                    pass
            res = orig_commit_block(self, draft_cache, count)
            if (
                isinstance(pending, tuple)
                and len(pending) == 5
                and isinstance(draft_cache, (list, tuple))
            ):
                pend_ids, start, win_len, packed_olds, packed_news = pending
                cur_ids = tuple(id(item) for item in draft_cache)
                count_i = int(count)
                if cur_ids == pend_ids and len(draft_cache) == len(packed_olds) == len(packed_news) and count_i > 0:
                    cfg = getattr(self, "_config", None)
                    max_sz = int(getattr(cfg, "window_size", 0) or 0)
                    all_ok = True
                    new_entries = []
                    for item, p_old, p_new in zip(draft_cache, packed_olds, packed_news):
                        keys = getattr(item, "keys", None)
                        new_off = getattr(item, "offset", None)
                        if keys is None or not isinstance(new_off, int):
                            all_ok = False
                            break
                        new_len = int(keys.shape[2])
                        if not (new_len == win_len + count_i and new_off == start + count_i):
                            all_ok = False
                            break
                        if not (max_sz <= 0 or new_len < max_sz or new_off % max_sz == 0):
                            all_ok = False
                            break
                        new_entries.append((item, id(keys), new_off, new_len, mx.concatenate([p_old, p_new[:count_i]], axis=0)))
                    if all_ok:
                        for item, kid, new_off, new_len, merged in new_entries:
                            try:
                                setattr(item, "_lr_packed_ring", (kid, new_off, new_len, merged))
                            except Exception:
                                pass
            return res

        setattr(_wrapped_commit_block, "_lr_short_queue_wrapped", True)
        mixin.dspark_commit_block = _wrapped_commit_block

    _V41_PATCH_STATE["dspark_short_queue"] = True
    return True


def install_v41_dspark_copies_follow_patch() -> bool:
    """Optionally enable context-copy suffix appending on GPU via ``OMLX_LR_DSPARK_COPIES_FOLLOW``."""
    if not _env_truthy("OMLX_LR_DSPARK_COPIES_FOLLOW", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    _, mtp_mod, _ = loaded
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    if mixin is None:
        return False

    prop = getattr(mixin, "_omlx_mtp_copies_follow_block", None)
    if getattr(getattr(prop, "fget", None), "_lr_copies_follow_wrapped", False):
        _V41_PATCH_STATE["dspark_copies_follow"] = True
        return True

    def _copies_follow_gpu(self: Any) -> bool:
        return mx.default_device() == mx.gpu

    setattr(_copies_follow_gpu, "_lr_copies_follow_wrapped", True)
    setattr(mixin, "_omlx_mtp_copies_follow_block", property(_copies_follow_gpu))
    _V41_PATCH_STATE["dspark_copies_follow"] = True
    return True


def install_v41_dspark_gpu_sampling_patch() -> bool:
    """Optionally enable GPU fallback for DSpark block sampling via ``OMLX_LR_DSPARK_GPU_SAMPLE``."""
    if not _env_truthy("OMLX_LR_DSPARK_GPU_SAMPLE", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    _, mtp_mod, _ = loaded
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    if mixin is None:
        return False

    draft_sampling = None
    for mod_name in ("omlx.patches.deepseek_v41.draft_sampling", "deepseek_v41.draft_sampling"):
        try:
            draft_sampling = importlib.import_module(mod_name)
            break
        except Exception:
            continue
    if draft_sampling is None:
        return False

    orig_sample = getattr(mixin, "dspark_sample_block", None)
    if callable(orig_sample) and not getattr(orig_sample, "_lr_gpu_sample_wrapped", False):
        def _wrapped_sample_block(self: Any, logits: Any, anchor: Any, temperature: Any, top_p: Any, cut: Any) -> Any:
            res = orig_sample(self, logits, anchor, temperature, top_p, cut)
            if res is not None:
                return res
            if mx.default_device() != mx.gpu or not hasattr(self, "_dspark_confidence"):
                return None
            mtp_stages = getattr(self, "mtp", None) or ()
            if not mtp_stages:
                return None
            sample_fn = getattr(draft_sampling, "sample_block", None)
            if not callable(sample_fn):
                return None
            try:
                return sample_fn(
                    mtp_stages[-1].markov_head,
                    *self._dspark_confidence,
                    logits[0],
                    anchor,
                    temperature,
                    top_p,
                    cut,
                )
            except Exception:
                return None

        setattr(_wrapped_sample_block, "_lr_gpu_sample_wrapped", True)
        mixin.dspark_sample_block = _wrapped_sample_block

    orig_settle = getattr(mixin, "dspark_settle_block", None)
    if callable(orig_settle) and not getattr(orig_settle, "_lr_gpu_sample_wrapped", False):
        def _wrapped_settle_block(self: Any, logits: Any, drafts: Any, densities: Any, temperature: Any, top_p: Any) -> Any:
            res = orig_settle(self, logits, drafts, densities, temperature, top_p)
            if res is not None:
                return res
            if mx.default_device() != mx.gpu:
                return None
            settle_fn = getattr(draft_sampling, "settle_block", None)
            if not callable(settle_fn):
                return None
            try:
                return settle_fn(logits, drafts, densities, temperature, top_p)
            except Exception:
                return None

        setattr(_wrapped_settle_block, "_lr_gpu_sample_wrapped", True)
        mixin.dspark_settle_block = _wrapped_settle_block

    _V41_PATCH_STATE["dspark_gpu_sample"] = True
    return True


def install_v41_dspark_expect_l0_patch() -> bool:
    """Optionally unlock first-layer speculation on non-NAX GPUs via ``OMLX_LR_DSPARK_EXPECT_L0``."""
    if not _env_truthy("OMLX_LR_DSPARK_EXPECT_L0", "0"):
        return False

    loaded = _load_v41_modules()
    if loaded is None:
        return False
    _, mtp_mod, decode_fused_mod = loaded
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    orig_start = getattr(mixin, "_start_first_layer", None) if mixin is not None else None
    if not callable(orig_start):
        return False

    if getattr(orig_start, "_lr_expect_l0_wrapped", False):
        _V41_PATCH_STATE["dspark_expect_l0"] = True
        return True

    max_batch = int(getattr(decode_fused_mod, "MAX_BATCH", 8))

    def _wrapped_start_first_layer(self: Any, item: Any, token: Any, drafts: Any) -> Any:
        held = item[1]
        if (
            mx.default_device() != mx.gpu
            or held is None
            or getattr(drafts, "size", 0) >= max_batch
            or self._config.compress_ratios[0]
            or not self._stages_decode_fused()
        ):
            return None
        ids = mx.concatenate([mx.array([token], drafts.dtype), drafts])
        started = (held, token, drafts, *self._first_layer_rows(ids, item, item.size()))
        object.__setattr__(self, "_first_layer", started)
        return None

    setattr(_wrapped_start_first_layer, "_lr_expect_l0_wrapped", True)
    mixin._start_first_layer = _wrapped_start_first_layer
    _V41_PATCH_STATE["dspark_expect_l0"] = True
    return True


def install_v41_dspark_qhead_patch() -> Optional[int]:
    """Optionally quantize draft-only vocabulary head logits via ``OMLX_LR_DSPARK_HEAD_QBITS``."""
    raw_qbits = os.environ.get("OMLX_LR_DSPARK_HEAD_QBITS", "").strip()
    if raw_qbits not in {"4", "8"}:
        return None
    qbits = int(raw_qbits)

    loaded = _load_v41_modules()
    if loaded is None:
        return None
    dspark_mod, mtp_mod, _ = loaded

    head_mod = None
    for mod_name in ("omlx.patches.deepseek_v41.head", "deepseek_v41.head"):
        try:
            head_mod = importlib.import_module(mod_name)
            break
        except Exception:
            continue
    if head_mod is None:
        return None

    orig_head_logits = getattr(head_mod, "head_logits", None)
    if not callable(orig_head_logits):
        return None

    packed_head_cls = getattr(head_mod, "PackedHead", None)

    if not getattr(orig_head_logits, "_lr_qhead_wrapped", False):
        def _wrapped_head_logits(head_obj: Any, x: Any, draft: bool = False) -> Any:
            if draft is True:
                is_packed = isinstance(head_obj, packed_head_cls) if packed_head_cls is not None else False
                weight = getattr(head_obj, "weight", None)
                if (
                    not is_packed
                    and isinstance(weight, mx.array)
                    and weight.ndim == 2
                    and weight.dtype == mx.bfloat16
                    and weight.shape[1] % 64 == 0
                ):
                    active_qbits = _V41_PATCH_STATE.get("dspark_head_qbits") or qbits
                    cache = getattr(head_obj, "_lr_qhead_cache", None)
                    if (
                        isinstance(cache, tuple)
                        and len(cache) == 5
                        and cache[0] == id(weight)
                        and cache[1] == active_qbits
                    ):
                        _, _, wq, scales, biases = cache
                    else:
                        wq, scales, biases = mx.quantize(weight, group_size=64, bits=active_qbits)
                        mx.eval(wq, scales, biases)
                        try:
                            setattr(head_obj, "_lr_qhead_cache", (id(weight), active_qbits, wq, scales, biases))
                        except Exception:
                            pass
                    return mx.quantized_matmul(
                        x, wq, scales, biases, transpose=True, group_size=64, bits=active_qbits
                    ).astype(mx.float32)
            return orig_head_logits(head_obj, x, draft=draft)

        setattr(_wrapped_head_logits, "_lr_qhead_wrapped", True)
        head_mod.head_logits = _wrapped_head_logits
        wrapped_head_logits = _wrapped_head_logits
    else:
        wrapped_head_logits = orig_head_logits

    for mod in (dspark_mod, mtp_mod):
        if hasattr(mod, "head_logits"):
            setattr(mod, "head_logits", wrapped_head_logits)

    _V41_PATCH_STATE["dspark_head_qbits"] = qbits
    return qbits


def install_v41_v2_patches() -> dict:
    """Install DeepSeek-V4.1 v2 acceleration patches and return their status."""
    dspark_short_queue = install_v41_dspark_short_queue_patch()
    warm_depth = install_v41_warm_depth_patch()
    verify_mma = install_v41_verify_mma_patch()
    dspark_short_window = install_v41_dspark_short_window_patch()
    dspark_copies_follow = install_v41_dspark_copies_follow_patch()
    dspark_gpu_sample = install_v41_dspark_gpu_sampling_patch()
    dspark_expect_l0 = install_v41_dspark_expect_l0_patch()
    dspark_head_qbits = install_v41_dspark_qhead_patch()
    return {
        "warm_depth": warm_depth,
        "verify_mma": verify_mma,
        "dspark_short_window": dspark_short_window,
        "dspark_short_queue": dspark_short_queue,
        "dspark_copies_follow": dspark_copies_follow,
        "dspark_gpu_sample": dspark_gpu_sample,
        "dspark_expect_l0": dspark_expect_l0,
        "dspark_head_qbits": dspark_head_qbits,
    }
