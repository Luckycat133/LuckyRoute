"""DeepSeek-V4.1 acceleration helpers for oMLX 0.8.10rc1."""

from __future__ import annotations

import fcntl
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
}


def _env_truthy(name: str, default: str = "0") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val in {"1", "true", "yes", "on"}


def cached_slot_table(slots: Any) -> Optional[mx.array]:
    """Return an O(1) cached MLX int32 expert-to-slot table for ``slots``."""
    if slots is None:
        return None
    slot_of = getattr(slots, "slot_of", None) or {}
    key = (
        int(getattr(slots, "misses", 0)),
        len(slot_of),
        int(getattr(slots, "capacity", 0)),
    )
    cached = getattr(slots, "_slot_table_mx", None)
    if cached is not None and getattr(slots, "_slot_table_key", None) == key:
        return cached

    capacity = int(getattr(slots, "capacity", 0))
    n_exp = max([capacity, *(int(k) + 1 for k in slot_of.keys())], default=0)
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


def seed_slots_v41_0810(
    plan: Any,
    slots: Any,
    prefix: str,
    hot_ids: list[int] | tuple[int, ...],
    *,
    sync_k: int = 64,
    async_enabled: bool = False,
    executor: Any = None,
) -> int:
    """Seed hot MoE expert slots synchronously via ``slots.ensure_ids``."""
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

    sync_seeded = 0
    ensure_ids = getattr(slots, "ensure_ids", None)
    if sync_ids and callable(ensure_ids):
        ensure_ids(sync_ids)
        cached_slot_table(slots)
        sync_seeded = len(sync_ids)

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


def install_v41_v2_patches() -> dict:
    """Install DeepSeek-V4.1 v2 acceleration patches and return their status."""
    warm_depth = install_v41_warm_depth_patch()
    verify_mma = install_v41_verify_mma_patch()
    return {
        "warm_depth": warm_depth,
        "verify_mma": verify_mma,
    }
