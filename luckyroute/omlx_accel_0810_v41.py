"""DeepSeek-V4.1 acceleration helpers for oMLX 0.8.10rc1."""
from __future__ import annotations
import fcntl, functools, importlib, logging, os, threading
from typing import Any, Optional
import mlx.core as mx, numpy as np

logger = logging.getLogger(__name__)
_DARWIN_F_NOCACHE, _V41_FIRST_VERIFY_LOGGED = 48, False
_VERIFY_MMA_ACTIVE = threading.local()
_V41_PATCH_STATE: dict[str, Any] = {
    "warm_depth": None, "verify_mma": False, "dspark_short_window": False,
    "dspark_short_queue": False, "dspark_copies_follow": False,
    "dspark_gpu_sample": False, "dspark_expect_l0": False, "dspark_head_qbits": None,
}

_env_truthy = lambda n, d="0": os.environ.get(n, d).strip().lower() in {"1", "true", "yes", "on"}

def _env_int(name: str, default: int) -> int:
    try: return int(os.environ.get(name, "").strip() or default)
    except ValueError: return default

def _import_first(names: tuple[str, ...]) -> Optional[Any]:
    for n in names:
        try: return importlib.import_module(n)
        except Exception: continue
    return None

def _mx_clear_cache() -> None:
    for fn in (getattr(mx, "clear_cache", None), getattr(getattr(mx, "metal", None), "clear_cache", None)):
        if callable(fn):
            try: fn(); return
            except Exception: pass

def cached_slot_table(slots: Any) -> Optional[mx.array]:
    if slots is None: return None
    slot_of = getattr(slots, "slot_of", None) or {}
    plan_count = int(getattr(getattr(slots, "plan", None), "count", 0) or 0)
    key = (int(getattr(slots, "misses", 0)), len(slot_of), int(getattr(slots, "capacity", 0)), plan_count)
    cached = getattr(slots, "_slot_table_mx", None)
    if cached is not None and getattr(slots, "_slot_table_key", None) == key: return cached
    n_exp = max([int(getattr(slots, "capacity", 0)), plan_count, *(int(k) + 1 for k in slot_of.keys())], default=0)
    if n_exp <= 0: return None
    table_np = np.full((n_exp,), -1, dtype=np.int32)
    for eid, slot_idx in slot_of.items():
        if 0 <= int(eid) < n_exp: table_np[int(eid)] = int(slot_idx)
    table_mx = mx.array(table_np, dtype=mx.int32)
    try: setattr(slots, "_slot_table_mx", table_mx); setattr(slots, "_slot_table_key", key)
    except Exception: pass
    return table_mx

def _apply_nocache(plan: Any) -> None:
    fds = getattr(plan, "_fds", None)
    if not isinstance(fds, dict): return
    for fd in fds.values():
        if isinstance(fd, int) and fd >= 0:
            try: fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
            except OSError: pass

def seed_slots_v41_0810(plan: Any, slots: Any, prefix: str, hot_ids: list[int] | tuple[int, ...], *, sync_k: int = 64, async_enabled: bool = False, executor: Any = None, chunk_size: Optional[int] = None) -> int:
    _ = (async_enabled, executor)
    if slots is None or plan is None: return 0
    _apply_nocache(plan)
    cap, n_exp = int(getattr(slots, "capacity", 0) or 0), int(getattr(plan, "count", 0) or 0)
    deduped, seen = [], set()
    for e in hot_ids:
        eid = int(e)
        if (eid < 0 if n_exp <= 0 else not (0 <= eid < n_exp)) or eid in seen: continue
        seen.add(eid); deduped.append(eid)
    limit = min(max(0, int(sync_k)), cap) if cap > 0 else max(0, int(sync_k))
    sync_ids = deduped[:limit]
    eff_chunk = max(1, int(chunk_size) if chunk_size is not None else _env_int("OMLX_LR_HOT_INIT_CHUNK_SIZE", 16))
    sync_seeded = 0
    ensure_ids = getattr(slots, "ensure_ids", None)
    if sync_ids and callable(ensure_ids):
        if len(sync_ids) <= eff_chunk:
            ensure_ids(sync_ids)
        else:
            for i in range(0, len(sync_ids), eff_chunk):
                ensure_ids(sync_ids[i : i + eff_chunk])
                params_fn = getattr(getattr(slots, "expert", None), "parameters", None)
                if callable(params_fn):
                    try:
                        params, leaves, stack = params_fn(), [], list(params_fn().values()) if isinstance(params_fn(), dict) else []
                        while stack:
                            cur = stack.pop()
                            if isinstance(cur, mx.array): leaves.append(cur)
                            elif isinstance(cur, dict): stack.extend(cur.values())
                            elif isinstance(cur, (list, tuple)): stack.extend(cur)
                        if leaves: mx.eval(*leaves)
                    except Exception: pass
                _mx_clear_cache()
            uses, clock = getattr(slots, "_uses", None), getattr(slots, "_clock", None)
            if isinstance(uses, dict) and isinstance(clock, int):
                for eid in sync_ids:
                    if eid in uses: uses[eid] = (1.0, clock)
        cached_slot_table(slots); sync_seeded = len(sync_ids)
    _apply_nocache(plan)
    free = getattr(slots, "free", None)
    if prefix.endswith((".0", ".39")): logger.info("HOT_INIT_0810 %s: sync_seeded=%d free=%d (via ensure_ids)", prefix, sync_seeded, len(free) if free is not None else 0)
    return sync_seeded

def flush_deferred_hot_init(target: Any, *, chunk_size: Optional[int] = None) -> int:
    if target is None: return 0
    plan = getattr(target, "_moe_offload_plan", None) or target
    pending = getattr(plan, "_lr_deferred_hot_init", None)
    if not isinstance(pending, list) or not pending: return 0
    entries = list(pending); pending.clear(); _mx_clear_cache(); total_seeded = 0
    for entry in entries:
        if not (isinstance(entry, tuple) and len(entry) >= 4): continue
        slots, prefix, hot_ids, item_sync_k = entry[:4]
        if slots is None: continue
        setattr(slots, "_lr_hot_init_pending", False)
        if getattr(slots, "_lr_0810_seeded", False): continue
        total_seeded += seed_slots_v41_0810(plan, slots, prefix, hot_ids, sync_k=item_sync_k, chunk_size=chunk_size)
        setattr(slots, "_lr_0810_seeded", True)
    _mx_clear_cache()
    logger.info("HOT_INIT_0810_DEFERRED_FLUSH: layers=%d total_seeded=%d", len(entries), total_seeded)
    return total_seeded

def _load_v41_modules() -> Optional[tuple[Any, Any, Any]]:
    for d_name, m_name, f_name in (("omlx.patches.deepseek_v41.dspark", "omlx.patches.deepseek_v41.mtp", "omlx.patches.deepseek_v41.decode_fused"), ("deepseek_v41.dspark", "deepseek_v41.mtp", "deepseek_v41.decode_fused")):
        try: return importlib.import_module(d_name), importlib.import_module(m_name), importlib.import_module(f_name)
        except Exception: continue
    return None

def _heads_are_2d(model: Any) -> bool:
    mtp_stages = getattr(model, "mtp", None) or ()
    if not mtp_stages: return True
    for attr in ("confidence_head", "markov_head"):
        w = getattr(getattr(mtp_stages[-1], attr, None), "weight", None)
        if w is not None and getattr(w, "ndim", 0) >= 3: return False
    return True

def install_v41_warm_depth_patch() -> Optional[int]:
    raw_env = os.environ.get("OMLX_LR_MTP_DEPTH", "").strip()
    if not raw_env: return None
    try: raw = int(raw_env)
    except ValueError: return None
    if raw <= 5: return None
    loaded = _load_v41_modules()
    if loaded is None: return None
    dspark_mod, mtp_mod, decode_fused_mod = loaded
    max_draft = max(5, int(getattr(decode_fused_mod, "MAX_BATCH", 8)) - 1)
    want = min(raw, max_draft)
    if want <= 5: return None
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    if mixin is not None and hasattr(mixin, "configure_mtp"):
        orig_configure = mixin.configure_mtp
        if not getattr(orig_configure, "_lr_warm_depth_wrapped", False):
            def _wrapped_configure(self: Any, enabled: bool, depth: int, verify_only: bool = False) -> Any:
                cfg = getattr(self, "_config", None)
                if cfg is not None and not hasattr(self, "_lr_orig_dspark_block_size"):
                    orig_bs_init = getattr(cfg, "dspark_block_size", None)
                    if isinstance(orig_bs_init, int): self._lr_orig_dspark_block_size = orig_bs_init
                orig_bs = getattr(self, "_lr_orig_dspark_block_size", getattr(cfg, "dspark_block_size", None) if cfg is not None else None)
                elevated = False
                if not enabled:
                    if cfg is not None and hasattr(self, "_lr_orig_dspark_block_size"): cfg.dspark_block_size = self._lr_orig_dspark_block_size
                    return orig_configure(self, enabled, depth, verify_only=verify_only)
                if _heads_are_2d(self) and cfg is not None and isinstance(orig_bs, int) and want > orig_bs:
                    cfg.dspark_block_size = want; elevated = True
                res = orig_configure(self, enabled, min(max(int(depth), int(want)), max_draft) if _heads_are_2d(self) else depth, verify_only=verify_only)
                if _heads_are_2d(self):
                    self._omlx_mtp_depth = min(max(int(getattr(self, "_omlx_mtp_depth", depth)), want), max_draft)
                    if elevated and not getattr(self, "_lr_warm_depth_logged", False):
                        setattr(self, "_lr_warm_depth_logged", True)
                        logger.info("WARM_DEPTH_0810: elevated dspark_block_size %d -> %d (mtp_depth=%d)", orig_bs, want, self._omlx_mtp_depth)
                return res
            setattr(_wrapped_configure, "_lr_warm_depth_wrapped", True); mixin.configure_mtp = _wrapped_configure
    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    if dspark_block is not None and hasattr(dspark_block, "queue_block"):
        orig_qb = dspark_block.queue_block
        if not getattr(orig_qb, "_lr_warm_depth_wrapped", False):
            @functools.wraps(orig_qb)
            def _wrapped_qb(self: Any, model: Any, main_hidden: Any, row: Any, anchor: Any, cache: Any, depth: int) -> Any:
                cfg = getattr(model, "_config", None)
                if cfg is None or not _heads_are_2d(model): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
                orig_bs, eff_d = getattr(cfg, "dspark_block_size", depth), min(max(int(depth), int(want)), max_draft)
                try:
                    if eff_d > orig_bs: cfg.dspark_block_size = eff_d
                    return orig_qb(self, model, main_hidden, row, anchor, cache, eff_d)
                finally: cfg.dspark_block_size = orig_bs
            setattr(_wrapped_qb, "_lr_warm_depth_wrapped", True); dspark_block.queue_block = _wrapped_qb
    if hasattr(dspark_mod, "proposal_hidden"):
        orig_ph = dspark_mod.proposal_hidden
        if not getattr(orig_ph, "_lr_warm_depth_wrapped", False):
            def _wrapped_ph(model: Any, input_ids: Any, cache: Any, draft_length: Optional[int] = None) -> Any:
                cfg = getattr(model, "_config", None)
                if cfg is None or not _heads_are_2d(model): return orig_ph(model, input_ids, cache, draft_length)
                orig_bs = getattr(cfg, "dspark_block_size", 1)
                eff_w = min(max(int(draft_length or orig_bs), int(want)), max_draft)
                try:
                    if eff_w > orig_bs: cfg.dspark_block_size = eff_w
                    return orig_ph(model, input_ids, cache, eff_w)
                finally: cfg.dspark_block_size = orig_bs
            setattr(_wrapped_ph, "_lr_warm_depth_wrapped", True); dspark_mod.proposal_hidden = _wrapped_ph
    _V41_PATCH_STATE["warm_depth"] = want; return want

def install_v41_verify_mma_patch() -> bool:
    if not _env_truthy("OMLX_LR_VERIFY_MMA", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    _, _, df = loaded
    has_nb = callable(getattr(df, "decode_block_verify_nb", None))
    target_name = "decode_block_verify_nb" if has_nb else "decode_block_verify"
    orig_verify = getattr(df, target_name, None)
    if not callable(orig_verify): return False
    if getattr(orig_verify, "_lr_verify_mma_wrapped", False): _V41_PATCH_STATE["verify_mma"] = True; return True
    mma_min_batch = int(getattr(getattr(df, "DM", None), "MMA_MIN_BATCH", 4))
    def _wrap_flag(attr: str, set_tiles: bool = False) -> None:
        orig = getattr(df, attr, None)
        if callable(orig) and not getattr(orig, "_lr_verify_mma_wrapped", False):
            def _w(*a: Any, **kw: Any) -> Any:
                a = list(a)
                if getattr(_VERIFY_MMA_ACTIVE, "on", False):
                    if set_tiles and len(a) >= 7: a[5] = True; a[6] = True
                    elif attr == "_q_kv_mixes" and len(a) >= 8: a[7] = True
                    elif attr == "_ffn_half" and len(a) >= 5: a[4] = True
                return orig(*a, **kw)
            setattr(_w, "_lr_verify_mma_wrapped", True); setattr(df, attr, _w)
    _wrap_flag("_q_kv_mixes"); _wrap_flag("_attn_out", set_tiles=True); _wrap_flag("_ffn_half")
    orig_db = getattr(df, "decode_block", None)
    if callable(orig_db) and not getattr(orig_db, "_lr_verify_mma_wrapped", False):
        def _w_db(blk: Any, *a: Any, **kw: Any) -> Any:
            if not kw.get("_omlx_verify_exact", False): return orig_db(blk, *a, **kw)
            prev = getattr(_VERIFY_MMA_ACTIVE, "on", False); _VERIFY_MMA_ACTIVE.on = True
            try: return orig_db(blk, *a, **kw)
            finally: _VERIFY_MMA_ACTIVE.on = prev
        setattr(_w_db, "_lr_verify_mma_wrapped", True); df.decode_block = _w_db
    def _run_with_mma(blk: Any, h: Any, invoke_orig: Any) -> Any:
        global _V41_FIRST_VERIFY_LOGGED
        shape = getattr(h, "shape", None) or ()
        use_mma = ((int(shape[0]) if len(shape) > 0 else 0) * (int(shape[1]) if len(shape) > 1 else 0)) >= mma_min_batch
        lid = int(getattr(blk, "_layer", getattr(getattr(blk, "attn", None), "_layer", -1)))
        if not _V41_FIRST_VERIFY_LOGGED and (lid == 0 or use_mma):
            _V41_FIRST_VERIFY_LOGGED = True
            logger.info("V41_DISPATCH_CHECK: layer=%d b_n=%d r_n=%d fused_decode_ok=%s verify_mma=%s attn_mma=%s", lid, int(shape[0]) if shape else 0, int(shape[1]) if len(shape) > 1 else 0, has_nb, use_mma, use_mma)
        if not use_mma: return invoke_orig()
        prev = getattr(_VERIFY_MMA_ACTIVE, "on", False); _VERIFY_MMA_ACTIVE.on = True
        try: return invoke_orig()
        finally: _VERIFY_MMA_ACTIVE.on = prev
    if has_nb:
        def _w_v(blk: Any, h: Any, pre: Any, caches: Any, shareds: Any, starts: Any, c: Any) -> Any: return _run_with_mma(blk, h, lambda: orig_verify(blk, h, pre, caches, shareds, starts, c))
        setattr(_w_v, "_lr_verify_mma_wrapped", True); df.decode_block_verify_nb = _w_v
    else:
        def _w_v(blk: Any, h: Any, pre: Any, cache: Any, shared: Any, start: int, c: Any) -> Any: return _run_with_mma(blk, h, lambda: orig_verify(blk, h, pre, cache, shared, start, c))
        setattr(_w_v, "_lr_verify_mma_wrapped", True); df.decode_block_verify = _w_v
    _V41_PATCH_STATE["verify_mma"] = True; return True

class _WindowConfigProxy:
    __slots__ = ("_base", "window_size")
    def __init__(self, base: Any, window_size: int) -> None: self._base, self.window_size = base, int(window_size)
    def __getattr__(self, name: str) -> Any: return getattr(self._base, name)

def _get_or_pack_ring(item: Any, pack_fn: Any) -> Any:
    keys, offset = item.keys, getattr(item, "offset", None)
    win_len = int(keys.shape[2])
    cached = getattr(item, "_lr_packed_ring", None)
    if isinstance(cached, tuple) and len(cached) == 4 and cached[0] == id(keys) and cached[1] == offset and cached[2] == win_len: return cached[3]
    packed = pack_fn(keys[0, 0])
    try: setattr(item, "_lr_packed_ring", (id(keys), offset, win_len, packed))
    except Exception: pass
    return packed

def install_v41_dspark_short_window_patch() -> bool:
    if not _env_truthy("OMLX_LR_DSPARK_SHORT_WINDOW", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    dspark_mod, _, df = loaded
    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    orig_call = getattr(dspark_block, "__call__", None) if dspark_block is not None else None
    draft_block_nb, draft_trig, supported = (getattr(df, n, None) for n in ("draft_block_nb", "draft_trig", "supported"))
    max_batch = int(getattr(df, "MAX_BATCH", 8))
    if not (callable(orig_call) and callable(draft_block_nb) and callable(draft_trig) and callable(supported)): return False
    if getattr(orig_call, "_lr_short_window_wrapped", False): _V41_PATCH_STATE["dspark_short_window"] = True; return True
    def _wrapped_call(self: Any, h: Any, pre: Any, cache: Any) -> Any:
        c = getattr(self, "_config", None)
        items = cache if isinstance(cache, list) else [cache]
        pack_fn = getattr(dspark_mod, "pack_activation", None)
        if c is None or not items or (h.shape[0] * h.shape[1]) > max_batch or not callable(pack_fn) or not all(getattr(i, "keys", None) is not None for i in items): return orig_call(self, h, pre, cache)
        lengths = {int(i.keys.shape[2]) for i in items}
        win_len, cfg_win = next(iter(lengths)), int(getattr(c, "window_size", 0))
        if len(lengths) != 1 or not (1 <= win_len <= cfg_win) or not supported(self, c): return orig_call(self, h, pre, cache)
        rings = [_get_or_pack_ring(i, pack_fn) for i in items]
        trig = draft_trig(c, [getattr(i, "offset", None) for i in items], h.shape[1])
        return draft_block_nb(self, h, pre, rings, *trig, c if win_len == cfg_win else _WindowConfigProxy(c, win_len), {})
    setattr(_wrapped_call, "_lr_short_window_wrapped", True); dspark_block.__call__ = _wrapped_call; _V41_PATCH_STATE["dspark_short_window"] = True; return True

def install_v41_dspark_short_queue_patch() -> bool:
    if not _env_truthy("OMLX_LR_DSPARK_SHORT_QUEUE", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    dspark_mod, mtp_mod, df = loaded
    dspark_block = getattr(dspark_mod, "DSparkBlock", None)
    orig_qb = getattr(dspark_block, "queue_block", None) if dspark_block is not None else None
    pack_fn = getattr(dspark_mod, "pack_activation", None)
    if not (callable(orig_qb) and callable(pack_fn)): return False
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    orig_commit = getattr(mixin, "dspark_commit_block", None) if mixin is not None else None
    if getattr(orig_qb, "_lr_short_queue_wrapped", False): _V41_PATCH_STATE["dspark_short_queue"] = True; return True
    def _window_attention_bq_dynamic(att: Any, q: Any, win: Any, wi: Any, meta: Any, nbmax_host: int, cos: Any, sin: Any, c: Any) -> Any:
        b_n, h, d = int(q.shape[0]), int(c.n_heads), int(c.head_dim)
        pooled, ci, scalep = df._dummy(mx.uint8), df._dummy(mx.int32), df._const((d**-0.5,))
        dn_mod, dl_mod = getattr(df, "DN", None), getattr(df, "DL", None)
        if dn_mod is not None and callable(getattr(dn_mod, "sparse_attention_supported", None)) and dn_mod.sparse_attention_supported(h, d) and callable(getattr(dn_mod, "sparse_attention_nax", None)):
            return dn_mod.sparse_attention_nax(q, win, pooled, wi, ci, att.attn_sink, cos, sin, meta, d, h, c.rope_head_dim, nbmax_host, scalep)
        tmpl, grid = [("D", d), ("H", h), ("WIS", 0)], (h // 8 * 1024, nbmax_host, b_n)
        s, bmax = dl_mod.kernel("attn_scores_bq")(inputs=[q, win, pooled, wi, ci, meta, scalep], template=tmpl, grid=grid, threadgroup=(1024, 1, 1), output_shapes=[(b_n * h * nbmax_host * 64,), (b_n * h * nbmax_host,)], output_dtypes=[mx.float32, mx.float32])
        pv, den = dl_mod.kernel("attn_pv_bq")(inputs=[win, pooled, wi, ci, meta, s, bmax], template=tmpl, grid=grid, threadgroup=(1024, 1, 1), output_shapes=[(b_n * h * nbmax_host * d,), (b_n * h * nbmax_host,)], output_dtypes=[mx.float32, mx.float32])
        return dl_mod.kernel("o_merge_bq")(inputs=[pv, den, bmax, att.attn_sink, meta, cos, sin], template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)], grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1), threadgroup=(1024, 1, 1), output_shapes=[(b_n * h * d,)], output_dtypes=[df._aq_dtype()])[0].reshape(b_n, h * d)
    def _draft_block_short_queue(stage: Any, h: Any, pre: Any, packed_ctx: Any, cos: Any, sin: Any, meta: Any, wi: Any, nbmax_host: int, c: Any, shared: dict[str, Any]) -> Any:
        b_n, r_n = int(h.shape[0]), int(h.shape[1])
        x, xq, h1 = df._turn(stage.attn_norm, df._residual(h, pre, shared), c)
        dm_mod, dn_mod = getattr(df, "DM", None), getattr(df, "DN", None)
        mma = bool((dm_mod and callable(getattr(dm_mod, "use_mma", None)) and dm_mod.use_mma(b_n * r_n)) or (dn_mod and callable(getattr(dn_mod, "nax_enabled", None)) and dn_mod.nax_enabled()))
        q, _, packed, coef = df._q_kv_mixes(stage, x, xq, h1, cos, sin, c, mma, False)
        mx.async_eval(q, packed)
        oq = _window_attention_bq_dynamic(stage.attn, q, mx.concatenate([packed_ctx, packed], axis=0), wi, meta, nbmax_host, cos, sin, c)
        return df._ffn_half(stage, *df._attn_out(stage, oq, h1, coef, c, mma, mma, False), c, mma, (b_n, r_n), shared)
    @functools.wraps(orig_qb)
    def _wrapped_qb(self: Any, model: Any, main_hidden: Any, row: Any, anchor: Any, cache: Any, depth: int) -> Any:
        c, stages = getattr(model, "_config", None), getattr(model, "mtp", None)
        supported_fn, draft_trig_fn = getattr(df, "supported", None), getattr(df, "draft_trig", None)
        block_input_fn, head_logits_fn = getattr(dspark_mod, "_block_input", None), getattr(dspark_mod, "head_logits", None)
        if not (c and stages and isinstance(cache, (list, tuple)) and len(cache) == len(stages) and all(callable(f) for f in (supported_fn, draft_trig_fn, block_input_fn, head_logits_fn))): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        if not all(getattr(i, "keys", None) is not None for i in cache) or not all(supported_fn(st, getattr(st, "_config", c)) for st in stages): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        lengths, offsets = {int(i.keys.shape[2]) for i in cache}, {getattr(i, "offset", None) for i in cache}
        if len(lengths) != 1 or len(offsets) != 1: return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        win_len, start = next(iter(lengths)), next(iter(offsets))
        cfg_win, depth_i = int(getattr(c, "window_size", 0)), int(depth)
        h_shape = getattr(main_hidden, "shape", None) or ()
        rows = int(h_shape[1]) if len(h_shape) >= 2 else 0
        if not isinstance(start, int) or not (1 <= win_len < cfg_win) or not (1 <= depth_i <= min(int(getattr(c, "dspark_block_size", depth)), int(getattr(df, "MAX_BATCH", 8)))) or rows < 1 or row is None or anchor is None: return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        if not (win_len + rows < cfg_win or (win_len + rows == cfg_win and start == win_len)): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        dn_mod, dl_mod = getattr(df, "DN", None), getattr(df, "DL", None)
        n_heads, head_dim = int(getattr(c, "n_heads", 0)), int(getattr(c, "head_dim", 0))
        use_nax = bool(dn_mod and callable(getattr(dn_mod, "sparse_attention_supported", None)) and dn_mod.sparse_attention_supported(n_heads, head_dim))
        if use_nax and not callable(getattr(dn_mod, "sparse_attention_nax", None)): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        if not use_nax and (dl_mod is None or not callable(getattr(dl_mod, "kernel", None))): return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        bk = int(getattr(dn_mod, "ATTN_BLOCK_KEYS", 64)) if use_nax else 64
        span_max = win_len + rows + depth_i; nbmax_host = max(1, (span_max + bk - 1) // bk)
        if use_nax and nbmax_host > 32: return orig_qb(self, model, main_hidden, row, anchor, cache, depth)
        tu_rows = getattr(df, "tensor_unit_rows", None)
        proj = tu_rows(self.main_proj, main_hidden) if callable(tu_rows) else None
        projected = self.main_norm(self.main_proj(main_hidden) if proj is None else proj)
        cos, sin = draft_trig_fn(c, [start + 1], rows + depth_i - 1)
        row_i32 = row.reshape(()).astype(mx.int32); at = row_i32 + mx.arange(depth_i, dtype=mx.int32)
        context = [st.attn.context_rows(projected, start) for st in stages]; mx.async_eval(context)
        packed_ctxs, packed_olds, packed_news = [], [], []
        for item, kv in zip(cache, context):
            p_old, p_new = _get_or_pack_ring(item, pack_fn), pack_fn(kv[0])
            packed_olds.append(p_old); packed_news.append(p_new); packed_ctxs.append(mx.concatenate([p_old, p_new], axis=0))
        mx.async_eval(packed_ctxs)
        z, o = mx.array(0, dtype=mx.int32), mx.array(1, dtype=mx.int32)
        w_eff = mx.array(win_len + 1 + depth_i, dtype=mx.int32) + row_i32
        nb_eff = (w_eff + (mx.array(bk, dtype=mx.int32) - o)) // mx.array(bk, dtype=mx.int32)
        meta = mx.repeat(mx.stack([w_eff, z, mx.array(span_max, dtype=mx.int32), z, nb_eff, z, o, mx.array(nbmax_host, dtype=mx.int32), z])[None, :], depth_i, axis=0)
        arange_fn = getattr(df, "_arange_i32", None)
        idx = arange_fn(span_max) if callable(arange_fn) else mx.arange(span_max, dtype=mx.int32)
        cut, gap = mx.array(win_len, dtype=mx.int32) + row_i32, mx.array(rows - 1, dtype=mx.int32) - row_i32
        wi = mx.where(idx < w_eff, mx.where(idx <= cut, idx, idx + gap), mx.array(-1, dtype=mx.int32))
        h, pre = block_input_fn(model, anchor.reshape(1, 1), depth_i); shared = {}
        for st, pctx in zip(stages, packed_ctxs): h, pre = _draft_block_short_queue(st, h, pre, pctx, cos[at], sin[at], meta, wi, nbmax_host, st._config, shared)
        _, hidden, sums = df._expand(df.residual_of(h, shared), c)
        normed = df._norm_quant(*df._normed(stages[-1].norm, hidden, sums, c))[0]
        confidence = stages[-1].confidence_head.split(hidden); mx.async_eval(confidence)
        try: setattr(model, "_lr_dspark_pending_packed", (tuple(id(i) for i in cache), start, win_len, packed_olds, packed_news))
        except Exception: pass
        logits = head_logits_fn(model.head, normed[None], draft=True)
        return (logits[None] if (logits.ndim == 2 and logits.shape[0] == depth_i) else logits), confidence, context
    setattr(_wrapped_qb, "_lr_short_queue_wrapped", True); dspark_block.queue_block = _wrapped_qb
    if mixin is not None and callable(orig_commit) and not getattr(orig_commit, "_lr_short_queue_wrapped", False):
        def _wrapped_commit(self: Any, draft_cache: Any, count: int) -> Any:
            pending = getattr(self, "_lr_dspark_pending_packed", None)
            if hasattr(self, "_lr_dspark_pending_packed"):
                try: delattr(self, "_lr_dspark_pending_packed")
                except Exception: pass
            res = orig_commit(self, draft_cache, count)
            if isinstance(pending, tuple) and len(pending) == 5 and isinstance(draft_cache, (list, tuple)):
                pend_ids, start, win_len, packed_olds, packed_news = pending
                count_i = int(count)
                if tuple(id(i) for i in draft_cache) == pend_ids and len(draft_cache) == len(packed_olds) == len(packed_news) and count_i > 0:
                    max_sz = int(getattr(getattr(self, "_config", None), "window_size", 0) or 0)
                    new_entries = []
                    for item, p_old, p_new in zip(draft_cache, packed_olds, packed_news):
                        keys, new_off = getattr(item, "keys", None), getattr(item, "offset", None)
                        if keys is None or not isinstance(new_off, int): new_entries = []; break
                        new_len = int(keys.shape[2])
                        if not (new_len == win_len + count_i and new_off == start + count_i and (max_sz <= 0 or new_len < max_sz or new_off % max_sz == 0)): new_entries = []; break
                        new_entries.append((item, id(keys), new_off, new_len, mx.concatenate([p_old, p_new[:count_i]], axis=0)))
                    for item, kid, new_off, new_len, merged in new_entries:
                        try: setattr(item, "_lr_packed_ring", (kid, new_off, new_len, merged))
                        except Exception: pass
            return res
        setattr(_wrapped_commit, "_lr_short_queue_wrapped", True); mixin.dspark_commit_block = _wrapped_commit
    _V41_PATCH_STATE["dspark_short_queue"] = True; return True

def install_v41_dspark_copies_follow_patch() -> bool:
    if not _env_truthy("OMLX_LR_DSPARK_COPIES_FOLLOW", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    mixin = getattr(loaded[1], "DSparkMixin", None)
    if mixin is None: return False
    prop = getattr(mixin, "_omlx_mtp_copies_follow_block", None)
    if getattr(getattr(prop, "fget", None), "_lr_copies_follow_wrapped", False): _V41_PATCH_STATE["dspark_copies_follow"] = True; return True
    _gpu = lambda self: mx.default_device() == mx.gpu
    setattr(_gpu, "_lr_copies_follow_wrapped", True)
    setattr(mixin, "_omlx_mtp_copies_follow_block", property(_gpu))
    _V41_PATCH_STATE["dspark_copies_follow"] = True; return True

def install_v41_dspark_gpu_sampling_patch() -> bool:
    if not _env_truthy("OMLX_LR_DSPARK_GPU_SAMPLE", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    mixin = getattr(loaded[1], "DSparkMixin", None)
    draft_sampling = _import_first(("omlx.patches.deepseek_v41.draft_sampling", "deepseek_v41.draft_sampling"))
    if mixin is None or draft_sampling is None: return False
    orig_sample = getattr(mixin, "dspark_sample_block", None)
    if callable(orig_sample) and not getattr(orig_sample, "_lr_gpu_sample_wrapped", False):
        def _w_sample(self: Any, logits: Any, anchor: Any, temperature: Any, top_p: Any, cut: Any) -> Any:
            res = orig_sample(self, logits, anchor, temperature, top_p, cut)
            if res is not None: return res
            mtp_stages = getattr(self, "mtp", None) or ()
            sample_fn = getattr(draft_sampling, "sample_block", None)
            if mx.default_device() != mx.gpu or not hasattr(self, "_dspark_confidence") or not mtp_stages or not callable(sample_fn): return None
            try: return sample_fn(mtp_stages[-1].markov_head, *self._dspark_confidence, logits[0], anchor, temperature, top_p, cut)
            except Exception: return None
        setattr(_w_sample, "_lr_gpu_sample_wrapped", True); mixin.dspark_sample_block = _w_sample
    orig_settle = getattr(mixin, "dspark_settle_block", None)
    if callable(orig_settle) and not getattr(orig_settle, "_lr_gpu_sample_wrapped", False):
        def _w_settle(self: Any, logits: Any, drafts: Any, densities: Any, temperature: Any, top_p: Any) -> Any:
            res = orig_settle(self, logits, drafts, densities, temperature, top_p)
            if res is not None: return res
            settle_fn = getattr(draft_sampling, "settle_block", None)
            if mx.default_device() != mx.gpu or not callable(settle_fn): return None
            try: return settle_fn(logits, drafts, densities, temperature, top_p)
            except Exception: return None
        setattr(_w_settle, "_lr_gpu_sample_wrapped", True); mixin.dspark_settle_block = _w_settle
    _V41_PATCH_STATE["dspark_gpu_sample"] = True; return True

def install_v41_dspark_expect_l0_patch() -> bool:
    if not _env_truthy("OMLX_LR_DSPARK_EXPECT_L0", "0"): return False
    loaded = _load_v41_modules()
    if loaded is None: return False
    _, mtp_mod, df = loaded
    mixin = getattr(mtp_mod, "DSparkMixin", None)
    orig_start = getattr(mixin, "_start_first_layer", None) if mixin is not None else None
    if not callable(orig_start): return False
    if getattr(orig_start, "_lr_expect_l0_wrapped", False): _V41_PATCH_STATE["dspark_expect_l0"] = True; return True
    max_batch = int(getattr(df, "MAX_BATCH", 8))
    def _w_start(self: Any, item: Any, token: Any, drafts: Any) -> Any:
        held = item[1]
        if mx.default_device() != mx.gpu or held is None or getattr(drafts, "size", 0) >= max_batch or self._config.compress_ratios[0] or not self._stages_decode_fused(): return None
        object.__setattr__(self, "_first_layer", (held, token, drafts, *self._first_layer_rows(mx.concatenate([mx.array([token], drafts.dtype), drafts]), item, item.size())))
        return None
    setattr(_w_start, "_lr_expect_l0_wrapped", True); mixin._start_first_layer = _w_start; _V41_PATCH_STATE["dspark_expect_l0"] = True; return True

def install_v41_dspark_qhead_patch() -> Optional[int]:
    raw_qbits = os.environ.get("OMLX_LR_DSPARK_HEAD_QBITS", "").strip()
    if raw_qbits not in {"4", "8"}: return None
    qbits = int(raw_qbits)
    loaded = _load_v41_modules()
    head_mod = _import_first(("omlx.patches.deepseek_v41.head", "deepseek_v41.head"))
    if loaded is None or head_mod is None: return None
    dspark_mod, mtp_mod, _ = loaded
    orig_head_logits = getattr(head_mod, "head_logits", None)
    if not callable(orig_head_logits): return None
    packed_head_cls = getattr(head_mod, "PackedHead", None)
    if not getattr(orig_head_logits, "_lr_qhead_wrapped", False):
        def _wrapped_head_logits(head_obj: Any, x: Any, draft: bool = False) -> Any:
            weight = getattr(head_obj, "weight", None)
            if draft is True and not (packed_head_cls is not None and isinstance(head_obj, packed_head_cls)) and isinstance(weight, mx.array) and weight.ndim == 2 and weight.dtype == mx.bfloat16 and weight.shape[1] % 64 == 0:
                active_qbits = _V41_PATCH_STATE.get("dspark_head_qbits") or qbits
                cache = getattr(head_obj, "_lr_qhead_cache", None)
                if isinstance(cache, tuple) and len(cache) == 5 and cache[0] == id(weight) and cache[1] == active_qbits:
                    _, _, wq, scales, biases = cache
                else:
                    wq, scales, biases = mx.quantize(weight, group_size=64, bits=active_qbits); mx.eval(wq, scales, biases)
                    try: setattr(head_obj, "_lr_qhead_cache", (id(weight), active_qbits, wq, scales, biases))
                    except Exception: pass
                return mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=64, bits=active_qbits).astype(mx.float32)
            return orig_head_logits(head_obj, x, draft=draft)
        setattr(_wrapped_head_logits, "_lr_qhead_wrapped", True); head_mod.head_logits = _wrapped_head_logits; wrapped_head_logits = _wrapped_head_logits
    else: wrapped_head_logits = orig_head_logits
    for mod in (dspark_mod, mtp_mod):
        if hasattr(mod, "head_logits"): setattr(mod, "head_logits", wrapped_head_logits)
    _V41_PATCH_STATE["dspark_head_qbits"] = qbits; return qbits

def install_v41_v2_patches() -> dict:
    return {
        "warm_depth": install_v41_warm_depth_patch(), "verify_mma": install_v41_verify_mma_patch(),
        "dspark_short_window": install_v41_dspark_short_window_patch(), "dspark_short_queue": install_v41_dspark_short_queue_patch(),
        "dspark_copies_follow": install_v41_dspark_copies_follow_patch(), "dspark_gpu_sample": install_v41_dspark_gpu_sampling_patch(),
        "dspark_expect_l0": install_v41_dspark_expect_l0_patch(), "dspark_head_qbits": install_v41_dspark_qhead_patch(),
    }
