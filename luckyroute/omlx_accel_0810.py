"""Cellar/App-independent runtime patcher & launcher for oMLX 0.8.10rc1 + LuckyRoute.

Usage:
    python3 -m luckyroute.omlx_accel_0810 --check-hooks
    python3 -m luckyroute.omlx_accel_0810 serve --model-dir ... --base-path ... --port 8099
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import ctypes
import dataclasses
from dataclasses import dataclass
import fcntl
from functools import cache
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_LOG = logging.getLogger("luckyroute.omlx_accel_0810")

F_NOCACHE = 48
F_RDAHEAD = 45
BOS_SINK_EXPERTS: Tuple[int, ...] = (0,)
OFF_PROFILES = frozenset({"", "off", "none", "exact", "0", "false"})
_LAYER_RE = re.compile(r"layers\.(\d+)")

DEFAULT_HOT_EXPERTS_PATH = Path.home() / ".omlx" / "v41_hot_experts.json"
DEFAULT_HOT_CACHE_DIR = Path.home() / ".cache/luckyroute/hot_experts"
DEFAULT_OMLX_0810_ROOT = Path(
    os.environ.get(
        "OMLX_0810_APP_RESOURCES",
        "/Applications/oMLX.app/Contents/Resources",
    )
)
DEFAULT_V41_FAST_DIR = Path(
    os.environ.get(
        "OMLX_V41_FAST_DIR",
        str(Path.home() / ".omlx" / "omlx-v41-fast"),
    )
)

_APPLIED_STATE: Dict[str, Any] = {
    "installed": False,
    "lossless_io": False,
    "v41_moe_offload": False,
    "v41_fused_decode_moe": False,
    "v41_draft_cut": None,
    "generic_hot_init": False,
    "routing_profile": "off",
    "routing_hooks": [],
    "errors": [],
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return float(raw.strip())


def is_routing_enabled(profile: Optional[str] = None) -> bool:
    val = (os.environ.get("OMLX_HOTROUTE_PROFILE") if profile is None else profile) or ""
    return val.strip().lower() not in OFF_PROFILES


def parse_layer_id(prefix: Any) -> Optional[int]:
    if not isinstance(prefix, str):
        return None
    match = _LAYER_RE.search(prefix)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def apply_darwin_fd_hints(fd: int, *, nocache: bool = True, rdahead_off: bool = True) -> None:
    """Best-effort Darwin fcntl hints; never fatal on non-Darwin or mocked fds."""
    if sys.platform != "darwin":
        return
    try:
        if rdahead_off:
            fcntl.fcntl(fd, F_RDAHEAD, 0)
    except OSError:
        pass
    try:
        if nocache:
            fcntl.fcntl(fd, F_NOCACHE, 1)
    except OSError:
        pass


def coalesced_preadv(fd: int, slices: Sequence[Tuple[int, int]]) -> bytes:
    """Read multiple (offset, length) byte slices using os.preadv when available."""
    if not slices:
        return b""
    buffers = [bytearray(length) for _, length in slices]
    offsets = [offset for offset, _ in slices]
    if hasattr(os, "preadv") and len(slices) > 1:
        remaining_bufs = buffers
        remaining_offs = offsets
        while remaining_bufs:
            views = [memoryview(b) for b in remaining_bufs]
            n = os.preadv(fd, views, remaining_offs[0])
            if n <= 0:
                break
            consumed = 0
            next_bufs: List[bytearray] = []
            next_offs: List[int] = []
            for idx, buf in enumerate(remaining_bufs):
                blen = len(buf)
                if consumed + blen <= n:
                    consumed += blen
                elif consumed < n:
                    part = n - consumed
                    next_bufs.append(bytearray(buf[part:]))
                    next_offs.append(remaining_offs[idx] + part)
                    consumed = n
                else:
                    next_bufs.append(buf)
                    next_offs.append(remaining_offs[idx])
            remaining_bufs = next_bufs
            remaining_offs = next_offs
        return b"".join(buffers)

    out = bytearray()
    for offset, length in slices:
        chunk = os.pread(fd, length, offset) if hasattr(os, "pread") else b""
        if not chunk:
            os.lseek(fd, offset, os.SEEK_SET)
            chunk = os.read(fd, length)
        out.extend(chunk)
    return bytes(out)


def safe_async_eval(*arrays: Any) -> None:
    """Guard mx.async_eval inside MLX graph transforms (compile/vjp/grad)."""
    if not arrays:
        return
    try:
        import mlx.core as mx  # type: ignore

        mx.async_eval(*arrays)
    except ValueError:
        pass
    except Exception:
        pass


def _load_plugin_helpers() -> Tuple[Optional[Any], Optional[Any]]:
    """Load get_luckyroute_runtime and resolve_layer_capacities from luckyroute.omlx_plugin."""
    repo_str = os.environ.get("OMLX_HOTROUTE_REPO", "").strip() or str(Path(__file__).resolve().parent.parent)
    repo = Path(repo_str).expanduser()
    if repo.is_dir() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        plugin = importlib.import_module("luckyroute.omlx_plugin")
        return (
            getattr(plugin, "get_luckyroute_runtime", None),
            getattr(plugin, "resolve_layer_capacities", None),
        )
    except Exception as exc:
        _LOG.debug("LuckyRoute plugin unavailable: %s", exc)
        return None, None


@dataclass
class HotExpertSeed:
    layers: Dict[int, List[int]]

    @classmethod
    def from_json(cls, path: Path) -> Optional["HotExpertSeed"]:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_layers = data.get("layers", data) if isinstance(data, dict) else {}
        layers: Dict[int, List[int]] = {}
        for k, v in raw_layers.items():
            layer_idx = parse_layer_id(k)
            if layer_idx is None:
                try:
                    layer_idx = int(k)
                except (TypeError, ValueError):
                    continue
            if isinstance(v, list):
                layers[layer_idx] = [int(x) for x in v]
        return cls(layers=layers)


def _patch_checkpoint_expert_store(store_cls: Any) -> None:
    """PR #7417: F_RDAHEAD=0 on store fds + os.preadv into preallocated bytearray."""
    orig_init = getattr(store_cls, "__init__", None)
    if callable(orig_init) and not getattr(orig_init, "_lr_0810_init", False):
        def _wrapped_init(self: Any, model_path: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, model_path, *args, **kwargs)
            fds = getattr(self, "_fds", None)
            if isinstance(fds, dict):
                for fd in fds.values():
                    if isinstance(fd, int) and fd >= 0:
                        apply_darwin_fd_hints(fd, nocache=False, rdahead_off=True)

        _wrapped_init._lr_0810_init = True  # type: ignore[attr-defined]
        store_cls.__init__ = _wrapped_init

    orig_read = getattr(store_cls, "read", None)
    if callable(orig_read) and not getattr(orig_read, "_lr_0810_preadv", False):
        def _read_preadv(plan: Any) -> bytes:
            nbytes = int(getattr(plan, "nbytes", 0))
            offset = int(getattr(plan, "offset", 0))
            fd = getattr(plan, "fd", -1)
            if nbytes <= 0:
                return b""
            buf = bytearray(nbytes)
            mv = memoryview(buf)
            got = 0
            if hasattr(os, "preadv"):
                while got < nbytes:
                    count = os.preadv(fd, [mv[got:]], offset + got)
                    if count <= 0:
                        raise OSError(f"short read of {nbytes} bytes at {offset}")
                    got += count
            else:
                while got < nbytes:
                    chunk = os.pread(fd, nbytes - got, offset + got)
                    if not chunk:
                        raise OSError(f"short read of {nbytes} bytes at {offset}")
                    buf[got : got + len(chunk)] = chunk
                    got += len(chunk)
            return bytes(buf)

        _read_preadv._lr_0810_preadv = True  # type: ignore[attr-defined]
        store_cls.read = staticmethod(_read_preadv)


def _build_slot_table_np(slots: Any) -> Optional[Any]:
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None
    plan = getattr(slots, "plan", None)
    count = getattr(plan, "count", None) if plan is not None else None
    try:
        n_exp = int(count) if count is not None else 0
    except (TypeError, ValueError):
        n_exp = 0
    if n_exp <= 0:
        return None
    arr = np.full((n_exp,), -1, dtype=np.int32)
    slot_of = getattr(slots, "slot_of", None)
    if isinstance(slot_of, dict):
        for eid, slot in slot_of.items():
            if isinstance(eid, int) and 0 <= eid < n_exp:
                arr[eid] = int(slot)
    setattr(slots, "_slot_table_np", arr)
    setattr(slots, "_slot_table_dirty", True)
    return arr


def _refresh_slot_table(slots: Any) -> None:
    slot_of = getattr(slots, "slot_of", None)
    slot_len = len(slot_of) if isinstance(slot_of, dict) else 0
    misses = int(getattr(slots, "misses", 0) or 0)
    cap = int(getattr(slots, "capacity", 0) or 0)
    key = (misses, slot_len, cap)
    if getattr(slots, "_slot_table_mx", None) is not None and getattr(slots, "_slot_table_key", None) == key:
        return
    arr = _build_slot_table_np(slots)
    if arr is None:
        return
    try:
        import mlx.core as mx  # type: ignore

        setattr(slots, "_slot_table_mx", mx.array(arr, dtype=mx.int32))
        setattr(slots, "_slot_table_key", key)
        setattr(slots, "_slot_table_dirty", False)
    except Exception:
        pass


def _as_uint8_mv(view: Any) -> Optional[memoryview]:
    if isinstance(view, memoryview):
        return view.cast("B")
    if isinstance(view, bytearray):
        return memoryview(view)
    try:
        import numpy as np  # type: ignore

        if isinstance(view, np.ndarray):
            return memoryview(view.reshape(-1).view(np.uint8))
    except Exception:
        pass
    return None


_HOT_INIT_EXECUTOR_LOCK = threading.Lock()
_HOT_INIT_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_hot_init_executor(max_workers: int = 4) -> ThreadPoolExecutor:
    global _HOT_INIT_EXECUTOR
    if _HOT_INIT_EXECUTOR is None or getattr(_HOT_INIT_EXECUTOR, "_shutdown", False):
        with _HOT_INIT_EXECUTOR_LOCK:
            if _HOT_INIT_EXECUTOR is None or getattr(_HOT_INIT_EXECUTOR, "_shutdown", False):
                _HOT_INIT_EXECUTOR = ThreadPoolExecutor(
                    max_workers=max(1, int(max_workers)),
                    thread_name_prefix="lr-hot-seed",
                )
    return _HOT_INIT_EXECUTOR


def _seed_slots_coalesced(
    plan: Any,
    slots: Any,
    prefix: str,
    seed: Optional[HotExpertSeed],
    *,
    sync_k: int,
    async_enabled: bool,
    nocache_enabled: bool,
    io_workers: int,
) -> None:
    """Pre-seed _ExpertSlots via plan.slabs + coalesced os.preadv directly into slots._views."""
    if getattr(slots, "_lr_0810_seeded", False):
        return
    setattr(slots, "_lr_0810_seeded", True)

    free = getattr(slots, "free", None)
    slot_of = getattr(slots, "slot_of", None)
    views = getattr(slots, "_views", None)
    projections = getattr(slots, "projections", None)
    if not free or not isinstance(slot_of, dict) or not views or not projections:
        return
    if not hasattr(plan, "slabs"):
        return

    layer_id = parse_layer_id(prefix)
    ordered: List[int] = []
    seen: set[int] = set()
    for eid in BOS_SINK_EXPERTS:
        if eid not in seen:
            seen.add(eid)
            ordered.append(eid)
    if seed is not None and layer_id is not None:
        for eid in seed.layers.get(layer_id, ()):
            if eid not in seen:
                seen.add(eid)
                ordered.append(eid)
    n_experts = int(getattr(plan, "count", 0) or 0)
    ordered = [e for e in ordered if 0 <= e < n_experts]
    if not ordered:
        return

    candidates = [e for e in ordered if e not in slot_of]
    if not candidates:
        return

    sync_n = min(len(candidates), len(free), max(0, sync_k)) if async_enabled else min(len(candidates), len(free))
    sync_ids = candidates[:sync_n]
    async_ids = candidates[sync_n : min(len(candidates), len(free))]

    slot_lock = getattr(slots, "_slot_lock", None)
    lock_ctx = slot_lock if slot_lock is not None else contextlib.nullcontext()

    def _read_batch(batch: Sequence[Tuple[int, int]], *, from_async: bool) -> None:
        if not batch:
            return
        items: List[Tuple[int, int, int, memoryview]] = []
        fds_seen: set[int] = set()
        installed_bytes = 0
        for eid, slot in batch:
            exp_items: List[Tuple[int, int, int, memoryview]] = []
            for proj in projections:
                fields = views.get(proj)
                if not fields:
                    continue
                for slab in plan.slabs(prefix, proj, eid):
                    raw_field = slab.key.rsplit(".", 1)[1]
                    field_name = raw_field if raw_field in fields else ("scales" if raw_field == "scale" and "scales" in fields else raw_field)
                    entry = fields.get(field_name)
                    if entry is None:
                        continue
                    view = entry[2][slot]
                    mv = _as_uint8_mv(view)
                    fd = getattr(slab, "fd", -1)
                    off = int(getattr(slab, "offset", 0))
                    nb = int(getattr(slab, "nbytes", 0))
                    if mv is None or mv.readonly or mv.nbytes != nb or not isinstance(fd, int) or fd < 0:
                        exp_items = []
                        break
                    exp_items.append((fd, off, nb, mv))
                    fds_seen.add(fd)
            if not exp_items:
                with lock_ctx:
                    free.append(slot)
                continue
            items.extend(exp_items)
            installed_bytes += sum(x[2] for x in exp_items)

        if not items:
            return
        if nocache_enabled and sys.platform == "darwin":
            for fd in fds_seen:
                apply_darwin_fd_hints(fd, nocache=True, rdahead_off=True)
        items.sort(key=lambda t: (t[0], t[1]))
        try:
            if hasattr(os, "preadv"):
                i = 0
                while i < len(items):
                    fd0, off0, nb0, mv0 = items[i]
                    vecs = [mv0]
                    end_off = off0 + nb0
                    j = i + 1
                    while j < len(items) and items[j][0] == fd0 and items[j][1] == end_off:
                        vecs.append(items[j][3])
                        end_off += items[j][2]
                        j += 1
                    got = 0
                    want = end_off - off0
                    while got < want:
                        rem_vecs = []
                        skip = got
                        for v in vecs:
                            if skip >= v.nbytes:
                                skip -= v.nbytes
                            else:
                                rem_vecs.append(v[skip:] if skip else v)
                                skip = 0
                        n = os.preadv(fd0, rem_vecs, off0 + got)
                        if n <= 0:
                            raise OSError("short coalesced preadv")
                        got += n
                    i = j
            else:
                for fd_i, off_i, nb_i, mv_i in items:
                    data = os.pread(fd_i, nb_i, off_i)
                    mv_i[:] = data
        except Exception as exc:
            _LOG.debug("Hot-init coalesced read failed for %s: %s", prefix, exc)
            with lock_ctx:
                for _, slot in batch:
                    if slot not in slot_of.values():
                        free.append(slot)
            return

        with lock_ctx:
            clock = int(getattr(slots, "_clock", 0))
            uses = getattr(slots, "_uses", None)
            score = getattr(slots, "score", None)
            hot = getattr(slots, "hot", None)
            for eid, slot in batch:
                if eid in slot_of or getattr(plan, "_closed", False):
                    free.append(slot)
                    continue
                slot_of[eid] = slot
                if isinstance(uses, dict) and eid not in uses:
                    uses[eid] = (1.0, clock)
                if isinstance(score, dict):
                    score[eid] = 1.0
                if isinstance(hot, set):
                    hot.add(eid)
            if installed_bytes and hasattr(slots, "fetched_bytes") and not from_async:
                slots.fetched_bytes += installed_bytes
        _refresh_slot_table(slots)

    sync_assigned: List[Tuple[int, int]] = []
    with lock_ctx:
        for eid in sync_ids:
            if not free:
                break
            sync_assigned.append((eid, free.pop()))
    if sync_assigned:
        _read_batch(sync_assigned, from_async=False)

    if async_enabled and async_ids and free:
        def _async_worker() -> None:
            pool = _get_hot_init_executor(max_workers=max(1, min(io_workers, 4)))
            async_assigned: List[Tuple[int, int]] = []
            with lock_ctx:
                for eid in async_ids:
                    if not free or getattr(plan, "_closed", False):
                        break
                    if eid in slot_of:
                        continue
                    async_assigned.append((eid, free.pop()))
            if async_assigned:
                fut = pool.submit(_read_batch, async_assigned, from_async=True)
                fut.result()

        threading.Thread(target=_async_worker, name=f"lr-hot-seed-{layer_id}", daemon=True).start()


def _make_deferred_load_wrapper(orig_fn: Any) -> Any:
    def _wrapped_load(*args: Any, **kwargs: Any) -> Any:
        res = orig_fn(*args, **kwargs)
        model = res[0] if isinstance(res, tuple) and res else res
        try:
            from luckyroute import omlx_accel_0810_v41 as _v41_mod  # type: ignore
            flush_fn = getattr(_v41_mod, "flush_deferred_hot_init", None)
            if callable(flush_fn):
                chunk_sz = max(1, _env_int("OMLX_LR_HOT_INIT_CHUNK_SIZE", 16))
                flush_fn(model, chunk_size=chunk_sz)
        except Exception as exc:
            _LOG.debug("Deferred hot-init flush on load failed: %s", exc)
        return res

    _wrapped_load._lr_0810_deferred_load = True  # type: ignore[attr-defined]
    return _wrapped_load


def _install_v41_deferred_hot_init_hooks(moe_offload_mod: Any) -> None:
    """Install idempotent hooks to flush deferred hot-init slot seeding after load or first forward."""
    for mod_name in ("omlx.patches.deepseek_v41.loading", "deepseek_v41.loading"):
        loading_mod = sys.modules.get(mod_name)
        if loading_mod is None:
            try:
                loading_mod = importlib.import_module(mod_name)
            except ImportError:
                continue
        orig_load = getattr(loading_mod, "load", None)
        if callable(orig_load) and not getattr(orig_load, "_lr_0810_deferred_load", False):
            loading_mod.load = _make_deferred_load_wrapper(orig_load)

    offloaded_cls = getattr(moe_offload_mod, "OffloadedExpert", None)
    orig_call = getattr(offloaded_cls, "__call__", None) if offloaded_cls is not None else None
    if callable(orig_call) and not getattr(orig_call, "_lr_0810_deferred_fwd", False):
        def _wrapped_expert_call(self: Any, *args: Any, **kwargs: Any) -> Any:
            slots = getattr(self, "slots", None)
            if slots is not None and getattr(slots, "_lr_hot_init_pending", False):
                plan = getattr(slots, "plan", None)
                if plan is not None:
                    try:
                        from luckyroute import omlx_accel_0810_v41 as _v41_mod  # type: ignore
                        flush_fn = getattr(_v41_mod, "flush_deferred_hot_init", None)
                        if callable(flush_fn):
                            chunk_sz = max(1, _env_int("OMLX_LR_HOT_INIT_CHUNK_SIZE", 16))
                            flush_fn(plan, chunk_size=chunk_sz)
                    except Exception as exc:
                        _LOG.debug("Deferred hot-init flush on forward failed: %s", exc)
            return orig_call(self, *args, **kwargs)

        _wrapped_expert_call._lr_0810_deferred_fwd = True  # type: ignore[attr-defined]
        offloaded_cls.__call__ = _wrapped_expert_call


def _install_v41_moe_offload(moe_offload_mod: Any) -> bool:
    plan_cls = getattr(moe_offload_mod, "ExpertOffloadPlan", None)
    slots_cls = getattr(moe_offload_mod, "_ExpertSlots", None)
    if plan_cls is None or slots_cls is None:
        return False

    nocache_enabled = _env_bool("OMLX_LR_NOCACHE", True)
    hot_init_enabled = _env_bool("OMLX_LR_HOT_INIT", True)
    sync_k = _env_int("OMLX_LR_HOT_INIT_SYNC_K", 32)
    async_enabled = _env_bool("OMLX_LR_HOT_INIT_ASYNC", True)
    io_workers = _env_int("OMLX_LR_IO_WORKERS", 32)
    hot_path = Path(os.environ.get("OMLX_LR_HOT_EXPERTS", str(DEFAULT_HOT_EXPERTS_PATH)))
    seed = HotExpertSeed.from_json(hot_path) if hot_init_enabled else None

    if hasattr(moe_offload_mod, "_EXPERT_IO_POOL") and io_workers > 0:
        pool = moe_offload_mod._EXPERT_IO_POOL
        if getattr(pool, "_max_workers", 0) < io_workers:
            moe_offload_mod._EXPERT_IO_POOL = ThreadPoolExecutor(
                max_workers=io_workers, thread_name_prefix="lr-0810-io"
            )

    _install_v41_deferred_hot_init_hooks(moe_offload_mod)

    orig_init = plan_cls.__init__
    if not getattr(orig_init, "_lr_0810_rlock", False):
        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            self._lock = threading.RLock()
            self._luckyroute_rt = None
            self._layer_capacities = {}
            self._lr_0810_resolved = False
            if nocache_enabled and isinstance(getattr(self, "_fds", None), dict):
                for fd in self._fds.values():
                    if isinstance(fd, int) and fd >= 0:
                        apply_darwin_fd_hints(fd, nocache=True, rdahead_off=True)

        _wrapped_init._lr_0810_rlock = True  # type: ignore[attr-defined]
        plan_cls.__init__ = _wrapped_init

    orig_fd = getattr(plan_cls, "_fd", None)
    if callable(orig_fd) and not getattr(orig_fd, "_lr_0810_fd", False):
        def _wrapped_fd(self: Any, filename: Any, *args: Any, **kwargs: Any) -> Any:
            fd = orig_fd(self, filename, *args, **kwargs)
            if nocache_enabled and isinstance(fd, int) and fd >= 0:
                apply_darwin_fd_hints(fd, nocache=True, rdahead_off=True)
            return fd

        _wrapped_fd._lr_0810_fd = True  # type: ignore[attr-defined]
        plan_cls._fd = _wrapped_fd

    orig_bind = getattr(plan_cls, "bind", None)
    if callable(orig_bind) and not getattr(orig_bind, "_lr_0810_bind", False):
        try:
            bind_accepts_cap = "capacity" in inspect.signature(orig_bind).parameters
        except (TypeError, ValueError):
            bind_accepts_cap = False

        def _wrapped_bind(self: Any, expert: Any, prefix: str, capacity: Optional[int] = None) -> Any:
            if is_routing_enabled() and capacity is None and not getattr(self, "_lr_0810_resolved", True):
                self._lr_0810_resolved = True
                get_rt, resolve_caps = _load_plugin_helpers()
                n_layers = len(getattr(self, "layers", {}) or {})
                n_experts = int(getattr(self, "count", 0) or 0)
                floor = int(getattr(self, "floor", 0) or 0)
                model_path = getattr(self, "path", Path("."))
                if callable(resolve_caps) and n_layers > 0 and n_experts > 0:
                    try:
                        plan_cap = getattr(self, "capacity", None)
                        rf = (float(plan_cap) / float(n_experts)) if (isinstance(plan_cap, (int, float)) and plan_cap > 0) else 0.48
                        rf = max(0.0, min(1.0, rf))
                        caps = resolve_caps(Path(model_path), "deepseek_v41", n_layers, n_experts, rf, floor)
                        if caps and len(caps) == n_layers:
                            self._layer_capacities = {
                                f"language_model.layers.{i}.ffn.experts": int(c)
                                for i, c in enumerate(caps)
                            }
                    except Exception as exc:
                        _LOG.debug("resolve_layer_capacities skipped: %s", exc)
                if callable(get_rt) and n_layers > 0 and n_experts > 0:
                    try:
                        self._luckyroute_rt = get_rt(Path(model_path), "deepseek_v41", n_layers, n_experts)
                    except Exception as exc:
                        _LOG.debug("get_luckyroute_runtime skipped: %s", exc)

            layer_caps = getattr(self, "_layer_capacities", None) or {}
            target_cap = capacity if capacity is not None else layer_caps.get(prefix)
            saved_cap = getattr(self, "capacity", None)
            if bind_accepts_cap:
                wrapped, slots = orig_bind(self, expert, prefix, capacity=target_cap)
            elif target_cap is not None and saved_cap is not None and target_cap != saved_cap:
                self.capacity = int(target_cap)
                try:
                    wrapped, slots = orig_bind(self, expert, prefix)
                finally:
                    self.capacity = saved_cap
            else:
                wrapped, slots = orig_bind(self, expert, prefix)

            setattr(slots, "_layer_id", parse_layer_id(prefix))
            rt = getattr(self, "_luckyroute_rt", None)
            if rt is not None:
                setattr(slots, "_luckyroute_rt", rt)
            _refresh_slot_table(slots)

            if hot_init_enabled:
                cur_sync_k = _env_int("OMLX_LR_HOT_INIT_SYNC_K", sync_k)
                cur_chunk_size = max(1, _env_int("OMLX_LR_HOT_INIT_CHUNK_SIZE", 16))
                deferred_enabled = _env_bool("OMLX_LR_HOT_INIT_DEFERRED", False)
                v41_seeded = False
                try:
                    from luckyroute import omlx_accel_0810_v41 as _v41_mod  # type: ignore
                    seed_fn = getattr(_v41_mod, "seed_slots_v41_0810", None)
                    layer_map = getattr(seed, "layers", None) if seed is not None else None
                    if callable(seed_fn) and isinstance(layer_map, dict):
                        lid_for_seed = parse_layer_id(prefix)
                        layer_hot_ids = layer_map.get(lid_for_seed)
                        if deferred_enabled:
                            queued_ids = list(layer_hot_ids) if layer_hot_ids else list(BOS_SINK_EXPERTS)
                            pending = getattr(self, "_lr_deferred_hot_init", None)
                            if not isinstance(pending, list):
                                pending = []
                                setattr(self, "_lr_deferred_hot_init", pending)
                            pending.append((slots, prefix, queued_ids, cur_sync_k))
                            setattr(slots, "_lr_hot_init_pending", True)
                            v41_seeded = True
                        elif layer_hot_ids:
                            seed_fn(
                                self,
                                slots,
                                prefix,
                                layer_hot_ids,
                                sync_k=cur_sync_k,
                                async_enabled=async_enabled,
                                executor=_get_hot_init_executor(),
                                chunk_size=cur_chunk_size,
                            )
                            setattr(slots, "_lr_0810_seeded", True)
                            v41_seeded = True
                except Exception as exc:
                    _LOG.warning("HOT_INIT_0810 v41 seed fallback for %s: %s", prefix, exc)
                    v41_seeded = False
                if not v41_seeded:
                    _seed_slots_coalesced(
                        self,
                        slots,
                        prefix,
                        seed,
                        sync_k=cur_sync_k,
                        async_enabled=async_enabled,
                        nocache_enabled=nocache_enabled,
                        io_workers=io_workers,
                    )
            return wrapped, slots

        _wrapped_bind._lr_0810_bind = True  # type: ignore[attr-defined]
        plan_cls.bind = _wrapped_bind

    for method_name in ("ensure_ids", "_ensure_in_place", "_resize"):
        orig_fn = getattr(slots_cls, method_name, None)
        if callable(orig_fn) and not getattr(orig_fn, "_lr_0810_slot_sync", False):
            def _make_slot_wrapper(fn: Any) -> Any:
                def _wrapped_slot_fn(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = fn(self, *args, **kwargs)
                    _refresh_slot_table(self)
                    return res

                _wrapped_slot_fn._lr_0810_slot_sync = True  # type: ignore[attr-defined]
                return _wrapped_slot_fn

            setattr(slots_cls, method_name, _make_slot_wrapper(orig_fn))

    return True


def _build_slot_up_source(src: str) -> str:
    """Convert stock decode_moe _UP_NB / _UP_NB_MMA / _UP_NB_ROUTED source to read pre-routed slots & weights."""
    lines = src.splitlines()
    out: List[str] = []
    skipping = False
    replaced = False
    for line in lines:
        stripped = line.strip()
        if "threadgroup int chosen[8];" in stripped:
            continue
        if not replaced and stripped.startswith("const device float* sc_b = scores + b * NE;"):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}const uint e = uint(in_slots[b * TOPK + slot]);")
            out.append(f"{indent}const float rw = in_w[b * TOPK + slot];")
            skipping = True
            replaced = True
            continue
        if skipping:
            if stripped.startswith("const uint e = uint(chosen[slot]);"):
                skipping = False
            continue
        out.append(line)
    if not replaced or skipping:
        raise RuntimeError("Unexpected decode_moe _UP kernel source layout")
    return "\n".join(out) + "\n"


def _build_zero_sync_up_source(src: str) -> str:
    """Convert stock decode_moe _UP_NB / _UP_NB_MMA / _UP_NB_ROUTED source to zero-sync slot indexing."""
    lines = src.splitlines()
    out: List[str] = []
    inserted_out_idx = False
    replaced_slot_e = False
    for line in lines:
        stripped = line.strip()
        if not inserted_out_idx and "out_idx[" in line and "chosen[" in line:
            out.append(line.replace("chosen[j]", "st_mx[chosen[j]]"))
            inserted_out_idx = True
            continue
        if not replaced_slot_e and "const uint e = uint(chosen[slot]);" in stripped:
            out.append(line.replace("chosen[slot]", "st_mx[chosen[slot]]"))
            replaced_slot_e = True
            continue
        out.append(line)
    if not replaced_slot_e:
        raise RuntimeError("Unexpected decode_moe _UP kernel source layout for zero-sync")
    return "\n".join(out) + "\n"


def _cache_ready_for_zero_sync(cache: Any, top_k: int) -> bool:
    if cache is None:
        return False
    free = getattr(cache, "free", None)
    if isinstance(free, (list, set, tuple)):
        return len(free) == 0
    slot_of = getattr(cache, "slot_of", None)
    if isinstance(slot_of, dict):
        cap = int(getattr(cache, "capacity", 1) or 1)
        return len(slot_of) >= cap and len(slot_of) >= int(top_k)
    return False


_FUSED_SIGMOID_ZS_SOURCE = r"""
    const uint b = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint NE_U = uint(NE);
    const uint TOPK_U = uint(TOPK);
    constexpr uint PER = (NE + 31) / 32;
    float vals[PER];
    float sigs[PER];
    for (uint i = 0; i < PER; ++i) {
        const uint e = lane + 32u * i;
        if (e < NE_U && slot_table[e] >= 0) {
            const float lg = logits[b * NE_U + e];
            const float s = 1.0f / (1.0f + metal::exp(-lg));
            sigs[i] = s;
            vals[i] = (HAS_BIAS != 0) ? (s + bias[e]) : s;
        } else {
            sigs[i] = 0.0f;
            vals[i] = -1e30f;
        }
    }
    threadgroup uint chosen_e[16];
    threadgroup float chosen_s[16];
    for (uint j = 0; j < TOPK_U; ++j) {
        float best_v = -1e30f;
        uint best_i = 0;
        for (uint i = 0; i < PER; ++i) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best_i = i;
            }
        }
        const float gmax = simd_max(best_v);
        const uint my_e = lane + 32u * best_i;
        const uint tie_e = (best_v == gmax) ? my_e : 0xFFFFFFFFu;
        const uint win_e = simd_min(tie_e);
        const float my_s = (win_e == my_e) ? sigs[best_i] : 0.0f;
        const float win_s = simd_sum(my_s);
        if (win_e == my_e) {
            vals[best_i] = -1e30f;
        }
        if (lane == 0) {
            chosen_e[j] = win_e;
            chosen_s[j] = win_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        float wsum = 1e-20f;
        for (uint j = 0; j < TOPK_U; ++j) {
            wsum += chosen_s[j];
        }
        const float sc = scale[0];
        for (uint j = 0; j < TOPK_U; ++j) {
            const uint e = chosen_e[j];
            out_idx[b * TOPK_U + j] = int(e);
            out_slots[b * TOPK_U + j] = (e < NE_U) ? slot_table[e] : -1;
            out_w[b * TOPK_U + j] = (chosen_s[j] / wsum) * sc;
        }
    }
"""


@cache
def _fused_sigmoid_zs_kernel(ne: int, top_k: int, has_bias: int) -> Any:
    import mlx.core as mx  # type: ignore

    return mx.fast.metal_kernel(
        name=f"lr0810_fused_sigmoid_zs_ne{ne}_k{top_k}_b{has_bias}",
        input_names=["logits", "bias", "slot_table", "scale"],
        output_names=["out_idx", "out_slots", "out_w"],
        source=_FUSED_SIGMOID_ZS_SOURCE,
        header="#include <metal_math>\n",
    )


def _fused_sigmoid_zero_sync_route(
    logits: Any,
    bias: Any,
    slot_table: Any,
    top_k: int,
    scale: float,
) -> Tuple[Any, Any, Any]:
    """Return (expert_idx [nb, k] int32, slot_idx [nb, k] int32, weights [nb, k] float32)."""
    import mlx.core as mx  # type: ignore

    logits_f32 = logits.astype(mx.float32)
    orig_shape = logits_f32.shape
    ne = int(orig_shape[-1])
    nb = int(logits_f32.size // ne) if ne else 0
    k = min(int(top_k), ne)
    logits_2d = logits_f32.reshape(nb, ne)
    slot_arr = slot_table.reshape(-1).astype(mx.int32)

    if (
        1 <= nb <= 16
        and 1 <= k <= 16
        and ne <= 512
        and getattr(mx, "default_device", lambda: None)() == getattr(mx, "gpu", object())
        and hasattr(mx, "fast")
        and hasattr(mx.fast, "metal_kernel")
    ):
        try:
            has_bias = 1 if bias is not None else 0
            bias_arr = bias.astype(mx.float32).reshape(-1) if bias is not None else mx.zeros((ne,), dtype=mx.float32)
            scale_arr = mx.array([float(scale)], dtype=mx.float32)
            kern = _fused_sigmoid_zs_kernel(ne, k, has_bias)
            inds, slots_idx, weights = kern(
                inputs=[logits_2d, bias_arr, slot_arr, scale_arr],
                template=[("NE", ne), ("TOPK", k), ("HAS_BIAS", has_bias)],
                grid=(32, nb, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(nb, k), (nb, k), (nb, k)],
                output_dtypes=[mx.int32, mx.int32, mx.float32],
            )
            if len(orig_shape) > 2:
                prefix = orig_shape[:-1]
                return inds.reshape(*prefix, k), slots_idx.reshape(*prefix, k), weights.reshape(*prefix, k)
            return inds, slots_idx, weights
        except Exception:
            pass

    raw_scores = mx.sigmoid(logits_2d)
    choice = raw_scores + bias.astype(mx.float32) if bias is not None else raw_scores
    choice_dtype = getattr(choice, "dtype", mx.float32)
    neg_inf = mx.array(-1e9, dtype=choice_dtype)
    masked_choice = mx.where(slot_arr >= 0, choice, neg_inf)

    inds = mx.argpartition(-masked_choice, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
    chosen_raw = mx.take_along_axis(raw_scores, inds, axis=-1)
    norm_w = chosen_raw / (mx.sum(chosen_raw, axis=-1, keepdims=True) + 1e-20)
    weights = (norm_w * float(scale)).astype(mx.float32)
    slots_idx = mx.take(slot_arr, inds.reshape(-1)).reshape(nb, k).astype(mx.int32)

    if len(orig_shape) > 2:
        prefix = orig_shape[:-1]
        return inds.reshape(*prefix, k), slots_idx.reshape(*prefix, k), weights.reshape(*prefix, k)
    return inds, slots_idx, weights


def _route_union_or_none(moe: Any, slots: Any, scores: Any, nb: int, ne: int, topk: int, route_scale: float) -> Optional[Tuple[Any, Any]]:
    if not is_routing_enabled():
        return None
    rt = getattr(slots, "_luckyroute_rt", None)
    lid = getattr(slots, "_layer_id", None)
    st_mx = getattr(slots, "_slot_table_mx", None)
    if rt is None or lid is None or st_mx is None:
        return None
    if getattr(slots, "free", None):
        return None
    bypass_nb = _env_int("OMLX_HOTROUTE_PREFILL_BYPASS_NB", 16)
    if not (1 <= nb <= bypass_nb):
        return None
    route_fn = getattr(rt, "route_speculative_batch_union", None)
    if not callable(route_fn):
        return None
    try:
        bias = moe.gate.routing_bias() if hasattr(moe, "gate") and hasattr(moe.gate, "routing_bias") else None
        return route_fn(
            lid,
            scores.reshape(nb, ne),
            bias,
            None,
            topk,
            route_scale,
            cache_ver=int(getattr(slots, "misses", 0)),
            slot_table=st_mx,
        )
    except Exception as exc:
        _LOG.debug("LuckyRoute union routing fallback: %s", exc)
        return None


def _install_v41_fused_decode_moe() -> bool:
    if not _env_bool("OMLX_LR_FUSED_OFFLOAD_MOE", True):
        return False
    try:
        decode_moe = importlib.import_module("omlx.patches.deepseek_v41.decode_moe")
        moe_offload = importlib.import_module("omlx.patches.deepseek_v41.moe_offload")
    except ImportError:
        return False

    offloaded_cls = getattr(moe_offload, "OffloadedExpert", None)
    mx = getattr(decode_moe, "mx", None)
    if offloaded_cls is None or mx is None:
        return False

    # Hook MoE.__call__ fallback path for LuckyRoute
    try:
        lang_mod = importlib.import_module("omlx.patches.deepseek_v41.language")
        moe_cls = getattr(lang_mod, "MoE", None)
        if moe_cls is not None and not getattr(moe_cls.__call__, "_lr_0810_moe_call", False):
            orig_moe_call = moe_cls.__call__

            def _wrapped_moe_call(self: Any, x: Any, image_mask: Any, sequence_start: bool = False, *, routing: Any = None) -> Any:
                if (
                    routing is None
                    and not sequence_start
                    and image_mask is None
                    and isinstance(getattr(self, "experts", None), offloaded_cls)
                ):
                    slots = self.experts.slots
                    c = getattr(self.gate, "_config", None)
                    if c is not None and getattr(c, "score_func", "sqrtsoftplus") == "sqrtsoftplus":
                        nb = int(x.size // c.dim) if getattr(x, "size", 0) and c.dim else 0
                        scores, _ = decode_moe._gate(self, x.reshape(nb, c.dim), c)
                        routed = _route_union_or_none(
                            self, slots, scores, nb, c.n_routed_experts, c.n_activated_experts, c.route_scale
                        )
                        if routed is not None:
                            idx_2d, w_2d = routed
                            target_shape = (*x.shape[:-1], c.n_activated_experts)
                            routing = (idx_2d.reshape(target_shape), w_2d.reshape(target_shape))
                return orig_moe_call(self, x, image_mask, sequence_start, routing=routing)

            _wrapped_moe_call._lr_0810_moe_call = True  # type: ignore[attr-defined]
            moe_cls.__call__ = _wrapped_moe_call
    except ImportError:
        pass

    required = ("_UP_NB", "_UP_NB_MMA", "_UP_NB_ROUTED", "decode_moe_parts", "fused_decode_moe", "_formats")
    if not all(hasattr(decode_moe, attr) for attr in required):
        return False

    if getattr(decode_moe.decode_moe_parts, "_lr_0810_fused_parts", False):
        return True

    orig_formats = decode_moe._formats

    def _patched_formats(moe: Any) -> Any:
        e = moe.experts
        if isinstance(e, offloaded_cls):
            e = e.slots.expert
        s = moe.shared_experts
        return tuple(decode_moe.weight_format(getattr(m, n, None)) for m in (e, s) for n in ("w1", "w3", "w2"))

    try:
        up_slots_src = _build_slot_up_source(decode_moe._UP_NB)
        up_slots_mma_src = _build_slot_up_source(decode_moe._UP_NB_MMA)
        up_slots_routed_src = _build_slot_up_source(decode_moe._UP_NB_ROUTED)
    except Exception as exc:
        _LOG.warning("Skipping slot-indexed decode_moe kernels (fallback to MoE.__call__): %s", exc)
        return False

    try:
        zs_up_src = _build_zero_sync_up_source(decode_moe._UP_NB)
        zs_up_mma_src = _build_zero_sync_up_source(decode_moe._UP_NB_MMA)
        zs_up_routed_src = _build_zero_sync_up_source(decode_moe._UP_NB_ROUTED)
    except Exception:
        zs_up_src = zs_up_mma_src = zs_up_routed_src = None

    @cache
    def _zero_sync_routed_up_kernel(formats: Any) -> Any:
        if zs_up_routed_src is None:
            raise RuntimeError("zero-sync routed up source unavailable")
        header = decode_moe.format_macros(zip(decode_moe._ROLES, formats)) + decode_moe._HEADER
        tag = decode_moe.format_tag(formats)
        rot_x, rot_h = decode_moe._oqh_io(formats)
        up_inputs = ["scores", "bias", "route_scale", "limit", "st_mx", "xq", "w1", "s1p", "b1p", "w3", "s3p", "b3p"] + ["xr"] * rot_x
        up_outputs = ["hq", "out_idx", "out_w"] + ["hb"] * rot_h
        return mx.fast.metal_kernel(
            name=f"lr0810_decode_moe_zs_up_routed_nb_{tag}",
            input_names=up_inputs,
            output_names=up_outputs,
            source=zs_up_routed_src,
            header=header,
        )

    @cache
    def _zero_sync_up_kernel(mma: bool, formats: Any) -> Any:
        src = zs_up_mma_src if mma else zs_up_src
        if src is None:
            raise RuntimeError("zero-sync up source unavailable")
        header = decode_moe.format_macros(zip(decode_moe._ROLES, formats)) + decode_moe._HEADER
        tag = decode_moe.format_tag(formats)
        rot_x, rot_h = decode_moe._oqh_io(formats)
        up_inputs = [
            "scores", "bias", "route_scale", "limit", "st_mx", "xq",
            "w1", "s1p", "b1p", "w3", "s3p", "b3p",
            "sw1", "ss1", "sb1", "sw3", "ss3", "sb3",
        ] + ["xr"] * rot_x
        up_outputs = ["hq", "hqs", "out_idx", "out_w"] + ["hb"] * rot_h
        return mx.fast.metal_kernel(
            name=f"lr0810_decode_moe_zs_up_nb_{'mma_' if mma else ''}{tag}",
            input_names=up_inputs,
            output_names=up_outputs,
            source=src,
            header=header,
        )

    @cache
    def _slot_routed_up_kernel(formats: Any) -> Any:
        header = decode_moe.format_macros(zip(decode_moe._ROLES, formats)) + decode_moe._HEADER
        tag = decode_moe.format_tag(formats)
        rot_x, rot_h = decode_moe._oqh_io(formats)
        up_inputs = ["in_slots", "in_w", "limit", "xq", "w1", "s1p", "b1p", "w3", "s3p", "b3p"] + ["xr"] * rot_x
        up_outputs = ["hq"] + ["hb"] * rot_h
        return mx.fast.metal_kernel(
            name=f"lr0810_decode_moe_up_slots_routed_nb_{tag}",
            input_names=up_inputs,
            output_names=up_outputs,
            source=up_slots_routed_src,
            header=header,
        )

    @cache
    def _slot_up_kernel(mma: bool, formats: Any) -> Any:
        header = decode_moe.format_macros(zip(decode_moe._ROLES, formats)) + decode_moe._HEADER
        tag = decode_moe.format_tag(formats)
        rot_x, rot_h = decode_moe._oqh_io(formats)
        up_inputs = [
            "in_slots", "in_w", "limit", "xq",
            "w1", "s1p", "b1p", "w3", "s3p", "b3p",
            "sw1", "ss1", "sb1", "sw3", "ss3", "sb3",
        ] + ["xr"] * rot_x
        up_outputs = ["hq", "hqs"] + ["hb"] * rot_h
        return mx.fast.metal_kernel(
            name=f"lr0810_decode_moe_up_slots_nb_{'mma_' if mma else ''}{tag}",
            input_names=up_inputs,
            output_names=up_outputs,
            source=up_slots_mma_src if mma else up_slots_src,
            header=header,
        )

    orig_parts = decode_moe.decode_moe_parts
    orig_fused_1 = decode_moe.fused_decode_moe

    def _patched_decode_moe_parts(
        moe: Any, x: Any, config: Any, mma: Any = None, xq: Any = None, normed: Any = None, own_xq: Any = None, beside: Any = ()
    ) -> Any:
        if not isinstance(moe.experts, offloaded_cls):
            return orig_parts(moe, x, config, mma=mma, xq=xq, normed=normed, own_xq=own_xq, beside=beside)

        slots = moe.experts.slots
        e = slots.expert
        s = moe.shared_experts
        nb = int(x.shape[0])
        formats = _patched_formats(moe)
        use_mma_flag = (decode_moe.use_mma(nb) if mma is None else bool(mma)) and all(
            f[0] in ("mxfp8", "affine") for f in formats[3:]
        )
        dim, inter, ne, topk = config.dim, config.moe_inter_dim, config.n_routed_experts, config.n_activated_experts
        dn_mod = decode_moe.DN
        use_nax = (
            use_mma_flag
            and nb <= dn_mod.MAX_ROWS
            and dn_mod.nax_enabled()
            and dn_mod.format_supported(formats[3], inter, dim)
            and dn_mod.format_supported(formats[4], inter, dim)
            and dn_mod.format_supported(formats[5], dim, inter)
        )
        rot_x, rot_h = decode_moe._oqh_io(formats)
        scores, xq_all = decode_moe._gate(moe, x, config, xq_dtype=mx.bfloat16 if use_nax else mx.float32)

        zero_sync_from = _env_int("OMLX_LR_ZERO_SYNC_FROM_LAYER", -1)
        lid = getattr(slots, "_layer_id", None)
        st_mx = getattr(slots, "_slot_table_mx", None)
        bypass_nb = _env_int("OMLX_HOTROUTE_PREFILL_BYPASS_NB", 16)
        zero_sync_active = (
            zero_sync_from >= 0
            and lid is not None
            and int(lid) >= zero_sync_from
            and not getattr(slots, "free", True)
            and st_mx is not None
            and 1 <= nb <= bypass_nb
        )
        if zero_sync_active:
            base_bias = moe.gate.routing_bias()
            bias_key = (getattr(slots, "_slot_table_key", None), id(base_bias))
            if getattr(slots, "_lr_masked_bias_key", None) != bias_key:
                masked_bias = mx.where(st_mx >= 0, base_bias, mx.array(-1e9, dtype=base_bias.dtype))
                setattr(slots, "_lr_masked_bias_key", bias_key)
                setattr(slots, "_lr_masked_bias", masked_bias)
            else:
                masked_bias = getattr(slots, "_lr_masked_bias")
            lim = decode_moe._const((config.swiglu_limit,))
            slots.hits = int(getattr(slots, "hits", 0)) + int(nb * topk)
            if not getattr(decode_moe, "_lr_v41_zero_sync_logged", False):
                decode_moe._lr_v41_zero_sync_logged = True  # type: ignore[attr-defined]
                _LOG.info("V41_ZERO_SYNC_ACTIVE: from_layer=%d lid=%d nb=%d", zero_sync_from, int(lid), nb)
            fused_zs_ok = False
            if zs_up_src is not None and hasattr(mx, "fast") and hasattr(mx.fast, "metal_kernel"):
                try:
                    if use_nax:
                        _, down_r, _ = decode_moe._kernels_nb(False, formats)
                        zs_up_r = _zero_sync_routed_up_kernel(formats)
                        hq, slot_idx, w, *hb = zs_up_r(
                            inputs=[
                                scores, masked_bias, decode_moe._const((config.route_scale,)), lim, st_mx, xq_all,
                                *decode_moe._parts(e.w1), *decode_moe._parts(e.w3),
                            ] + ([e.w1.rotate(x)] if rot_x else []),
                            template=[("NE", ne), ("TOPK", topk), ("DIM", dim), ("INTER", inter), ("NB", nb)],
                            grid=(nb * topk * 256, inter // 32, 1),
                            threadgroup=(256, 1, 1),
                            output_shapes=[(nb * topk * inter,), (nb * topk,), (nb * topk,)] + [(nb * topk * inter,)] * rot_h,
                            output_dtypes=[mx.float32, mx.int32, mx.float32] + [mx.bfloat16] * rot_h,
                        )
                        hqs = dn_mod.shared_up_nax(xq_all.reshape(nb, dim) if xq is None else xq, s, lim, config)
                        partial = down_r(
                            inputs=[hq, slot_idx.reshape(-1), *decode_moe._parts(e.w2)] + [e.w2.rotate(h.reshape(nb * topk, inter)) for h in hb],
                            template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
                            grid=(nb * topk * 32, dim // 4, 1),
                            threadgroup=(topk * 32, 1, 1),
                            output_shapes=[(nb * dim,)],
                            output_dtypes=[mx.float32],
                        )[0]
                        out = dn_mod.shared_down_nax(hqs, partial, s, config)
                        return out.reshape(nb, dim), None, slot_idx.reshape(nb, topk), w.reshape(nb, topk)
                    _, down_r, down_s = decode_moe._kernels_nb(use_mma_flag, formats)
                    zs_up_k = _zero_sync_up_kernel(use_mma_flag, formats)
                    hq, hqs, slot_idx, w, *hb = zs_up_k(
                        inputs=[
                            scores, masked_bias, decode_moe._const((config.route_scale,)), lim, st_mx, xq_all,
                            *decode_moe._parts(e.w1), *decode_moe._parts(e.w3),
                            *decode_moe._parts(s.w1), *decode_moe._parts(s.w3),
                        ] + ([e.w1.rotate(x)] if rot_x else []),
                        template=[("NE", ne), ("TOPK", topk), ("DIM", dim), ("INTER", inter), ("NB", nb)],
                        grid=((nb * topk + 1) * 256, inter // 32, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(nb * topk * inter,), (nb * inter,), (nb * topk,), (nb * topk,)] + [(nb * topk * inter,)] * rot_h,
                        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32] + [mx.bfloat16] * rot_h,
                    )
                    partial = down_r(
                        inputs=[hq, slot_idx.reshape(-1), *decode_moe._parts(e.w2)] + [e.w2.rotate(h.reshape(nb * topk, inter)) for h in hb],
                        template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
                        grid=(nb * topk * 32, dim // 4, 1),
                        threadgroup=(topk * 32, 1, 1),
                        output_shapes=[(nb * dim,)],
                        output_dtypes=[mx.float32],
                    )[0]
                    out = down_s(
                        inputs=[hqs, partial, *decode_moe._parts(s.w2)],
                        template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
                        grid=(dim // 8 * 64, 1, 1),
                        threadgroup=(64, 1, 1),
                        output_shapes=[(nb, dim)],
                        output_dtypes=[mx.bfloat16],
                    )[0]
                    return out.reshape(nb, dim), None, slot_idx.reshape(nb, topk), w.reshape(nb, topk)
                except Exception:
                    fused_zs_ok = False
            if not fused_zs_ok:
                expert_idx, w = decode_moe._route_kernel()(
                    inputs=[scores, masked_bias, decode_moe._const((config.route_scale,))],
                    template=[("NE", ne), ("TOPK", topk)],
                    grid=(32, nb, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(nb, topk), (nb, topk)],
                    output_dtypes=[mx.uint32, mx.float32],
                )
                slot_idx = mx.take(st_mx, expert_idx.reshape(-1)).astype(mx.int32)
        else:
            routed = _route_union_or_none(moe, slots, scores, nb, ne, topk, config.route_scale)
            if routed is not None:
                expert_idx, w = routed
            else:
                expert_idx, w = decode_moe._route_kernel()(
                    inputs=[scores, moe.gate.routing_bias(), decode_moe._const((config.route_scale,))],
                    template=[("NE", ne), ("TOPK", topk)],
                    grid=(32, nb, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(nb, topk), (nb, topk)],
                    output_dtypes=[mx.uint32, mx.float32],
                )
            slot_idx = slots.route(expert_idx).reshape(-1).astype(mx.int32)
        w_flat = w.reshape(-1).astype(mx.float32)
        lim = decode_moe._const((config.swiglu_limit,))

        if use_nax:
            _, down_r, _ = decode_moe._kernels_nb(False, formats)
            up_r = _slot_routed_up_kernel(formats)
            hq, *hb = up_r(
                inputs=[slot_idx, w_flat, lim, xq_all, *decode_moe._parts(e.w1), *decode_moe._parts(e.w3)]
                + ([e.w1.rotate(x)] if rot_x else []),
                template=[("TOPK", topk), ("DIM", dim), ("INTER", inter), ("NB", nb)],
                grid=(nb * topk * 256, inter // 32, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(nb * topk * inter,)] + [(nb * topk * inter,)] * rot_h,
                output_dtypes=[mx.float32] + [mx.bfloat16] * rot_h,
            )
            hqs = dn_mod.shared_up_nax(xq_all.reshape(nb, dim) if xq is None else xq, s, lim, config)
            partial = down_r(
                inputs=[hq, slot_idx, *decode_moe._parts(e.w2)] + [e.w2.rotate(h.reshape(nb * topk, inter)) for h in hb],
                template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
                grid=(nb * topk * 32, dim // 4, 1),
                threadgroup=(topk * 32, 1, 1),
                output_shapes=[(nb * dim,)],
                output_dtypes=[mx.float32],
            )[0]
            out = dn_mod.shared_down_nax(hqs, partial, s, config)
            return out.reshape(nb, dim), None, expert_idx.reshape(nb, topk), w.reshape(nb, topk)

        _, down_r, down_s = decode_moe._kernels_nb(use_mma_flag, formats)
        up_k = _slot_up_kernel(use_mma_flag, formats)
        hq, hqs, *hb = up_k(
            inputs=[
                slot_idx, w_flat, lim, xq_all,
                *decode_moe._parts(e.w1), *decode_moe._parts(e.w3),
                *decode_moe._parts(s.w1), *decode_moe._parts(s.w3),
            ] + ([e.w1.rotate(x)] if rot_x else []),
            template=[("TOPK", topk), ("DIM", dim), ("INTER", inter), ("NB", nb)],
            grid=((nb * topk + 1) * 256, inter // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(nb * topk * inter,), (nb * inter,)] + [(nb * topk * inter,)] * rot_h,
            output_dtypes=[mx.float32, mx.float32] + [mx.bfloat16] * rot_h,
        )
        partial = down_r(
            inputs=[hq, slot_idx, *decode_moe._parts(e.w2)] + [e.w2.rotate(h.reshape(nb * topk, inter)) for h in hb],
            template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
            grid=(nb * topk * 32, dim // 4, 1),
            threadgroup=(topk * 32, 1, 1),
            output_shapes=[(nb * dim,)],
            output_dtypes=[mx.float32],
        )[0]
        out = down_s(
            inputs=[hqs, partial, *decode_moe._parts(s.w2)],
            template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
            grid=(dim // 8 * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(nb, dim)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(nb, dim), None, expert_idx.reshape(nb, topk), w.reshape(nb, topk)

    def _patched_fused_decode_moe(moe: Any, x: Any, config: Any) -> Any:
        if not isinstance(moe.experts, offloaded_cls):
            return orig_fused_1(moe, x, config)
        out, routed, idx, w = _patched_decode_moe_parts(moe, x.reshape(1, -1), config, mma=False)
        combined = decode_moe.whole_output(out, routed)
        return combined.reshape(x.shape), idx.reshape(-1), w.reshape(-1)

    _patched_decode_moe_parts._lr_0810_fused_parts = True  # type: ignore[attr-defined]
    decode_moe._formats = _patched_formats
    decode_moe.decode_moe_parts = _patched_decode_moe_parts
    decode_moe.fused_decode_moe = _patched_fused_decode_moe
    return True


def _patch_generic_expert_cache(cache_cls: Any) -> bool:
    if not _env_bool("OMLX_LR_GENERIC_HOT_INIT", True):
        return False
    cache_dir = Path(os.environ.get("OMLX_LR_HOT_CACHE_DIR", str(DEFAULT_HOT_CACHE_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_init = getattr(cache_cls, "__init__", None)
    if not callable(orig_init) or getattr(orig_init, "_lr_0810_hot_cache", False):
        return False

    def _lr_slot_table(self: Any) -> Any:
        slot_map = getattr(self, "map", None)
        if slot_map is not None:
            shape = getattr(slot_map, "shape", None)
            if isinstance(shape, (tuple, list)) and len(shape) == 1 and int(shape[0]) > 0:
                return slot_map
        slot_of = getattr(self, "slot_of", None)
        if not isinstance(slot_of, dict):
            return None
        key = (
            int(getattr(self, "misses", 0) or 0),
            len(slot_of),
            int(getattr(self, "capacity", 0) or 0),
        )
        cached = getattr(self, "_slot_table_mx", None)
        if cached is not None and getattr(self, "_slot_table_key", None) == key:
            return cached
        try:
            import numpy as np  # type: ignore
            import mlx.core as mx  # type: ignore
        except Exception:
            return None
        n_exp = int(
            getattr(self, "_lr_num_experts", 0)
            or getattr(self, "count", 0)
            or getattr(self, "num_experts", 0)
            or getattr(getattr(self, "plan", None), "count", 0)
            or 0
        )
        if n_exp <= 0:
            n_exp = max(slot_of.keys(), default=-1) + 1
        if n_exp <= 0:
            return None
        arr = np.full((n_exp,), -1, dtype=np.int32)
        for eid, slot in slot_of.items():
            if isinstance(eid, int) and 0 <= eid < n_exp:
                arr[eid] = int(slot)
        mx_arr = mx.array(arr, dtype=mx.int32)
        setattr(self, "_slot_table_mx", mx_arr)
        setattr(self, "_slot_table_key", key)
        return mx_arr

    if not hasattr(cache_cls, "_lr_slot_table"):
        setattr(cache_cls, "_lr_slot_table", _lr_slot_table)

    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        _lr_slot_table(self)
        layer_id = getattr(self, "layer_idx", None)
        if layer_id is None:
            return
        seed_file = cache_dir / f"layer_{layer_id}.json"
        if seed_file.exists():
            try:
                ids = json.loads(seed_file.read_text(encoding="utf-8"))
                if isinstance(ids, list) and hasattr(self, "prefetch"):
                    self.prefetch([int(i) for i in ids[:32]])
            except Exception:
                pass

    for method_name in ("_install", "_resize", "release_slots"):
        orig_m = getattr(cache_cls, method_name, None)
        if callable(orig_m) and not getattr(orig_m, "_lr_0810_slot_sync", False):
            def _make_sync(fn: Any) -> Any:
                def _wrapped_m(self: Any, *args: Any, **kwargs: Any) -> Any:
                    res = fn(self, *args, **kwargs)
                    _lr_slot_table(self)
                    return res
                _wrapped_m._lr_0810_slot_sync = True  # type: ignore[attr-defined]
                return _wrapped_m
            setattr(cache_cls, method_name, _make_sync(orig_m))

    _wrapped_init._lr_0810_hot_cache = True  # type: ignore[attr-defined]
    cache_cls.__init__ = _wrapped_init
    return True


def _observe_online_cache(
    rt: Any,
    lid: Any,
    cache: Any,
    nb: int,
    top_k: int,
    dh: int = 0,
    dm: int = 0,
) -> None:
    if rt is None or lid is None:
        return
    obs_fn = getattr(rt, "_observe_cache_counters_cpu", None)
    if callable(obs_fn):
        obs_fn(lid, cache, nb, top_k)
        return
    if (dh + dm) > 0 and callable(getattr(rt, "record_layer_miss", None)):
        rt.record_layer_miss(lid, dm, dh + dm)


def _get_cache_slot_table(cache: Any) -> Any:
    if cache is None:
        return None
    slot_map = getattr(cache, "map", None)
    shape = getattr(slot_map, "shape", None)
    if slot_map is not None and isinstance(shape, (tuple, list)) and len(shape) == 1 and shape[0] > 0:
        return slot_map
    if callable(getattr(cache, "_lr_slot_table", None)):
        return cache._lr_slot_table()
    return getattr(cache, "_slot_table_mx", None)


def _glm5_exec_routed(
    self: Any,
    x: Any,
    indices: Any,
    scores: Any,
    cache: Any,
    *,
    zero_sync: bool,
    nb: int,
    top_k: int,
    precomputed_slots: Any = None,
) -> Any:
    import mlx.core as mx  # type: ignore

    slot_table = _get_cache_slot_table(cache)
    glu = getattr(cache, "glu", None)
    use_fused = _env_bool("OMLX_LR_GLM5_FUSED_DECODE", False)
    slots_idx = None

    if zero_sync and glu is not None and (precomputed_slots is not None or slot_table is not None):
        slots_idx = precomputed_slots if precomputed_slots is not None else mx.take(slot_table, indices)
        cache.hits = int(getattr(cache, "hits", 0) or 0) + int(nb * top_k)
    elif (
        use_fused
        and glu is not None
        and slot_table is not None
        and callable(getattr(cache, "ensure", None))
    ):
        cache.ensure(indices)
        slot_table = _get_cache_slot_table(cache)
        if slot_table is not None:
            slots_idx = mx.take(slot_table, indices)
    else:
        try:
            y = self.switch_mlp(x, indices, scores=scores, weighted_sum=True)
        except TypeError:
            y = self.switch_mlp(x, indices)
        if getattr(y, "ndim", 0) == getattr(x, "ndim", 0) + 1:
            y = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
        shared_experts = getattr(self, "shared_experts", None)
        if shared_experts is not None:
            y = y + shared_experts(x)
        return y

    if slots_idx is not None and glu is not None:
        decode_fn = getattr(self, "_decode_experts", None)
        if (
            use_fused
            and callable(decode_fn)
            and getattr(x, "ndim", 0) == 3
            and x.shape[0] == 1
            and 1 <= x.shape[1] <= 16
        ):
            orig_sw = self.switch_mlp
            try:
                self.switch_mlp = glu
                y = decode_fn(x, slots_idx, scores)
            finally:
                self.switch_mlp = orig_sw
            if y is not None:
                lid = getattr(self, "_luckyroute_layer_id", None)
                if lid is None:
                    lid = getattr(cache, "_luckyroute_layer_id", None)
                if not getattr(self, "_lr_glm5_fused_logged", False):
                    setattr(self, "_lr_glm5_fused_logged", True)
                    _LOG.info(
                        "GLM5_FUSED_DECODE_ACTIVE: lid=%d nb=%d zero_sync=%s",
                        int(lid) if lid is not None else -1,
                        nb,
                        zero_sync,
                    )
                return y
        try:
            y = glu(x, slots_idx, scores=scores, weighted_sum=True)
        except TypeError:
            y = glu(x, slots_idx)
        if getattr(y, "ndim", 0) == getattr(x, "ndim", 0) + 1:
            y = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
        shared_experts = getattr(self, "shared_experts", None)
        if shared_experts is not None:
            y = y + shared_experts(x)
        return y

    try:
        y = self.switch_mlp(x, indices, scores=scores, weighted_sum=True)
    except TypeError:
        y = self.switch_mlp(x, indices)
    if getattr(y, "ndim", 0) == getattr(x, "ndim", 0) + 1:
        y = (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
    shared_experts = getattr(self, "shared_experts", None)
    if shared_experts is not None:
        y = y + shared_experts(x)
    return y


def _attach_luckyroute_to_offloaded_model(model: Any, model_path: Any) -> int:
    if model is None or not is_routing_enabled():
        return 0
    get_rt, _ = _load_plugin_helpers()
    if not callable(get_rt):
        return 0
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return 0

    mlps = []
    first_cache = None
    model_type = "generic_moe"
    for _, mod in named_modules():
        switch_mlp = getattr(mod, "switch_mlp", None)
        cache = getattr(switch_mlp, "cache", None)
        if cache is None:
            continue
        mlps.append(mod)
        if first_cache is None:
            first_cache = cache
        cls_name = type(mod).__name__
        if cls_name == "MistralLatentMoE":
            model_type = "mistral_large5"
        elif cls_name == "Glm5NextMoE" and model_type != "mistral_large5":
            model_type = "glm5_next"

    if not mlps or first_cache is None:
        return 0

    n_layers = len(mlps)
    first_mlp = mlps[0]
    gate = getattr(first_mlp, "gate", None)
    gate_weight = getattr(gate, "weight", None)
    gate_shape = getattr(gate_weight, "shape", None)
    gate_experts = int(gate_shape[0]) if gate_shape is not None and len(gate_shape) >= 1 else 0
    n_experts = int(
        getattr(first_cache, "count", None)
        or getattr(first_cache, "num_experts", None)
        or getattr(getattr(first_cache, "disk", None), "count", None)
        or getattr(first_mlp, "num_experts", None)
        or getattr(first_mlp, "n_routed_experts", None)
        or getattr(gate, "n_routed_experts", None)
        or getattr(gate, "num_experts", None)
        or gate_experts
        or 0
    )
    rt = get_rt(Path(model_path), model_type, n_layers, n_experts)
    if rt is None:
        _LOG.warning("LuckyRoute runtime unavailable for %s", model_path)
        return 0
    target_miss = _env_float("OMLX_HOTROUTE_ONLINE_TARGET_MISS")
    if target_miss is not None:
        ctrl = getattr(rt, "online_controller", None)
        cfg = getattr(ctrl, "cfg", None)
        if cfg is not None and hasattr(cfg, "target_miss_rate"):
            try:
                cfg.target_miss_rate = target_miss
            except Exception:
                if dataclasses.is_dataclass(cfg) and ctrl is not None:
                    try:
                        ctrl.cfg = dataclasses.replace(cfg, target_miss_rate=target_miss)
                    except Exception:
                        pass
        rt_cfg = getattr(rt, "cfg", None)
        if rt_cfg is not None:
            try:
                rt_cfg.online_target_miss_rate = target_miss
            except Exception:
                if dataclasses.is_dataclass(rt_cfg):
                    try:
                        rt.cfg = dataclasses.replace(rt_cfg, online_target_miss_rate=target_miss)
                    except Exception:
                        pass
    lam_init = _env_float("OMLX_HOTROUTE_ONLINE_LAM_INIT")
    if lam_init is not None:
        rt._online_lam_miss = lam_init
        rt_cfg = getattr(rt, "cfg", None)
        if rt_cfg is not None:
            try:
                rt_cfg.online_lam_miss_init = lam_init
            except Exception:
                if dataclasses.is_dataclass(rt_cfg):
                    try:
                        rt.cfg = dataclasses.replace(rt_cfg, online_lam_miss_init=lam_init)
                    except Exception:
                        pass
        ctrl = getattr(rt, "online_controller", None)
        if ctrl is not None:
            try:
                ctrl.lam_miss = lam_init
            except Exception:
                pass

    for idx, mlp in enumerate(mlps):
        cache = getattr(getattr(mlp, "switch_mlp", None), "cache", None)
        next_mlp = mlps[idx + 1] if idx + 1 < n_layers else None
        next_cache = getattr(getattr(next_mlp, "switch_mlp", None), "cache", None) if next_mlp is not None else None
        for attr, val in (
            ("_luckyroute_runtime", rt),
            ("_luckyroute_layer_id", idx),
            ("_luckyroute_next_cache", next_cache),
        ):
            try:
                object.__setattr__(mlp, attr, val)
            except Exception:
                setattr(mlp, attr, val)
        if cache is not None:
            for attr, val in (
                ("_luckyroute_runtime", rt),
                ("_luckyroute_layer_id", idx),
                ("_lr_num_experts", int(n_experts)),
                ("_slot_table_key", None),
            ):
                try:
                    object.__setattr__(cache, attr, val)
                except Exception:
                    setattr(cache, attr, val)

    mode = str(
        getattr(getattr(rt, "online_controller", None), "mode", None)
        or os.environ.get("OMLX_HOTROUTE_PROFILE", "off")
    )
    mtp_targets = [model]
    lang_model = getattr(model, "language_model", None)
    if lang_model is not None and lang_model is not model:
        mtp_targets.append(lang_model)

    if model_type == "glm5_next":
        raw_marginal = os.environ.get("OMLX_LR_MTP_MARGINAL_MS")
        marginal_val: Optional[float] = None
        if raw_marginal is None or not raw_marginal.strip():
            marginal_val = 8.0
        elif raw_marginal.strip().lower() not in {"stock", "off", "none", "default"}:
            try:
                marginal_val = float(raw_marginal.strip())
            except ValueError:
                marginal_val = None
        if marginal_val is not None:
            for target in mtp_targets:
                setattr(target, "_omlx_mtp_marginal_ms", marginal_val)
        raw_depth = os.environ.get("OMLX_LR_MTP_DEPTH")
        if raw_depth and raw_depth.strip():
            try:
                d = int(raw_depth.strip())
                if d > 0:
                    depth_val = min(7, d)
                    for target in mtp_targets:
                        setattr(target, "_omlx_mtp_depth", depth_val)
            except ValueError:
                pass
        if _env_bool("OMLX_LR_MTP_DEPTH_FIXED", False):
            for target in mtp_targets:
                setattr(target, "_omlx_mtp_depth_fixed", True)
    elif model_type == "mistral_large5":
        raw_marginal = os.environ.get("OMLX_LR_MTP_MARGINAL_MS")
        if raw_marginal and raw_marginal.strip().lower() not in {"stock", "off", "none", "default"}:
            try:
                marginal_val = float(raw_marginal.strip())
                for target in mtp_targets:
                    setattr(target, "_omlx_mtp_marginal_ms", marginal_val)
            except ValueError:
                pass
        raw_depth = os.environ.get("OMLX_LR_MTP_DEPTH")
        if raw_depth and raw_depth.strip():
            try:
                d = int(raw_depth.strip())
                if d > 0:
                    depth_val = min(7, d)
                    for target in mtp_targets:
                        setattr(target, "_omlx_mtp_depth", depth_val)
            except ValueError:
                pass
        if _env_bool("OMLX_LR_MTP_DEPTH_FIXED", False):
            for target in mtp_targets:
                setattr(target, "_omlx_mtp_depth_fixed", True)
        _install_mistral_offload_zero_sync_wrappers()

    live_cls = type(first_mlp)
    cls_name = getattr(live_cls, "__name__", "")
    if (
        cls_name == "Glm5NextMoE"
        and not getattr(live_cls, "_lr_0810_live_glm", False)
        and not getattr(live_cls, "_lr_0810_routed", False)
        and not getattr(getattr(live_cls, "__call__", None), "_lr_0810_routed", False)
    ):
        orig_glm_call = getattr(live_cls, "__call__", None)
        if callable(orig_glm_call):
            def _wrapped_live_glm_call(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
                rt_local = getattr(self, "_luckyroute_runtime", None) or getattr(cache, "_luckyroute_runtime", None)
                lid = getattr(self, "_luckyroute_layer_id", None)
                if lid is None:
                    lid = getattr(cache, "_luckyroute_layer_id", None)
                gate = getattr(self, "gate", None)
                nb = int(x.shape[0] * x.shape[1]) if getattr(x, "ndim", 0) == 3 else int(x.shape[0])
                if (
                    is_routing_enabled()
                    and cache is not None
                    and rt_local is not None
                    and lid is not None
                    and gate is not None
                    and getattr(gate, "n_group", 1) == 1
                    and 1 <= nb <= 16
                    and callable(getattr(rt_local, "route_speculative_batch_union", None))
                ):
                    try:
                        import mlx.core as mx  # type: ignore
                        gw = getattr(gate, "weight", None)
                        gw_key = id(gw) if gw is not None else None
                        if gw is not None and getattr(gate, "_lr_w_f32_t_key", None) != gw_key:
                            setattr(gate, "_lr_w_f32_t", gw.astype(mx.float32).T)
                            setattr(gate, "_lr_w_f32_t_key", gw_key)
                        gw_t = getattr(gate, "_lr_w_f32_t", None)
                        logits = x.astype(mx.float32) @ (gw_t if gw_t is not None else gw.astype(mx.float32).T)
                        slot_table = _get_cache_slot_table(cache)
                        top_k = int(getattr(gate, "top_k", 8) or 8)
                        zero_sync_from = _env_int("OMLX_LR_ZERO_SYNC_FROM_LAYER", -1)
                        do_zero_sync = (
                            zero_sync_from >= 0
                            and int(lid) >= zero_sync_from
                            and slot_table is not None
                            and getattr(cache, "glu", None) is not None
                            and _cache_ready_for_zero_sync(cache, top_k)
                        )
                        h0 = getattr(cache, "hits", 0)
                        m0 = getattr(cache, "misses", 0)
                        precomputed_slots = None
                        if do_zero_sync:
                            bias = getattr(gate, "e_score_correction_bias", None)
                            scale = float(getattr(gate, "routed_scaling_factor", 1.0) or 1.0)
                            inds, slots_idx, norm_w = _fused_sigmoid_zero_sync_route(
                                logits, bias, slot_table, top_k, scale
                            )
                            scores = norm_w.reshape(*x.shape[:-1], top_k)
                            indices = inds.reshape(*x.shape[:-1], top_k)
                            precomputed_slots = slots_idx.reshape(*x.shape[:-1], top_k)
                        else:
                            raw_scores = mx.sigmoid(logits)
                            inds, scores = rt_local.route_speculative_batch_union(
                                lid,
                                raw_scores.reshape(nb, -1),
                                getattr(gate, "e_score_correction_bias", None),
                                None,
                                top_k,
                                getattr(gate, "routed_scaling_factor", 1.0),
                                cache_ver=int(getattr(cache, "misses", 0)),
                                slot_table=slot_table,
                            )
                            indices = inds.reshape(*x.shape[:-1], top_k)
                            scores = scores.reshape(*x.shape[:-1], top_k)
                        y = _glm5_exec_routed(
                            self,
                            x,
                            indices,
                            scores,
                            cache,
                            zero_sync=do_zero_sync,
                            nb=nb,
                            top_k=top_k,
                            precomputed_slots=precomputed_slots,
                        )
                        dh = getattr(cache, "hits", 0) - h0
                        dm = getattr(cache, "misses", 0) - m0
                        _observe_online_cache(
                            rt_local,
                            lid,
                            cache,
                            nb,
                            int(getattr(gate, "top_k", 8) or 8),
                            dh=dh,
                            dm=dm,
                        )
                        if int(lid) == 0 and not getattr(rt_local, "_lr_glm5_logged", False):
                            setattr(rt_local, "_lr_glm5_logged", True)
                            _LOG.info("GLM5_LR_ACTIVE: lid=0 nb=%d dh=%d dm=%d st_ok=%s", nb, dh, dm, slot_table is not None)
                        safe_async_eval(y)
                        return y
                    except Exception:
                        if not getattr(rt_local, "_lr_live_glm_warned", False):
                            setattr(rt_local, "_lr_live_glm_warned", True)
                            _LOG.warning("GLM5_LR_FALLBACK: live call failed", exc_info=True)
                out = orig_glm_call(self, x, *args, **kwargs)
                if isinstance(out, tuple):
                    safe_async_eval(*[a for a in out if a is not None])
                return out
            _wrapped_live_glm_call._lr_0810_routed = True  # type: ignore[attr-defined]
            _wrapped_live_glm_call._lr_0810_safe_call = True  # type: ignore[attr-defined]
            live_cls.__call__ = _wrapped_live_glm_call
            setattr(live_cls, "_lr_0810_live_glm", True)
            setattr(live_cls, "_lr_0810_routed", True)
            setattr(live_cls, "_lr_0810_safe_call", True)
    elif (
        cls_name == "MistralLatentMoE"
        and not getattr(live_cls, "_lr_0810_live_mistral", False)
        and not getattr(live_cls, "_lr_0810_routed", False)
        and not getattr(getattr(live_cls, "_route", None), "_lr_0810_routed", False)
    ):
        orig_route = getattr(live_cls, "_route", None)
        if callable(orig_route):
            def _wrapped_live_route(self: Any, router_input: Any) -> Any:
                cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
                rt_local = getattr(self, "_luckyroute_runtime", None) or getattr(cache, "_luckyroute_runtime", None)
                lid = getattr(self, "_luckyroute_layer_id", None)
                if lid is None:
                    lid = getattr(cache, "_luckyroute_layer_id", None)
                nb = (
                    int(router_input.shape[0] * router_input.shape[1])
                    if getattr(router_input, "ndim", 0) == 3
                    else int(getattr(router_input, "shape", [1])[0])
                )
                bypass_nb = int(os.environ.get("OMLX_LR_MISTRAL_BYPASS_NB", "16") or 16)
                if (
                    is_routing_enabled()
                    and cache is not None
                    and rt_local is not None
                    and lid is not None
                    and 1 <= nb <= bypass_nb
                    and callable(getattr(rt_local, "route_speculative_batch_union", None))
                ):
                    try:
                        import mlx.core as mx  # type: ignore
                        gate = getattr(self, "gate", None)
                        decode_fn = getattr(self, "decode_exact_linear", None)
                        if callable(decode_fn) and gate is not None:
                            logits = decode_fn(gate, router_input)
                        elif callable(gate):
                            logits = gate(router_input)
                        elif gate is not None and hasattr(gate, "weight"):
                            logits = router_input.astype(mx.float32) @ gate.weight.astype(mx.float32).T
                        else:
                            logits = router_input.astype(mx.float32)
                        scores = mx.sigmoid(logits.astype(mx.float32))
                        slot_table = _get_cache_slot_table(cache)
                        top_k = int(getattr(self, "top_k", 8) or 8)
                        num_experts = int(getattr(self, "num_experts", scores.shape[-1]) or scores.shape[-1])
                        inds, weights = rt_local.route_speculative_batch_union(
                            lid,
                            scores.reshape(nb, num_experts),
                            getattr(self, "router_biases", None),
                            None,
                            top_k,
                            float(getattr(self, "routed_scaling_factor", 1.0) or 1.0),
                            cache_ver=int(getattr(cache, "misses", 0)),
                            slot_table=slot_table,
                        )
                        if int(lid) == 0 and not getattr(rt_local, "_lr_mistral5_logged", False):
                            setattr(rt_local, "_lr_mistral5_logged", True)
                            _LOG.info("MISTRAL5_LR_ACTIVE: lid=0 nb=%d", nb)
                        out_inds = inds.reshape(*logits.shape[:-1], top_k)
                        out_weights = weights.reshape(*logits.shape[:-1], top_k)
                        safe_async_eval(out_inds, out_weights)
                        return out_inds, out_weights
                    except Exception:
                        if not getattr(rt_local, "_lr_live_route_warned", False):
                            setattr(rt_local, "_lr_live_route_warned", True)
                            _LOG.warning("MISTRAL5_LR_FALLBACK: live route failed", exc_info=True)
                return orig_route(self, router_input)
            _wrapped_live_route._lr_0810_routed = True  # type: ignore[attr-defined]
            _wrapped_live_route._lr_0810_safe_call = True  # type: ignore[attr-defined]
            live_cls._route = _wrapped_live_route
            setattr(live_cls, "_lr_0810_live_mistral", True)
            setattr(live_cls, "_lr_0810_routed", True)
            setattr(live_cls, "_lr_0810_safe_call", True)
        orig_call = getattr(live_cls, "__call__", None)
        if callable(orig_call) and not getattr(orig_call, "_lr_0810_safe_call", False):
            def _wrapped_live_call(self: Any, *args: Any, **kwargs: Any) -> Any:
                cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
                rt_local = getattr(self, "_luckyroute_runtime", None) or getattr(cache, "_luckyroute_runtime", None)
                lid = getattr(self, "_luckyroute_layer_id", None)
                if lid is None:
                    lid = getattr(cache, "_luckyroute_layer_id", None)
                h0 = getattr(cache, "hits", 0) if cache is not None else 0
                m0 = getattr(cache, "misses", 0) if cache is not None else 0
                res = orig_call(self, *args, **kwargs)
                if cache is not None and rt_local is not None and lid is not None:
                    try:
                        dh = getattr(cache, "hits", 0) - h0
                        dm = getattr(cache, "misses", 0) - m0
                        _observe_online_cache(
                            rt_local,
                            lid,
                            cache,
                            1,
                            int(getattr(self, "top_k", 8) or 8),
                            dh=dh,
                            dm=dm,
                        )
                    except Exception:
                        pass
                if isinstance(res, tuple):
                    safe_async_eval(*[a for a in res if a is not None])
                return res
            _wrapped_live_call._lr_0810_safe_call = True  # type: ignore[attr-defined]
            live_cls.__call__ = _wrapped_live_call
            setattr(live_cls, "_lr_0810_safe_call", True)
    _LOG.info(
        "LuckyRoute attached to %s (%d layers, %d experts, mode=%s, rt_ok=%s)",
        model_path,
        n_layers,
        n_experts,
        mode,
        rt is not None,
    )
    return n_layers


def _patch_apply_moe_expert_offload(offload_mod: Any, fn_name: str = "apply_moe_expert_offload") -> bool:
    orig_apply = getattr(offload_mod, fn_name, None)
    if not callable(orig_apply) or getattr(orig_apply, "_lr_0810_apply_offload", False):
        return False

    def _wrapped_apply(model: Any, model_path: Any, *args: Any, **kwargs: Any) -> Any:
        n = orig_apply(model, model_path, *args, **kwargs)
        if n and is_routing_enabled() and not getattr(model, "_lr_0810_attached", False):
            try:
                _attach_luckyroute_to_offloaded_model(model, model_path)
                try:
                    object.__setattr__(model, "_lr_0810_attached", True)
                except Exception:
                    setattr(model, "_lr_0810_attached", True)
            except Exception:
                _LOG.warning("LuckyRoute attach failed for %s", model_path, exc_info=True)
        return n

    _wrapped_apply._lr_0810_apply_offload = True  # type: ignore[attr-defined]
    setattr(offload_mod, fn_name, _wrapped_apply)
    return True


def _transform_kda_source_512(kda_source: str) -> Optional[str]:
    """Transform GLM-5.3 _KDA_SOURCE from 1024-thread to 512-thread (16-simdgroup)."""
    if not isinstance(kda_source, str) or not kda_source:
        return None
    src = kda_source

    # 1. PRE_AG loop stride
    anchor_pre_ag = "e += 1024"
    if anchor_pre_ag not in src:
        return None
    src = src.replace(anchor_pre_ag, "e += 512")

    # 2. GATE5 simdgroup tile counts (16 simdgroups instead of 32)
    anchor_gate5_loop = "(2 * DK) / 32"
    if anchor_gate5_loop not in src:
        return None
    src = src.replace(anchor_gate5_loop, "(2 * DK) / 16")
    src = src.replace("sg * 32", "sg * 16")

    # 3. qmv_quad (4/8-bit) branch: loop over which=0..1 with 512 threads (128 quads)
    anchor_quad = (
        "    const int quad = int(tid) / 4;\n"
        "    const int ql = int(tid) % 4;\n"
        "    const int which = quad / DK;\n"
        "    const int i = quad % DK;"
    )
    if anchor_quad not in src:
        return None
    src = src.replace(
        anchor_quad,
        "    const int i = int(tid) / 4;\n"
        "    const int ql = int(tid) % 4;\n"
        "    for (int which = 0; which < 2; ++which) {",
        1,
    )
    quad_start = src.index("    const int i = int(tid) / 4;\n    const int ql = int(tid) % 4;\n    for (int which = 0; which < 2; ++which) {")
    close_anchor = "    }\n  }\n#endif"
    close_idx = src.find(close_anchor, quad_start)
    if close_idx == -1:
        return None
    src = (
        src[:close_idx]
        + "    }\n    }\n  }\n#endif"
        + src[close_idx + len(close_anchor) :]
    )

    # 4. Step 3b (g calculation)
    anchor_g = (
        "  if (tid < uint(TOK * DK)) {\n"
        "    const int t = int(tid) / DK;\n"
        "    const int i = int(tid) % DK;"
    )
    if anchor_g not in src:
        return None
    src = src.replace(
        anchor_g,
        "  for (int e = int(tid); e < TOK * DK; e += 512) {\n"
        "    const int t = e / DK;\n"
        "    const int i = e % DK;",
        1,
    )

    # 5. Step 4 (vector-gated delta rule outer j loop only; keep n_per_t = DK / 32)
    anchor_step4 = (
        "  for (int j = 0; j < DK / 32; j++) {\n"
        "    const int dv_idx = int(sg) + 32 * j;"
    )
    if anchor_step4 not in src:
        return None
    src = src.replace(
        anchor_step4,
        "  for (int j = 0; j < DK / 16; j++) {\n"
        "    const int dv_idx = int(sg) + 16 * j;",
        1,
    )
    return src


def _build_kda_512_step(dk_mod: Any) -> Any:
    """Build a 512-thread replacement for dk_mod.kda_decode_step."""
    kda_source = getattr(dk_mod, "_KDA_SOURCE", None)
    qmv_header = getattr(dk_mod, "_QMV_HEADER", "")
    source_fn = getattr(dk_mod, "_source", None)
    affine_parts_fn = getattr(dk_mod, "_affine_parts", None)
    stats = getattr(dk_mod, "STATS", None)
    if not callable(source_fn) or not callable(affine_parts_fn):
        return None
    transformed = _transform_kda_source_512(kda_source)
    if transformed is None:
        return None

    import functools
    import mlx.core as mx  # type: ignore

    @functools.lru_cache(maxsize=None)
    def _cached_kernel(has_conv_state: bool, has_state: bool, pre_ag: bool, gate5: bool):
        inputs = ["proj_rows", "conv_w", "a_log", "dt_bias", "norm_w", "consts"]
        if has_conv_state:
            inputs.append("conv_state_rows")
        if has_state:
            inputs.append("state_in_rows")
        if pre_ag:
            inputs += ["a_pre_rows", "gate_pre_rows"]
        else:
            inputs += ["fb_w", "fb_s", "fb_b", "gb_w", "gb_s", "gb_b"]
        return mx.fast.metal_kernel(
            name=(
                f"glm5_kda_decode512_c{int(has_conv_state)}_s{int(has_state)}_p{int(pre_ag)}"
                f"{'_q5' if gate5 else ''}"
            ),
            input_names=inputs,
            output_names=["y_rows", "conv_state_out_rows", "state_out_rows"],
            header=qmv_header,
            source=source_fn(
                transformed,
                HAS_CONV_STATE=int(has_conv_state),
                HAS_STATE=int(has_state),
                PRE_AG=int(pre_ag),
                GATE5=int(gate5),
            ),
        )

    def _kda_decode_step_512(
        proj: Any,
        conv_state: Any,
        conv_w: Any,
        a_log: Any,
        dt_bias: Any,
        state: Any,
        norm_w: Any,
        *,
        heads: int,
        head_dim: int,
        off_fa: int,
        off_ga: int,
        off_b: int,
        q_scale: float,
        l2_eps: float,
        norm_eps: float,
        lower_bound: float,
        f_b: Any = None,
        g_b: Any = None,
        a_pre: Any = None,
        gate_pre: Any = None,
    ):
        if proj.ndim != 3 or proj.dtype not in (mx.bfloat16, mx.float16):
            return None
        B, T, width = proj.shape
        qkv = heads * head_dim
        if not 1 <= T <= 8 or head_dim != 128 or heads < 1:
            return None
        if conv_w.shape != (3 * qkv, 4, 1) or conv_w.dtype != proj.dtype:
            return None
        if norm_w.shape != (head_dim,) or norm_w.dtype != proj.dtype:
            return None
        if a_log.size != heads or a_log.dtype != mx.float32:
            return None
        if dt_bias.size != qkv or dt_bias.dtype != mx.float32:
            return None
        if conv_state is not None and (
            conv_state.shape != (B, 3, 3 * qkv) or conv_state.dtype != proj.dtype
        ):
            return None
        if state is not None and (
            state.shape != (B, heads, head_dim, head_dim) or state.dtype != mx.float32
        ):
            return None
        pre = a_pre is not None
        inputs_extra = []
        template = [
            ("T", proj.dtype),
            ("TOK", T),
            ("DK", head_dim),
            ("QKV", qkv),
            ("PROJ_W", width),
            ("OFF_FA", off_fa),
            ("OFF_GA", off_ga),
            ("OFF_B", off_b),
        ]
        if pre:
            if gate_pre is None or a_pre.shape != (B, T, qkv) or gate_pre.shape != (B, T, qkv):
                return None
            if a_pre.dtype != proj.dtype or gate_pre.dtype != proj.dtype:
                return None
            inputs_extra = [a_pre, gate_pre]
            template += [("BITS", 8), ("GS", 64)]
        else:
            parts = [affine_parts_fn(m) for m in (f_b, g_b)]
            if any(p is None for p in parts):
                return None
            (fw, fs, fbias, fbits, fgs), (gw, gs_, gbias, gbits, ggs) = parts
            if (fbits, fgs) != (gbits, ggs) or fgs not in (32, 64, 128):
                return None
            if fbits not in (4, 8) and not (fbits == 5 and T == 1):
                return None
            if fw.shape != (qkv, 128 * fbits // 32) or gw.shape != fw.shape:
                return None
            if fs.dtype != proj.dtype or gs_.dtype != proj.dtype:
                return None
            inputs_extra = [fw, fs, fbias, gw, gs_, gbias]
            template += [("BITS", fbits), ("GS", fgs)]
        consts = mx.array(
            [q_scale, l2_eps, norm_eps, lower_bound, 1.0 / head_dim], dtype=mx.float32
        )
        inputs = [proj, conv_w, a_log.reshape(-1), dt_bias.reshape(-1), norm_w, consts]
        if conv_state is not None:
            inputs.append(conv_state)
        if state is not None:
            inputs.append(state)
        inputs += inputs_extra
        gate5 = not pre and dict(template)["BITS"] == 5
        kernel = _cached_kernel(conv_state is not None, state is not None, pre, gate5)
        if isinstance(stats, dict):
            stats["kda"] = stats.get("kda", 0) + 1
            if gate5:
                stats["kda_gate5"] = stats.get("kda_gate5", 0) + 1
        y, conv_out, state_out = kernel(
            inputs=inputs,
            template=template,
            grid=(512 * heads, B, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(B, T, qkv), (B, 3, 3 * qkv), (B, heads, head_dim, head_dim)],
            output_dtypes=[proj.dtype, proj.dtype, mx.float32],
        )
        return y, conv_out, state_out

    return _kda_decode_step_512


def _install_glm5_decode_fusion() -> bool:
    """Opt-in unlock for GLM-5.3 _DECODE_FUSION via OMLX_LR_GLM5_DECODE_FUSION."""
    if not _env_bool("OMLX_LR_GLM5_DECODE_FUSION", False):
        return False
    unlocked = False
    try:
        dk_mod = importlib.import_module("omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels")
        supported_fn = getattr(dk_mod, "fused_decode_supported", None)
        orig_supported = False
        if callable(supported_fn):
            try:
                orig_supported = bool(supported_fn())
            except Exception:
                orig_supported = False
        if callable(getattr(supported_fn, "cache_clear", None)):
            supported_fn.cache_clear()
        setattr(dk_mod, "fused_decode_supported", lambda: True)
        if not orig_supported:
            setattr(dk_mod, "hc_defer_supported", lambda *args, **kwargs: False)
            setattr(dk_mod, "hc_pre_fused", lambda *args, **kwargs: None)
            setattr(dk_mod, "dsa_select_topk", lambda *args, **kwargs: None)
            kda_512_enabled = _env_bool("OMLX_LR_GLM5_KDA_512", True)
            kda_512_fn = _build_kda_512_step(dk_mod) if kda_512_enabled else None
            if callable(kda_512_fn):
                setattr(dk_mod, "kda_decode_step", kda_512_fn)
            else:
                setattr(dk_mod, "kda_decode_step", lambda *args, **kwargs: None)
        unlocked = True
    except ImportError:
        pass
    try:
        for mod_name, lang_mod in list(sys.modules.items()):
            if lang_mod is not None and (
                mod_name == "mlx_vlm.models.glm5_next.language"
                or mod_name.endswith("glm5_next.language")
            ):
                setattr(lang_mod, "_DECODE_FUSION", True)
                unlocked = True
    except Exception:
        pass
    if unlocked:
        _APPLIED_STATE["glm5_decode_fusion"] = True
    return unlocked


def _install_glm5_routing(profile: str, target_miss: Optional[float]) -> Optional[str]:
    patched = False
    _install_glm5_decode_fusion()
    get_rt, _ = _load_plugin_helpers()
    for mod_name in ("mlx_vlm.models.glm5_next.language", "omlx.patches.mlx_vlm_glm5_next_compat"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod_name == "omlx.patches.mlx_vlm_glm5_next_compat":
            apply_fn = getattr(mod, "apply_mlx_vlm_glm5_next_compat_patch", None)
            if callable(apply_fn) and not getattr(apply_fn, "_lr_0810_glm5_hook", False):
                def _wrapped_apply(*args: Any, **kwargs: Any) -> Any:
                    _install_glm5_decode_fusion()
                    res = apply_fn(*args, **kwargs)
                    _install_glm5_decode_fusion()
                    if is_routing_enabled():
                        _install_glm5_routing(profile, target_miss)
                    return res
                _wrapped_apply._lr_0810_glm5_hook = True  # type: ignore[attr-defined]
                mod.apply_mlx_vlm_glm5_next_compat_patch = _wrapped_apply
                patched = True
        else:
            moe_cls = getattr(mod, "Glm5NextMoE", None)
            gate_cls = getattr(mod, "MoEGate", None)
            if (
                moe_cls is not None
                and not getattr(moe_cls, "_lr_0810_routed", False)
                and not getattr(getattr(moe_cls, "__call__", None), "_lr_0810_routed", False)
            ):
                orig_call = getattr(moe_cls, "__call__", None)
                if callable(orig_call):
                    def _wrapped_glm_call(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                        cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
                        rt = getattr(self, "_luckyroute_runtime", None) or getattr(cache, "_luckyroute_runtime", None)
                        lid = getattr(self, "_luckyroute_layer_id", None)
                        if lid is None:
                            lid = getattr(cache, "_luckyroute_layer_id", None)
                        gate = getattr(self, "gate", None)
                        nb = int(x.shape[0] * x.shape[1]) if getattr(x, "ndim", 0) == 3 else int(x.shape[0])
                        if (
                            is_routing_enabled()
                            and cache is not None
                            and rt is not None
                            and lid is not None
                            and gate is not None
                            and getattr(gate, "n_group", 1) == 1
                            and 1 <= nb <= 16
                            and callable(getattr(rt, "route_speculative_batch_union", None))
                        ):
                            try:
                                import mlx.core as mx  # type: ignore
                                gw = getattr(gate, "weight", None)
                                gw_key = id(gw) if gw is not None else None
                                if gw is not None and getattr(gate, "_lr_w_f32_t_key", None) != gw_key:
                                    setattr(gate, "_lr_w_f32_t", gw.astype(mx.float32).T)
                                    setattr(gate, "_lr_w_f32_t_key", gw_key)
                                gw_t = getattr(gate, "_lr_w_f32_t", None)
                                logits = x.astype(mx.float32) @ (gw_t if gw_t is not None else gw.astype(mx.float32).T)
                                slot_table = _get_cache_slot_table(cache)
                                top_k = int(getattr(gate, "top_k", 8) or 8)
                                zero_sync_from = _env_int("OMLX_LR_ZERO_SYNC_FROM_LAYER", -1)
                                do_zero_sync = (
                                    zero_sync_from >= 0
                                    and int(lid) >= zero_sync_from
                                    and slot_table is not None
                                    and getattr(cache, "glu", None) is not None
                                    and _cache_ready_for_zero_sync(cache, top_k)
                                )
                                h0 = getattr(cache, "hits", 0)
                                m0 = getattr(cache, "misses", 0)
                                precomputed_slots = None
                                if do_zero_sync:
                                    bias = getattr(gate, "e_score_correction_bias", None)
                                    scale = float(getattr(gate, "routed_scaling_factor", 1.0) or 1.0)
                                    inds, slots_idx, norm_w = _fused_sigmoid_zero_sync_route(
                                        logits, bias, slot_table, top_k, scale
                                    )
                                    scores = norm_w.reshape(*x.shape[:-1], top_k)
                                    indices = inds.reshape(*x.shape[:-1], top_k)
                                    precomputed_slots = slots_idx.reshape(*x.shape[:-1], top_k)
                                else:
                                    raw_scores = mx.sigmoid(logits)
                                    inds, scores = rt.route_speculative_batch_union(
                                        lid,
                                        raw_scores.reshape(nb, -1),
                                        getattr(gate, "e_score_correction_bias", None),
                                        None,
                                        top_k,
                                        getattr(gate, "routed_scaling_factor", 1.0),
                                        cache_ver=int(getattr(cache, "misses", 0)),
                                        slot_table=slot_table,
                                    )
                                    indices = inds.reshape(*x.shape[:-1], top_k)
                                    scores = scores.reshape(*x.shape[:-1], top_k)
                                y = _glm5_exec_routed(
                                    self,
                                    x,
                                    indices,
                                    scores,
                                    cache,
                                    zero_sync=do_zero_sync,
                                    nb=nb,
                                    top_k=top_k,
                                    precomputed_slots=precomputed_slots,
                                )
                                dh = getattr(cache, "hits", 0) - h0
                                dm = getattr(cache, "misses", 0) - m0
                                _observe_online_cache(
                                    rt,
                                    lid,
                                    cache,
                                    nb,
                                    int(getattr(gate, "top_k", 8) or 8),
                                    dh=dh,
                                    dm=dm,
                                )
                                if int(lid) == 0 and not getattr(rt, "_lr_glm5_logged", False):
                                    setattr(rt, "_lr_glm5_logged", True)
                                    _LOG.info("GLM5_LR_ACTIVE: lid=0 nb=%d dh=%d dm=%d st_ok=%s", nb, dh, dm, slot_table is not None)
                                safe_async_eval(y)
                                return y
                            except Exception:
                                if not getattr(rt, "_lr_glm5_warned", False):
                                    setattr(rt, "_lr_glm5_warned", True)
                                    _LOG.warning("GLM5_LR_FALLBACK: glm call failed", exc_info=True)
                        out = orig_call(self, x, *args, **kwargs)
                        if isinstance(out, tuple):
                            safe_async_eval(*[a for a in out if a is not None])
                        return out
                    _wrapped_glm_call._lr_0810_routed = True  # type: ignore[attr-defined]
                    _wrapped_glm_call._lr_0810_safe_call = True  # type: ignore[attr-defined]
                    moe_cls.__call__ = _wrapped_glm_call
                setattr(moe_cls, "_lr_0810_routed", True)
                setattr(moe_cls, "_lr_0810_safe_call", True)
                setattr(moe_cls, "_lr_0810_profile", profile)
                setattr(moe_cls, "_lr_0810_target_miss", target_miss)
                patched = True
            if gate_cls is not None and not getattr(gate_cls, "_lr_0810_routed", False):
                orig_gate_call = getattr(gate_cls, "__call__", None)
                if callable(orig_gate_call):
                    def _wrapped_gate_call(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                        res = orig_gate_call(self, x, *args, **kwargs)
                        if isinstance(res, tuple):
                            safe_async_eval(*[a for a in res if a is not None])
                        return res
                    gate_cls.__call__ = _wrapped_gate_call
                setattr(gate_cls, "_lr_0810_routed", True)
                setattr(gate_cls, "_lr_0810_profile", profile)
                setattr(gate_cls, "_lr_0810_target_miss", target_miss)
                patched = True
    if patched and target_miss is not None and callable(get_rt):
        os.environ["OMLX_HOTROUTE_ONLINE_TARGET_MISS"] = str(target_miss)
    return "glm5_next" if patched else None


def _install_mistral5_routing(profile: str, target_miss: Optional[float]) -> Optional[str]:
    try:
        m_moe = importlib.import_module("omlx.patches.mistral_large5.moe")
    except ImportError:
        return None
    latent_cls = getattr(m_moe, "MistralLatentMoE", None)
    if latent_cls is None or not hasattr(latent_cls, "_route"):
        return None
    if (
        not getattr(latent_cls, "_lr_0810_routed", False)
        and not getattr(getattr(latent_cls, "_route", None), "_lr_0810_routed", False)
    ):
        orig_route = latent_cls._route
        get_rt, _ = _load_plugin_helpers()

        def _wrapped_route(self: Any, router_input: Any) -> Any:
            cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
            rt = getattr(self, "_luckyroute_runtime", None) or getattr(cache, "_luckyroute_runtime", None)
            lid = getattr(self, "_luckyroute_layer_id", None)
            if lid is None:
                lid = getattr(cache, "_luckyroute_layer_id", None)
            nb = (
                int(router_input.shape[0] * router_input.shape[1])
                if getattr(router_input, "ndim", 0) == 3
                else int(getattr(router_input, "shape", [1])[0])
            )
            bypass_nb = int(os.environ.get("OMLX_LR_MISTRAL_BYPASS_NB", "16") or 16)
            if is_routing_enabled() and cache is not None and rt is not None and lid is not None and 1 <= nb <= bypass_nb:
                try:
                    slot_table = _get_cache_slot_table(cache)
                    route_fn = getattr(rt, "route_speculative_batch_union", None)
                    if callable(route_fn):
                        import mlx.core as mx  # type: ignore
                        gate = getattr(self, "gate", None)
                        decode_fn = getattr(self, "decode_exact_linear", None)
                        if callable(decode_fn) and gate is not None:
                            logits = decode_fn(gate, router_input)
                        elif callable(gate):
                            logits = gate(router_input)
                        elif gate is not None and hasattr(gate, "weight"):
                            logits = router_input.astype(mx.float32) @ gate.weight.astype(mx.float32).T
                        else:
                            logits = router_input.astype(mx.float32)
                        logits_f32 = logits.astype(mx.float32)
                        top_k = int(getattr(self, "top_k", 8) or 8)
                        num_experts = int(getattr(self, "num_experts", logits_f32.shape[-1]) or logits_f32.shape[-1])
                        zero_sync_from = _env_int("OMLX_LR_ZERO_SYNC_FROM_LAYER", -1)
                        do_zero_sync = (
                            zero_sync_from >= 0
                            and int(lid) >= zero_sync_from
                            and slot_table is not None
                            and _cache_ready_for_zero_sync(cache, top_k)
                        )
                        switch_mlp = getattr(self, "switch_mlp", None)
                        if do_zero_sync:
                            scale = float(getattr(self, "routed_scaling_factor", 1.0) or 1.0)
                            inds, slots_idx, weights = _fused_sigmoid_zero_sync_route(
                                logits_f32, getattr(self, "router_biases", None), slot_table, top_k, scale
                            )
                            out_inds = inds.reshape(*logits_f32.shape[:-1], top_k)
                            out_weights = weights.reshape(*logits_f32.shape[:-1], top_k)
                            if switch_mlp is not None:
                                setattr(switch_mlp, "_lr_zs_pending", (out_inds, slots_idx.reshape(*logits_f32.shape[:-1], top_k)))
                            safe_async_eval(out_inds, out_weights)
                            return out_inds, out_weights
                        scores = mx.sigmoid(logits_f32)
                        routed_inds, routed_weights = route_fn(
                            lid,
                            scores.reshape(nb, num_experts),
                            getattr(self, "router_biases", None),
                            None,
                            top_k,
                            float(getattr(self, "routed_scaling_factor", 1.0) or 1.0),
                            cache_ver=int(getattr(cache, "misses", 0)),
                            slot_table=slot_table,
                        )
                        if int(lid) == 0 and not getattr(rt, "_lr_mistral5_logged", False):
                            setattr(rt, "_lr_mistral5_logged", True)
                            _LOG.info("MISTRAL5_LR_ACTIVE: lid=0 nb=%d", nb)
                        inds = routed_inds.reshape(*logits.shape[:-1], top_k)
                        weights = routed_weights.reshape(*logits.shape[:-1], top_k)
                        safe_async_eval(inds, weights)
                        return inds, weights
                except Exception:
                    if not getattr(rt, "_lr_route_warned", False):
                        setattr(rt, "_lr_route_warned", True)
                        _LOG.warning("MISTRAL5_LR_FALLBACK: route failed", exc_info=True)
            inds, weights = orig_route(self, router_input)
            safe_async_eval(inds, weights)
            return inds, weights

    orig_call = getattr(latent_cls, "__call__", None)
    if (
        not getattr(latent_cls, "_lr_0810_routed", False)
        and not getattr(getattr(latent_cls, "_route", None), "_lr_0810_routed", False)
        and callable(orig_call)
        and not getattr(orig_call, "_lr_0810_safe_call", False)
    ):
            def _wrapped_call(self: Any, *args: Any, **kwargs: Any) -> Any:
                cache = getattr(getattr(self, "switch_mlp", None), "cache", None)
                rt = getattr(self, "_luckyroute_runtime", None)
                lid = getattr(self, "_luckyroute_layer_id", None)
                h0 = getattr(cache, "hits", 0) if cache is not None else 0
                m0 = getattr(cache, "misses", 0) if cache is not None else 0
                res = orig_call(self, *args, **kwargs)
                if cache is not None and rt is not None and lid is not None:
                    try:
                        dh = getattr(cache, "hits", 0) - h0
                        dm = getattr(cache, "misses", 0) - m0
                        _observe_online_cache(
                            rt,
                            lid,
                            cache,
                            nb,
                            int(getattr(self, "top_k", 8) or 8),
                            dh=dh,
                            dm=dm,
                        )
                    except Exception:
                        pass
                if isinstance(res, tuple):
                    safe_async_eval(*[a for a in res if a is not None])
                return res
            _wrapped_call._lr_0810_safe_call = True  # type: ignore[attr-defined]
            latent_cls.__call__ = _wrapped_call

            _wrapped_route._lr_0810_routed = True  # type: ignore[attr-defined]
            _wrapped_route._lr_0810_safe_call = True  # type: ignore[attr-defined]
            latent_cls._route = _wrapped_route
            latent_cls._lr_0810_routed = True  # type: ignore[attr-defined]
            latent_cls._lr_0810_safe_call = True  # type: ignore[attr-defined]
            latent_cls._lr_0810_profile = profile  # type: ignore[attr-defined]
            latent_cls._lr_0810_target_miss = target_miss  # type: ignore[attr-defined]
    _install_mistral_offload_zero_sync_wrappers()
    return "omlx.patches.mistral_large5.moe"


def _install_mistral_offload_zero_sync_wrappers() -> None:
    try:
        offload_mod = importlib.import_module("omlx.patches.moe_expert_offload")
    except ImportError:
        return
    off_sw_cls = None
    for cls_name in ("OffloadSwitchReLU2", "OffloadedSwitchClampedReLU2MLP"):
        off_sw_cls = getattr(offload_mod, cls_name, None)
        if off_sw_cls is not None:
            break
    if off_sw_cls is None:
        return
    orig_prepare = getattr(off_sw_cls, "prepare_routes", None)
    if callable(orig_prepare) and not getattr(orig_prepare, "_lr_0810_zs_prepare", False):
        def _wrapped_prepare_routes(self: Any, indices: Any, scores: Any, expert_reads: Any = None) -> Any:
            pending = getattr(self, "_lr_zs_pending", None)
            if pending is not None and pending[0] is indices:
                delattr(self, "_lr_zs_pending")
                slots_idx = pending[1]
                cache = getattr(self, "cache", None)
                if cache is not None:
                    cache.hits = int(getattr(cache, "hits", 0) or 0) + int(getattr(indices, "size", 0) or 0)
                return indices, scores, slots_idx
            return orig_prepare(self, indices, scores, expert_reads)
        _wrapped_prepare_routes._lr_0810_zs_prepare = True  # type: ignore[attr-defined]
        off_sw_cls.prepare_routes = _wrapped_prepare_routes

    orig_sw_call = getattr(off_sw_cls, "__call__", None)
    if callable(orig_sw_call) and not getattr(orig_sw_call, "_lr_0810_zs_call", False):
        def _wrapped_sw_call(self: Any, x: Any, indices: Any, scores: Any = None, weighted_sum: bool = False) -> Any:
            pending = getattr(self, "_lr_zs_pending", None)
            if pending is not None and pending[0] is indices:
                delattr(self, "_lr_zs_pending")
                slots_idx = pending[1]
                cache = getattr(self, "cache", None)
                if cache is not None:
                    cache.hits = int(getattr(cache, "hits", 0) or 0) + int(getattr(indices, "size", 0) or 0)
                gathered = self._gather_slots(x, slots_idx)
                if weighted_sum and scores is not None and hasattr(self, "_weighted_sum"):
                    return self._weighted_sum(x, indices, scores, gathered)
                return gathered
            return orig_sw_call(self, x, indices, scores, weighted_sum)
        _wrapped_sw_call._lr_0810_zs_call = True  # type: ignore[attr-defined]
        off_sw_cls.__call__ = _wrapped_sw_call


def _install_routing_hooks(profile: str) -> List[str]:
    hooks: List[str] = []
    target_miss = _env_float("OMLX_HOTROUTE_ONLINE_TARGET_MISS")

    try:
        v41_moe = importlib.import_module("omlx.patches.deepseek_v41.moe_offload")
        plan_cls = getattr(v41_moe, "ExpertOffloadPlan", None)
        if plan_cls is not None and not getattr(plan_cls, "_lr_0810_head0", False):
            plan_cls._lr_0810_head0 = True  # type: ignore[attr-defined]
            plan_cls._lr_0810_profile = profile  # type: ignore[attr-defined]
            plan_cls._lr_0810_target_miss = target_miss  # type: ignore[attr-defined]
            hooks.append("deepseek_v41.moe_offload")
    except ImportError:
        pass

    glm_hook = _install_glm5_routing(profile, target_miss)
    if glm_hook:
        hooks.append(glm_hook)

    mistral_hook = _install_mistral5_routing(profile, target_miss)
    if mistral_hook:
        hooks.append(mistral_hook)

    return hooks


def _install_v41_mtp_draft_cut() -> Optional[float]:
    raw = os.environ.get("OMLX_LR_DRAFT_CUT")
    explicit = raw is not None and raw.strip() != ""
    if not explicit:
        val = 0.12
    else:
        norm = raw.strip().lower()
        if norm in {"off", "none", "stock", "default"}:
            return None
        try:
            val = float(norm)
        except ValueError:
            return None
    try:
        mtp_mod = importlib.import_module("omlx.patches.deepseek_v41.mtp")
    except ImportError:
        return None
    if hasattr(mtp_mod, "_DRAFT_CUT"):
        setattr(mtp_mod, "_DRAFT_CUT", val)
    if explicit and hasattr(mtp_mod, "_TENSOR_UNIT_DRAFT_CUT"):
        cur_unit = getattr(mtp_mod, "_TENSOR_UNIT_DRAFT_CUT")
        try:
            setattr(mtp_mod, "_TENSOR_UNIT_DRAFT_CUT", min(float(cur_unit), val))
        except (TypeError, ValueError):
            setattr(mtp_mod, "_TENSOR_UNIT_DRAFT_CUT", val)
    return val


def install_patches(profile: Optional[str] = None) -> Dict[str, Any]:
    """Idempotently install lossless I/O/kernel hooks and optional LuckyRoute routing hooks."""
    effective_profile = (
        os.environ.get("OMLX_HOTROUTE_PROFILE", "off") if profile is None else profile
    ).strip()

    try:
        offload_mod = importlib.import_module("omlx.patches.moe_expert_offload")
        _patch_apply_moe_expert_offload(offload_mod)
        store_cls = getattr(offload_mod, "CheckpointExpertStore", None)
        if store_cls is not None:
            _patch_checkpoint_expert_store(store_cls)
        cache_cls = getattr(offload_mod, "ExpertCache", None)
        if cache_cls is not None:
            _APPLIED_STATE["generic_hot_init"] = _patch_generic_expert_cache(cache_cls)
        _APPLIED_STATE["lossless_io"] = True
    except ImportError as exc:
        _APPLIED_STATE["errors"].append(f"moe_expert_offload:{exc}")

    try:
        slot_cache_mod = importlib.import_module("omlx.patches.moe_slot_cache")
        slot_cache_cls = getattr(slot_cache_mod, "SlotCache", None)
        if slot_cache_cls is not None:
            _patch_generic_expert_cache(slot_cache_cls)
    except ImportError as exc:
        _APPLIED_STATE["errors"].append(f"moe_slot_cache:{exc}")

    try:
        v41_mod = importlib.import_module("omlx.patches.deepseek_v41.moe_offload")
        _patch_apply_moe_expert_offload(v41_mod)
        _APPLIED_STATE["v41_moe_offload"] = _install_v41_moe_offload(v41_mod)
    except ImportError as exc:
        _APPLIED_STATE["errors"].append(f"deepseek_v41.moe_offload:{exc}")

    try:
        v4_offload_mod = importlib.import_module("omlx.patches.deepseek_v4.moe_offload")
        _patch_apply_moe_expert_offload(v4_offload_mod, "apply_deepseek_v4_moe_expert_offload")
    except ImportError as exc:
        _APPLIED_STATE["errors"].append(f"deepseek_v4.moe_offload:{exc}")

    _APPLIED_STATE["v41_fused_decode_moe"] = _install_v41_fused_decode_moe()
    _APPLIED_STATE["v41_draft_cut"] = _install_v41_mtp_draft_cut()

    raw_cache_limit = os.environ.get("OMLX_LR_MLX_CACHE_LIMIT_MB", "").strip()
    if raw_cache_limit:
        try:
            cache_limit_mb = int(raw_cache_limit)
            if cache_limit_mb > 0:
                try:
                    import mlx.core as mx  # type: ignore

                    limit_bytes = cache_limit_mb * 1024 * 1024
                    set_limit = getattr(mx, "set_cache_limit", None)
                    if not callable(set_limit):
                        metal_mod = getattr(mx, "metal", None)
                        set_limit = getattr(metal_mod, "set_cache_limit", None)
                    if callable(set_limit):
                        set_limit(limit_bytes)
                        _APPLIED_STATE["mlx_cache_limit_mb"] = cache_limit_mb
                except Exception:
                    pass
        except ValueError:
            pass
    try:
        from luckyroute import omlx_accel_0810_v41 as _v41_accel  # type: ignore

        _APPLIED_STATE["v41_v2"] = _v41_accel.install_v41_v2_patches()
    except Exception as exc:
        _APPLIED_STATE["v41_v2"] = None
        _APPLIED_STATE["errors"].append(f"omlx_accel_0810_v41:{exc}")

    if is_routing_enabled(effective_profile):
        _APPLIED_STATE["routing_profile"] = effective_profile
        _APPLIED_STATE["routing_hooks"] = _install_routing_hooks(effective_profile)
    else:
        _APPLIED_STATE["routing_profile"] = "off"
        _APPLIED_STATE["routing_hooks"] = []

    _APPLIED_STATE["installed"] = True
    return dict(_APPLIED_STATE)


def check_hooks() -> Dict[str, Any]:
    """Import-only hook verification report."""
    report = install_patches()
    modules = {
        "omlx.patches.moe_expert_offload": False,
        "omlx.patches.deepseek_v41.moe_offload": False,
        "omlx.patches.deepseek_v41.decode_moe": False,
        "omlx.patches.mistral_large5.moe": False,
        "mlx_vlm.models.glm5_next.language": False,
    }
    for name in list(modules.keys()):
        try:
            importlib.import_module(name)
            modules[name] = True
        except ImportError:            modules[name] = False
    report["modules"] = modules
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--check-hooks":
        print(json.dumps(check_hooks(), indent=2, sort_keys=True))
        return 0
    install_patches()
    from omlx.cli import main as omlx_main  # type: ignore

    sys.argv = ["omlx", *args]
    res = omlx_main()
    return int(res) if isinstance(res, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
