"""Thin ctypes loader with auto-build cache for luckyroute/_fastcore.c."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

_SRC = Path(__file__).resolve().with_name("_fastcore.c")


def _cache_dir() -> Path:
    base = os.environ.get("LUCKYROUTE_CACHE_DIR")
    if base:
        return Path(base)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "luckyroute"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "luckyroute"


def _load_lib() -> Optional[ctypes.CDLL]:
    if os.environ.get("LUCKYROUTE_DISABLE_FASTCORE") == "1" or not _SRC.is_file():
        return None
    cc = shutil.which("clang") or shutil.which("cc")
    if not cc:
        return None
    digest = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    ext = "dylib" if sys.platform == "darwin" else "so"
    out_dir = _cache_dir()
    so_path = out_dir / f"_fastcore_{digest}.{ext}"
    if not so_path.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_dir / f".tmp_{os.getpid()}_{digest}.{ext}"
        cmd = [cc, "-O3", "-std=c99", "-shared", "-fPIC"]
        if sys.platform == "darwin":
            cmd += ["-mcpu=native", "-undefined", "dynamic_lookup"]
        cmd += [str(_SRC), "-o", str(tmp_path), "-lm"]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            os.replace(tmp_path, so_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError:
        return None
    lib.fast_merge_io_runs.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_merge_io_runs.restype = ctypes.c_int32
    lib.fast_elastic_reclaim.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.fast_elastic_reclaim.restype = ctypes.c_int32
    lib.fast_draft_tree_prune.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.fast_draft_tree_prune.restype = ctypes.c_int32
    lib.fast_joint_alloc_dp.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fast_joint_alloc_dp.restype = ctypes.c_int32
    return lib


LIB = _load_lib()
