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
    P_I32, P_I64, P_U64, P_F64, P_F32 = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    P_I16 = ctypes.c_void_p
    lib.fast_merge_io_runs.argtypes = [
        ctypes.c_int32, P_I32, P_I64, P_I64, P_I64, P_I32,
        ctypes.c_int64, ctypes.c_int64, P_I32, P_I32, P_I64, P_I64, P_I32, P_I64, P_I64,
    ]
    lib.fast_merge_io_runs.restype = ctypes.c_int32
    lib.fast_elastic_reclaim.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, P_I64, P_I64, P_F64,
        ctypes.c_double, ctypes.c_double, P_I64,
    ]
    lib.fast_elastic_reclaim.restype = ctypes.c_int32
    lib.fast_draft_tree_prune.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, P_U64, P_F64, P_I32, P_I32, ctypes.c_int32, P_U64,
    ]
    lib.fast_draft_tree_prune.restype = ctypes.c_int32
    lib.fast_joint_alloc_dp.argtypes = [
        ctypes.c_int32, ctypes.c_int32, P_I32, P_I32, P_F64, P_I32,
    ]
    lib.fast_joint_alloc_dp.restype = ctypes.c_int32
    lib.fast_clique_edge_update.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32,
        P_I32, ctypes.c_int32, P_I32, ctypes.c_int32, P_I16, P_F32, P_F32, P_I32,
    ]
    lib.fast_clique_edge_update.restype = None
    lib.fast_clique_noisy_or.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, P_I32, ctypes.c_int32,
        P_I16, P_F32, P_F32, P_F32,
    ]
    lib.fast_clique_noisy_or.restype = None
    lib.fast_sprt_observe_kls.argtypes = [
        ctypes.c_int64, P_F64, ctypes.c_double, ctypes.c_double, P_F64, P_F64, P_F64, P_F64,
    ]
    lib.fast_sprt_observe_kls.restype = None
    lib.fast_elastic_sim_profile.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        P_I32, P_I64, P_I64, P_F64, P_I64, P_I32, P_I32,
    ]
    lib.fast_elastic_sim_profile.restype = None
    lib.fast_safeopt_predict_select.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        P_F64, P_F64, P_F64, P_F64, P_F64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        P_I16, P_I16,
        P_F64, P_F64, P_F64, P_F64, P_F64, P_F64,
        P_I32,
    ]
    lib.fast_safeopt_predict_select.restype = None
    lib.fast_online_clique_step_all_layers.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
        P_I32, P_I32, ctypes.c_int32, P_F32, P_I64,
        P_I16, P_F32, P_F32, P_I32,
        P_I16, P_F32, P_F32, P_I32,
        ctypes.c_void_p, P_I64, P_I32, P_F32, P_F32, P_I32, P_I32,
        P_F64, P_F64, P_I64, P_I32, P_I32,
    ]
    lib.fast_online_clique_step_all_layers.restype = None
    lib.fast_elastic_topk_f32.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_elastic_topk_f32.restype = None
    lib.fast_elastic_topk_full_f32.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fast_elastic_topk_full_f32.restype = None
    lib.fast_dynamic_gates_union_f32.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fast_dynamic_gates_union_f32.restype = None
    return lib


LIB = _load_lib()
