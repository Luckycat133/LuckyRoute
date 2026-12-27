from __future__ import annotations

import numpy as np

from luckyroute._omlx_config import (
    ENV_CLIQUE_PREFETCH,
    ENV_ELASTIC_K,
    ENV_ENTROPY_GATE,
    ENV_ZERO_SHOT_ONLINE,
    EntropyGateConfig,
    HotRouteConfig,
    PREFILL_BATCH_THRESHOLD,
    _DLR_PAIR_W1_RE,
    _FALSY_ENV,
    _MLX_CACHE,
    _OFF_PROFILES,
    _TRUTHY_ENV,
    _env_flag,
    _get_metal_kernels,
    _get_mx,
    _get_nn,
    _is_mx_array,
)
from luckyroute._omlx_kernels import (
    OmlxKernelsMixin,
    _env_flag,
    _is_mx_array,
    _get_mx,
    _get_nn,
    _get_metal_kernels,
)
from luckyroute._omlx_clique import OmlxCliqueMixin
from luckyroute._omlx_runtime import HotRouteRuntime
from luckyroute._omlx_loader import build_zero_shot_online_runtime, load_profile_runtime

__all__ = [
    "HotRouteConfig",
    "HotRouteRuntime",
    "OmlxKernelsMixin",
    "OmlxCliqueMixin",
    "build_zero_shot_online_runtime",
    "load_profile_runtime",
    "ENV_ENTROPY_GATE",
    "ENV_ZERO_SHOT_ONLINE",
    "ENV_CLIQUE_PREFETCH",
    "ENV_ELASTIC_K",
    "PREFILL_BATCH_THRESHOLD",
]
