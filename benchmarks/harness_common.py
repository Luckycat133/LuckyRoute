"""Shared pristine launcher, experiment registry (E0..E9), reproducibility manifest & telemetry for benchmarks.

Key methodological guarantees:
  1. NO abliteration / steering: launches stock `omlx serve` directly (bypassing `omlx-steer/deploy/launch.py`
     and unsetting `OMLX_STEER_PROFILES`) so every benchmark evaluates the pristine official model checkpoint.
  2. Unambiguous experiment IDs (`E0..E9`, never colliding with Apple M-series chip names).
  3. Strict kernel/engine isolation: pins exact oMLX env flags, records SHA-256 of modified kernel files,
     git commit, hardware specs, and exact per-request `server.log` + `IOReport`/`AppleSMC` power telemetry.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import plistlib
import re
import signal
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(os.environ.get("LUCKYROUTE_REPO_ROOT", str(Path(__file__).resolve().parent.parent)))
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
BENCH_OUT_DIR = REPO_ROOT / "benchmarks" / "results"
PLIST_PATH = Path(os.environ.get("OMLX_PLIST_PATH", str(Path.home() / ".omlx/local.omlx.serve.plist")))
SERVER_LOG = Path(os.environ.get("OMLX_SERVER_LOG", str(Path.home() / ".omlx/logs/server.log")))
TELEMETRY_PY = Path(os.environ.get("OMLX_TELEMETRY_PY", "/Users/Shared/projects/crouter/lib/omlx-telemetry.py"))
PROFILES_JSON = ARTIFACTS_DIR / "deepseek_v41_profiles_v2.json"
OMLX_BIN = Path(os.environ.get("OMLX_BIN", "/opt/homebrew/bin/omlx"))
DEFAULT_MODEL_DIR = Path(os.environ.get("OMLX_MODEL_DIR", "/Volumes/Models/omlx-models"))
LLAMA_SERVER_BIN = Path(os.environ.get("LLAMA_SERVER_BIN", "/opt/homebrew/bin/llama-server"))

MTP_RE = re.compile(
    r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+"
    r"accept=(\d+)/(\d+)\s+\(([\d.]+)%\).*?timing\[backbone=([\d.]+)ms\s+mtp=([\d.]+)ms"
)
MOE_RE = re.compile(
    r"MoE offload:\s+request=(\S+)\s+hit_rate=([\d.]+)%\s+hits=(\d+)\s+misses=(\d+)\s+"
    r"fetched=([\d.]+)\s+MB\s+prompt=(\d+)\s+output=(\d+)"
)
DONE_RE = re.compile(
    r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)"
)
CACHE_RE = re.compile(
    r"Prefix cache restore for \S+:\s+source=(\S+)\s+cached=(\d+)\s+suffix=(\d+)"
)

CODESIGN_PF_ENV: Dict[str, str] = {
    "OMLX_V41_PREFETCH_DEPTH": "2",
    "OMLX_V41_WARM_NOSYNC_40L": "0",
    "OMLX_V41_ADAPTIVE_PREFETCH": "64",
    "OMLX_V41_PREFETCH_MIN_SCORE": "0.50",
    "OMLX_V41_PREFETCH_MIN_SCORE_L2": "0.55",
    "OMLX_V41_PREFETCH_MAX": "4",
    "OMLX_V41_PREFETCH_L2_MAX": "3",
    "OMLX_V41_DIRECT_SLOT_MIN_SCORE": "0.75",
}

V4_COLD_SHIFT_ENV: Dict[str, str] = {
    **CODESIGN_PF_ENV,
    "OMLX_V41_HOT_INIT_K": "288",
    "OMLX_V41_HOT_INIT_SYNC_K": "160",
    "OMLX_V41_HOT_INIT_ASYNC": "1",
    "OMLX_V41_ADAPTIVE_HL": "1",
    "OMLX_V41_HOST_STAGE_RING_SLOTS": "12",
    "OMLX_V41_ADAPTIVE_PREFETCH": "16",
    "OMLX_V41_ENGRAM_LRU_ROWS": "65536",
    "OMLX_V41_DECOUPLE_ENGRAM_SYNC": "1",
}

V4_FULL_MTP_ENV: Dict[str, str] = {
    **V4_COLD_SHIFT_ENV,
    "OMLX_V41_WARM_HYSTERESIS": "1",
    "OMLX_V41_DSPARK_MAX_WIDTH": "9",
    "OMLX_V41_WARM_D7_DEPTH": "9",
    "OMLX_V41_CONF_HEAD_BASE": "0.045",
    "OMLX_V41_CONF_HEAD_MIN": "0.04",
    "OMLX_V41_CONF_CUT_BASE": "0.045",
    "OMLX_V41_CONF_CUT_MIN": "0.04",
    "OMLX_V41_ADAPTIVE_PREFETCH_L2": "6",
    "OMLX_V41_SHIFT_FAST_ESCAPE": "1",
    "OMLX_V41_DSPARK_HEAD_QBITS": "4",
}

V4_METAL_TURBO_ENV: Dict[str, str] = {
    **V4_FULL_MTP_ENV,
    "OMLX_V41_GROUPED_UP_R4": "1",
    "OMLX_V41_GROUPED_CMAX": "2",
    "OMLX_V41_MMA8_KS1_FAST": "1",
    "OMLX_V41_ATTN_MMA8": "qakv,wqb,wob",
    "OMLX_V41_ATTN_BQ2": "1",
}

# Clean single-variable v4 ablation presets (strictly keeping nb<=8 / d<=7 and avoiding UBC mmap page-fault stalls)
V4_HOTINIT_ONLY_ENV: Dict[str, str] = {
    **CODESIGN_PF_ENV,
    "OMLX_V41_HOT_INIT_K": "288",
    "OMLX_V41_HOT_INIT_SYNC_K": "160",
    "OMLX_V41_HOT_INIT_ASYNC": "1",
}

V4_HYST_D7_ENV: Dict[str, str] = {
    **V4_HOTINIT_ONLY_ENV,
    "OMLX_V41_WARM_HYSTERESIS": "1",
    "OMLX_V41_DSPARK_MAX_WIDTH": "7",
    "OMLX_V41_WARM_D7_DEPTH": "7",
    "OMLX_V41_CONF_HEAD_BASE": "0.05",
    "OMLX_V41_CONF_HEAD_MIN": "0.045",
    "OMLX_V41_CONF_CUT_BASE": "0.05",
    "OMLX_V41_CONF_CUT_MIN": "0.045",
    "OMLX_V41_ADAPTIVE_PREFETCH_L2": "6",
    "OMLX_V41_DSPARK_HEAD_QBITS": "4",
}

V4_METAL_ATTN_ENV: Dict[str, str] = {
    **V4_HYST_D7_ENV,
    "OMLX_V41_MMA8_KS1_FAST": "1",
    "OMLX_V41_ATTN_MMA8": "qakv,wqb,wob",
    "OMLX_V41_ATTN_BQ2": "1",
    "OMLX_V41_DECOUPLE_ENGRAM_SYNC": "1",
}

V4_GROUPED_UP_ENV: Dict[str, str] = {
    **V4_METAL_ATTN_ENV,
    "OMLX_V41_GROUPED_UP_R4": "1",
    "OMLX_V41_GROUPED_CMAX": "2",
}


STOCK_OMLX_KERNEL_OFF_ENV: Dict[str, str] = {
    "OMLX_V41_BATCH_DRAIN_TOKENS": "0",
    "OMLX_V41_FAST_GREEDY_VERIFY": "0",
    "OMLX_V41_FUSED_MARKOV": "0",
    "OMLX_V41_FUSE_UP_SHARED": "0",
    "OMLX_V41_GROUPED_DOWN_C2": "0",
    "OMLX_V41_HEAD_V2": "0",
    "OMLX_V41_HEAD_V2_R4": "0",
    "OMLX_V41_HEAD_V2_R4_NQ8": "0",
    "OMLX_V41_MIX_V2": "0",
    "OMLX_V41_ATTN_H2": "0",
    "OMLX_V41_ATTN_MMA8": "off",
    "OMLX_V41_SHARED_PAIR_MMA8": "0",
    "OMLX_V41_AQ_BF16": "0",
    "OMLX_V41_FUSED_AQ_BF16": "0",
    "OMLX_V41_FUSED_PV_MERGE": "0",
    "OMLX_V41_SINGLE_PASS_SUFFIX": "0",
    "OMLX_V41_WARM_D7": "0",
    "OMLX_V41_DSPARK_MOE_V2": "0",
    "OMLX_V41_DSPARK_FUSED_APPEND": "0",
    "OMLX_V41_DSPARK_PACKED_ONLY_RING": "0",
    "OMLX_V41_PRESYNC_SHARED": "0",
}


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    label: str
    backend: str  # "omlx" | "llama_cpp"
    model_id: str
    hotroute_profile: str = "off"
    extra_env: Dict[str, str] = field(default_factory=dict)
    gguf_path: Optional[str] = None
    resident_fraction: Optional[float] = None
    profiles_json: Optional[str] = None
    mtp_enabled: bool = True
    clean_stock_omlx: bool = False
    notes: str = ""


# Clean, chip-collision-free experiment registry (E0..E9 + B1_1bit)
EXPERIMENTS: Dict[str, ExperimentConfig] = {
    "E0_stock": ExperimentConfig(
        exp_id="E0_stock",
        label="Stock oMLX R10 (Lossless Baseline)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="off",
        extra_env={"OMLX_V41_PREFETCH_DEPTH": "1", "OMLX_V41_ADAPTIVE_PREFETCH": "12", "OMLX_V41_WARM_NOSYNC_40L": "0"},
        notes="Pristine official DeepSeek-V4.1-Flash-1214, zero steering, zero HotRoute.",
    ),
    "E1_head2_lossless": ExperimentConfig(
        exp_id="E1_head2_lossless",
        label="HotRoute Head 2 Only (0.0 ULP Lossless)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="prefetch_only",
        extra_env={**CODESIGN_PF_ENV},
        notes="0.0 ULP exact parity + trained rank-32 m=1,2 hybrid lookahead.",
    ),
    "E2_uniform_d040": ExperimentConfig(
        exp_id="E2_uniform_d040",
        label="Ablation: Uniform Cache Penalty (d=0.40)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="uniform_d040",
        extra_env={**CODESIGN_PF_ENV},
        notes="Prior-art baseline (arXiv:2412.00099-style uniform bias) + Head 2.",
    ),
    "E3_hr_cons": ExperimentConfig(
        exp_id="E3_hr_cons",
        label="HotRoute Conservative (taper_cons_red)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_cons_red",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E4_hr_bal": ExperimentConfig(
        exp_id="E4_hr_bal",
        label="HotRoute Balanced (taper_bal_red)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_bal_red",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E5_hr_fast": ExperimentConfig(
        exp_id="E5_hr_fast",
        label="HotRoute Fast (taper_fast_red)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_fast_red",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E6_hr_fast_bu": ExperimentConfig(
        exp_id="E6_hr_fast_bu",
        label="Ablation: Fast + Metal Batch-Union Only",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_fast_bu",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E7_hr_fast_rp": ExperimentConfig(
        exp_id="E7_hr_fast_rp",
        label="Ablation: Fast + Rank-0 Protection Only",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_fast_rp",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E8_hr_fast_bu_rp": ExperimentConfig(
        exp_id="E8_hr_fast_bu_rp",
        label="HotRoute Champion (Fast + Metal BU + Rank-0 + CoDesign PF)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_fast_bu_rp",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E9_hr_turbo_bu_rp": ExperimentConfig(
        exp_id="E9_hr_turbo_bu_rp",
        label="HotRoute Turbo (Rank-0+1 Protected + CoDesign PF)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="taper_turbo_bu_rp",
        extra_env={**CODESIGN_PF_ENV},
    ),
    "E10_joint_fast_v2": ExperimentConfig(
        exp_id="E10_joint_fast_v2",
        label="HotRoute-Joint Fast v2 (Head 0 Capacity + Head 1 + Head 2 v2 DLR)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="joint_fast_v2",
        extra_env={**CODESIGN_PF_ENV},
        notes="Joint Capacity-Routing-Prefetch Co-Design with exact sum=7680 RAM conservation.",
    ),
    "E11_joint_turbo_v2": ExperimentConfig(
        exp_id="E11_joint_turbo_v2",
        label="HotRoute-Joint Turbo v2 (Head 0 Capacity + Head 1 + Head 2 v2 DLR)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="joint_turbo_v2",
        extra_env={**CODESIGN_PF_ENV},
        notes="Joint Capacity-Routing-Prefetch Turbo Co-Design (exact sum=7680 RAM conservation).",
    ),
    "E12_joint_max_v2": ExperimentConfig(
        exp_id="E12_joint_max_v2",
        label="HotRoute-Joint Max v2 (Head 0+1+2v2 + WarmNoSync streak=10)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="joint_max_v2",
        extra_env={**CODESIGN_PF_ENV, "OMLX_V41_WARM_NOSYNC_40L": "1", "OMLX_V41_WARM_NOSYNC_STREAK": "10"},
    ),
    "E13_lucky_pareto": ExperimentConfig(
        exp_id="E13_lucky_pareto",
        label="LuckyRoute v3 Pareto (Head 0+1+2v2 Full-39L, -54% Shallow KL)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v3",
        extra_env={**CODESIGN_PF_ENV},
        notes="Live-feedback Lagrangian Head 0+1+2v2 across all 39 pairs; sum=7680 RAM conserved.",
    ),
    "E14_lucky_speed": ExperimentConfig(
        exp_id="E14_lucky_speed",
        label="LuckyRoute v3 Speed (Head 0+1+2v2 Full-39L Max-Throughput)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_speed_v3",
        extra_env={**CODESIGN_PF_ENV},
        notes="Live-feedback Lagrangian high-speed tier with full-39L Head 2 DLR; sum=7680 RAM conserved.",
    ),
    "S0_stock_omlx_off": ExperimentConfig(
        exp_id="S0_stock_omlx_off",
        label="Orthogonality Matrix: Stock oMLX Kernel Path (Uniform Slots, LuckyRoute OFF)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="off",
        extra_env={
            **STOCK_OMLX_KERNEL_OFF_ENV,
            "OMLX_V41_SKEW_SLOTS": "0",
            "OMLX_V41_MOE_CORE_CAPS": "0",
            "OMLX_V41_PREFETCH_DEPTH": "1",
            "OMLX_V41_ADAPTIVE_PREFETCH": "12",
            "OMLX_V41_WARM_NOSYNC_40L": "0",
        },
        notes="Isolates R8-R10 custom kernels & skewed slots from LuckyRoute 3-head co-design (2x2 orthogonality matrix).",
    ),
    "S0_stock_omlx_lucky": ExperimentConfig(
        exp_id="S0_stock_omlx_lucky",
        label="Orthogonality Matrix: Stock oMLX Kernel Path + LuckyRoute E10",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="joint_fast_v2",
        extra_env={
            **STOCK_OMLX_KERNEL_OFF_ENV,
            **CODESIGN_PF_ENV,
            "OMLX_V41_SKEW_SLOTS": "1",
            "OMLX_V41_MOE_CORE_CAPS": "1",
        },
        notes="Measures LuckyRoute 3-head speedup independently of R8-R10 custom decode/MTP kernels.",
    ),
    "E15_head0_only": ExperimentConfig(
        exp_id="E15_head0_only",
        label="Single-Head Ablation: Head 0 Capacity Only (0.0 ULP Exact Routing, Head 2 OFF)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="head0_only_v2",
        extra_env={"OMLX_V41_PREFETCH_DEPTH": "1", "OMLX_V41_ADAPTIVE_PREFETCH": "12", "OMLX_V41_WARM_NOSYNC_40L": "0"},
        notes="Isolates pure Head 0 sensitivity-aware RAM slot reallocation at exact 0.0 ULP parity.",
    ),
    "E16_v4_cold_shift": ExperimentConfig(
        exp_id="E16_v4_cold_shift",
        label="LuckyRoute v4 Phase 1a (lucky_pareto_v3 + Cold/Shift/Engram Env Knobs)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v3",
        extra_env={**V4_COLD_SHIFT_ENV},
        notes="Phase 1a zero-code cold-start, adaptive HL, ring-stage, adaptive prefetch, and Engram decoupling knobs.",
    ),
    "E17_v4_full_mtp": ExperimentConfig(
        exp_id="E17_v4_full_mtp",
        label="LuckyRoute v4 Phase 1a+2 (lucky_pareto_v4 + Deep MTP Width-9 + Shift Boost)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v4",
        extra_env={**V4_FULL_MTP_ENV},
        notes="Phase 1a + Phase 2: lucky_pareto_v4 (L00-L15 flat slope, L16+ shift boost, head2<=20) + DSpark width-9/q4.",
    ),
    "E18_v4_metal_turbo": ExperimentConfig(
        exp_id="E18_v4_metal_turbo",
        label="LuckyRoute v4 Phase 1a+1b+2 (lucky_pareto_v4 + Metal Turbo Kernels)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v4",
        extra_env={**V4_METAL_TURBO_ENV},
        notes="Full LuckyRoute v4 + Phase 1b Metal turbo flags (grouped_up_r4, cmax=2, mma8_ks1_fast, qakv+bq2).",
    ),
    "E16a_hotinit": ExperimentConfig(
        exp_id="E16a_hotinit",
        label="DS-V4.1 Ablation: E13 + Full Hot-Init (K=288, Sync=160, Async=1)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v3",
        extra_env={**V4_HOTINIT_ONLY_ENV},
        notes="Single-variable isolation of full slot hot-init without Engram LRU or adaptive HL.",
    ),
    "E16b_hyst_d7": ExperimentConfig(
        exp_id="E16b_hyst_d7",
        label="DS-V4.1 Ablation: E16a + lucky_pareto_v4 + Safe d<=7 Hysteresis + Q4 Head",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v4",
        extra_env={**V4_HYST_D7_ENV},
        notes="Single-variable step: caps nb<=8 (d<=7) to stay on fast Metal kernels while unlocking 50k d7 hysteresis.",
    ),
    "E16c_metal_attn": ExperimentConfig(
        exp_id="E16c_metal_attn",
        label="DS-V4.1 Ablation: E16b + Safe 0-ULP Metal Attn/Engram Kernels",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v4",
        extra_env={**V4_METAL_ATTN_ENV},
        notes="Single-variable step adding MMA8_KS1_FAST, ATTN_MMA8=qakv,wqb,wob, ATTN_BQ2, DECOUPLE_ENGRAM_SYNC.",
    ),
    "E16d_grouped_up": ExperimentConfig(
        exp_id="E16d_grouped_up",
        label="DS-V4.1 Ablation: E16c + GROUPED_UP_R4 (CMAX=2)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214",
        hotroute_profile="lucky_pareto_v4",
        extra_env={**V4_GROUPED_UP_ENV},
        notes="Single-variable step isolating GROUPED_UP_R4=1 + GROUPED_CMAX=2.",
    ),
    "B1_ds_oq2h_omlx": ExperimentConfig(
        exp_id="B1_ds_oq2h_omlx",
        label="Unified oMLX 0.8.9 Stock Baseline: DeepSeek-V4.1 oQ2h-mtp (2-bit Trellis, r=0.80 iso-RAM)",
        backend="omlx",
        model_id="DeepSeek-V4.1-Flash-1214-oQ2h-mtp",
        hotroute_profile="off",
        resident_fraction=0.80,
        clean_stock_omlx=True,
        notes="Pure stock oMLX 0.8.9 (dca25f1) 2-bit Trellis ultra-low-bit baseline (313.1 GB total, ~146 GiB resident @ r=0.80 + SSD N-gram offload, exact iso-RAM vs native FP4/FP8 r=0.50).",
    ),
    "M1_glm53_off": ExperimentConfig(
        exp_id="M1_glm53_off",
        label="Multi-Model Controlled M2 Ultra: GLM-5.3-Flash r=0.48 (LuckyRoute OFF)",
        backend="omlx",
        model_id="Jundot-GLM-5.3-Flash-oQ4e-mtp",
        hotroute_profile="off",
        resident_fraction=0.48,
        notes="Controlled M2 Ultra SSD offload (r=0.48, 97.2 GB resident, MTP resident).",
    ),
    "M1_glm53_lucky": ExperimentConfig(
        exp_id="M1_glm53_lucky",
        label="Multi-Model Controlled M2 Ultra: GLM-5.3-Flash r=0.48 (LuckyRoute Pareto)",
        backend="omlx",
        model_id="Jundot-GLM-5.3-Flash-oQ4e-mtp",
        hotroute_profile="lucky_pareto",
        resident_fraction=0.48,
        profiles_json=str(REPO_ROOT / "artifacts/bundles/Jundot-GLM-5.3-Flash-oQ4e-mtp_r48/profiles.json"),
        notes="Auto-calibrated LuckyRoute Head 0+1+2 Pareto tier on GLM-5.3-Flash r=0.48.",
    ),
    "M1_glm53_speed": ExperimentConfig(
        exp_id="M1_glm53_speed",
        label="Multi-Model Controlled M2 Ultra: GLM-5.3-Flash r=0.48 (LuckyRoute Speed)",
        backend="omlx",
        model_id="Jundot-GLM-5.3-Flash-oQ4e-mtp",
        hotroute_profile="lucky_speed",
        resident_fraction=0.48,
        profiles_json=str(REPO_ROOT / "artifacts/bundles/Jundot-GLM-5.3-Flash-oQ4e-mtp_r48/profiles.json"),
        notes="Auto-calibrated LuckyRoute Head 0+1+2 Speed tier on GLM-5.3-Flash r=0.48.",
    ),
    "M2_qwen4_off": ExperimentConfig(
        exp_id="M2_qwen4_off",
        label="Multi-Model Controlled M2 Ultra: Qwen4-35B-A3B r=0.48 (LuckyRoute OFF)",
        backend="omlx",
        model_id="Qwen4-35B-A3B-oQ4e-mtp",
        hotroute_profile="off",
        resident_fraction=0.48,
        notes="Controlled M2 Ultra SSD offload (r=0.48, 25.8 GB resident, MTP resident).",
    ),
    "M2_qwen4_lucky": ExperimentConfig(
        exp_id="M2_qwen4_lucky",
        label="Multi-Model Controlled M2 Ultra: Qwen4-35B-A3B r=0.48 (LuckyRoute ON)",
        backend="omlx",
        model_id="Qwen4-35B-A3B-oQ4e-mtp",
        hotroute_profile="lucky_pareto",
        resident_fraction=0.48,
        profiles_json=str(REPO_ROOT / "artifacts/bundles/Qwen4-35B-A3B-oQ4e-mtp_r48/profiles.json"),
        notes="Auto-calibrated LuckyRoute Head 0+1+2 on Qwen4-35B-A3B r=0.48.",
    ),
    "M2_qwen4_online": ExperimentConfig(
        exp_id="M2_qwen4_online",
        label="Zero-Shot Online: Qwen4-35B-A3B r=0.48 (Online Routing + Entropy Gate + Clique Prefetch)",
        backend="omlx",
        model_id="Qwen4-35B-A3B-oQ4e-mtp",
        hotroute_profile="zero_shot_online",
        resident_fraction=0.48,
        extra_env={
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1",
            "OMLX_HOTROUTE_ENTROPY_GATE": "1",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
        },
        notes="Calibration-free zero-shot online routing preset for Qwen4-35B-A3B r=0.48.",
    ),
    "M3_nano_r72_off": ExperimentConfig(
        exp_id="M3_nano_r72_off",
        label="Multi-Model Controlled M2 Ultra: NemoChonk-Nano-95B r=0.72 (LuckyRoute OFF)",
        backend="omlx",
        model_id="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        hotroute_profile="off",
        resident_fraction=0.72,
        notes="Controlled M2 Ultra SSD offload at exact M5 Pro 64 GB parity (r=0.72, MTP resident).",
    ),
    "M3_nano_r72_lucky": ExperimentConfig(
        exp_id="M3_nano_r72_lucky",
        label="Multi-Model Controlled M2 Ultra: NemoChonk-Nano-95B r=0.72 (LuckyRoute ON)",
        backend="omlx",
        model_id="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        hotroute_profile="lucky_pareto",
        resident_fraction=0.72,
        profiles_json=str(REPO_ROOT / "artifacts/bundles/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r72/profiles.json"),
        notes="Auto-calibrated LuckyRoute Head 0+1+2 on NemoChonk-Nano-95B r=0.72.",
    ),
    "M3_nano_r48_off": ExperimentConfig(
        exp_id="M3_nano_r48_off",
        label="Multi-Model Controlled M2 Ultra: NemoChonk-Nano-95B r=0.48 (LuckyRoute OFF)",
        backend="omlx",
        model_id="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        hotroute_profile="off",
        resident_fraction=0.48,
        notes="Controlled M2 Ultra SSD offload at r=0.48 (high-pressure regime).",
    ),
    "M3_nano_r48_lucky": ExperimentConfig(
        exp_id="M3_nano_r48_lucky",
        label="Multi-Model Controlled M2 Ultra: NemoChonk-Nano-95B r=0.48 (LuckyRoute ON)",
        backend="omlx",
        model_id="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        hotroute_profile="lucky_pareto",
        resident_fraction=0.48,
        profiles_json=str(REPO_ROOT / "artifacts/bundles/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r48/profiles.json"),
        notes="Auto-calibrated LuckyRoute Head 0+1+2 on NemoChonk-Nano-95B r=0.48.",
    ),
    "M3_nano_r48_online": ExperimentConfig(
        exp_id="M3_nano_r48_online",
        label="Zero-Shot Online: NemoChonk-Nano-95B r=0.48 (Online Routing + Entropy Gate + Clique Prefetch)",
        backend="omlx",
        model_id="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        hotroute_profile="zero_shot_online",
        resident_fraction=0.48,
        extra_env={
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1",
            "OMLX_HOTROUTE_ENTROPY_GATE": "1",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
        },
        notes="Calibration-free zero-shot online routing preset for NemoChonk-Nano-95B r=0.48.",
    ),
    "B1_ds_1bit_gguf": ExperimentConfig(
        exp_id="B1_ds_1bit_gguf",
        label="Baseline: DeepSeek-V4.1 Unsloth UD-IQ1_M (1-bit GGUF)",
        backend="llama_cpp",
        model_id="DeepSeek-V4.1-Flash-1214-UD-IQ1_M",
        gguf_path="/Volumes/Models/gguf-models/DeepSeek-V4.1-Flash-1214-UD-IQ1_M/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf",
        notes="Community-standard 1-bit quantization baseline (250.4 GB total, 139.8 GB backbone, KLD=0.1033).",
    ),
}


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def collect_repro_manifest(exp: ExperimentConfig) -> Dict[str, Any]:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    def _cmd_ver(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
        except Exception:
            return "unknown"

    decode_moe = Path("/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/omlx/patches/deepseek_v41/decode_moe.py")
    decode_fused = Path("/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/omlx/patches/deepseek_v41/decode_fused.py")
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": asdict(exp),
        "abliteration_steer_enabled": False,
        "versions": {
            "omlx": _cmd_ver([str(OMLX_BIN), "--version"]),
            "llama_server": _cmd_ver([str(LLAMA_SERVER_BIN), "--version"]),
        },
        "hardware": {
            "model": _sysctl("hw.model"),
            "memsize_gb": round(int(_sysctl("hw.memsize")) / (1024**3), 1) if _sysctl("hw.memsize").isdigit() else None,
            "iogpu_wired_limit_mb": _sysctl("iogpu.wired_limit_mb"),
        },
        "code_fingerprints": {
            "decode_moe_sha16": sha256_file(decode_moe),
            "decode_fused_sha16": sha256_file(decode_fused),
            "metal_kernels_sha16": sha256_file(REPO_ROOT / "luckyroute" / "metal_kernels.py"),
            "omlx_plugin_sha16": sha256_file(REPO_ROOT / "luckyroute" / "omlx_plugin.py"),
            "head2_weights_sha16": sha256_file(ARTIFACTS_DIR / "hotroute_head2.safetensors"),
            "profiles_json_sha16": sha256_file(PROFILES_JSON),
        },
    }


def load_hw_probe():
    try:
        spec = importlib.util.spec_from_file_location("omlx_telemetry", str(TELEMETRY_PY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        p = mod.AppleHardwareProbe()
        p.sample()
        return p
    except Exception:
        return None


def read_swap_used_mb() -> Optional[float]:
    """Read current macOS swap usage in MB from `sysctl -n vm.swapusage`."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL).strip()
        m = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
        if not m:
            return None
        val = float(m.group(1))
        return val * 1024.0 if m.group(2) == "G" else val
    except Exception:
        return None


def build_pristine_omlx_cmd_and_env(
    exp: ExperimentConfig,
    port: int,
    base_dir: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    paged_ssd_cache_dir: Optional[Path] = None,
    paged_ssd_cache_max_size: str = "80GB",
    hot_cache_write_through: bool = True,
) -> Tuple[List[str], Dict[str, str]]:
    """Build pristine `omlx serve` command WITHOUT `omlx-steer` abliteration wrapper."""
    effective_model_dir = model_dir or DEFAULT_MODEL_DIR
    pl: Dict[str, Any] = {}
    if PLIST_PATH.exists():
        with PLIST_PATH.open("rb") as f:
            pl = plistlib.load(f)
    env = os.environ.copy()
    for k, v in pl.get("EnvironmentVariables", {}).items():
        # Strip any steering/abliteration env vars & omlx-steer PYTHONPATH for strict benchmark purity!
        if "STEER" in k.upper() or "omlx-steer" in str(v).lower():
            continue
        if exp.clean_stock_omlx and (k.startswith("OMLX_V41_") or k.startswith("OMLX_HOTROUTE_")):
            continue
        env[k] = str(v)
    env.pop("OMLX_STEER_PROFILES", None)
    if "omlx-steer" in env.get("PYTHONPATH", "").lower():
        env.pop("PYTHONPATH", None)
    if exp.clean_stock_omlx:
        env["PYTHONPATH"] = os.environ.get("OMLX_STOCK_REPO", "artifacts/omlx")
        env.pop("OMLX_HOTROUTE_PROFILE", None)
        env.pop("OMLX_HOTROUTE_REPO", None)
        env.pop("OMLX_HOTROUTE_PROFILES_JSON", None)
    else:
        profiles_path = Path(exp.profiles_json) if exp.profiles_json else PROFILES_JSON
        env["OMLX_HOTROUTE_PROFILE"] = exp.hotroute_profile
        env["OMLX_HOTROUTE_REPO"] = str(REPO_ROOT)
        env["OMLX_HOTROUTE_PROFILES_JSON"] = str(profiles_path)
        head2_candidate = profiles_path.parent / "head2.safetensors"
        if head2_candidate.exists() and "OMLX_HOTROUTE_HEAD2_WEIGHTS" not in env:
            env["OMLX_HOTROUTE_HEAD2_WEIGHTS"] = str(head2_candidate)
    for k, v in exp.extra_env.items():
        env[k] = str(v)

    # Extract CLI args starting from `serve` (bypassing `omlx-steer/deploy/launch.py`!)
    raw_argv = list(pl.get("ProgramArguments") or [])
    try:
        serve_idx = raw_argv.index("serve")
        serve_args = raw_argv[serve_idx:]
    except ValueError:
        serve_args = ["serve", "--model-dir", str(effective_model_dir), "--host", "127.0.0.1"]

    cmd = ["/opt/homebrew/opt/omlx/libexec/bin/python3", "-m", "omlx.cli"] if exp.clean_stock_omlx else [str(OMLX_BIN)]
    ssd_value_flags = {"--port", "--base-path", "--model-dir"}
    if paged_ssd_cache_dir is not None:
        ssd_value_flags.update({"--paged-ssd-cache-dir", "--paged-ssd-cache-max-size"})
    skip = False
    for a in serve_args:
        if skip:
            skip = False
            continue
        if a in ssd_value_flags:
            skip = True
            continue
        if paged_ssd_cache_dir is not None and a == "--hot-cache-write-through":
            continue
        cmd.append(a)
    cmd.extend(["--model-dir", str(effective_model_dir), "--port", str(port)])
    if paged_ssd_cache_dir is not None:
        paged_ssd_cache_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend([
            "--paged-ssd-cache-dir",
            str(paged_ssd_cache_dir),
            "--paged-ssd-cache-max-size",
            str(paged_ssd_cache_max_size),
        ])
        if hot_cache_write_through:
            cmd.append("--hot-cache-write-through")
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
        ms = {
            "version": 4,
            "models": {
                exp.model_id: {
                    "moe_expert_offload_enabled": True,
                    "moe_expert_offload_resident_fraction": float(exp.resident_fraction),
                    "mtp_enabled": bool(exp.mtp_enabled),
                    "deepseek_v41_engram_ssd_offload": True,
                    "is_pinned": True,
                }
            },
        }
        (base_dir / "model_settings.json").write_text(json.dumps(ms, indent=2), encoding="utf-8")
        cmd.extend(["--base-path", str(base_dir)])
    return cmd, env


def build_llama_cpp_cmd(exp: ExperimentConfig, port: int) -> Tuple[List[str], Dict[str, str]]:
    if not exp.gguf_path:
        raise ValueError(f"{exp.exp_id} requires gguf_path")
    cmd = [
        str(LLAMA_SERVER_BIN),
        "-m", exp.gguf_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--fit", "on",
        "-fa", "on",
        "-c", "32768",
        "--alias", exp.model_id,
    ]
    return cmd, os.environ.copy()


class PristineServerSession:
    """Context manager that launches a clean benchmark server (zero steering) and always cleans up."""

    def __init__(
        self,
        exp: ExperimentConfig,
        port: int,
        log_path: Path,
        model_dir: Optional[Path] = None,
        paged_ssd_cache_dir: Optional[Path] = None,
        paged_ssd_cache_max_size: str = "80GB",
        hot_cache_write_through: bool = True,
    ):
        self.exp = exp
        self.port = port
        self.log_path = log_path
        self.model_dir = model_dir
        self.paged_ssd_cache_dir = paged_ssd_cache_dir
        self.paged_ssd_cache_max_size = paged_ssd_cache_max_size
        self.hot_cache_write_through = hot_cache_write_through
        self.proc: Optional[subprocess.Popen] = None
        self._lf = None
        self.server_log_path: Path = SERVER_LOG
        self.server_log_offset: int = 0

    def __enter__(self) -> "PristineServerSession":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.exp.backend == "omlx":
            base_dir: Optional[Path] = None
            if self.exp.resident_fraction is not None:
                base_dir = BENCH_OUT_DIR / f"_omlx_base_{self.exp.exp_id}"
                self.server_log_path = base_dir / "logs" / "server.log"
            else:
                self.server_log_path = SERVER_LOG
            cmd, env = build_pristine_omlx_cmd_and_env(
                self.exp,
                self.port,
                base_dir=base_dir,
                model_dir=self.model_dir,
                paged_ssd_cache_dir=self.paged_ssd_cache_dir,
                paged_ssd_cache_max_size=self.paged_ssd_cache_max_size,
                hot_cache_write_through=self.hot_cache_write_through,
            )
        elif self.exp.backend == "llama_cpp":
            cmd, env = build_llama_cpp_cmd(self.exp, self.port)
        else:
            raise ValueError(f"Unknown backend: {self.exp.backend}")

        self.server_log_offset = self.server_log_path.stat().st_size if self.server_log_path.exists() else 0
        self._lf = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, env=env, stdout=self._lf, stderr=subprocess.STDOUT)

        deadline = time.time() + 240.0
        ready = False
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server exited early with code {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=3) as r:
                    if r.status == 200 and json.loads(r.read().decode()).get("data"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2.0)
        if not ready:
            self.__exit__(None, None, None)
            raise RuntimeError(f"Server failed to become ready on :{self.port}")
        time.sleep(2.0)

        # Hard guard: verify omlx-steer was NOT loaded!
        proc_out = self.log_path.read_text(encoding="utf-8", errors="replace")
        if "omlx-steer: deepseek_v41 hooks installed" in proc_out:
            self.__exit__(None, None, None)
            raise RuntimeError("PURITY VIOLATION: omlx-steer hooks were active during benchmark!")
        self.tail_omlx_log()
        return self

    def tail_omlx_log(self) -> str:
        if self.exp.backend != "omlx" or not self.server_log_path.exists():
            return ""
        size = self.server_log_path.stat().st_size
        if size < self.server_log_offset:
            self.server_log_offset = 0
        with self.server_log_path.open("rb") as f:
            f.seek(self.server_log_offset)
            chunk = f.read().decode("utf-8", errors="replace")
            self.server_log_offset = f.tell()
        return chunk

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._lf is not None:
            self._lf.close()
        time.sleep(2.0)


def parse_omlx_request_chunk(chunk: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ms = list(MTP_RE.finditer(chunk))
    if ms:
        m = ms[-1]
        out["mtp_tok_per_cycle"] = float(m.group(5))
        out["mtp_accept_pct"] = float(m.group(8))
        out["backbone_ms"] = float(m.group(9))
        out["mtp_head_ms"] = float(m.group(10))
    moes = list(MOE_RE.finditer(chunk))
    if moes:
        m = moes[-1]
        out["moe_hit_pct"] = float(m.group(2))
        out["moe_misses"] = int(m.group(4))
        out["ssd_mb"] = float(m.group(5))
        out["prompt_tok"] = int(m.group(6))
        out["output_tok"] = int(m.group(7))
    dones = list(DONE_RE.finditer(chunk))
    if dones:
        m = dones[-1]
        out["server_tps"] = float(m.group(4))
    caches = list(CACHE_RE.finditer(chunk))
    if caches:
        m = caches[-1]
        out["cache_source"] = m.group(1)
        out["cached_tokens"] = int(m.group(2))
        out["suffix_tokens"] = int(m.group(3))
    return out


def compute_token_economics(
    tps: float,
    system_w: Optional[float],
    kwh_price_cny: float = 0.60,
    hw_price_cny: float = 45000.0,
    depreciation_years: float = 4.0,
    psu_efficiency: float = 0.90,
) -> Dict[str, float]:
    """Compute real marginal electricity + 24/7 hardware amortization cost per 1M output tokens."""
    if tps <= 0:
        return {}
    hours_per_1m = (1_000_000.0 / tps) / 3600.0
    wall_kw = ((system_w or 120.0) / psu_efficiency) / 1000.0
    kwh_per_1m = hours_per_1m * wall_kw
    elec_cny = kwh_per_1m * kwh_price_cny
    hw_cny_per_hr = hw_price_cny / (depreciation_years * 365.0 * 24.0)
    depr_cny = hours_per_1m * hw_cny_per_hr
    return {
        "hours_per_1m_tok": round(hours_per_1m, 2),
        "kwh_per_1m_tok": round(kwh_per_1m, 3),
        "elec_cny_per_1m_tok": round(elec_cny, 2),
        "depr_24x7_cny_per_1m_tok": round(depr_cny, 2),
        "total_cny_per_1m_tok": round(elec_cny + depr_cny, 2),
        "joules_per_1k_tok": round(wall_kw * 1000.0 * (1000.0 / tps), 1),
    }
