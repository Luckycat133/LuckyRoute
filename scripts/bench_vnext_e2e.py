#!/usr/bin/env python3
"""End-to-end live M2 Ultra benchmark comparing Stock oMLX vs Optimized Kernels + LuckyRoute vNext.

Designed for `scripts/quiet_gpu_runner.sh` execution using an isolated standalone
`omlx serve` instance on port 18011 (never mutating `~/.omlx` or production Darkbloom).

Canonical Modes Compared
------------------------
  1. ``stock_omlx_089``:
     Unmodified upstream oMLX 0.8.9 baseline (exact routing, stock kernels).
  2. ``lossless_kernels_only``:
     Optimized lossless oMLX kernels with LuckyRoute explicitly disabled.
  3. ``kernels_plus_luckyroute_calibrated``:
     Optimized oMLX kernels + offline-calibrated LuckyRoute profile
     (``lucky_pareto_v4`` on DeepSeek-V4.1, ``lucky_pareto`` on multi-model bundles).
  4. ``kernels_plus_luckyroute_entropy_clique``:
     Optimized oMLX kernels + calibrated profile + Token-Adaptive Entropy Gating
     (``OMLX_HOTROUTE_ENTROPY_GATE=1``) + Cross-Layer Co-Activation Clique Prefetch
     (``OMLX_HOTROUTE_CLIQUE_PREFETCH=1``).
  5. ``kernels_plus_luckyroute_zero_shot_online``:
     Optimized oMLX kernels + Zero-Calibration Online Self-Calibrating LuckyRoute
     (``OMLX_HOTROUTE_ZERO_SHOT_ONLINE=1``, zero offline calibration pass).

Usage
-----
  # Dry-run plan + manifest check (pure CPU, zero GPU execution):
  python3 scripts/bench_vnext_e2e.py --dry-run

  # Live quiet-window M2 Ultra benchmark on DeepSeek-V4.1:
  ./scripts/quiet_gpu_runner.sh -- \\
    /opt/homebrew/opt/omlx/libexec/bin/python3 scripts/bench_vnext_e2e.py \\
    --models DeepSeek-V4.1-Flash-1214 \\
    --kernels-repo /path/to/optimized-omlx-checkout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON_BIN = "/opt/homebrew/opt/omlx/libexec/bin/python3"
DEFAULT_MODEL_DIR = "/Volumes/Models/omlx-models"
DEFAULT_STOCK_REPO = os.environ.get(
    "OMLX_STOCK_REPO", "artifacts/omlx"
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "results"
DEFAULT_PORT = 18011

CANONICAL_MODES: Tuple[str, ...] = (
    "stock_omlx_089",
    "lossless_kernels_only",
    "kernels_plus_luckyroute_calibrated",
    "kernels_plus_luckyroute_entropy_clique",
    "kernels_plus_luckyroute_elastic_k",
    "kernels_plus_luckyroute_zero_shot_online",
)

# Server log regexes matching oMLX runtime telemetry lines
MTP_LOG_RE = re.compile(
    r"MTP\[(\d+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+"
    r"accept=(\d+)/(\d+)\s+\(([\d.]+)%\)(?:.*?timing\[backbone=([\d.]+)ms\s+mtp=([\d.]+)ms)?"
)
MOE_LOG_RE = re.compile(
    r"MoE offload:\s+request=(\S+)\s+hit_rate=([\d.]+)%\s+hits=(\d+)\s+misses=(\d+)\s+"
    r"fetched=([\d.]+)\s+MB"
)
CHAT_DONE_RE = re.compile(
    r"Chat completion:\s+model=([^,]+),\s+(\d+)\s+tokens\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+tok/s\)"
)
PREFIX_CACHE_RE = re.compile(
    r"Prefix cache restore for \S+:\s+source=(\S+)\s+cached=(\d+)\s+suffix=(\d+)"
)

CODE_SNIPPET = """\
class RingBufferCache:
    def __init__(self, capacity: int, block_size: int = 64):
        self.capacity = capacity
        self.block_size = block_size
        self.entries = {}
        self.order = []
        self.hits = 0
        self.misses = 0

    def lookup(self, key: str):
        if key in self.entries:
            self.hits += 1
            self.order.remove(key)
            self.order.append(key)
            return self.entries[key]
        self.misses += 1
        return None

    def insert(self, key: str, value: bytes):
        if key in self.entries:
            self.entries[key] = value
            self.order.remove(key)
            self.order.append(key)
            return
        while len(self.order) >= self.capacity:
            oldest = self.order.pop(0)
            del self.entries[oldest]
        self.entries[key] = value
        self.order.append(key)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
"""

LONG_CONTEXT_PREFIX = "\n".join(
    [
        f"# Module shard {i}: systems specification for prefix-cached decode evaluation\n"
        + CODE_SNIPPET.replace("RingBufferCache", f"RingBufferCacheShard{i}")
        for i in range(10)
    ]
)


@dataclass(frozen=True)
class BenchmarkPrompt:
    name: str
    content: str
    max_tokens: int
    measured: bool = True


DEFAULT_PROMPTS: Tuple[BenchmarkPrompt, ...] = (
    BenchmarkPrompt(
        name="warmup",
        content="Reply with the single word OK.",
        max_tokens=16,
        measured=False,
    ),
    BenchmarkPrompt(
        name="coding_algorithm",
        content=(
            "Implement a thread-safe O(1) LRU Cache in Python using a custom doubly-linked list "
            "(without OrderedDict) supporting get, put, delete, and hit_rate(). Output clean Python code only."
        ),
        max_tokens=220,
        measured=True,
    ),
    BenchmarkPrompt(
        name="code_edit_burst",
        content=(
            "Copy the exact Python class below verbatim, changing ONLY `hit_rate` to return "
            "`(rate, hits, misses)` as a 3-tuple and adding a one-line docstring to `lookup`. "
            "Output only the full Python code:\n\n```python\n"
            + CODE_SNIPPET
            + "```"
        ),
        max_tokens=240,
        measured=True,
    ),
    BenchmarkPrompt(
        name="reasoning_systems",
        content=(
            "Explain in 4 concise technical bullet points why SSD-offloaded Mixture-of-Experts "
            "models experience I/O bandwidth amplification under multi-token speculative verification "
            "when cold miss rates exceed 5%, and how batch-union routing with token-adaptive entropy "
            "gating mitigates it without mutating weights."
        ),
        max_tokens=220,
        measured=True,
    ),
    BenchmarkPrompt(
        name="prefix_prime",
        content=(
            "Read the following codebase carefully and reply with READY:\n\n"
            + LONG_CONTEXT_PREFIX
            + "\n\nReply with READY."
        ),
        max_tokens=16,
        measured=False,
    ),
    BenchmarkPrompt(
        name="prefix_cached_query",
        content=(
            "Read the following codebase carefully and reply with READY:\n\n"
            + LONG_CONTEXT_PREFIX
            + "\n\nWhich method updates self.hits and what is its worst-case time complexity due to `order.remove`? "
            "Answer concisely in two sentences."
        ),
        max_tokens=96,
        measured=True,
    ),
)


@dataclass(frozen=True)
class ModelBenchSpec:
    name: str
    family: str
    offload_enabled: bool
    resident_fraction: float
    engram_ssd_offload: bool
    calibrated_profile: str
    profiles_json_rel: Optional[str] = None


DEFAULT_MODEL_SPECS: Tuple[ModelBenchSpec, ...] = (
    ModelBenchSpec(
        name="DeepSeek-V4.1-Flash-1214",
        family="deepseek_v41",
        offload_enabled=True,
        resident_fraction=0.48,
        engram_ssd_offload=True,
        calibrated_profile="lucky_pareto_v4",
        profiles_json_rel="artifacts/deepseek_v41_profiles_v2.json",
    ),
    ModelBenchSpec(
        name="Jundot-GLM-5.3-Flash-oQ4e-mtp",
        family="glm5_next",
        offload_enabled=True,
        resident_fraction=0.48,
        engram_ssd_offload=False,
        calibrated_profile="lucky_pareto",
        profiles_json_rel="artifacts/bundles/Jundot-GLM-5.3-Flash-oQ4e-mtp_r48/profiles.json",
    ),
    ModelBenchSpec(
        name="NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        family="mistral_large5",
        offload_enabled=True,
        resident_fraction=0.48,
        engram_ssd_offload=False,
        calibrated_profile="lucky_pareto",
        profiles_json_rel="artifacts/bundles/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r48/profiles.json",
    ),
    ModelBenchSpec(
        name="Qwen4-35B-A3B-oQ4e-mtp",
        family="qwen4_moe",
        offload_enabled=True,
        resident_fraction=0.48,
        engram_ssd_offload=False,
        calibrated_profile="lucky_pareto",
        profiles_json_rel="artifacts/bundles/Qwen4-35B-A3B-oQ4e-mtp_r48/profiles.json",
    ),
)


@dataclass(frozen=True)
class ModeExecutionPlan:
    mode: str
    description: str
    omlx_repo: Optional[str]
    env_overrides: Dict[str, str] = field(default_factory=dict)


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def git_repo_metadata(repo_path: Optional[str]) -> Dict[str, Any]:
    if not repo_path:
        return {"path": None, "status": "installed_package"}
    p = Path(repo_path)
    if not p.exists():
        return {"path": str(p), "status": "missing"}
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(p), "branch", "--show-current"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(p), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"path": str(p), "commit": sha, "branch": branch, "dirty": dirty}
    except Exception:
        return {"path": str(p), "status": "non_git_dir"}


def collect_hardware_metadata() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
    }
    if sys.platform == "darwin":
        for key, sysctl_name in (
            ("cpu_brand", "machdep.cpu.brand_string"),
            ("memory_bytes", "hw.memsize"),
            ("logical_cores", "hw.logicalcpu"),
        ):
            try:
                val = subprocess.check_output(
                    ["sysctl", "-n", sysctl_name], text=True, stderr=subprocess.DEVNULL
                ).strip()
                meta[key] = int(val) if val.isdigit() else val
            except Exception:
                pass
    return meta


def build_reproducibility_manifest(
    stock_repo: Optional[str],
    kernels_repo: Optional[str],
    luckyroute_repo: Path,
    selected_models: Sequence[ModelBenchSpec],
    selected_modes: Sequence[str],
    port: int,
) -> Dict[str, Any]:
    """Assemble an exact reproducibility manifest with repo SHAs and source file digests."""
    key_files = {
        "omlx_plugin_sha16": luckyroute_repo / "luckyroute" / "omlx_plugin.py",
        "dynamic_router_sha16": luckyroute_repo / "luckyroute" / "dynamic_router.py",
        "online_luckyroute_sha16": luckyroute_repo / "luckyroute" / "online_luckyroute.py",
        "unified_engine_sha16": luckyroute_repo / "luckyroute" / "unified_engine.py",
        "metal_kernels_sha16": luckyroute_repo / "luckyroute" / "metal_kernels.py",
    }
    file_digests = {k: sha256_file(v) for k, v in key_files.items()}
    profile_digests: Dict[str, Optional[str]] = {}
    for m in selected_models:
        if m.profiles_json_rel:
            profile_digests[m.name] = sha256_file(luckyroute_repo / m.profiles_json_rel)

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": int(port),
        "hardware": collect_hardware_metadata(),
        "repos": {
            "stock_omlx": git_repo_metadata(stock_repo),
            "optimized_kernels_omlx": git_repo_metadata(kernels_repo),
            "luckyroute": git_repo_metadata(str(luckyroute_repo)),
        },
        "source_digests": file_digests,
        "profile_digests": profile_digests,
        "models": [asdict(m) for m in selected_models],
        "modes": list(selected_modes),
    }


def safe_hot_init_k(resident_fraction: float, num_experts: int = 384, cap: int = 288, margin: int = 8) -> int:
    return min(int(cap), max(0, int(num_experts * float(resident_fraction)) - int(margin)))


def parse_macos_swap_usage(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    out: Dict[str, Any] = {"total_mb": None, "used_mb": None, "free_mb": None, "raw": text}
    for key, field in (("total", "total_mb"), ("used", "used_mb"), ("free", "free_mb")):
        m = re.search(rf"\b{key}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([MG])?", text, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "M").upper()
            out[field] = val * 1024.0 if unit == "G" else val
    return out


def read_macos_swap_usage() -> Dict[str, Any]:
    empty = {"total_mb": None, "used_mb": None, "free_mb": None, "raw": ""}
    if sys.platform != "darwin":
        return empty
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode != 0:
            return empty
        return parse_macos_swap_usage(proc.stdout)
    except Exception:
        return empty


FULL_STACK_V41_ENV: Dict[str, str] = {
    "OMLX_V41_PREFETCH_DEPTH": "2",
    "OMLX_V41_WARM_NOSYNC_40L": "0",
    "OMLX_V41_ADAPTIVE_PREFETCH": "64",
    "OMLX_V41_ADAPTIVE_PREFETCH_L2": "6",
    "OMLX_V41_PREFETCH_MIN_SCORE": "0.50",
    "OMLX_V41_PREFETCH_MIN_SCORE_L2": "0.55",
    "OMLX_V41_PREFETCH_MAX": "4",
    "OMLX_V41_PREFETCH_L2_MAX": "3",
    "OMLX_V41_DIRECT_SLOT_MIN_SCORE": "0.75",
    "OMLX_V41_HOT_INIT_K": "288",
    "OMLX_V41_HOT_INIT_SYNC_K": "160",
    "OMLX_V41_HOT_INIT_ASYNC": "0",
    "OMLX_V41_WARM_HYSTERESIS": "1",
    "OMLX_V41_DSPARK_MAX_WIDTH": "7",
    "OMLX_V41_WARM_D7_DEPTH": "7",
    "OMLX_V41_CONF_HEAD_BASE": "0.05",
    "OMLX_V41_CONF_HEAD_MIN": "0.045",
    "OMLX_V41_CONF_CUT_BASE": "0.05",
    "OMLX_V41_CONF_CUT_MIN": "0.045",
    "OMLX_V41_DSPARK_HEAD_QBITS": "4",
}


def build_mode_plan(
    mode: str,
    model_spec: ModelBenchSpec,
    stock_repo: Optional[str],
    kernels_repo: Optional[str],
    luckyroute_repo: Path,
    full_stack: bool = False,
) -> ModeExecutionPlan:
    """Construct exact server repository and environment overrides for a canonical mode."""
    profiles_json = (
        str((luckyroute_repo / model_spec.profiles_json_rel).resolve())
        if model_spec.profiles_json_rel
        else ""
    )
    extra_fs = (
        {str(k): str(v) for k, v in FULL_STACK_V41_ENV.items()}
        if (full_stack and model_spec.family == "deepseek_v41")
        else {}
    )
    if extra_fs:
        k_cap = safe_hot_init_k(model_spec.resident_fraction)
        extra_fs["OMLX_V41_HOT_INIT_K"] = str(k_cap)
        extra_fs["OMLX_V41_HOT_INIT_SYNC_K"] = str(min(160, k_cap))
    base_off_env = {
        "OMLX_HOTROUTE_PROFILE": "off",
        "OMLX_HOTROUTE_ENTROPY_GATE": "0",
        "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
        "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
        "OMLX_V41_PREFETCH_DEPTH": "1",
    }

    if mode == "stock_omlx_089":
        return ModeExecutionPlan(
            mode=mode,
            description="Stock oMLX 0.8.9 baseline (exact routing, unoptimized kernels)",
            omlx_repo=stock_repo,
            env_overrides=base_off_env,
        )

    if mode == "lossless_kernels_only":
        env = dict(base_off_env)
        env.update(extra_fs)
        return ModeExecutionPlan(
            mode=mode,
            description="Optimized lossless oMLX kernels only (LuckyRoute disabled)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "kernels_plus_luckyroute_calibrated":
        env = {
            **extra_fs,
            "OMLX_HOTROUTE_REPO": str(luckyroute_repo.resolve()),
            "OMLX_HOTROUTE_PROFILE": model_spec.calibrated_profile,
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_V41_PREFETCH_DEPTH": "2",
        }
        if profiles_json:
            env["OMLX_HOTROUTE_PROFILES_JSON"] = profiles_json
        return ModeExecutionPlan(
            mode=mode,
            description=f"Optimized kernels + calibrated LuckyRoute ({model_spec.calibrated_profile})",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "kernels_plus_luckyroute_entropy_clique":
        env = {
            **extra_fs,
            "OMLX_HOTROUTE_REPO": str(luckyroute_repo.resolve()),
            "OMLX_HOTROUTE_PROFILE": model_spec.calibrated_profile,
            "OMLX_HOTROUTE_ENTROPY_GATE": "1",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
            "OMLX_V41_PREFETCH_DEPTH": "2",
        }
        if profiles_json:
            env["OMLX_HOTROUTE_PROFILES_JSON"] = profiles_json
        return ModeExecutionPlan(
            mode=mode,
            description="Optimized kernels + LuckyRoute vNext (Entropy-Gated + Co-Activation Clique Prefetch)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "kernels_plus_luckyroute_elastic_k":
        env = {
            **extra_fs,
            "OMLX_HOTROUTE_REPO": str(luckyroute_repo.resolve()),
            "OMLX_HOTROUTE_PROFILE": model_spec.calibrated_profile,
            "OMLX_HOTROUTE_ENTROPY_GATE": "0",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "0",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "0",
            "OMLX_HOTROUTE_ELASTIC_K": "1",
            "OMLX_V41_PREFETCH_DEPTH": "2",
        }
        if profiles_json:
            env["OMLX_HOTROUTE_PROFILES_JSON"] = profiles_json
        return ModeExecutionPlan(
            mode=mode,
            description="Optimized kernels + LuckyRoute 3-Action Elastic-K (Fetch/Sub/Drop Metal kernel)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    if mode == "kernels_plus_luckyroute_zero_shot_online":
        # Zero offline calibration: no profile JSON or Head-2 weights required!
        env = {
            **extra_fs,
            "OMLX_HOTROUTE_REPO": str(luckyroute_repo.resolve()),
            "OMLX_HOTROUTE_PROFILE": "zero_shot_online",
            "OMLX_HOTROUTE_ENTROPY_GATE": "1",
            "OMLX_HOTROUTE_ZERO_SHOT_ONLINE": "1",
            "OMLX_HOTROUTE_CLIQUE_PREFETCH": "1",
            "OMLX_V41_PREFETCH_DEPTH": "2",
        }
        return ModeExecutionPlan(
            mode=mode,
            description="Optimized kernels + LuckyRoute Zero-Shot Online (0 offline calibration)",
            omlx_repo=kernels_repo,
            env_overrides=env,
        )

    raise ValueError(f"Unknown benchmark mode: {mode!r} (expected one of {CANONICAL_MODES})")


def sanitize_subprocess_env(
    plan: ModeExecutionPlan,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Strip stray LuckyRoute/oMLX tuning variables and apply exact mode env overrides."""
    env = dict(os.environ if base_env is None else base_env)
    for k in list(env.keys()):
        if (
            "STEER" in k.upper()
            or k.startswith("OMLX_HOTROUTE_")
            or k.startswith("OMLX_V41_")
        ):
            env.pop(k, None)
    if plan.omlx_repo:
        env["PYTHONPATH"] = plan.omlx_repo
    else:
        env.pop("PYTHONPATH", None)
    env["HF_HUB_OFFLINE"] = "1"
    env.update(plan.env_overrides)
    return env


def hot_start_payload():
    """Order each layer by native counts on the archived 10,240 training inputs.

    A fresh server base directory alone does not isolate oMLX's expert
    manifest. Never use the user's evolving hot list to initialize a trial.
    """
    import numpy as np
    with np.load(REPO_ROOT/"artifacts/verification_grid.npz", allow_pickle=False) as grid:
        counts = grid["train_counts"]
    if (counts.shape != (40, 384) or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or not np.all(counts.sum(axis=1) == 10240*6)):
        raise ValueError("invalid training counts for initial expert placement")
    order = np.argsort(-counts.astype(np.int64), axis=1, kind="stable")
    table = {f"language_model.layers.{lid}.ffn.experts": row.tolist() for lid, row in enumerate(order)}
    return json.dumps(table, sort_keys=True, separators=(",", ":")).encode()


def isolate_hot_start(env, directory, family):
    """Give the worker a private immutable seed, independent of launch order."""
    seed = Path(directory)/"initial_experts.json"
    raw = hot_start_payload() if family == "deepseek_v41" else b"{}"
    with seed.open("xb") as f:
        f.write(raw)
    env["OMLX_V41_HOT_MANIFEST"] = str(seed.resolve())
    env["OMLX_V41_HOT_SAVE"] = "0"
    return seed, raw


def parse_server_log_chunk(chunk: str) -> Dict[str, Any]:
    """Extract MTP tok/cycle, MoE RAM hit %, SSD MB read, prefix cache, and server tok/s."""
    out: Dict[str, Any] = {}
    mtp_hits = list(MTP_LOG_RE.finditer(chunk))
    if mtp_hits:
        m = mtp_hits[-1]
        out["mtp_tokens"] = int(m.group(3))
        out["mtp_cycles"] = int(m.group(4))
        out["mtp_tok_per_cycle"] = float(m.group(5))
        out["mtp_accept_pct"] = float(m.group(8))
        if m.group(9) is not None:
            out["backbone_ms"] = float(m.group(9))
        if m.group(10) is not None:
            out["mtp_ms"] = float(m.group(10))

    moe_hits = list(MOE_LOG_RE.finditer(chunk))
    if moe_hits:
        m = moe_hits[-1]
        out["moe_hit_pct"] = float(m.group(2))
        out["moe_hits"] = int(m.group(3))
        out["moe_misses"] = int(m.group(4))
        out["ssd_mb_read"] = float(m.group(5))

    done_hits = list(CHAT_DONE_RE.finditer(chunk))
    if done_hits:
        m = done_hits[-1]
        out["server_tokens"] = int(m.group(2))
        out["server_sec"] = float(m.group(3))
        out["server_tok_s"] = float(m.group(4))

    cache_hits = list(PREFIX_CACHE_RE.finditer(chunk))
    if cache_hits:
        m = cache_hits[-1]
        out["prefix_cache_source"] = m.group(1)
        out["prefix_cached_tokens"] = int(m.group(2))
        out["prefix_suffix_tokens"] = int(m.group(3))

    return out


def aggregate_mode_metrics(prompt_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate mean tok/s, TTFT, MTP t/cyc, MoE RAM hit %, and total SSD MB across measured prompts."""
    defaults = {p.name: p.measured for p in DEFAULT_PROMPTS}
    rows = [row for name, row in prompt_results.items()
            if row.get("measured", defaults.get(name, True))]

    def _mean(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 3) if vals else None

    tps_vals = [float(r.get("server_tok_s") or r.get("client_decode_tps") or 0.0) for r in rows]
    ttft_vals = [float(r["ttft_ms"]) for r in rows if "ttft_ms" in r]
    mtp_vals = [float(r["mtp_tok_per_cycle"]) for r in rows if "mtp_tok_per_cycle" in r]
    acc_vals = [float(r["mtp_accept_pct"]) for r in rows if "mtp_accept_pct" in r]
    hit_vals = [float(r["moe_hit_pct"]) for r in rows if "moe_hit_pct" in r]
    ssd_vals = [float(r["ssd_mb_read"]) for r in rows if "ssd_mb_read" in r]

    return {
        "n_measured_prompts": len(rows),
        "mean_tok_s": _mean(tps_vals),
        "mean_ttft_ms": _mean(ttft_vals),
        "mean_mtp_tok_per_cycle": _mean(mtp_vals),
        "mean_mtp_accept_pct": _mean(acc_vals),
        "mean_moe_hit_pct": _mean(hit_vals),
        "total_ssd_mb_read": round(sum(ssd_vals), 2) if ssd_vals else None,
        "mean_ssd_mb_per_prompt": _mean(ssd_vals),
    }


def format_markdown_table(report: Dict[str, Any]) -> str:
    """Render a clean publication-ready Markdown summary table from benchmark results."""
    lines: List[str] = [
        "# LuckyRoute vNext End-to-End M2 Ultra Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{report['manifest']['timestamp_utc']}`",
        f"- **Port**: `{report['manifest']['port']}`",
        f"- **LuckyRoute Commit**: `{report['manifest']['repos']['luckyroute'].get('commit', 'unknown')}`",
        f"- **Stock oMLX Commit**: `{report['manifest']['repos']['stock_omlx'].get('commit', 'unknown')}`",
        f"- **Optimized Kernels Commit**: `{report['manifest']['repos']['optimized_kernels_omlx'].get('commit', 'installed')}`",
        "",
    ]

    for model_name, model_data in (report.get("models") or {}).items():
        lines.extend(
            [
                f"## {model_name}",
                "",
                "| Mode | Mean tok/s | vs Stock | Mean TTFT (ms) | MTP t/cyc | MoE RAM Hit % | SSD Read (MB) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        modes_map = model_data.get("modes") or {}
        stock_tps = None
        if "stock_omlx_089" in modes_map:
            stock_tps = (modes_map["stock_omlx_089"].get("summary") or {}).get("mean_tok_s")

        for mode_name, mres in modes_map.items():
            s = mres.get("summary") or {}
            tps = s.get("mean_tok_s")
            ttft = s.get("mean_ttft_ms")
            mtp = s.get("mean_mtp_tok_per_cycle")
            hit = s.get("mean_moe_hit_pct")
            ssd = s.get("total_ssd_mb_read")

            speedup_str = (
                f"{tps / stock_tps:.2f}x"
                if (tps is not None and stock_tps and stock_tps > 0)
                else "-"
            )
            lines.append(
                f"| `{mode_name}` "
                f"| {f'{tps:.2f}' if tps is not None else '-'} "
                f"| {speedup_str} "
                f"| {f'{ttft:.1f}' if ttft is not None else '-'} "
                f"| {f'{mtp:.2f}' if mtp is not None else '-'} "
                f"| {f'{hit:.2f}%' if hit is not None else '-'} "
                f"| {f'{ssd:.1f}' if ssd is not None else '-'} |"
            )
        lines.append("")

    return "\n".join(lines)


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"omlx serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"omlx serve on port {port} did not become ready within {timeout_s}s")


def build_chat_completion_payload(
    model_name: str,
    prompt: str,
    max_tokens: int,
) -> Dict[str, Any]:
    """Build and validate an OpenAI-compatible chat completion payload."""
    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string")
    if not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    tokens = int(max_tokens)
    if tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def stream_chat_completion(
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 300.0,
    *,
    grade_response: Optional[Callable[[str, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    payload_dict = build_chat_completion_payload(model_name, prompt, max_tokens)
    body = json.dumps(payload_dict).encode("utf-8")
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    chunks: List[str] = []
    visible: List[str] = []
    finish = ""
    usage: Dict[str, Any] = {}
    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        raw_body = b""
        try:
            raw_body = exc.read(4096)
        except Exception:
            pass
        body_text = raw_body.decode("utf-8", errors="replace").strip()
        if len(body_text) > 512:
            body_text = body_text[:512] + "...(truncated)"
        meta = (
            f"model={payload_dict['model']!r} "
            f"prompt_chars={len(prompt)} "
            f"max_tokens={payload_dict['max_tokens']}"
        )
        msg = (
            f"Chat completion HTTPError {exc.code} on {url}: "
            f"body={body_text!r} ({meta})"
        )
        print(f"ERROR: {msg}", flush=True)
        raise RuntimeError(msg) from exc
    with resp_cm as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                if grade_response is not None:
                    raise ValueError("malformed scored stream")
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if grade_response is not None:
                    finish = choices[0].get("finish_reason") or finish
                    if delta.get("content"):
                        visible.append(delta["content"])
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t_start) * 1000.0
    total_s = t_end - t_start
    gen_s = max(1e-6, t_end - (t_first or t_start))
    comp_toks = int(usage.get("completion_tokens") or len(chunks))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    decode_tps = (
        max(0, comp_toks - 1) / gen_s
        if comp_toks > 1
        else comp_toks / max(1e-6, total_s)
    )
    full_text = "".join(chunks)
    if grade_response is not None:
        if not usage.get("completion_tokens") or not prompt_toks:
            raise ValueError("scored response must include usage")
        grade = grade_response("".join(visible), finish)
    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "client_decode_tps": round(decode_tps, 2),
        "text_sha16": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        **({"score": grade} if grade_response is not None
           else {"text_preview": full_text[:160].replace("\n", " ")}),
    }


def _configure_isolated_guard(base_dir: Path, tier: str) -> None:
    """Set only the requested tier, inside a newly created benchmark base."""
    if tier not in ("safe", "balanced", "aggressive"):
        raise ValueError("unknown memory guard tier")
    with (base_dir / "settings.json").open("x", encoding="utf-8") as stream:
        json.dump({"memory": {"prefill_memory_guard": True, "memory_guard_tier": tier}}, stream)


def run_mode_live(
    model_spec: ModelBenchSpec,
    plan: ModeExecutionPlan,
    prompts: Sequence[BenchmarkPrompt],
    python_bin: str,
    model_dir: str,
    port: int,
    startup_timeout_s: float = 180.0,
    verify_profile: bool = False,
    *,
    score: Optional[Callable[[BenchmarkPrompt, str, str], Dict[str, Any]]] = None,
    required_log: Sequence[str] = (),
    guard_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Launch isolated standalone `omlx serve` for one mode, run all prompts, and shut down cleanly."""
    print(
        f"\n=== [{model_spec.name}] mode={plan.mode} ({plan.description}) ===",
        flush=True,
    )
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", plan.mode)
    with tempfile.TemporaryDirectory(prefix=f"omlx_vnext_{safe_tag}_") as tmp:
        base_dir = Path(tmp) / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        if guard_tier is not None:
            _configure_isolated_guard(base_dir, guard_tier)
        log_path = Path(tmp) / "server.log"
        model_settings = {
            "version": 4,
            "models": {
                model_spec.name: {
                    "moe_expert_offload_enabled": bool(model_spec.offload_enabled),
                    "moe_expert_offload_resident_fraction": float(model_spec.resident_fraction),
                    "mtp_enabled": True,
                    "deepseek_v41_engram_ssd_offload": bool(model_spec.engram_ssd_offload),
                    "is_pinned": True,
                }
            },
        }
        (base_dir / "model_settings.json").write_text(
            json.dumps(model_settings, indent=2), encoding="utf-8"
        )
        env = sanitize_subprocess_env(plan)
        hot_path, initial = isolate_hot_start(env, tmp, model_spec.family)
        swap_before = read_macos_swap_usage()
        cmd = [
            python_bin,
            "-m",
            "omlx.cli",
            "serve",
            "--model-dir",
            model_dir,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--base-path",
            str(base_dir),
            "--paged-ssd-cache-dir",
            str(Path(tmp) / "ssd_kv"),
            "--log-level",
            "info",
        ]
        log_f = log_path.open("w+", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        prompt_results: Dict[str, Dict[str, Any]] = {}
        try:
            wait_server_ready(port, proc, timeout_s=startup_timeout_s)
            time.sleep(2.0)
            for p in prompts:
                log_f.flush()
                pos = log_path.stat().st_size
                callback = {}
                if score is not None and p.measured:
                    callback["grade_response"] = lambda text, end, p=p: score(p, text, end)
                res = stream_chat_completion(port, model_spec.name, p.content, p.max_tokens, **callback)
                time.sleep(0.3)
                log_f.flush()
                with log_path.open("r", encoding="utf-8", errors="ignore") as rf:
                    rf.seek(pos)
                    chunk = rf.read()
                if verify_profile and not prompt_results:
                    # The server may silently fall back to unmodified routing.
                    log = log_path.read_text(encoding="utf-8", errors="replace")
                    profile_name = env["OMLX_HOTROUTE_PROFILE"]
                    if (f"[HotRoute] Activated profile={profile_name} " not in log
                            or "[HotRoute-Alloc] Active Head 0 caps_050" not in log
                            or any(marker not in log for marker in required_log)
                            or "[HotRoute] Failed" in log or "omlx-steer:" in log):
                        errors = [line for line in log.splitlines() if "HotRoute" in line]
                        raise RuntimeError(f"Could not verify {profile_name} and allocation: {errors[-4:]}")
                res.update(parse_server_log_chunk(chunk))
                res["measured"] = bool(p.measured)
                prompt_results[p.name] = res
                print(
                    f"  {p.name:20s} | ttft={res['ttft_ms']:7.1f}ms | "
                    f"srv={res.get('server_tok_s', res['client_decode_tps']):6.2f} tok/s | "
                    f"t/cyc={res.get('mtp_tok_per_cycle', 0.0):.2f} | "
                    f"hit={res.get('moe_hit_pct', 0.0):5.1f}% | "
                    f"ssd={res.get('ssd_mb_read', 0.0):6.1f}MB",
                    flush=True,
                )
        finally:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()
            time.sleep(2.0)
            swap_after = read_macos_swap_usage()
        if hot_path.read_bytes() != initial:
            raise RuntimeError("hot expert seed changed during the trial")

    used_before = swap_before.get("used_mb")
    used_after = swap_after.get("used_mb")
    swap_delta_mb = (
        round(float(used_after) - float(used_before), 2)
        if (used_before is not None and used_after is not None)
        else None
    )

    return {
        "mode": plan.mode,
        "hot_start_sha256": hashlib.sha256(initial).hexdigest(),
        "warmup_counts": [
            {k: row.get(k) for k in ("prompt_tokens", "completion_tokens", "moe_hits", "moe_misses",
                                      "mtp_tokens", "mtp_cycles", "text_sha16")}
            for row in prompt_results.values() if not row["measured"]
        ],
        "profile_verified": verify_profile and bool(prompt_results),
        **({"guard_tier": guard_tier} if guard_tier else {}),
        "description": plan.description,
        "omlx_repo": plan.omlx_repo,
        "env_overrides": dict(plan.env_overrides),
        "swap_before": swap_before,
        "swap_after": swap_after,
        "swap_delta_mb": swap_delta_mb,
        "prompts": prompt_results,
        "summary": aggregate_mode_metrics(prompt_results),
    }


def resolve_default_kernels_repo() -> Optional[str]:
    """Return `$OMLX_KERNELS_REPO` if set, otherwise None (uses installed `omlx` package)."""
    override = os.environ.get("OMLX_KERNELS_REPO", "").strip()
    return override if override else None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="End-to-end live M2 Ultra benchmark for Stock oMLX vs Optimized Kernels + LuckyRoute vNext."
    )
    ap.add_argument(
        "--models",
        nargs="*",
        default=["DeepSeek-V4.1-Flash-1214"],
        help="Model names or substrings to benchmark (default: DeepSeek-V4.1-Flash-1214)",
    )
    ap.add_argument(
        "--modes",
        nargs="*",
        default=list(CANONICAL_MODES),
        choices=list(CANONICAL_MODES),
        help="Canonical benchmark modes to execute",
    )
    ap.add_argument("--python-bin", type=str, default=DEFAULT_PYTHON_BIN)
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--stock-repo", type=str, default=DEFAULT_STOCK_REPO)
    ap.add_argument(
        "--kernels-repo",
        type=str,
        default=resolve_default_kernels_repo(),
        help="Path to optimized lossless oMLX checkout (default: installed omlx package)",
    )
    ap.add_argument("--luckyroute-repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_DIR / "luckyroute_vnext_e2e_bench.json")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_DIR / "luckyroute_vnext_e2e_bench.md")
    ap.add_argument(
        "--full-stack",
        action="store_true",
        help="Enable full-stack DS-V4.1 d=7 MTP, hot-init, and adaptive prefetch env flags (r=0.48)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate mode plans and emit reproducibility manifest without launching omlx serve (pure CPU)",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    selected_models = [
        ModelBenchSpec(
            name=m.name,
            family=m.family,
            offload_enabled=m.offload_enabled,
            resident_fraction=m.resident_fraction,
            engram_ssd_offload=m.engram_ssd_offload,
            calibrated_profile=m.calibrated_profile,
            profiles_json_rel=m.profiles_json_rel,
        )
        for m in DEFAULT_MODEL_SPECS
        if any(q.lower() in m.name.lower() or q.lower() in m.family.lower() for q in args.models)
    ]
    if not selected_models:
        raise SystemExit(f"No matching models for --models={args.models!r}")

    luckyroute_repo = Path(args.luckyroute_repo).resolve()
    manifest = build_reproducibility_manifest(
        stock_repo=args.stock_repo,
        kernels_repo=args.kernels_repo,
        luckyroute_repo=luckyroute_repo,
        selected_models=selected_models,
        selected_modes=args.modes,
        port=args.port,
    )

    if args.dry_run:
        plans: Dict[str, Any] = {}
        for m in selected_models:
            plans[m.name] = {
                mode: asdict(
                    build_mode_plan(
                        mode=mode,
                        model_spec=m,
                        stock_repo=args.stock_repo,
                        kernels_repo=args.kernels_repo,
                        luckyroute_repo=luckyroute_repo,
                        full_stack=args.full_stack,
                    )
                )
                for mode in args.modes
            }
        print(json.dumps({"manifest": manifest, "plans": plans}, indent=2))
        return 0

    report: Dict[str, Any] = {
        "manifest": manifest,
        "models": {},
    }
    for m in selected_models:
        mode_results: Dict[str, Any] = report["models"].get(m.name, {}).get("modes", {})
        for mode in args.modes:
            plan = build_mode_plan(
                mode=mode,
                model_spec=m,
                stock_repo=args.stock_repo,
                kernels_repo=args.kernels_repo,
                luckyroute_repo=luckyroute_repo,
                full_stack=args.full_stack,
            )
            mode_results[mode] = run_mode_live(
                model_spec=m,
                plan=plan,
                prompts=DEFAULT_PROMPTS,
                python_bin=args.python_bin,
                model_dir=args.model_dir,
                port=args.port,
            )
            report["models"][m.name] = {
                "spec": asdict(m),
                "modes": mode_results,
            }
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(format_markdown_table(report), encoding="utf-8")

    print("\n" + format_markdown_table(report), flush=True)
    print(f"[bench_vnext_e2e] Wrote JSON -> {args.out_json}", flush=True)
    print(f"[bench_vnext_e2e] Wrote Markdown -> {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
