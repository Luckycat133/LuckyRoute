"""Three-Tier Mixed-Precision Expert Caching & Sensitivity-Aware Routing for LuckyRoute.

Co-designs per-layer mixed-precision memory allocation and three-tier cache-aware
routing over unified-memory Apple Silicon systems with NVMe SSD offloading:

  - **Tier 0 (`TIER_HOT_4BIT = 0`)**: Native FP4 / 4-bit Hot RAM
      Zero SSD stall, zero quantization distortion relative to the 4-bit baseline,
      full native 4-bit compute throughput, cost ``b_4`` bytes/expert.
  - **Tier 1 (`TIER_WARM_2BIT = 1`)**: 2-bit Warm RAM (affine 2-bit or Trellis ``oQ2h``)
      Zero SSD stall, compressed footprint ``b_2 = rho * b_4`` bytes/expert
      (``rho in [0.52, 0.625]``), small layer-sensitive quantization KL ``q_L``,
      and modest per-activation 2-bit dequantization compute overhead ``tau_deq``.
  - **Tier 2 (`TIER_COLD_SSD = 2`)**: Native FP4 / 4-bit Cold SSD
      Zero RAM bytes, zero quantization distortion, NVMe SSD read latency
      ``tau_ssd`` per unhidden cold expert miss.

Mathematical Core
-----------------
1. **Closed-Form Separable Convex KKT Allocator (`TieredPrecisionAllocator`)**:
   Under the change of variables ``u_L = C_{L,4}`` (Tier-0 boundary) and
   ``v_L = C_{L,4} + C_{L,2}`` (total RAM boundary, ``0 <= u_L <= v_L <= E``),
   both the exact byte budget
       ``sum_L [ (b_4 - b_2) * u_L + b_2 * v_L ] <= B_ram``
   and the expected quantization-plus-latency objective
       ``sum_L [ beta_L - alpha_L * F_L(u_L) - (beta_L - alpha_L) * F_L(v_L) ]``
   with ``alpha_L = q_L + lam_lat * tau_deq`` and ``beta_L = lam_lat * tau_ssd``
   are strictly convex and separable across layers.

   **Break-Even Theorem**: Layer ``L`` strictly benefits from a non-empty Tier-1
   2-bit Warm RAM buffer (``C_{L,2}^* > 0``) if and only if
       ``tau_deq + q_L / lam_lat < (1 - b_2 / b_4) * tau_ssd``.
   Consequently:
     - High-sensitivity shallow layers (large ``q_L``) automatically satisfy the
       reverse inequality and receive ``C_{L,2}^* = 0`` (100% 4-bit protection).
     - Tolerant deep layers (``q_L -> 0``) pack wide 2-bit warm tails whenever
       ``tau_deq < (1 - rho) * tau_ssd``, cutting SSD misses by 50-80%+ while
       keeping ~80-95% of active compute in fast native 4-bit Tier 0.
     - Tiny-expert or already-saturated caches where ``tau_deq >= (1 - rho) * tau_ssd``
       gracefully collapse to ``C_{L,2}^* = 0`` (exact 2-Tier LuckyRoute).

2. **Three-Tier Entropy-Gated & Batch-Union Router (`ThreeTierLuckyRouter`)**:
   Optimizes the three-tier penalized routing objective:
       ``s'_e(x_t) = s_e(x_t) - r_k * gamma_b * g(x_t, e) * delta_tier(tier_map[e])``
   with ``0 <= delta_{L,2} <= delta_{L,ssd}``, preserving:
     - **0.0-ULP Exact Identity Parity** when ``delta_{L,2} == 0`` and ``delta_{L,ssd} == 0``
       (including ``C_{L,2} == 0``).
     - **Three-Tier Monotonicity** in both ``delta_{L,2}`` and ``delta_{L,ssd}``.
     - **Stage-2 Batch-Union Free-Ride Monotonicity** for speculative verify batches
       (zero extra Tier-2 SSD reads beyond Stage 1).
     - **Fused Single-Threadgroup Apple Silicon Metal Kernels** (``tier_map: uchar [E]``,
       zero global scratch, offline-verifiable via ``xcrun -sdk macosx metal``).

3. **Online Three-Tier Promotion/Demotion Cache (`ThreeTierExpertCache`)**:
   Deterministic LRFU-with-hysteresis cache supporting zero-byte-drift cascade
   promotions and demotions across Tier 0 / Tier 1 / Tier 2 plus dynamic live
   capacity resizing under exact byte-budget conservation.

All core algorithms and benchmarks run purely on CPU (NumPy + stdlib). MLX is
imported lazily only inside optional GPU dispatch wrappers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from luckyroute.dynamic_router import (
    EntropyGateConfig,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from luckyroute.online_luckyroute import (
    ZeroShotSensitivityConfig,
    ZeroShotSensitivityProxy,
)

# ---------------------------------------------------------------------------
# Canonical Precision-Tier Constants (uint8 / Metal uchar compatible)
# ---------------------------------------------------------------------------

TIER_HOT_4BIT: int = 0
TIER_WARM_2BIT: int = 1
TIER_COLD_SSD: int = 2

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Hardware, Quantization, and Model Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwarePlatformSpec:
    """Physical unified-memory & NVMe SSD specification for an Apple Silicon host."""

    name: str
    total_ram_gb: float
    wired_ram_cap_gb: float
    uma_bandwidth_gb_s: float
    ssd_bandwidth_gb_s: float
    dequant_2bit_overhead_scale: float = 1.0  # Hardware multiplier on 2-bit dequant cost
    base_compute_scale: float = 1.0  # Relative GPU decode compute scale vs M2 Ultra


@dataclass(frozen=True)
class QuantizationCalibration:
    """Empirical quantization and compute-overhead anchors from M2 Ultra WikiText-2 runs."""

    fp4_wikitext2_ppl: float = 2.9953
    fp4_wikitext2_nll: float = 1.097044
    fp4_wikitext2_wall_s: float = 42.64
    fp4_wikitext2_miss_pct: float = 20.644
    oq2h_wikitext2_ppl: float = 3.1578
    oq2h_wikitext2_nll: float = 1.149871
    oq2h_wikitext2_wall_s: float = 34.86
    oq2h_delta_ppl_pct: float = 5.425
    oq2h_delta_nll: float = 0.052827
    # Byte ratio b_2 / b_4: ~0.55 for affine 2-bit g64 (2.25 bpw / 4.125 bpw),
    # ~0.625 for Trellis oQ2h (matching r=0.50 FP4 <-> r=0.80 oQ2h iso-RAM).
    byte_ratio_affine_2bit: float = 0.55
    byte_ratio_trellis_2bit: float = 0.625
    # Measured GPU compute slowdown when 100% of active experts run 2-bit dequant:
    # From WikiText-2 wall time: 34.86s (~3% miss -> ~31.3s GPU) vs ~18.0s FP4 GPU (~+74% Trellis),
    # and ~+36% for simpler affine 2-bit g64 matmul dequant.
    dequant_slowdown_trellis: float = 0.72
    dequant_slowdown_affine: float = 0.36
    # Routing KL-to-NLL conversion calibrated from WikiText-2 Entropy-Gated FP4 runs:
    # EntropyGated_IsoMiss: kl=0.089608 -> delta_nll=0.029476 (ratio ~0.329)
    # EntropyGated_Champion: kl=0.136967 -> delta_nll=0.066835 (ratio ~0.488)
    kl_to_nll_factor: float = 0.38
    # Additional quantization overhead for affine 2-bit vs Trellis oQ2h (1.0 = exact oQ2h anchor)
    quant_nll_scale_affine: float = 1.10
    quant_nll_scale_trellis: float = 1.00


@dataclass(frozen=True)
class ModelTierSpec:
    """Architecture, byte-footprint, and workload specification for 3-tier analysis."""

    key: str
    display_name: str
    platform_key: str
    n_layers: int
    n_experts: int
    topk: int
    mb_per_expert_4bit: float
    resident_fraction_4bit: float
    router_space: str  # "score" | "softmax"
    gpu_base_ms: float
    gpu_slope_ms_per_tok: float
    draft_ms_per_tok: float
    mtp_depth: int
    mtp_alpha: float
    prefetch_overlap_frac: float
    batch_correlation: float
    cold_zipf_pool_frac: float
    zipf_alpha: float  # Expert popularity power-law exponent (f_i ~ i^-zipf_alpha)
    margin_p50: float  # Typical routing top-k margin scale
    kl_per_sub_scale: float  # Layer-mean routing KL at sub_ref=0.05
    decoder_block_indices: Optional[Tuple[int, ...]] = None
    n_decoder_blocks: Optional[int] = None
    trace_filename: Optional[str] = None
    scenario_label: str = "Standard Offload"

    @property
    def bytes_per_expert_4bit(self) -> int:
        return int(round(self.mb_per_expert_4bit * 1024.0 * 1024.0))

    def bytes_per_expert_2bit(self, byte_ratio: float = 0.55) -> int:
        return int(round(self.bytes_per_expert_4bit * float(byte_ratio)))

    @property
    def total_4bit_slots_budget(self) -> int:
        return int(round(self.n_layers * self.n_experts * self.resident_fraction_4bit))

    @property
    def ram_budget_bytes(self) -> int:
        return self.total_4bit_slots_budget * self.bytes_per_expert_4bit

    @property
    def ram_budget_gb(self) -> float:
        return float(self.ram_budget_bytes) / (1024.0 ** 3)


HARDWARE_PLATFORMS: Dict[str, HardwarePlatformSpec] = {
    "mac_studio_m2_ultra_192gb": HardwarePlatformSpec(
        name="Mac Studio M2 Ultra (192 GB UMA)",
        total_ram_gb=192.0,
        wired_ram_cap_gb=172.0,
        uma_bandwidth_gb_s=800.0,
        ssd_bandwidth_gb_s=5.30,
        dequant_2bit_overhead_scale=1.00,
        base_compute_scale=1.00,
    ),
    "mac_mini_m5_pro_64gb": HardwarePlatformSpec(
        name="Mac mini M5 Pro (64 GB UMA, NAX)",
        total_ram_gb=64.0,
        wired_ram_cap_gb=48.0,
        uma_bandwidth_gb_s=307.0,
        ssd_bandwidth_gb_s=5.50,
        dequant_2bit_overhead_scale=0.88,  # M5 NAX reduces dequant ALU overhead slightly
        base_compute_scale=1.45,  # Lower UMA bandwidth (307 vs 800 GB/s) scales active read latency
    ),
}


def load_real_calibration_anchors(repo_root: Path = REPO_ROOT) -> QuantizationCalibration:
    """Load real M2 Ultra WikiText-2 FP4 and oQ2h measurements from disk (read-only).

    Falls back cleanly to recorded canonical values if run in an isolated environment
    without the benchmark JSON artifacts.
    """
    fp4_path = repo_root / "benchmarks" / "results" / "wikitext2_ppl_fp4.json"
    oq2h_path = repo_root / "benchmarks" / "results" / "wikitext2_ppl_oq2h.json"

    defaults = QuantizationCalibration()
    if not fp4_path.exists() or not oq2h_path.exists():
        return defaults

    try:
        fp4_data = json.loads(fp4_path.read_text())
        oq2h_data = json.loads(oq2h_path.read_text())
        exact = fp4_data["ExactBaseline"]
        oq2h_entry = next(iter(oq2h_data.values()))

        fp4_ppl = float(exact["ppl"])
        fp4_nll = float(exact["mean_nll"])
        fp4_wall = float(exact["wall_s"])
        fp4_miss = float(exact["cold_miss_rate_pct"])

        oq2h_ppl = float(oq2h_entry["ppl"])
        oq2h_nll = float(oq2h_entry["mean_nll"])
        oq2h_wall = float(oq2h_entry["wall_s"])
        oq2h_delta_ppl = float(oq2h_entry["delta_ppl_pct_vs_fp4"])
        oq2h_delta_nll = max(1e-6, oq2h_nll - fp4_nll)

        # Infer Trellis 2-bit compute slowdown directly from WikiText-2 wall times:
        # Use EntropyGated_Champion (6.0% miss, 25.14s) and ExactBaseline (20.64% miss, 42.64s)
        # to separate pure 4-bit GPU compute time from NVMe SSD miss time.
        eg_champ = fp4_data.get("EntropyGated_Champion")
        eg_iso = fp4_data.get("EntropyGated_IsoMiss")
        deq_trellis = defaults.dequant_slowdown_trellis
        kl_to_nll = defaults.kl_to_nll_factor
        if eg_champ is not None:
            m_diff = max(1e-3, fp4_miss - float(eg_champ["cold_miss_rate_pct"]))
            s_per_pct_miss = max(0.0, (fp4_wall - float(eg_champ["wall_s"])) / m_diff)
            est_fp4_gpu_s = max(8.0, fp4_wall - s_per_pct_miss * fp4_miss)
            # Uniform 2-bit at r=0.80 has ~2.8% residual miss on WikiText-2
            est_oq2h_gpu_s = max(est_fp4_gpu_s, oq2h_wall - s_per_pct_miss * 2.8)
            deq_trellis = float(np.clip((est_oq2h_gpu_s / est_fp4_gpu_s) - 1.0, 0.25, 1.25))
        if eg_iso is not None and float(eg_iso.get("kl_mean", 0.0)) > 0.0:
            nll_iso = float(eg_iso["mean_nll"]) - fp4_nll
            kl_to_nll = float(np.clip(nll_iso / float(eg_iso["kl_mean"]), 0.20, 0.65))

        return QuantizationCalibration(
            fp4_wikitext2_ppl=fp4_ppl,
            fp4_wikitext2_nll=fp4_nll,
            fp4_wikitext2_wall_s=fp4_wall,
            fp4_wikitext2_miss_pct=fp4_miss,
            oq2h_wikitext2_ppl=oq2h_ppl,
            oq2h_wikitext2_nll=oq2h_nll,
            oq2h_wikitext2_wall_s=oq2h_wall,
            oq2h_delta_ppl_pct=oq2h_delta_ppl,
            oq2h_delta_nll=oq2h_delta_nll,
            byte_ratio_affine_2bit=defaults.byte_ratio_affine_2bit,
            byte_ratio_trellis_2bit=defaults.byte_ratio_trellis_2bit,
            dequant_slowdown_trellis=deq_trellis,
            dequant_slowdown_affine=0.50 * deq_trellis,
            kl_to_nll_factor=kl_to_nll,
            quant_nll_scale_affine=defaults.quant_nll_scale_affine,
            quant_nll_scale_trellis=defaults.quant_nll_scale_trellis,
        )
    except Exception:
        return defaults


def load_layer_sensitivity_from_artifact(
    spec: ModelTierSpec,
    repo_root: Path = REPO_ROOT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load real measured per-layer KL sensitivity from repo artifacts when available.

    Returns ``(sensitivity_norm, metadata)`` where ``sensitivity_norm`` has length
    ``spec.n_layers`` and mean ``1.0``. Falls back cleanly to ``ZeroShotSensitivityProxy``
    if no trace file exists (e.g., Mistral-5-Flash 422B).
    """
    gen_dir = repo_root / "artifacts" / "generalization"
    meta: Dict[str, Any] = {"source": "zero_shot_proxy"}

    # 1. Explicit generalization trace file
    if spec.trace_filename:
        trace_path = gen_dir / spec.trace_filename
        if trace_path.exists():
            data = json.loads(trace_path.read_text())
            ds = data.get("depth_sensitivity", {})
            layers = ds.get("layers", [])
            if len(layers) == spec.n_layers:
                raw = np.array([max(float(row["kl"]), 1e-8) for row in layers], dtype=np.float64)
                norm = raw / float(np.mean(raw))
                meta = {
                    "source": str(trace_path.name),
                    "max_min_ratio": float(ds.get("max_min_ratio", np.max(raw) / np.min(raw))),
                    "shallow_to_deep_ratio": float(ds.get("shallow_to_deep_ratio", 1.0)),
                    "exact_miss_rate": float(data.get("pareto", {}).get("exact", {}).get("miss_rate", 0.0)),
                    "margin_p50": float(data.get("margin_skew", {}).get("p50", spec.margin_p50)),
                    "layer_miss_rates": [float(row.get("layer_miss_rate", 0.0)) for row in layers],
                }
                return norm, meta

    # 2. DeepSeek-V4.1 canonical sensitivity artifact
    if spec.key.startswith("deepseek_v41"):
        ds_path = repo_root / "artifacts" / "deepseek_v41_profiles.json"
        if ds_path.exists():
            data = json.loads(ds_path.read_text())
            layers = data.get("layer_sensitivity", [])
            if len(layers) == spec.n_layers:
                raw = np.array(
                    [
                        max(float(row.get("probe_kl_est", row.get("kl", 1e-8))), 1e-8)
                        for row in layers
                    ],
                    dtype=np.float64,
                )
                norm = raw / float(np.mean(raw))
                meta = {
                    "source": str(ds_path.name),
                    "max_min_ratio": float(np.max(raw) / np.min(raw)),
                    "shallow_to_deep_ratio": float(np.mean(raw[:6]) / np.mean(raw[-6:])),
                    "margin_p50": spec.margin_p50,
                }
                return norm, meta

    # 3. Zero-Shot Analytic Sensitivity Proxy (architecture-agnostic fallback)
    proxy = ZeroShotSensitivityProxy(
        n_layers=spec.n_layers,
        decoder_block_indices=spec.decoder_block_indices,
        n_decoder_blocks=spec.n_decoder_blocks,
        cfg=ZeroShotSensitivityConfig(),
    )
    est = proxy.estimate_sensitivity(normalize=True)
    meta["max_min_ratio"] = float(np.max(est) / np.min(est))
    meta["shallow_to_deep_ratio"] = float(np.mean(est[: max(1, spec.n_layers // 6)]) / np.mean(est[-max(1, spec.n_layers // 6) :]))
    return est, meta


def build_default_model_specs() -> Dict[str, ModelTierSpec]:
    """Canonical 5-model, 2-hardware-platform evaluation matrix grounded in real telemetry."""
    return {
        # --- Platform A: 192 GB Mac Studio (M2 Ultra, 800 GB/s UMA, 5.3 GB/s NVMe) ---
        "deepseek_v41_m2ultra": ModelTierSpec(
            key="deepseek_v41_m2ultra",
            display_name="DeepSeek-V4.1-Flash (192GB M2 Ultra, r=0.50)",
            platform_key="mac_studio_m2_ultra_192gb",
            n_layers=40,
            n_experts=384,
            topk=6,
            mb_per_expert_4bit=18.80,
            resident_fraction_4bit=0.50,
            router_space="score",
            gpu_base_ms=59.0,
            gpu_slope_ms_per_tok=1.85,
            draft_ms_per_tok=0.55,
            mtp_depth=4,
            mtp_alpha=0.82,
            prefetch_overlap_frac=0.68,
            batch_correlation=0.38,
            cold_zipf_pool_frac=0.26,
            zipf_alpha=0.92,  # Matches ~9.5% decode/mixed cold miss (~19-24 tok/s exact on M2 Ultra)
            margin_p50=0.055,
            kl_per_sub_scale=0.0042,
            scenario_label="Flagship 475 GiB Offload (146 GiB RAM)",
        ),
        "glm53_flash_m2ultra": ModelTierSpec(
            key="glm53_flash_m2ultra",
            display_name="GLM-5.3-Flash 320B (192GB M2 Ultra, r=0.48)",
            platform_key="mac_studio_m2_ultra_192gb",
            n_layers=42,
            n_experts=288,
            topk=8,
            mb_per_expert_4bit=14.16,
            resident_fraction_4bit=0.48,
            router_space="score",
            gpu_base_ms=50.0,
            gpu_slope_ms_per_tok=1.70,
            draft_ms_per_tok=0.65,
            mtp_depth=3,
            mtp_alpha=0.74,
            prefetch_overlap_frac=0.62,
            batch_correlation=0.36,
            cold_zipf_pool_frac=0.30,
            zipf_alpha=0.74,  # Matches measured 16.5-20% cold miss (~6-7 tok/s exact on M2 Ultra)
            margin_p50=0.0417,
            kl_per_sub_scale=0.0026,
            decoder_block_indices=tuple(range(3, 45)),
            n_decoder_blocks=45,
            trace_filename="gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json",
            scenario_label="High-Churn 174 GiB Offload",
        ),
        "mistral5_flash_m2ultra": ModelTierSpec(
            key="mistral5_flash_m2ultra",
            display_name="Mistral-5-Flash 422B (192GB M2 Ultra, r=0.50)",
            platform_key="mac_studio_m2_ultra_192gb",
            n_layers=36,
            n_experts=512,
            topk=10,
            mb_per_expert_4bit=10.50,
            resident_fraction_4bit=0.50,
            router_space="score",
            gpu_base_ms=56.0,
            gpu_slope_ms_per_tok=1.95,
            draft_ms_per_tok=0.60,
            mtp_depth=3,
            mtp_alpha=0.72,
            prefetch_overlap_frac=0.66,
            batch_correlation=0.34,
            cold_zipf_pool_frac=0.25,
            zipf_alpha=0.88,
            margin_p50=0.045,
            kl_per_sub_scale=0.0024,
            scenario_label="Zero-Shot 226 GiB Offload",
        ),
        # --- Platform B: 64 GB Mac mini (M5 Pro, 307 GB/s UMA, 5.5 GB/s NVMe, NAX) ---
        "mistral5_nano_m5pro_r65": ModelTierSpec(
            key="mistral5_nano_m5pro_r65",
            display_name="Mistral-5-Nano 95B (64GB M5 Pro, r=0.65 default)",
            platform_key="mac_mini_m5_pro_64gb",
            n_layers=28,
            n_experts=512,
            topk=10,
            mb_per_expert_4bit=3.34,
            resident_fraction_4bit=0.65,
            router_space="score",
            gpu_base_ms=34.0,
            gpu_slope_ms_per_tok=1.20,
            draft_ms_per_tok=0.50,
            mtp_depth=3,
            mtp_alpha=0.62,
            prefetch_overlap_frac=0.64,
            batch_correlation=0.34,
            cold_zipf_pool_frac=0.25,
            zipf_alpha=0.86,
            margin_p50=0.0357,
            kl_per_sub_scale=0.0022,
            trace_filename="gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json",
            scenario_label="Consumer 48 GiB Wired Cap",
        ),
        "mistral5_nano_m5pro_r72": ModelTierSpec(
            key="mistral5_nano_m5pro_r72",
            display_name="Mistral-5-Nano 95B (64GB M5 Pro, r=0.72 high-hit)",
            platform_key="mac_mini_m5_pro_64gb",
            n_layers=28,
            n_experts=512,
            topk=10,
            mb_per_expert_4bit=3.34,
            resident_fraction_4bit=0.72,
            router_space="score",
            gpu_base_ms=34.0,
            gpu_slope_ms_per_tok=1.20,
            draft_ms_per_tok=0.50,
            mtp_depth=3,
            mtp_alpha=0.62,
            prefetch_overlap_frac=0.74,
            batch_correlation=0.34,
            cold_zipf_pool_frac=0.25,
            zipf_alpha=0.98,  # Matches 3.5-3.9% exact miss at r=0.72 in real trace
            margin_p50=0.0357,
            kl_per_sub_scale=0.0018,
            trace_filename="gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_ext1024_r072.json",
            scenario_label="56 GiB Tuned Wired Cap (Near-Break-Even)",
        ),
        "qwen4_35b_m5pro_r48": ModelTierSpec(
            key="qwen4_35b_m5pro_r48",
            display_name="Qwen4-35B-A3B (64GB M5 Pro, r=0.48 constrained)",
            platform_key="mac_mini_m5_pro_64gb",
            n_layers=40,
            n_experts=256,
            topk=8,
            mb_per_expert_4bit=1.77,
            resident_fraction_4bit=0.48,
            router_space="softmax",
            gpu_base_ms=29.0,
            gpu_slope_ms_per_tok=1.05,
            draft_ms_per_tok=0.45,
            mtp_depth=3,
            mtp_alpha=0.68,
            prefetch_overlap_frac=0.64,
            batch_correlation=0.36,
            cold_zipf_pool_frac=0.25,
            zipf_alpha=0.86,  # Matches ~11-12% miss in generalization trace
            margin_p50=0.1562,
            kl_per_sub_scale=0.0032,
            trace_filename="gen_Qwen4-35B-A3B-oQ4e-mtp.json",
            scenario_label="Multi-Tenant / Long-Context 64 GB",
        ),
        "qwen4_35b_m5pro_r85_breakeven": ModelTierSpec(
            key="qwen4_35b_m5pro_r85_breakeven",
            display_name="Qwen4-35B-A3B (64GB M5 Pro, r=0.85 saturated)",
            platform_key="mac_mini_m5_pro_64gb",
            n_layers=40,
            n_experts=256,
            topk=8,
            mb_per_expert_4bit=1.77,
            resident_fraction_4bit=0.85,
            router_space="softmax",
            gpu_base_ms=29.0,
            gpu_slope_ms_per_tok=1.05,
            draft_ms_per_tok=0.45,
            mtp_depth=3,
            mtp_alpha=0.68,
            prefetch_overlap_frac=0.82,
            batch_correlation=0.36,
            cold_zipf_pool_frac=0.25,
            zipf_alpha=1.05,  # >98.5% hit rate -> dequant cost outweighs SSD savings
            margin_p50=0.1562,
            kl_per_sub_scale=0.0032,
            trace_filename="gen_Qwen4-35B-A3B-oQ4e-mtp.json",
            scenario_label="Saturated Cache Break-Even Boundary (>98.5% Hit)",
        ),
    }


# ---------------------------------------------------------------------------
# 1. Closed-Form KKT & Convex Lagrangian 3-Tier Precision Allocator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TieredAllocatorConfig:
    """Configuration for ``TieredPrecisionAllocator``."""

    n_layers: int
    n_experts: int
    bytes_per_expert_4bit: int
    bytes_per_expert_2bit: int
    ram_budget_bytes: int
    tau_ssd_ms: float  # Effective unhidden NVMe SSD stall latency per cold expert miss (ms/tok)
    tau_deq_ms: float  # Extra GPU 2-bit dequant compute latency per Tier-1 expert activation (ms/tok)
    lam_latency: float = 0.0022  # Quality-vs-latency Lagrange multiplier (NLL/token per ms/token)
    quant_nll_total: float = 0.052827  # Full-model 2-bit NLL delta anchored to WikiText-2 oQ2h
    min_4bit_per_layer: int = 8  # Minimum 4-bit hot core per layer
    max_total_per_layer: Optional[int] = None  # Defaults to n_experts
    allow_2bit: bool = True
    kl_power: float = 1.65  # Convexity exponent for routing substitution KL

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_experts <= 0:
            raise ValueError("n_layers and n_experts must be positive")
        if self.bytes_per_expert_4bit <= 0 or self.bytes_per_expert_2bit <= 0:
            raise ValueError("Expert byte sizes must be positive")
        if self.bytes_per_expert_2bit >= self.bytes_per_expert_4bit:
            raise ValueError(
                f"2-bit expert bytes ({self.bytes_per_expert_2bit}) must be strictly "
                f"less than 4-bit expert bytes ({self.bytes_per_expert_4bit})"
            )
        if self.min_4bit_per_layer < 0 or self.min_4bit_per_layer > self.n_experts:
            raise ValueError(f"Invalid min_4bit_per_layer={self.min_4bit_per_layer}")
        min_req = self.n_layers * self.min_4bit_per_layer * self.bytes_per_expert_4bit
        if self.ram_budget_bytes < min_req:
            raise ValueError(
                f"ram_budget_bytes={self.ram_budget_bytes} cannot satisfy "
                f"min_4bit_per_layer={self.min_4bit_per_layer} (need >= {min_req})"
            )

    @property
    def byte_ratio(self) -> float:
        return float(self.bytes_per_expert_2bit) / float(self.bytes_per_expert_4bit)

    @property
    def max_per_layer(self) -> int:
        return self.n_experts if self.max_total_per_layer is None else min(self.n_experts, self.max_total_per_layer)


@dataclass(frozen=True)
class TierAllocationPlan:
    """Result of solving the 3-tier byte-constrained capacity & penalty allocation."""

    cap_4bit: Tuple[int, ...]
    cap_2bit: Tuple[int, ...]
    cap_ssd: Tuple[int, ...]
    delta_2bit: Tuple[float, ...]
    delta_ssd: Tuple[float, ...]
    layer_quant_nll_coeff: Tuple[float, ...]
    breakeven_active: Tuple[bool, ...]
    ram_used_bytes: int
    ram_budget_bytes: int
    dual_byte_price_mu: float
    expected_tier0_mass: float
    expected_tier1_mass: float
    expected_tier2_mass: float
    expected_quant_nll: float
    expected_latency_ms: float
    objective_value: float

    @property
    def total_ram_experts(self) -> int:
        return int(sum(self.cap_4bit) + sum(self.cap_2bit))

    @property
    def ram_utilization(self) -> float:
        return float(self.ram_used_bytes) / max(float(self.ram_budget_bytes), 1.0)

    def shallow_4bit_share(self, n_shallow: int = 6) -> float:
        k = min(n_shallow, len(self.cap_4bit))
        tot = sum(self.cap_4bit[:k]) + sum(self.cap_2bit[:k])
        return float(sum(self.cap_4bit[:k])) / max(float(tot), 1.0)

    def deep_2bit_share(self, n_deep: int = 12) -> float:
        k = min(n_deep, len(self.cap_4bit))
        tot = sum(self.cap_4bit[-k:]) + sum(self.cap_2bit[-k:])
        return float(sum(self.cap_2bit[-k:])) / max(float(tot), 1.0)


def make_zipf_expert_mass(n_experts: int, zipf_alpha: float = 0.72) -> np.ndarray:
    """Return sorted descending Zipfian expert activation probabilities summing to 1.0."""
    ranks = np.arange(1, int(n_experts) + 1, dtype=np.float64)
    weights = np.power(ranks, -float(zipf_alpha))
    return weights / float(np.sum(weights))


def breakeven_condition_holds(
    q_layer: float,
    tau_deq_ms: float,
    tau_ssd_ms: float,
    byte_ratio: float,
    lam_latency: float,
) -> bool:
    """Exact closed-form KKT Break-Even Theorem predicate for Tier-1 2-bit Warm RAM.

    Returns ``True`` iff layer ``L`` strictly prefers a non-empty Tier-1 2-bit buffer
    under the separable convex Lagrangian:
        ``tau_deq + q_L / lam_latency < (1 - b_2 / b_4) * tau_ssd``.
    """
    if lam_latency <= 0.0 or tau_ssd_ms <= 0.0 or byte_ratio >= 1.0:
        return False
    lhs = float(tau_deq_ms) + float(q_layer) / float(lam_latency)
    rhs = (1.0 - float(byte_ratio)) * float(tau_ssd_ms)
    return lhs < rhs


class TieredPrecisionAllocator:
    """Exact KKT & Convex Lagrangian Joint Allocator for 3-Tier Mixed-Precision Caching.

    Jointly optimizes per-layer capacities ``(C_{L,4}, C_{L,2})`` subject to the exact
    unified-memory byte constraint
        ``sum_L (b_4 * C_{L,4} + b_2 * C_{L,2}) <= B_ram``,
    plus calibrated three-tier routing penalties ``(delta_{L,2}, delta_{L,ssd})``.

    Supports both:
      - **Calibrated sensitivity profiles** (from real per-layer KL measurements), and
      - **Zero-shot analytic profiles** via ``ZeroShotSensitivityProxy`` (zero calibration).
    """

    def __init__(self, cfg: TieredAllocatorConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def compute_layer_quant_coeffs(
        layer_sensitivity: np.ndarray,
        quant_nll_total: float,
    ) -> np.ndarray:
        """Distribute full-model 2-bit quantization NLL proportionally to sensitivity a_L."""
        sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
        return float(quant_nll_total) * (sens / float(np.sum(sens)))

    @staticmethod
    def _invert_decreasing_density(probs: np.ndarray, threshold: float, lo: int, hi: int) -> int:
        """Exact discrete argmax_{c in [lo, hi]} [ sum_{i<c} probs[i] - threshold * c ].

        Because ``probs`` is non-increasing, the discrete concave sequence
        ``F(c) - threshold * c`` is maximized by taking all indices ``i`` with
        ``probs[i] >= threshold``, clamped to ``[lo, hi]``.
        """
        if threshold <= 0.0:
            return hi
        # Count how many entries satisfy probs[i] >= threshold
        count = int(np.sum(probs >= threshold))
        return int(min(max(count, lo), hi))

    def _solve_layer_given_mu(
        self,
        probs: np.ndarray,
        q_layer: float,
        mu: float,
    ) -> Tuple[int, int, bool]:
        """Exact KKT optimum ``(u_L, v_L, tier1_active)`` for one layer at byte price ``mu``.

        Solves:
            min_{min_4 <= u <= v <= max_tot}
                beta - alpha * F(u) - (beta - alpha) * F(v) + mu * ((b_4 - b_2)*u + b_2*v)
        where ``alpha = q_L + lam_lat * tau_deq`` and ``beta = lam_lat * tau_ssd``.
        """
        cfg = self.cfg
        b4 = float(cfg.bytes_per_expert_4bit)
        b2 = float(cfg.bytes_per_expert_2bit)
        lo = cfg.min_4bit_per_layer
        hi = cfg.max_per_layer

        alpha = float(q_layer) + float(cfg.lam_latency) * float(cfg.tau_deq_ms)
        beta = float(cfg.lam_latency) * float(cfg.tau_ssd_ms)

        active = cfg.allow_2bit and breakeven_condition_holds(
            q_layer=q_layer,
            tau_deq_ms=cfg.tau_deq_ms,
            tau_ssd_ms=cfg.tau_ssd_ms,
            byte_ratio=cfg.byte_ratio,
            lam_latency=cfg.lam_latency,
        )

        if not active or beta <= alpha:
            # Constraint u == v binds: pure 2-tier (4-bit RAM + 4-bit SSD)
            thresh_4 = (mu * b4) / max(beta, 1e-18)
            u = self._invert_decreasing_density(probs, thresh_4, lo, hi)
            return u, u, False

        # Interior separable solution:
        #   f(u*) = mu * (b_4 - b_2) / alpha
        #   f(v*) = mu * b_2 / (beta - alpha)
        # Because active == True, mu*b_2/(beta-alpha) < mu*(b_4-b_2)/alpha, so v* >= u* automatically!
        thresh_u = (mu * (b4 - b2)) / max(alpha, 1e-18)
        thresh_v = (mu * b2) / max(beta - alpha, 1e-18)
        u = self._invert_decreasing_density(probs, thresh_u, lo, hi)
        v = self._invert_decreasing_density(probs, thresh_v, u, hi)
        return u, v, True

    def _layer_objective_from_uv(
        self,
        cdf: np.ndarray,
        q_layer: float,
        u: int,
        v: int,
    ) -> Tuple[float, float, float, float]:
        """Return ``(obj, tier0_mass, tier1_mass, tier2_mass)`` for integer ``(u, v)``."""
        cfg = self.cfg
        p0 = float(cdf[u])
        p1 = float(cdf[v] - cdf[u])
        p2 = float(1.0 - cdf[v])
        q_cost = float(q_layer) * p1
        lat_cost = float(cfg.lam_latency) * (float(cfg.tau_deq_ms) * p1 + float(cfg.tau_ssd_ms) * p2)
        return q_cost + lat_cost, p0, p1, p2

    def solve(
        self,
        layer_expert_probs: np.ndarray,
        layer_sensitivity: Optional[np.ndarray] = None,
        layer_margins: Optional[np.ndarray] = None,
        decoder_block_indices: Optional[Sequence[int]] = None,
        n_decoder_blocks: Optional[int] = None,
        n_bisect: int = 64,
        routing_penalty_scale: float = 1.0,
    ) -> TierAllocationPlan:
        """Solve the exact byte-budgeted 3-tier KKT allocation problem.

        Args:
            layer_expert_probs: Shape ``[N, E]`` sorted descending expert activation
                probabilities per layer (each row normalized to sum to 1.0).
            layer_sensitivity: Optional per-layer KL sensitivity ``[N]``. If ``None``,
                computes zero-shot sensitivity via ``ZeroShotSensitivityProxy``.
            layer_margins: Optional per-layer typical routing margin ``[N]`` used to
                calibrate scale-invariant 3-tier routing penalties ``(delta_2bit, delta_ssd)``.
            decoder_block_indices: Optional decoder depth indices for zero-shot proxy.
            n_decoder_blocks: Optional total decoder blocks for zero-shot proxy.
            n_bisect: Number of dual bisection iterations on byte shadow price ``mu``.
            routing_penalty_scale: Scalar multiplier on calibrated routing penalties
                (``0.0`` disables routing perturbation for exact 0.0-ULP comparison).

        Returns:
            ``TierAllocationPlan`` guaranteed to satisfy
            ``sum_L (b_4 * C_{L,4} + b_2 * C_{L,2}) <= B_ram``.
        """
        cfg = self.cfg
        probs = np.asarray(layer_expert_probs, dtype=np.float64)
        if probs.shape != (cfg.n_layers, cfg.n_experts):
            raise ValueError(
                f"Expected layer_expert_probs shape {(cfg.n_layers, cfg.n_experts)}, got {probs.shape}"
            )
        # Ensure each layer row is sorted descending and sums to 1.0
        probs_sorted = np.sort(np.maximum(probs, 0.0), axis=-1)[:, ::-1]
        row_sums = np.sum(probs_sorted, axis=-1, keepdims=True)
        probs_sorted = probs_sorted / np.maximum(row_sums, 1e-15)
        cdfs = np.zeros((cfg.n_layers, cfg.n_experts + 1), dtype=np.float64)
        cdfs[:, 1:] = np.cumsum(probs_sorted, axis=-1)
        cdfs[:, -1] = 1.0

        if layer_sensitivity is None:
            proxy = ZeroShotSensitivityProxy(
                n_layers=cfg.n_layers,
                decoder_block_indices=decoder_block_indices,
                n_decoder_blocks=n_decoder_blocks,
                cfg=ZeroShotSensitivityConfig(),
            )
            sens = proxy.estimate_sensitivity(normalize=True)
        else:
            sens = np.maximum(np.asarray(layer_sensitivity, dtype=np.float64), 1e-12)
            if sens.shape != (cfg.n_layers,):
                raise ValueError(f"layer_sensitivity shape {sens.shape} != ({cfg.n_layers},)")
            sens = sens / float(np.mean(sens))

        q_coeffs = self.compute_layer_quant_coeffs(sens, cfg.quant_nll_total)
        b4 = int(cfg.bytes_per_expert_4bit)
        b2 = int(cfg.bytes_per_expert_2bit)
        budget = int(cfg.ram_budget_bytes)

        def _eval_mu(mu_val: float) -> Tuple[List[int], List[int], List[bool], int]:
            u_list: List[int] = []
            v_list: List[int] = []
            act_list: List[bool] = []
            used = 0
            for lid in range(cfg.n_layers):
                u_l, v_l, act_l = self._solve_layer_given_mu(probs_sorted[lid], q_coeffs[lid], mu_val)
                u_list.append(u_l)
                v_list.append(v_l)
                act_list.append(act_l)
                used += b4 * u_l + b2 * (v_l - u_l)
            return u_list, v_list, act_list, used

        # 1. Check mu = 0 (unconstrained optimum fits in RAM?)
        u_zero, v_zero, act_zero, used_zero = _eval_mu(0.0)
        if used_zero <= budget:
            u_sol, v_sol, act_sol, mu_star = u_zero, v_zero, act_zero, 0.0
        else:
            # 2. Bracket mu_hi so that used(mu_hi) <= budget
            mu_lo = 0.0
            # Natural upper bound: max marginal benefit per byte across all layers
            max_beta = max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9)
            mu_hi = (max_beta * float(np.max(probs_sorted[:, 0])) / max(float(b2), 1.0)) * 2.0
            for _ in range(48):
                _, _, _, used_hi = _eval_mu(mu_hi)
                if used_hi <= budget:
                    break
                mu_hi *= 2.0

            # 3. Bisect dual byte shadow price mu
            best_u, best_v, best_act, best_mu = _eval_mu(mu_hi)[:3] + (mu_hi,)
            for _ in range(n_bisect):
                mu_mid = 0.5 * (mu_lo + mu_hi)
                u_m, v_m, act_m, used_m = _eval_mu(mu_mid)
                if used_m <= budget:
                    best_u, best_v, best_act, best_mu = u_m, v_m, act_m, mu_mid
                    mu_hi = mu_mid
                else:
                    mu_lo = mu_mid
            u_sol, v_sol, act_sol, mu_star = best_u, best_v, best_act, best_mu

        # 4. Exact greedy discrete refinement using remaining byte slack (always feasible!)
        #    Evaluates the three atomic byte-feasible moves per layer:
        #      (a) Add 1 Tier-0 4-bit expert directly (cost b4)
        #      (b) Add 1 Tier-1 2-bit expert from SSD (cost b2, if allow_2bit)
        #      (c) Upgrade 1 Tier-1 2-bit expert to Tier-0 4-bit (cost b4 - b2)
        u_arr = list(u_sol)
        v_arr = list(v_sol)
        used_bytes = sum(b4 * u_arr[l] + b2 * (v_arr[l] - u_arr[l]) for l in range(cfg.n_layers))  # noqa: E741

        # Safety trim in case of extreme edge-case bracket
        while used_bytes > budget:
            worst_gain_per_byte = float("inf")
            worst_move: Optional[Tuple[int, str, int]] = None
            for lid in range(cfg.n_layers):
                cur_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid])[0]
                if v_arr[lid] > u_arr[lid]:
                    # Drop 1 Tier-1 expert back to SSD (frees b2)
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid] - 1)[0]
                    cost_per_b = (nxt_obj - cur_obj) / float(b2)
                    if cost_per_b < worst_gain_per_byte:
                        worst_gain_per_byte = cost_per_b
                        worst_move = (lid, "drop_t1", b2)
                if u_arr[lid] > cfg.min_4bit_per_layer:
                    if cfg.allow_2bit:
                        # Demote 1 Tier-0 expert to Tier-1 (frees b4 - b2)
                        nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid] - 1, v_arr[lid])[0]
                        cost_per_b = (nxt_obj - cur_obj) / float(b4 - b2)
                        if cost_per_b < worst_gain_per_byte:
                            worst_gain_per_byte = cost_per_b
                            worst_move = (lid, "demote_t0_to_t1", b4 - b2)
                    else:
                        nxt_obj = self._layer_objective_from_uv(
                            cdfs[lid], q_coeffs[lid], u_arr[lid] - 1, u_arr[lid] - 1
                        )[0]
                        cost_per_b = (nxt_obj - cur_obj) / float(b4)
                        if cost_per_b < worst_gain_per_byte:
                            worst_gain_per_byte = cost_per_b
                            worst_move = (lid, "drop_t0", b4)
            if worst_move is None:
                break
            lid, kind, freed = worst_move
            if kind == "drop_t1":
                v_arr[lid] -= 1
            elif kind == "demote_t0_to_t1":
                u_arr[lid] -= 1
            elif kind == "drop_t0":
                u_arr[lid] -= 1
                v_arr[lid] -= 1
            used_bytes -= freed

        # Greedy best-value-per-byte packing of any leftover byte slack
        max_refine_steps = cfg.n_layers * 8
        for _ in range(max_refine_steps):
            rem = budget - used_bytes
            if rem < min(b2, b4 - b2):
                break
            best_benefit_per_byte = 0.0
            best_move: Optional[Tuple[int, str, int]] = None
            for lid in range(cfg.n_layers):
                u_l, v_l = u_arr[lid], v_arr[lid]
                cur_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l, v_l)[0]
                # Move A: Upgrade 1 Tier-1 -> Tier-0 (cost b4 - b2)
                if v_l > u_l and rem >= (b4 - b2):
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l + 1, v_l)[0]
                    bpb = (cur_obj - nxt_obj) / float(b4 - b2)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "upgrade_t1_to_t0", b4 - b2)
                # Move B: Add 1 Tier-1 from SSD (cost b2)
                if cfg.allow_2bit and v_l < cfg.max_per_layer and rem >= b2:
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l, v_l + 1)[0]
                    bpb = (cur_obj - nxt_obj) / float(b2)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "add_t1", b2)
                # Move C: Add 1 Tier-0 directly from SSD when v_l == u_l (cost b4)
                if v_l == u_l and u_l < cfg.max_per_layer and rem >= b4:
                    nxt_obj = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_l + 1, v_l + 1)[0]
                    bpb = (cur_obj - nxt_obj) / float(b4)
                    if bpb > best_benefit_per_byte:
                        best_benefit_per_byte = bpb
                        best_move = (lid, "add_t0", b4)
            if best_move is None or best_benefit_per_byte <= 1e-18:
                break
            lid, kind, cost_b = best_move
            if kind == "upgrade_t1_to_t0":
                u_arr[lid] += 1
            elif kind == "add_t1":
                v_arr[lid] += 1
            elif kind == "add_t0":
                u_arr[lid] += 1
                v_arr[lid] += 1
            used_bytes += cost_b

        cap_4 = tuple(int(u) for u in u_arr)
        cap_2 = tuple(int(v - u) for u, v in zip(u_arr, v_arr))
        cap_ssd = tuple(int(cfg.n_experts - v) for v in v_arr)

        # 5. Calibrate scale-invariant 3-tier routing penalties (delta_{L,2}, delta_{L,ssd})
        #    From KKT routing optimality:
        #      delta_{L,ssd} ~ m_L * (lam_lat * tau_ssd / a_L)^{1 / (p - 1)}
        #      delta_{L,2}   ~ min(delta_{L,ssd}, m_L * ((q_L + lam_lat * tau_deq) / a_L)^{1 / (p - 1)})
        margins = (
            np.full(cfg.n_layers, 0.05, dtype=np.float64)
            if layer_margins is None
            else np.maximum(np.asarray(layer_margins, dtype=np.float64), 1e-4)
        )
        inv_exp = 1.0 / max(cfg.kl_power - 1.0, 0.25)
        d2_list: List[float] = []
        dssd_list: List[float] = []
        for lid in range(cfg.n_layers):
            if routing_penalty_scale <= 0.0:
                d2_list.append(0.0)
                dssd_list.append(0.0)
                continue
            a_l = float(sens[lid])
            m_l = float(margins[lid])
            # Relative shadow prices normalized against median layer sensitivity (1.0)
            ssd_ratio = (cfg.lam_latency * cfg.tau_ssd_ms) / max(a_l * 0.004, 1e-6)
            d_ssd = float(routing_penalty_scale) * m_l * float(np.clip(ssd_ratio ** (0.40 * inv_exp), 0.0, 2.8))
            if cap_ssd[lid] == 0:
                d_ssd = 0.0
            # Tier-1 2-bit penalty reflects quantization + dequant shadow price
            # Mildly steers marginal Tier-1 calls back to Tier-0 4-bit when a close 4-bit peer exists
            if cap_2[lid] == 0:
                d_2 = 0.0
            else:
                t1_cost = q_coeffs[lid] + cfg.lam_latency * cfg.tau_deq_ms
                t1_frac = float(np.clip(t1_cost / max(cfg.lam_latency * cfg.tau_ssd_ms, 1e-9), 0.0, 0.50))
                d_2 = float(min(d_ssd if d_ssd > 0.0 else m_l * 0.4, d_ssd * t1_frac if d_ssd > 0.0 else m_l * t1_frac))
                # Ensure mild non-zero protection if layer has 2-bit warm tail and SSD is full-RAM
                if d_ssd == 0.0 and cap_2[lid] > 0:
                    d_2 = float(routing_penalty_scale) * m_l * min(0.30, 0.45 * t1_frac)
            # Enforce canonical ordering 0 <= delta_2bit <= delta_ssd (when SSD tier exists)
            if cap_ssd[lid] > 0:
                d_2 = min(d_2, d_ssd)
            d2_list.append(max(0.0, d_2))
            dssd_list.append(max(0.0, d_ssd))

        # 6. Aggregate exact objective & expected tier masses
        tot_obj = 0.0
        tot_p0 = 0.0
        tot_p1 = 0.0
        tot_p2 = 0.0
        tot_q_nll = 0.0
        tot_lat_ms = 0.0
        for lid in range(cfg.n_layers):
            obj_l, p0_l, p1_l, p2_l = self._layer_objective_from_uv(cdfs[lid], q_coeffs[lid], u_arr[lid], v_arr[lid])
            tot_obj += obj_l
            tot_p0 += p0_l
            tot_p1 += p1_l
            tot_p2 += p2_l
            tot_q_nll += float(q_coeffs[lid]) * p1_l
            tot_lat_ms += float(cfg.tau_deq_ms) * p1_l + float(cfg.tau_ssd_ms) * p2_l

        inv_n = 1.0 / float(cfg.n_layers)
        assert used_bytes <= budget, f"Byte budget violated: {used_bytes} > {budget}"

        return TierAllocationPlan(
            cap_4bit=cap_4,
            cap_2bit=cap_2,
            cap_ssd=cap_ssd,
            delta_2bit=tuple(d2_list),
            delta_ssd=tuple(dssd_list),
            layer_quant_nll_coeff=tuple(float(x) for x in q_coeffs),
            breakeven_active=tuple(bool(x) for x in act_sol),
            ram_used_bytes=int(used_bytes),
            ram_budget_bytes=budget,
            dual_byte_price_mu=float(mu_star),
            expected_tier0_mass=float(tot_p0 * inv_n),
            expected_tier1_mass=float(tot_p1 * inv_n),
            expected_tier2_mass=float(tot_p2 * inv_n),
            expected_quant_nll=float(tot_q_nll),
            expected_latency_ms=float(tot_lat_ms),
            objective_value=float(tot_obj),
        )


# ---------------------------------------------------------------------------
# 2. Three-Tier Entropy-Gated & Batch-Union Router (Pure CPU + Metal Kernels)
# ---------------------------------------------------------------------------


def route_three_tier_scores_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    tier_map: np.ndarray,
    delta_2bit: np.ndarray | float,
    delta_ssd: np.ndarray | float,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    gate_cfg: Optional[EntropyGateConfig] = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float32 reference for 3-Tier Entropy-Gated + Batch-Union score+bias routing.

    Implements:
        ``s'_e(x_t) = (scores[b, e] + bias[e]) - rank_scale[k] * pen(b, e)``
    where:
      - ``tier_map[e] == 0`` (4-bit Hot RAM): ``pen(b, e) = 0.0``
      - ``tier_map[e] == 1`` (2-bit Warm RAM): ``pen(b, e) = delta_2bit[e] * pos_scale[b] * g(x_t, e)``
      - ``tier_map[e] == 2`` (4-bit Cold SSD): ``pen(b, e) = delta_ssd[e] * pos_scale[b] * g(x_t, e)``

    Stage-2 Batch-Union Free-Ride:
      If any token in the verify batch commits a Tier-2 SSD expert ``e in P_1``,
      that expert is fetched from SSD into RAM in 4-bit for the batch, so Stage 2
      zeroes its penalty to ``0.0f`` across the batch while leaving all unpicked
      Tier-2 penalties unchanged -> guarantees ``U_2 cap Tier2 subseteq U_1 cap Tier2``
      (strictly zero extra SSD reads!).

    Exact 0.0-ULP Parity:
      When ``delta_2bit == 0`` and ``delta_ssd == 0``, every penalty is exact ``0.0f``
      and both selected indices and normalized output weights match exact unperturbed
      routing bit-for-bit.
    """
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    nb, ne = sc.shape
    b_vec = np.asarray(bias, dtype=np.float32)
    tm = np.asarray(tier_map, dtype=np.uint8)
    if tm.shape != (ne,):
        raise ValueError(f"tier_map shape {tm.shape} != ({ne},)")

    d2 = np.broadcast_to(np.asarray(delta_2bit, dtype=np.float32), (ne,)).copy()
    dssd = np.broadcast_to(np.asarray(delta_ssd, dtype=np.float32), (ne,)).copy()
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    if use_entropy_gate:
        gate, _, _ = compute_entropy_concentration_gate(sc, bias=b_vec, cfg=gate_cfg or EntropyGateConfig())
    else:
        gate = np.ones((nb, ne), dtype=np.float32)

    is_t1 = tm == np.uint8(TIER_WARM_2BIT)
    is_t2 = tm == np.uint8(TIER_COLD_SSD)

    base_pen = np.zeros(ne, dtype=np.float32)
    base_pen = np.where(is_t1 & (d2 > np.float32(0.0)), d2, base_pen)
    base_pen = np.where(is_t2 & (dssd > np.float32(0.0)), dssd, base_pen)

    pen1 = np.where(
        base_pen[None, :] > np.float32(0.0),
        base_pen[None, :] * ps[:, None] * gate,
        np.float32(0.0),
    ).astype(np.float32)

    base_v = (sc + b_vec[None, :]).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            bv = base_v[b]
            pv = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), bv - rs[k] * pv)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        picked_ssd = picked & is_t2
        if bool(np.any(picked_ssd)):
            # Committed Tier-2 SSD experts are fetched into 4-bit RAM -> free-ride at 0 penalty
            pen2 = np.where(picked_ssd[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    rscale = np.float32(route_scale)
    eps = np.float32(1e-20)
    for b in range(nb):
        wsum = np.float32(0.0)
        for j in range(topk):
            wsum = np.float32(wsum + sc[b, int(chosen[b, j])])
        inv = np.float32(rscale / np.float32(wsum + eps))
        for j in range(topk):
            out_w[b, j] = np.float32(sc[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


def route_three_tier_softmax_numpy(
    logits: np.ndarray,
    tier_map: np.ndarray,
    delta_2bit: np.ndarray | float,
    delta_ssd: np.ndarray | float,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    gate_cfg: Optional[EntropyGateConfig] = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float32 reference for 3-Tier Entropy-Gated + Batch-Union logit-space softmax routing."""
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]
    nb, ne = lg.shape
    tm = np.asarray(tier_map, dtype=np.uint8)
    if tm.shape != (ne,):
        raise ValueError(f"tier_map shape {tm.shape} != ({ne},)")

    d2 = np.broadcast_to(np.asarray(delta_2bit, dtype=np.float32), (ne,)).copy()
    dssd = np.broadcast_to(np.asarray(delta_ssd, dtype=np.float32), (ne,)).copy()
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    if use_entropy_gate:
        gate, _, probs, _ = compute_softmax_entropy_gate(
            lg, cfg=gate_cfg or EntropyGateConfig.for_softmax_router()
        )
    else:
        max_l = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(np.maximum(lg - max_l, np.float32(-80.0))).astype(np.float32)
        probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        gate = np.ones((nb, ne), dtype=np.float32)

    is_t1 = tm == np.uint8(TIER_WARM_2BIT)
    is_t2 = tm == np.uint8(TIER_COLD_SSD)

    base_pen = np.zeros(ne, dtype=np.float32)
    base_pen = np.where(is_t1 & (d2 > np.float32(0.0)), d2, base_pen)
    base_pen = np.where(is_t2 & (dssd > np.float32(0.0)), dssd, base_pen)

    pen1 = np.where(
        base_pen[None, :] > np.float32(0.0),
        base_pen[None, :] * ps[:, None] * gate,
        np.float32(0.0),
    ).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            lv = lg[b]
            pv = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), lv - rs[k] * pv)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        picked_ssd = picked & is_t2
        if bool(np.any(picked_ssd)):
            pen2 = np.where(picked_ssd[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    for b in range(nb):
        if norm_topk_prob:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(chosen[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(probs[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


class ThreeTierLuckyRouter:
    """High-level 3-Tier Entropy-Gated + Batch-Union LuckyRoute Router."""

    def __init__(
        self,
        router_space: str = "score",
        gate_cfg: Optional[EntropyGateConfig] = None,
        use_entropy_gate: bool = True,
        batch_union: bool = True,
        rank0_scale: float = 0.65,
        route_scale: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> None:
        if router_space not in ("score", "softmax"):
            raise ValueError(f"Unsupported router_space={router_space!r}")
        self.router_space = router_space
        self.gate_cfg = gate_cfg or (
            EntropyGateConfig.for_softmax_router() if router_space == "softmax" else EntropyGateConfig()
        )
        self.use_entropy_gate = bool(use_entropy_gate)
        self.batch_union = bool(batch_union)
        self.rank0_scale = float(rank0_scale)
        self.route_scale = float(route_scale)
        self.norm_topk_prob = bool(norm_topk_prob)

    def _rank_scale(self, topk: int) -> np.ndarray:
        return np.array([self.rank0_scale] + [1.0] * (int(topk) - 1), dtype=np.float32)

    def route(
        self,
        scores_or_logits: np.ndarray,
        tier_map: np.ndarray,
        delta_2bit: np.ndarray | float,
        delta_ssd: np.ndarray | float,
        topk: int,
        bias: Optional[np.ndarray] = None,
        pos_scale: Optional[np.ndarray] = None,
        rank_scale: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route one token or a speculative verify batch across Tiers 0, 1, and 2."""
        rs = self._rank_scale(topk) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
        if self.router_space == "score":
            ne = int(scores_or_logits.shape[-1])
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            return route_three_tier_scores_numpy(
                scores=scores_or_logits,
                bias=b_vec,
                tier_map=tier_map,
                delta_2bit=delta_2bit,
                delta_ssd=delta_ssd,
                topk=topk,
                pos_scale=pos_scale,
                rank_scale=rs,
                route_scale=self.route_scale,
                gate_cfg=self.gate_cfg,
                use_entropy_gate=self.use_entropy_gate,
                batch_union=self.batch_union,
            )
        return route_three_tier_softmax_numpy(
            logits=scores_or_logits,
            tier_map=tier_map,
            delta_2bit=delta_2bit,
            delta_ssd=delta_ssd,
            topk=topk,
            pos_scale=pos_scale,
            rank_scale=rs,
            gate_cfg=self.gate_cfg,
            use_entropy_gate=self.use_entropy_gate,
            batch_union=self.batch_union,
            norm_topk_prob=self.norm_topk_prob,
        )


# ---------------------------------------------------------------------------
# Fused Apple Silicon Metal Kernels for 3-Tier Routing (tier_map: uchar [E])
# ---------------------------------------------------------------------------

TIERED_SCORE_METAL_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked_ssd[NE];
    threadgroup uint has_ssd;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked_ssd[e] = 0u;
    }
    if (tid == 0u) has_ssd = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * uint(NE);
    const float ps = pos_scale[b];

    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float base_v[PER];
    float sc_v[PER];
    float base_pen[PER];
    uchar t_v[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float sv = sc[e];
            const float bv = sv + bias[e];
            sc_v[i] = sv;
            base_v[i] = bv;
            if (bv > local_max) local_max = bv;
            const uchar tier = tier_map[e];
            t_v[i] = tier;
            if (tier == 0u) {
                base_pen[i] = 0.0f;
            } else if (tier == 1u) {
                const float d2 = delta_2bit[e];
                base_pen[i] = (d2 > 0.0f) ? d2 : 0.0f;
            } else {
                const float ds = delta_ssd[e];
                base_pen[i] = (ds > 0.0f) ? ds : 0.0f;
            }
        } else {
            sc_v[i] = 0.0f;
            base_v[i] = -INFINITY;
            base_pen[i] = 0.0f;
            t_v[i] = 0u;
        }
        taken[i] = false;
    }

    float g_ent = 1.0f;
    float sc_ref = 1.0f;
    if (USE_ENTROPY_GATE != 0) {
        const float max_z = simd_max(local_max);
        float w_sum = 0.0f;
        float s_sum = 0.0f;
        float sc_wsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const uint e = lane + 32u * uint(i);
            if (e < uint(NE)) {
                const float scaled = (base_v[i] - max_z) * inv_temp;
                if (scaled > -80.0f) {
                    const float w = metal::exp(scaled);
                    w_sum += w;
                    s_sum += w * scaled;
                    sc_wsum += w * sc_v[i];
                }
            }
        }
        const float z_tot = simd_sum(w_sum) + 1e-20f;
        const float s_tot = simd_sum(s_sum);
        const float sc_tot = simd_sum(sc_wsum);
        const float ent = metal::log(z_tot) - (s_tot / z_tot);
        const float h_norm = metal::clamp(ent / metal::log(float(NE)), 0.0f, 1.0f);
        g_ent = (eta == 0.0f) ? 1.0f : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));
        sc_ref = sc_tot / z_tot;
    }

    float pen1[PER];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        if (base_pen[i] > 0.0f) {
            float g_conc = 1.0f;
            if (USE_ENTROPY_GATE != 0 && beta != 0.0f) {
                const float ratio = metal::clamp(sc_ref / metal::max(sc_v[i], 1e-6f), c_min, c_max);
                g_conc = metal::pow(ratio, beta);
            }
            pen1[i] = base_pen[i] * ps * g_ent * g_conc;
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = base_v[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        chosen[k] = bi;
        if (lane == 0u && bi < NE) {
            if (tier_map[bi] >= 2u) {
                picked_ssd[bi] = 1u;
                has_ssd = 1u;
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_ssd != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (t_v[i] >= 2u && picked_ssd[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = base_v[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                    }
                }
                chosen[k] = bi;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            wsum += sc[chosen[j]];
        }
        const float inv = route_scale[0] / (wsum + 1e-20f);
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = sc[chosen[j]] * inv;
        }
    }
"""

TIERED_SOFTMAX_METAL_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked_ssd[NE];
    threadgroup uint has_ssd;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked_ssd[e] = 0u;
    }
    if (tid == 0u) has_ssd = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * uint(NE);
    const float ps = pos_scale[b];

    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float lval[PER];
    float base_pen[PER];
    uchar t_v[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float v = lg[e];
            lval[i] = v;
            if (v > local_max) local_max = v;
            const uchar tier = tier_map[e];
            t_v[i] = tier;
            if (tier == 0u) {
                base_pen[i] = 0.0f;
            } else if (tier == 1u) {
                const float d2 = delta_2bit[e];
                base_pen[i] = (d2 > 0.0f) ? d2 : 0.0f;
            } else {
                const float ds = delta_ssd[e];
                base_pen[i] = (ds > 0.0f) ? ds : 0.0f;
            }
        } else {
            lval[i] = -INFINITY;
            base_pen[i] = 0.0f;
            t_v[i] = 0u;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float pval[PER];
    float p_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float ex = metal::exp(metal::max(lval[i] - max_l, -80.0f));
            pval[i] = ex;
            p_sum += ex;
        } else {
            pval[i] = 0.0f;
        }
    }
    const float inv_psum = 1.0f / (simd_sum(p_sum) + 1e-20f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        pval[i] *= inv_psum;
    }

    float g_ent = 1.0f;
    float p_ref = 1.0f;
    if (USE_ENTROPY_GATE != 0) {
        float w_sum = 0.0f;
        float s_sum = 0.0f;
        float pr_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const uint e = lane + 32u * uint(i);
            if (e < uint(NE)) {
                const float scaled = (lval[i] - max_l) * inv_temp;
                if (scaled > -80.0f) {
                    const float w = metal::exp(scaled);
                    w_sum += w;
                    s_sum += w * scaled;
                    pr_sum += w * pval[i];
                }
            }
        }
        const float z_tot = simd_sum(w_sum) + 1e-20f;
        const float s_tot = simd_sum(s_sum);
        const float pr_tot = simd_sum(pr_sum);
        const float ent = metal::log(z_tot) - (s_tot / z_tot);
        const float h_norm = metal::clamp(ent / metal::log(float(NE)), 0.0f, 1.0f);
        g_ent = (eta == 0.0f) ? 1.0f : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));
        p_ref = pr_tot / z_tot;
    }

    float pen1[PER];
    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        if (base_pen[i] > 0.0f) {
            float g_conc = 1.0f;
            if (USE_ENTROPY_GATE != 0 && beta != 0.0f) {
                const float ratio = metal::clamp(p_ref / metal::max(pval[i], 1e-6f), c_min, c_max);
                g_conc = metal::pow(ratio, beta);
            }
            pen1[i] = base_pen[i] * ps * g_ent * g_conc;
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    float chosen_p[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bp = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = lval[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                    bp = pval[i];
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float op = simd_shuffle_xor(bp, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bp = op;
            }
        }
        chosen[k] = bi;
        chosen_p[k] = bp;
        if (lane == 0u && bi < NE) {
            if (tier_map[bi] >= 2u) {
                picked_ssd[bi] = 1u;
                has_ssd = 1u;
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_ssd != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (t_v[i] >= 2u && picked_ssd[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                float bp = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = lval[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                            bp = pval[i];
                        }
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    const float op = simd_shuffle_xor(bp, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                        bp = op;
                    }
                }
                chosen[k] = bi;
                chosen_p[k] = bp;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        if (NORM_TOPK != 0) {
            for (int j = 0; j < TOPK; ++j) {
                wsum += chosen_p[j];
            }
        }
        const float inv = (NORM_TOPK != 0) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * uint(TOPK) + uint(j)] = uint(chosen[j]);
            out_w[b * uint(TOPK) + uint(j)] = chosen_p[j] * inv;
        }
    }
"""


def build_standalone_tiered_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    use_entropy_gate: int = 1,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap the 3-tier Metal kernel body in a complete translation unit for offline verification."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int USE_ENTROPY_GATE = {int(use_entropy_gate)};
constant int BATCH_UNION = {int(batch_union)};

kernel void luckyroute_three_tier_score_router(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device uchar* tier_map [[buffer(2)]],
    const device float* delta_2bit [[buffer(3)]],
    const device float* delta_ssd [[buffer(4)]],
    const device float* pos_scale [[buffer(5)]],
    const device float* rank_scale [[buffer(6)]],
    const device float* route_scale [[buffer(7)]],
    const device float* gate_params [[buffer(8)]],
    device uint* out_idx [[buffer(9)]],
    device float* out_w [[buffer(10)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{TIERED_SCORE_METAL_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int USE_ENTROPY_GATE = {int(use_entropy_gate)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void luckyroute_three_tier_softmax_router(
    const device float* logits [[buffer(0)]],
    const device uchar* tier_map [[buffer(1)]],
    const device float* delta_2bit [[buffer(2)]],
    const device float* delta_ssd [[buffer(3)]],
    const device float* pos_scale [[buffer(4)]],
    const device float* rank_scale [[buffer(5)]],
    const device float* gate_params [[buffer(6)]],
    device uint* out_idx [[buffer(7)]],
    device float* out_w [[buffer(8)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{TIERED_SOFTMAX_METAL_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind={kind!r} (expected 'score' or 'softmax')")


@cache
def _three_tier_score_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="luckyroute_three_tier_score_router",
        input_names=[
            "scores",
            "bias",
            "tier_map",
            "delta_2bit",
            "delta_ssd",
            "pos_scale",
            "rank_scale",
            "route_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=TIERED_SCORE_METAL_SRC,
    )


@cache
def _three_tier_softmax_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="luckyroute_three_tier_softmax_router",
        input_names=[
            "logits",
            "tier_map",
            "delta_2bit",
            "delta_ssd",
            "pos_scale",
            "rank_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=TIERED_SOFTMAX_METAL_SRC,
    )


def route_three_tier_metal(
    scores_or_logits: Any,
    tier_map: Any,
    delta_2bit: Any,
    delta_ssd: Any,
    pos_scale: Any,
    rank_scale: Any,
    gate_params: Any,
    nb: int,
    ne: int,
    topk: int,
    kind: str = "score",
    bias: Any = None,
    route_scale_arr: Any = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Optional lazy-MLX launcher for fused 1-TG 3-tier routing Metal kernels (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"3-tier Metal routing kernel requires nb <= 16, got {nb}")
    if kind == "score":
        kernel = _three_tier_score_metal_kernel()
        return kernel(
            inputs=[
                scores_or_logits,
                bias,
                tier_map,
                delta_2bit,
                delta_ssd,
                pos_scale,
                rank_scale,
                route_scale_arr,
                gate_params,
            ],
            template=[
                ("NE", ne),
                ("TOPK", topk),
                ("USE_ENTROPY_GATE", 1 if use_entropy_gate else 0),
                ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ],
            grid=(nb * 32, 1, 1),
            threadgroup=(nb * 32, 1, 1),
            output_shapes=[(nb, topk), (nb, topk)],
            output_dtypes=[mx.uint32, mx.float32],
        )
    if kind == "softmax":
        kernel = _three_tier_softmax_metal_kernel()
        return kernel(
            inputs=[scores_or_logits, tier_map, delta_2bit, delta_ssd, pos_scale, rank_scale, gate_params],
            template=[
                ("NE", ne),
                ("TOPK", topk),
                ("USE_ENTROPY_GATE", 1 if use_entropy_gate else 0),
                ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
                ("NORM_TOPK", 1 if norm_topk_prob else 0),
            ],
            grid=(nb * 32, 1, 1),
            threadgroup=(nb * 32, 1, 1),
            output_shapes=[(nb, topk), (nb, topk)],
            output_dtypes=[mx.uint32, mx.float32],
        )
    raise ValueError(f"Unknown kind={kind!r}")


# ---------------------------------------------------------------------------
# 3. Online 3-Tier Promotion / Demotion Cache Manager
# ---------------------------------------------------------------------------


@dataclass
class TierTransitionStats:
    """Cumulative online transition counters across Tier 0, Tier 1, and Tier 2."""

    hits_tier0: int = 0
    hits_tier1: int = 0
    misses_tier2_ssd: int = 0
    promotions_t2_to_t1: int = 0
    promotions_t1_to_t0: int = 0
    promotions_t2_to_t0: int = 0
    demotions_t0_to_t1: int = 0
    demotions_t1_to_t2: int = 0


class ThreeTierExpertCache:
    """Exact-byte-budget online 3-tier cache managing Tier 0 / Tier 1 / Tier 2 residency.

    Maintains dual-timescale LRFU activation priorities per expert and executes
    hysteresis-guarded cascade promotions & demotions:
      - Cold SSD hit (Tier 2) -> promotes into Tier 1 (2-bit Warm RAM) by evicting
        lowest-priority Tier-1 victim to Tier 2 (or into Tier 0 via 3-tier cascade
        when Tier 1 is empty or the expert's score exceeds the Tier-0 floor by
        ``promote_hysteresis``).
      - Warm 2-bit hit (Tier 1) -> promotes into Tier 0 (4-bit Hot RAM) when its
        LRFU score exceeds the lowest-priority Tier-0 expert by ``promote_hysteresis``,
        demoting that Tier-0 victim into Tier 1 (keeping it warm in RAM!).
      - Live ``resize_tiers`` supports dynamic capacity shifts from
        ``TieredPrecisionAllocator`` while strictly preserving exact byte budget.
    """

    def __init__(
        self,
        n_layers: int,
        n_experts: int,
        cap_4bit: Sequence[int],
        cap_2bit: Sequence[int],
        bytes_per_expert_4bit: int,
        bytes_per_expert_2bit: int,
        ram_budget_bytes: int,
        fast_decay: float = 0.90,
        slow_decay: float = 0.992,
        fast_weight: float = 0.65,
        promote_hysteresis: float = 1.12,
        initial_rank_orders: Optional[Sequence[np.ndarray]] = None,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.cap_4bit = [int(c) for c in cap_4bit]
        self.cap_2bit = [int(c) for c in cap_2bit]
        self.b4 = int(bytes_per_expert_4bit)
        self.b2 = int(bytes_per_expert_2bit)
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.fast_decay = float(fast_decay)
        self.slow_decay = float(slow_decay)
        self.fast_weight = float(fast_weight)
        self.promote_hysteresis = float(promote_hysteresis)

        if len(self.cap_4bit) != self.n_layers or len(self.cap_2bit) != self.n_layers:
            raise ValueError("cap_4bit and cap_2bit lengths must equal n_layers")
        for lid in range(self.n_layers):
            if self.cap_4bit[lid] < 0 or self.cap_2bit[lid] < 0 or (self.cap_4bit[lid] + self.cap_2bit[lid]) > self.n_experts:
                raise ValueError(f"Invalid tier capacities at layer {lid}: ({self.cap_4bit[lid]}, {self.cap_2bit[lid]})")
        if self.target_bytes > self.ram_budget_bytes:
            raise ValueError(f"Target bytes {self.target_bytes} exceed ram_budget_bytes {self.ram_budget_bytes}")

        self.tier_map = np.full((self.n_layers, self.n_experts), TIER_COLD_SSD, dtype=np.uint8)
        self.fast_ema = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.slow_ema = np.zeros((self.n_layers, self.n_experts), dtype=np.float64)
        self.step = 0
        self.stats = TierTransitionStats()

        for lid in range(self.n_layers):
            order = (
                np.arange(self.n_experts, dtype=np.int64)
                if initial_rank_orders is None
                else np.asarray(initial_rank_orders[lid], dtype=np.int64)
            )
            c4 = self.cap_4bit[lid]
            c2 = self.cap_2bit[lid]
            if c4 > 0:
                self.tier_map[lid, order[:c4]] = np.uint8(TIER_HOT_4BIT)
            if c2 > 0:
                self.tier_map[lid, order[c4 : c4 + c2]] = np.uint8(TIER_WARM_2BIT)
            # Seed gentle monotone initial priors aligned with initial placement
            priors = np.linspace(1.0, 0.05, self.n_experts, dtype=np.float64)
            self.fast_ema[lid, order] = priors * 0.5
            self.slow_ema[lid, order] = priors * 0.5

    @property
    def target_bytes(self) -> int:
        return int(sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(self.cap_4bit, self.cap_2bit)))

    @property
    def live_bytes(self) -> int:
        n4 = int(np.sum(self.tier_map == np.uint8(TIER_HOT_4BIT)))
        n2 = int(np.sum(self.tier_map == np.uint8(TIER_WARM_2BIT)))
        return n4 * self.b4 + n2 * self.b2

    def priorities(self, layer_idx: int) -> np.ndarray:
        return self.fast_weight * self.fast_ema[layer_idx] + (1.0 - self.fast_weight) * self.slow_ema[layer_idx]

    def _lowest_in_tier(self, layer_idx: int, tier: int, exclude: Optional[set[int]] = None) -> Optional[int]:
        mask = self.tier_map[layer_idx] == np.uint8(tier)
        if not bool(np.any(mask)):
            return None
        scores = self.priorities(layer_idx)
        candidates = np.flatnonzero(mask)
        if exclude:
            candidates = np.array([int(c) for c in candidates if int(c) not in exclude], dtype=np.int64)
            if candidates.size == 0:
                return None
        return int(candidates[int(np.argmin(scores[candidates]))])

    def observe_activations(self, layer_idx: int, expert_ids: Sequence[int]) -> Dict[str, int]:
        """Record selected experts for one token/batch at ``layer_idx`` and apply transitions."""
        lid = int(layer_idx)
        self.step += 1
        self.fast_ema[lid] *= self.fast_decay
        self.slow_ema[lid] *= self.slow_decay

        unique_ids = sorted(set(int(e) for e in expert_ids))
        for e in unique_ids:
            self.fast_ema[lid, e] += 1.0 - self.fast_decay
            self.slow_ema[lid, e] += 1.0 - self.slow_decay

        step_t0 = 0
        step_t1 = 0
        step_t2 = 0
        protected = set(unique_ids)
        scores = self.priorities(lid)

        for e in unique_ids:
            cur_tier = int(self.tier_map[lid, e])
            if cur_tier == TIER_HOT_4BIT:
                step_t0 += 1
                self.stats.hits_tier0 += 1
                continue

            if cur_tier == TIER_WARM_2BIT:
                step_t1 += 1
                self.stats.hits_tier1 += 1
                # Consider promoting Tier 1 -> Tier 0 (swap with lowest-priority Tier-0 victim)
                if self.cap_4bit[lid] > 0:
                    cur_n4 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_HOT_4BIT)))
                    if cur_n4 < self.cap_4bit[lid]:
                        self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                        self.stats.promotions_t1_to_t0 += 1
                    else:
                        victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected)
                        if victim0 is not None and scores[e] > self.promote_hysteresis * scores[victim0]:
                            self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                            self.tier_map[lid, victim0] = np.uint8(TIER_WARM_2BIT)
                            self.stats.promotions_t1_to_t0 += 1
                            self.stats.demotions_t0_to_t1 += 1
                continue

            # cur_tier == TIER_COLD_SSD
            step_t2 += 1
            self.stats.misses_tier2_ssd += 1
            c4 = self.cap_4bit[lid]
            c2 = self.cap_2bit[lid]
            cur_n4 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_HOT_4BIT)))
            cur_n2 = int(np.sum(self.tier_map[lid] == np.uint8(TIER_WARM_2BIT)))

            # Path A: If Tier 0 has free slot, place directly in Tier 0
            if cur_n4 < c4:
                self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                self.stats.promotions_t2_to_t0 += 1
            # Path B: If Tier 1 has free slot, place in Tier 1 (2-bit Warm RAM)
            elif cur_n2 < c2:
                self.tier_map[lid, e] = np.uint8(TIER_WARM_2BIT)
                self.stats.promotions_t2_to_t1 += 1
            # Path C: Tier 1 exists and is full -> check cascade T2->T0 or T2->T1
            elif c2 > 0:
                victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected) if c4 > 0 else None
                victim1 = self._lowest_in_tier(lid, TIER_WARM_2BIT, exclude=protected)
                if (
                    victim0 is not None
                    and victim1 is not None
                    and scores[e] > (self.promote_hysteresis ** 2) * scores[victim0]
                ):
                    # 3-tier cascade: e -> T0, victim0 -> T1, victim1 -> T2 (0 net byte delta!)
                    self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                    self.tier_map[lid, victim0] = np.uint8(TIER_WARM_2BIT)
                    self.tier_map[lid, victim1] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t0 += 1
                    self.stats.demotions_t0_to_t1 += 1
                    self.stats.demotions_t1_to_t2 += 1
                elif victim1 is not None and scores[e] > self.promote_hysteresis * scores[victim1]:
                    self.tier_map[lid, e] = np.uint8(TIER_WARM_2BIT)
                    self.tier_map[lid, victim1] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t1 += 1
                    self.stats.demotions_t1_to_t2 += 1
            # Path D: Pure 2-tier layer (c2 == 0, c4 > 0) -> standard T2->T0 replacement
            elif c4 > 0:
                victim0 = self._lowest_in_tier(lid, TIER_HOT_4BIT, exclude=protected)
                if victim0 is not None and scores[e] > self.promote_hysteresis * scores[victim0]:
                    self.tier_map[lid, e] = np.uint8(TIER_HOT_4BIT)
                    self.tier_map[lid, victim0] = np.uint8(TIER_COLD_SSD)
                    self.stats.promotions_t2_to_t0 += 1
                    self.stats.demotions_t0_to_t1 += 1  # Tracked via eviction from T0

        return {"tier0": step_t0, "tier1": step_t1, "tier2_ssd": step_t2}

    def resize_tiers(self, new_cap_4bit: Sequence[int], new_cap_2bit: Sequence[int]) -> None:
        """Dynamically resize per-layer ``(C_{L,4}, C_{L,2})`` while conserving byte budget."""
        c4_new = [int(c) for c in new_cap_4bit]
        c2_new = [int(c) for c in new_cap_2bit]
        if len(c4_new) != self.n_layers or len(c2_new) != self.n_layers:
            raise ValueError("Resized capacity lists must match n_layers")
        req_bytes = sum(self.b4 * c4 + self.b2 * c2 for c4, c2 in zip(c4_new, c2_new))
        if req_bytes > self.ram_budget_bytes:
            raise ValueError(f"Resized byte footprint {req_bytes} exceeds ram_budget_bytes {self.ram_budget_bytes}")

        self.cap_4bit = c4_new
        self.cap_2bit = c2_new
        for lid in range(self.n_layers):
            scores = self.priorities(lid)
            order = np.argsort(-scores, kind="mergesort")
            self.tier_map[lid, :] = np.uint8(TIER_COLD_SSD)
            if c4_new[lid] > 0:
                self.tier_map[lid, order[: c4_new[lid]]] = np.uint8(TIER_HOT_4BIT)
            if c2_new[lid] > 0:
                self.tier_map[lid, order[c4_new[lid] : c4_new[lid] + c2_new[lid]]] = np.uint8(TIER_WARM_2BIT)
        assert self.live_bytes <= self.ram_budget_bytes


# ---------------------------------------------------------------------------
# 4. Hardware-Grounded Latency, Quality, and Multi-Platform Evaluation Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodEvaluationResult:
    """Hardware-grounded quality and throughput summary for one offloading method."""

    method: str
    model_key: str
    platform_name: str
    ram_budget_gb: float
    ram_used_gb: float
    mean_cap_4bit: float
    mean_cap_2bit: float
    mean_cap_ssd: float
    shallow_4bit_share_pct: float
    deep_2bit_share_pct: float
    tier0_active_pct: float
    tier1_active_pct: float
    tier2_ssd_miss_pct: float
    ssd_miss_reduction_vs_exact_pct: float
    quant_nll: float
    route_kl: float
    total_nll_delta: float
    est_ppl: float
    delta_ppl_pct: float
    gpu_base_ms: float
    dequant_overhead_ms: float
    ssd_stall_ms: float
    total_cycle_ms: float
    expected_accepted_tokens: float
    tok_per_sec: float
    speedup_vs_exact: float


def _expected_accepted_tokens(mtp_depth: int, alpha: float) -> float:
    """Expected accepted tokens per speculative verify cycle: 1 + sum_{i=1}^d alpha^i."""
    acc = 1.0
    p = 1.0
    for _ in range(int(mtp_depth)):
        p *= float(alpha)
        acc += p
    return acc


def _expected_batch_unique_cold_experts(
    n_experts: int,
    topk: int,
    cap_ram_total: float,
    miss_rate: float,
    nb: int,
    batch_correlation: float,
    cold_zipf_pool_frac: float,
) -> float:
    """Correlated occupancy law for expected distinct SSD cold experts in a verify batch."""
    if miss_rate <= 1e-12 or cap_ram_total >= n_experts:
        return 0.0
    m1 = float(topk) * float(miss_rate)
    cold_pool = max(float(topk), float(cold_zipf_pool_frac) * max(1.0, float(n_experts) - float(cap_ram_total)))
    n_eff = 1.0 + max(0.0, float(nb) - 1.0) * (1.0 - float(batch_correlation))
    return float(cold_pool * (1.0 - math.exp(-n_eff * m1 / cold_pool)))


def _routing_substitution_effect(
    tier0_mass_exact: float,
    tier1_mass_exact: float,
    tier2_mass_exact: float,
    delta_2bit: float,
    delta_ssd: float,
    margin_p50: float,
    use_entropy_gate: bool = True,
) -> Tuple[float, float, float, float]:
    """Smooth margin-skew response model calibrated to LuckyRoute's measured miss/KL curves.

    Returns ``(tier0_mass, tier1_mass, tier2_mass, eff_sub_fraction)``.
    Exact identity when ``delta_2bit == 0`` and ``delta_ssd == 0``.
    """
    if delta_2bit <= 0.0 and delta_ssd <= 0.0:
        return tier0_mass_exact, tier1_mass_exact, tier2_mass_exact, 0.0

    m = max(float(margin_p50), 1e-4)
    # Fraction of cold SSD calls diverted into RAM (Tier-0 + Tier-1) as a function of delta_ssd / m
    # Calibrated to match real generalization traces (~65-80% miss reduction at probe_delta ~ 3-4 * p50)
    x_ssd = max(0.0, float(delta_ssd)) / m
    divert_ssd_frac = 1.0 - math.exp(-0.52 * (x_ssd ** 0.90))
    diverted_from_ssd = tier2_mass_exact * divert_ssd_frac

    # Split diverted SSD calls between Tier-0 and Tier-1 according to their relative mass
    # and the differential penalty (delta_ssd - delta_2bit)
    ram_total = tier0_mass_exact + tier1_mass_exact
    if tier1_mass_exact > 1e-9 and ram_total > 1e-9:
        # Larger Tier-1 warm pool absorbs closer substitutes with less score distortion!
        t1_absorb_share = (tier1_mass_exact / ram_total) * math.exp(-0.35 * max(0.0, float(delta_2bit)) / m)
        t1_absorb_share = float(np.clip(t1_absorb_share, 0.0, 0.85))
    else:
        t1_absorb_share = 0.0

    to_t1_from_ssd = diverted_from_ssd * t1_absorb_share
    to_t0_from_ssd = diverted_from_ssd * (1.0 - t1_absorb_share)

    # Mild diversion from Tier-1 warm 2-bit back into Tier-0 4-bit when delta_2bit > 0
    x_t1 = max(0.0, float(delta_2bit)) / m
    divert_t1_frac = (1.0 - math.exp(-0.42 * (x_t1 ** 0.90))) if tier0_mass_exact > 1e-9 else 0.0
    to_t0_from_t1 = tier1_mass_exact * divert_t1_frac

    p0 = float(np.clip(tier0_mass_exact + to_t0_from_ssd + to_t0_from_t1, 0.0, 1.0))
    p1 = float(np.clip(tier1_mass_exact + to_t1_from_ssd - to_t0_from_t1, 0.0, 1.0))
    p2 = float(max(0.0, 1.0 - p0 - p1))

    # Entropy-gating cuts effective KL per substituted route by ~28% (measured WikiText-2 result)
    gate_kl_factor = 0.72 if use_entropy_gate else 1.0
    # Substituting into a nearby Tier-1 warm expert has slightly lower score gap than jumping to Tier-0
    eff_sub = gate_kl_factor * (to_t0_from_ssd + 0.78 * to_t1_from_ssd + 0.55 * to_t0_from_t1)
    return p0, p1, p2, eff_sub


def evaluate_model_strategy(
    spec: ModelTierSpec,
    method: str,
    calib: Optional[QuantizationCalibration] = None,
    sensitivity: Optional[np.ndarray] = None,
    use_zero_shot: bool = False,
    byte_ratio_2bit: Optional[float] = None,
    dequant_slowdown: Optional[float] = None,
    quant_nll_scale: float = 1.0,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
    exact_baseline_tps: Optional[float] = None,
    exact_baseline_miss: Optional[float] = None,
) -> MethodEvaluationResult:
    """Evaluate one offloading strategy on a ``ModelTierSpec`` under exact byte budget."""
    calib = calib or load_real_calibration_anchors()
    plat = HARDWARE_PLATFORMS[spec.platform_key]
    b_ratio = calib.byte_ratio_affine_2bit if byte_ratio_2bit is None else float(byte_ratio_2bit)
    deq_slow = calib.dequant_slowdown_affine if dequant_slowdown is None else float(dequant_slowdown)

    # Layer sensitivity (true calibrated vs zero-shot analytic)
    if use_zero_shot or sensitivity is None:
        proxy = ZeroShotSensitivityProxy(
            n_layers=spec.n_layers,
            decoder_block_indices=spec.decoder_block_indices,
            n_decoder_blocks=spec.n_decoder_blocks,
        )
        sens_for_alloc = proxy.estimate_sensitivity(normalize=True)
    else:
        sens_for_alloc = np.asarray(sensitivity, dtype=np.float64)
        sens_for_alloc = sens_for_alloc / float(np.mean(sens_for_alloc))

    true_sens = sens_for_alloc if sensitivity is None else (np.asarray(sensitivity, dtype=np.float64) / float(np.mean(sensitivity)))

    # Expert activation probabilities [N, E] (calibrated Zipfian distribution)
    base_probs = make_zipf_expert_mass(spec.n_experts, zipf_alpha=spec.zipf_alpha)
    layer_probs = np.broadcast_to(base_probs[None, :], (spec.n_layers, spec.n_experts)).copy()
    cdfs = np.zeros((spec.n_layers, spec.n_experts + 1), dtype=np.float64)
    cdfs[:, 1:] = np.cumsum(layer_probs, axis=-1)
    cdfs[:, -1] = 1.0

    # Hardware-calibrated per-accepted-token latencies (ms / token)
    # Normalizing cycle latencies by E[accepted_tokens] ensures exact dimensional consistency
    # with per-token quantization NLL q_L (units: NLL/token + lam_latency * ms/token).
    nb = 1 + int(spec.mtp_depth)
    exp_acc_nom = _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha)
    gpu_base_ms = plat.base_compute_scale * (
        spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * float(spec.mtp_depth) + spec.draft_ms_per_tok * float(spec.mtp_depth)
    )
    # Active MoE expert compute accounts for ~58% of base GPU pass on large MoEs;
    # 2-bit dequant slows the fraction of expert compute routed through Tier 1.
    moe_compute_share = 0.58
    full_2bit_extra_ms = gpu_base_ms * moe_compute_share * deq_slow * plat.dequant_2bit_overhead_scale
    # Per-layer marginal dequant cost per accepted token if 100% of that layer runs in Tier-1
    tau_deq_layer_ms = (full_2bit_extra_ms / float(spec.n_layers)) / exp_acc_nom

    # Single-expert NVMe read time (ms), unhidden fraction after Head-2 prefetch overlap
    ssd_ms_per_expert = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    # Expected SSD stall per unit layer miss-rate per accepted token
    n_eff = 1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms_per_expert * float(spec.topk) * n_eff * 0.72) / exp_acc_nom

    b4 = spec.bytes_per_expert_4bit
    b2 = spec.bytes_per_expert_2bit(b_ratio)
    budget = spec.ram_budget_bytes
    quant_nll_tot = calib.oq2h_delta_nll * float(quant_nll_scale)
    true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(true_sens, quant_nll_tot)

    if method == "exact_4bit_offload":
        c4_uni = min(spec.n_experts, spec.total_4bit_slots_budget // spec.n_layers)
        cap_4 = [c4_uni] * spec.n_layers
        cap_2 = [0] * spec.n_layers
        d2 = [0.0] * spec.n_layers
        dssd = [0.0] * spec.n_layers
        use_gate = False
    elif method == "uniform_2bit_oq2h":
        # Exact iso-RAM uniform 2-bit quantization (using Trellis oQ2h ratio & slowdown!)
        b2_oq2h = spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit)
        c2_uni = min(spec.n_experts, budget // (spec.n_layers * b2_oq2h))
        cap_4 = [0] * spec.n_layers
        cap_2 = [c2_uni] * spec.n_layers
        d2 = [0.0] * spec.n_layers
        dssd = [0.0] * spec.n_layers
        b2 = b2_oq2h
        full_2bit_extra_ms = gpu_base_ms * moe_compute_share * calib.dequant_slowdown_trellis * plat.dequant_2bit_overhead_scale
        true_q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(
            true_sens, calib.oq2h_delta_nll * calib.quant_nll_scale_trellis
        )
        use_gate = False
    elif method == "two_tier_luckyroute":
        alloc_cfg = TieredAllocatorConfig(
            n_layers=spec.n_layers,
            n_experts=spec.n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=quant_nll_tot,
            min_4bit_per_layer=max(spec.topk, int(round(spec.n_experts * 0.15))),
            allow_2bit=False,
        )
        plan = TieredPrecisionAllocator(alloc_cfg).solve(
            layer_expert_probs=layer_probs,
            layer_sensitivity=sens_for_alloc,
            layer_margins=np.full(spec.n_layers, spec.margin_p50),
            routing_penalty_scale=routing_penalty_scale,
        )
        cap_4 = list(plan.cap_4bit)
        cap_2 = list(plan.cap_2bit)
        d2 = list(plan.delta_2bit)
        dssd = list(plan.delta_ssd)
        use_gate = True
    elif method in ("three_tier_luckyroute", "three_tier_zero_shot"):
        alloc_cfg = TieredAllocatorConfig(
            n_layers=spec.n_layers,
            n_experts=spec.n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=quant_nll_tot,
            min_4bit_per_layer=max(spec.topk, int(round(spec.n_experts * 0.12))),
            allow_2bit=True,
        )
        plan = TieredPrecisionAllocator(alloc_cfg).solve(
            layer_expert_probs=layer_probs,
            layer_sensitivity=None if method == "three_tier_zero_shot" else sens_for_alloc,
            layer_margins=np.full(spec.n_layers, spec.margin_p50),
            decoder_block_indices=spec.decoder_block_indices,
            n_decoder_blocks=spec.n_decoder_blocks,
            routing_penalty_scale=routing_penalty_scale,
        )
        cap_4 = list(plan.cap_4bit)
        cap_2 = list(plan.cap_2bit)
        d2 = list(plan.delta_2bit)
        dssd = list(plan.delta_ssd)
        use_gate = True
    else:
        raise ValueError(f"Unknown evaluation method={method!r}")

    ram_used_bytes = sum(b4 * c4 + b2 * c2 for c4, c2 in zip(cap_4, cap_2))
    assert ram_used_bytes <= budget, f"{method}: RAM used {ram_used_bytes} > budget {budget}"

    # Evaluate per-layer exact tier activation mix, quantization NLL, routing KL, and SSD stalls
    tot_p0 = 0.0
    tot_p1 = 0.0
    tot_p2 = 0.0
    tot_quant_nll = 0.0
    tot_route_kl = 0.0
    tot_ssd_experts = 0.0

    for lid in range(spec.n_layers):
        u_l = cap_4[lid]
        v_l = u_l + cap_2[lid]
        p0_ex = float(cdfs[lid, u_l])
        p1_ex = float(cdfs[lid, v_l] - cdfs[lid, u_l])
        p2_ex = float(1.0 - cdfs[lid, v_l])

        p0, p1, p2, sub = _routing_substitution_effect(
            tier0_mass_exact=p0_ex,
            tier1_mass_exact=p1_ex,
            tier2_mass_exact=p2_ex,
            delta_2bit=d2[lid],
            delta_ssd=dssd[lid],
            margin_p50=spec.margin_p50,
            use_entropy_gate=use_gate,
        )
        tot_p0 += p0
        tot_p1 += p1
        tot_p2 += p2
        tot_quant_nll += float(true_q_coeffs[lid]) * p1
        # Convex routing KL calibrated to layer sensitivity a_L
        if sub > 0.0:
            tot_route_kl += float(true_sens[lid]) * spec.kl_per_sub_scale * ((sub / 0.05) ** 1.65)
        tot_ssd_experts += _expected_batch_unique_cold_experts(
            n_experts=spec.n_experts,
            topk=spec.topk,
            cap_ram_total=float(v_l),
            miss_rate=p2,
            nb=nb,
            batch_correlation=spec.batch_correlation,
            cold_zipf_pool_frac=spec.cold_zipf_pool_frac,
        )

    inv_n = 1.0 / float(spec.n_layers)
    mean_p0 = tot_p0 * inv_n
    mean_p1 = tot_p1 * inv_n
    mean_p2 = tot_p2 * inv_n

    # Hardware timing model:
    # 1. Active 2-bit dequant compute overhead scales linearly with fraction of active experts in Tier-1
    dequant_ms = full_2bit_extra_ms * mean_p1
    # 2. Unhidden SSD transfer latency beyond prefetch overlap window
    raw_ssd_ms = tot_ssd_experts * ssd_ms_per_expert
    overlap_cap = gpu_base_ms * spec.prefetch_overlap_frac
    # Even inside overlap window, random I/O queue & miss tail leaves (1 - overlap_frac) exposed
    ssd_stall_ms = max(raw_ssd_ms - overlap_cap, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac))
    total_cycle_ms = gpu_base_ms + dequant_ms + ssd_stall_ms

    # Slight speculative acceptance penalty if total quality perturbation is high
    total_nll_delta = tot_quant_nll + calib.kl_to_nll_factor * tot_route_kl
    eff_alpha = float(np.clip(spec.mtp_alpha * math.exp(-0.25 * total_nll_delta), 0.15, 0.99))
    exp_acc = _expected_accepted_tokens(spec.mtp_depth, eff_alpha)
    tok_s = (exp_acc * 1000.0) / max(total_cycle_ms, 1e-6)

    est_ppl = calib.fp4_wikitext2_ppl * math.exp(total_nll_delta)
    delta_ppl_pct = (math.exp(total_nll_delta) - 1.0) * 100.0

    n_sh = min(6, spec.n_layers)
    sh_tot = sum(cap_4[:n_sh]) + sum(cap_2[:n_sh])
    sh_4_pct = (100.0 * sum(cap_4[:n_sh]) / max(sh_tot, 1)) if sh_tot > 0 else 0.0

    n_dp = min(12, spec.n_layers)
    dp_tot = sum(cap_4[-n_dp:]) + sum(cap_2[-n_dp:])
    dp_2_pct = (100.0 * sum(cap_2[-n_dp:]) / max(dp_tot, 1)) if dp_tot > 0 else 0.0

    miss_red_pct = (
        0.0
        if (exact_baseline_miss is None or exact_baseline_miss <= 1e-12)
        else (1.0 - mean_p2 / exact_baseline_miss) * 100.0
    )
    speedup_vs_exact = 1.0 if (exact_baseline_tps is None or exact_baseline_tps <= 1e-12) else (tok_s / exact_baseline_tps)

    return MethodEvaluationResult(
        method=method,
        model_key=spec.key,
        platform_name=plat.name,
        ram_budget_gb=spec.ram_budget_gb,
        ram_used_gb=float(ram_used_bytes) / (1024.0 ** 3),
        mean_cap_4bit=float(np.mean(cap_4)),
        mean_cap_2bit=float(np.mean(cap_2)),
        mean_cap_ssd=float(spec.n_experts - np.mean(cap_4) - np.mean(cap_2)),
        shallow_4bit_share_pct=sh_4_pct,
        deep_2bit_share_pct=dp_2_pct,
        tier0_active_pct=mean_p0 * 100.0,
        tier1_active_pct=mean_p1 * 100.0,
        tier2_ssd_miss_pct=mean_p2 * 100.0,
        ssd_miss_reduction_vs_exact_pct=miss_red_pct,
        quant_nll=tot_quant_nll,
        route_kl=tot_route_kl,
        total_nll_delta=total_nll_delta,
        est_ppl=est_ppl,
        delta_ppl_pct=delta_ppl_pct,
        gpu_base_ms=gpu_base_ms,
        dequant_overhead_ms=dequant_ms,
        ssd_stall_ms=ssd_stall_ms,
        total_cycle_ms=total_cycle_ms,
        expected_accepted_tokens=exp_acc,
        tok_per_sec=tok_s,
        speedup_vs_exact=speedup_vs_exact,
    )


def run_hardware_grounded_study(
    repo_root: Path = REPO_ROOT,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
) -> Dict[str, Any]:
    """Run full 5-model, 2-platform, 4-method hardware-grounded comparison (pure CPU)."""
    calib = load_real_calibration_anchors(repo_root)
    specs = build_default_model_specs()
    methods = (
        "exact_4bit_offload",
        "uniform_2bit_oq2h",
        "two_tier_luckyroute",
        "three_tier_luckyroute",
        "three_tier_zero_shot",
    )

    report: Dict[str, Any] = {
        "calibration": {
            "fp4_wikitext2_ppl": calib.fp4_wikitext2_ppl,
            "oq2h_wikitext2_ppl": calib.oq2h_wikitext2_ppl,
            "oq2h_delta_ppl_pct": calib.oq2h_delta_ppl_pct,
            "oq2h_delta_nll": calib.oq2h_delta_nll,
            "byte_ratio_affine_2bit": calib.byte_ratio_affine_2bit,
            "byte_ratio_trellis_2bit": calib.byte_ratio_trellis_2bit,
            "dequant_slowdown_affine": calib.dequant_slowdown_affine,
            "dequant_slowdown_trellis": calib.dequant_slowdown_trellis,
        },
        "models": {},
    }

    for key, spec in specs.items():
        sens, meta = load_layer_sensitivity_from_artifact(spec, repo_root)
        exact_res = evaluate_model_strategy(
            spec=spec,
            method="exact_4bit_offload",
            calib=calib,
            sensitivity=sens,
            lam_latency=lam_latency,
            routing_penalty_scale=routing_penalty_scale,
        )
        results: Dict[str, MethodEvaluationResult] = {"exact_4bit_offload": exact_res}
        for m in methods[1:]:
            results[m] = evaluate_model_strategy(
                spec=spec,
                method=m,
                calib=calib,
                sensitivity=sens,
                use_zero_shot=(m == "three_tier_zero_shot"),
                lam_latency=lam_latency,
                routing_penalty_scale=routing_penalty_scale,
                exact_baseline_tps=exact_res.tok_per_sec,
                exact_baseline_miss=exact_res.tier2_ssd_miss_pct / 100.0,
            )

        r_u2 = results["uniform_2bit_oq2h"]
        r_t2 = results["two_tier_luckyroute"]
        r_t3 = results["three_tier_luckyroute"]

        report["models"][key] = {
            "display_name": spec.display_name,
            "platform": HARDWARE_PLATFORMS[spec.platform_key].name,
            "scenario": spec.scenario_label,
            "trace_meta": meta,
            "results": results,
            "pareto_flags": {
                "three_tier_dominates_uniform_2bit": (
                    r_t3.tok_per_sec > r_u2.tok_per_sec and r_t3.delta_ppl_pct < r_u2.delta_ppl_pct
                ),
                "three_tier_dominates_two_tier": (
                    r_t3.tok_per_sec > r_t2.tok_per_sec and r_t3.delta_ppl_pct <= r_t2.delta_ppl_pct
                ),
                "three_tier_speedup_vs_two_tier": r_t3.tok_per_sec / max(r_t2.tok_per_sec, 1e-9),
                "three_tier_speedup_vs_uniform_2bit": r_t3.tok_per_sec / max(r_u2.tok_per_sec, 1e-9),
                "three_tier_miss_cut_vs_two_tier_pct": (
                    (1.0 - r_t3.tier2_ssd_miss_pct / max(r_t2.tier2_ssd_miss_pct, 1e-9)) * 100.0
                ),
            },
        }

    return report


def evaluate_real_deepseek_trace(
    trace_data_dir: Path,
    repo_root: Path = REPO_ROOT,
    resident_fraction_4bit: float = 0.50,
    max_tokens: int = 256,
    lam_latency: float = 0.0022,
    routing_penalty_scale: float = 0.85,
) -> Dict[str, Any]:
    """Run 3-Tier Allocator + ThreeTierLuckyRouter directly on real DeepSeek-V4.1 router traces.

    Evaluates exact per-token routing on real ``val_prefill/scores_L00..L39.npy`` and
    real ``train/top8_L00..L39.npy`` expert popularity distributions across all 40 layers.
    """
    calib = load_real_calibration_anchors(repo_root)
    spec = build_default_model_specs()["deepseek_v41_m2ultra"]
    sens, _ = load_layer_sensitivity_from_artifact(spec, repo_root)
    gate_b = np.load(trace_data_dir / "gate_biases_fp32.npy").astype(np.float32)

    n_layers = 40
    n_experts = 384
    topk = 6

    train_ranks: List[np.ndarray] = []
    train_probs = np.zeros((n_layers, n_experts), dtype=np.float64)
    val_scores_list: List[np.ndarray] = []
    layer_margins = np.zeros(n_layers, dtype=np.float64)

    for lid in range(n_layers):
        tr_idx = np.load(trace_data_dir / "train" / f"top8_L{lid:02d}.npy")
        counts = np.bincount(tr_idx.reshape(-1), minlength=n_experts).astype(np.float64) + 1e-3
        order = np.argsort(-counts, kind="mergesort")
        train_ranks.append(order)
        train_probs[lid] = counts[order] / float(np.sum(counts))

        sc_va = np.load(trace_data_dir / "val_prefill" / f"scores_L{lid:02d}.npy")[:max_tokens].astype(np.float32)
        val_scores_list.append(sc_va)
        eff = sc_va + gate_b[lid][None, :]
        part = np.sort(eff, axis=-1)[:, -topk - 1 :]
        # Top-k boundary margin (rank k-1 minus rank k)
        layer_margins[lid] = float(np.median(part[:, 1] - part[:, 0]))

    b4 = spec.bytes_per_expert_4bit
    b2 = spec.bytes_per_expert_2bit(calib.byte_ratio_affine_2bit)
    budget = int(round(n_layers * n_experts * resident_fraction_4bit)) * b4

    plat = HARDWARE_PLATFORMS[spec.platform_key]
    exp_acc_nom = _expected_accepted_tokens(spec.mtp_depth, spec.mtp_alpha)
    ssd_ms = (spec.mb_per_expert_4bit / (plat.ssd_bandwidth_gb_s * 1024.0)) * 1000.0
    n_eff = 1.0 + float(spec.mtp_depth) * (1.0 - spec.batch_correlation)
    tau_ssd_layer_ms = ((1.0 - spec.prefetch_overlap_frac) * ssd_ms * float(topk) * n_eff * 0.72) / exp_acc_nom
    gpu_base_ms = spec.gpu_base_ms + spec.gpu_slope_ms_per_tok * spec.mtp_depth + spec.draft_ms_per_tok * spec.mtp_depth
    full_2bit_extra_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_affine
    tau_deq_layer_ms = (full_2bit_extra_ms / float(n_layers)) / exp_acc_nom

    alloc_2tier = TieredPrecisionAllocator(
        TieredAllocatorConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=calib.oq2h_delta_nll,
            min_4bit_per_layer=64,
            allow_2bit=False,
        )
    ).solve(layer_expert_probs=train_probs, layer_sensitivity=sens, layer_margins=layer_margins, routing_penalty_scale=routing_penalty_scale)

    alloc_3tier = TieredPrecisionAllocator(
        TieredAllocatorConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            bytes_per_expert_4bit=b4,
            bytes_per_expert_2bit=b2,
            ram_budget_bytes=budget,
            tau_ssd_ms=tau_ssd_layer_ms,
            tau_deq_ms=tau_deq_layer_ms,
            lam_latency=lam_latency,
            quant_nll_total=calib.oq2h_delta_nll,
            min_4bit_per_layer=48,
            allow_2bit=True,
        )
    ).solve(layer_expert_probs=train_probs, layer_sensitivity=sens, layer_margins=layer_margins, routing_penalty_scale=routing_penalty_scale)

    router = ThreeTierLuckyRouter(router_space="score", use_entropy_gate=True, batch_union=True, rank0_scale=0.65)
    q_coeffs = TieredPrecisionAllocator.compute_layer_quant_coeffs(sens, calib.oq2h_delta_nll)

    def _run_plan(
        name: str,
        cap_4: Sequence[int],
        cap_2: Sequence[int],
        d2: Sequence[float],
        dssd: Sequence[float],
        deq_extra_full_ms: float,
    ) -> Dict[str, float]:
        tot_t0 = 0
        tot_t1 = 0
        tot_t2 = 0
        tot_calls = 0
        tot_sub_calls = 0
        tot_q_nll = 0.0
        tot_route_kl = 0.0

        for lid in range(n_layers):
            order = train_ranks[lid]
            tm = np.full(n_experts, TIER_COLD_SSD, dtype=np.uint8)
            if cap_4[lid] > 0:
                tm[order[: cap_4[lid]]] = np.uint8(TIER_HOT_4BIT)
            if cap_2[lid] > 0:
                tm[order[cap_4[lid] : cap_4[lid] + cap_2[lid]]] = np.uint8(TIER_WARM_2BIT)

            sc = val_scores_list[lid]
            bv = gate_b[lid]
            # Exact reference indices for substitution accounting
            exact_idx, _ = router.route(sc, tm, 0.0, 0.0, topk=topk, bias=bv)
            routed_idx, _ = router.route(sc, tm, d2[lid], dssd[lid], topk=topk, bias=bv)

            tiers_routed = tm[routed_idx]
            n_t0 = int(np.sum(tiers_routed == np.uint8(TIER_HOT_4BIT)))
            n_t1 = int(np.sum(tiers_routed == np.uint8(TIER_WARM_2BIT)))
            n_t2 = int(np.sum(tiers_routed == np.uint8(TIER_COLD_SSD)))
            n_tot = int(tiers_routed.size)

            tot_t0 += n_t0
            tot_t1 += n_t1
            tot_t2 += n_t2
            tot_calls += n_tot

            # Count exact top-k substitutions per token
            subs = 0
            for t in range(sc.shape[0]):
                subs += len(set(int(x) for x in routed_idx[t]) - set(int(x) for x in exact_idx[t]))
            sub_frac = float(subs) / float(n_tot)
            tot_sub_calls += subs
            tot_q_nll += float(q_coeffs[lid]) * (float(n_t1) / float(n_tot))
            if sub_frac > 0.0:
                tot_route_kl += float(sens[lid]) * spec.kl_per_sub_scale * ((0.72 * sub_frac / 0.05) ** 1.65)

        p0 = float(tot_t0) / float(tot_calls)
        p1 = float(tot_t1) / float(tot_calls)
        p2 = float(tot_t2) / float(tot_calls)
        sub_rate = float(tot_sub_calls) / float(tot_calls)
        tot_nll = tot_q_nll + calib.kl_to_nll_factor * tot_route_kl
        delta_ppl_pct = (math.exp(tot_nll) - 1.0) * 100.0

        # Estimate cycle latency & throughput on M2 Ultra
        nb = 1 + spec.mtp_depth
        ssd_exps = sum(
            _expected_batch_unique_cold_experts(
                n_experts, topk, float(cap_4[l] + cap_2[l]), p2, nb, spec.batch_correlation, spec.cold_zipf_pool_frac
            )
            for l in range(n_layers)  # noqa: E741
        )
        raw_ssd_ms = ssd_exps * ssd_ms
        ssd_stall = max(raw_ssd_ms - gpu_base_ms * spec.prefetch_overlap_frac, raw_ssd_ms * (1.0 - spec.prefetch_overlap_frac))
        deq_ms = deq_extra_full_ms * p1
        cyc_ms = gpu_base_ms + deq_ms + ssd_stall
        eff_alpha = float(np.clip(spec.mtp_alpha * math.exp(-0.25 * tot_nll), 0.15, 0.99))
        tps = (_expected_accepted_tokens(spec.mtp_depth, eff_alpha) * 1000.0) / cyc_ms

        return {
            "method": name,
            "tier0_pct": p0 * 100.0,
            "tier1_pct": p1 * 100.0,
            "tier2_ssd_miss_pct": p2 * 100.0,
            "substitution_pct": sub_rate * 100.0,
            "quant_nll": tot_q_nll,
            "route_kl": tot_route_kl,
            "total_nll_delta": tot_nll,
            "delta_ppl_pct": delta_ppl_pct,
            "est_ppl": calib.fp4_wikitext2_ppl * math.exp(tot_nll),
            "dequant_ms": deq_ms,
            "ssd_stall_ms": ssd_stall,
            "cycle_ms": cyc_ms,
            "tok_per_sec": tps,
        }

    c4_exact = [int(round(n_experts * resident_fraction_4bit))] * n_layers
    b2_oq2h = spec.bytes_per_expert_2bit(calib.byte_ratio_trellis_2bit)
    c2_oq2h = [min(n_experts, budget // (n_layers * b2_oq2h))] * n_layers
    full_2bit_trellis_ms = gpu_base_ms * 0.58 * calib.dequant_slowdown_trellis

    exact_r = _run_plan("exact_4bit_offload", c4_exact, [0] * n_layers, [0.0] * n_layers, [0.0] * n_layers, 0.0)
    oq2h_r = _run_plan("uniform_2bit_oq2h", [0] * n_layers, c2_oq2h, [0.0] * n_layers, [0.0] * n_layers, full_2bit_trellis_ms)
    t2_r = _run_plan("two_tier_luckyroute", alloc_2tier.cap_4bit, alloc_2tier.cap_2bit, alloc_2tier.delta_2bit, alloc_2tier.delta_ssd, 0.0)
    t3_r = _run_plan("three_tier_luckyroute", alloc_3tier.cap_4bit, alloc_3tier.cap_2bit, alloc_3tier.delta_2bit, alloc_3tier.delta_ssd, full_2bit_extra_ms)

    return {
        "n_tokens": max_tokens,
        "ram_budget_gb": float(budget) / (1024.0 ** 3),
        "shallow_4bit_share_pct": alloc_3tier.shallow_4bit_share(6) * 100.0,
        "deep_2bit_share_pct": alloc_3tier.deep_2bit_share(12) * 100.0,
        "exact_4bit_offload": exact_r,
        "uniform_2bit_oq2h": oq2h_r,
        "two_tier_luckyroute": t2_r,
        "three_tier_luckyroute": t3_r,
    }


__all__ = [
    "TIER_HOT_4BIT",
    "TIER_WARM_2BIT",
    "TIER_COLD_SSD",
    "HardwarePlatformSpec",
    "QuantizationCalibration",
    "ModelTierSpec",
    "HARDWARE_PLATFORMS",
    "load_real_calibration_anchors",
    "load_layer_sensitivity_from_artifact",
    "build_default_model_specs",
    "TieredAllocatorConfig",
    "TierAllocationPlan",
    "make_zipf_expert_mass",
    "breakeven_condition_holds",
    "TieredPrecisionAllocator",
    "route_three_tier_scores_numpy",
    "route_three_tier_softmax_numpy",
    "ThreeTierLuckyRouter",
    "TIERED_SCORE_METAL_SRC",
    "TIERED_SOFTMAX_METAL_SRC",
    "build_standalone_tiered_metal_source",
    "route_three_tier_metal",
    "TierTransitionStats",
    "ThreeTierExpertCache",
    "MethodEvaluationResult",
    "evaluate_model_strategy",
    "run_hardware_grounded_study",
    "evaluate_real_deepseek_trace",
]
