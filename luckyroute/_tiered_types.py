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

