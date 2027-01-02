from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
from luckyroute.online_luckyroute import ZeroShotSensitivityConfig, ZeroShotSensitivityProxy

TIER_HOT_4BIT: int = 0
TIER_WARM_2BIT: int = 1
TIER_COLD_SSD: int = 2
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class HardwarePlatformSpec:
    name: str; total_ram_gb: float; wired_ram_cap_gb: float; uma_bandwidth_gb_s: float; ssd_bandwidth_gb_s: float
    dequant_2bit_overhead_scale: float = 1.0; base_compute_scale: float = 1.0


@dataclass(frozen=True)
class QuantizationCalibration:
    fp4_wikitext2_ppl: float = 2.9953; fp4_wikitext2_nll: float = 1.097044; fp4_wikitext2_wall_s: float = 42.64; fp4_wikitext2_miss_pct: float = 20.644
    oq2h_wikitext2_ppl: float = 3.1578; oq2h_wikitext2_nll: float = 1.149871; oq2h_wikitext2_wall_s: float = 34.86
    oq2h_delta_ppl_pct: float = 5.425; oq2h_delta_nll: float = 0.052827
    byte_ratio_affine_2bit: float = 0.55; byte_ratio_trellis_2bit: float = 0.625
    dequant_slowdown_trellis: float = 0.72; dequant_slowdown_affine: float = 0.36; kl_to_nll_factor: float = 0.38
    quant_nll_scale_affine: float = 1.10; quant_nll_scale_trellis: float = 1.00


@dataclass(frozen=True)
class ModelTierSpec:
    key: str; display_name: str; platform_key: str; n_layers: int; n_experts: int; topk: int
    mb_per_expert_4bit: float; resident_fraction_4bit: float; router_space: str
    gpu_base_ms: float; gpu_slope_ms_per_tok: float; draft_ms_per_tok: float; mtp_depth: int; mtp_alpha: float
    prefetch_overlap_frac: float; batch_correlation: float; cold_zipf_pool_frac: float; zipf_alpha: float
    margin_p50: float; kl_per_sub_scale: float
    decoder_block_indices: Optional[Tuple[int, ...]] = None; n_decoder_blocks: Optional[int] = None
    trace_filename: Optional[str] = None; scenario_label: str = "Standard Offload"

    @property
    def bytes_per_expert_4bit(self) -> int: return int(round(self.mb_per_expert_4bit * 1024.0 * 1024.0))
    def bytes_per_expert_2bit(self, byte_ratio: float = 0.55) -> int: return int(round(self.bytes_per_expert_4bit * float(byte_ratio)))
    @property
    def total_4bit_slots_budget(self) -> int: return int(round(self.n_layers * self.n_experts * self.resident_fraction_4bit))
    @property
    def ram_budget_bytes(self) -> int: return self.total_4bit_slots_budget * self.bytes_per_expert_4bit
    @property
    def ram_budget_gb(self) -> float: return float(self.ram_budget_bytes) / (1024.0 ** 3)


HARDWARE_PLATFORMS: Dict[str, HardwarePlatformSpec] = {
    "mac_studio_m2_ultra_192gb": HardwarePlatformSpec("Mac Studio M2 Ultra (192 GB UMA)", 192.0, 172.0, 800.0, 5.30, 1.00, 1.00),
    "mac_mini_m5_pro_64gb": HardwarePlatformSpec("Mac mini M5 Pro (64 GB UMA, NAX)", 64.0, 48.0, 307.0, 5.50, 0.88, 1.45),
}


def load_real_calibration_anchors(repo_root: Path = REPO_ROOT) -> QuantizationCalibration:
    fp4_path, oq2h_path = repo_root / "benchmarks/results/wikitext2_ppl_fp4.json", repo_root / "benchmarks/results/wikitext2_ppl_oq2h.json"
    d = QuantizationCalibration()
    if not fp4_path.exists() or not oq2h_path.exists(): return d
    try:
        fp4, oq2h = json.loads(fp4_path.read_text()), json.loads(oq2h_path.read_text())
        ex, oe = fp4["ExactBaseline"], next(iter(oq2h.values()))
        fp4_ppl, fp4_nll, fp4_wall, fp4_miss = float(ex["ppl"]), float(ex["mean_nll"]), float(ex["wall_s"]), float(ex["cold_miss_rate_pct"])
        oq2h_ppl, oq2h_nll, oq2h_wall = float(oe["ppl"]), float(oe["mean_nll"]), float(oe["wall_s"])
        eg_champ, eg_iso = fp4.get("EntropyGated_Champion"), fp4.get("EntropyGated_IsoMiss")
        deq_t, kl_nll = d.dequant_slowdown_trellis, d.kl_to_nll_factor
        if eg_champ is not None:
            spp = max(0.0, (fp4_wall - float(eg_champ["wall_s"])) / max(1e-3, fp4_miss - float(eg_champ["cold_miss_rate_pct"])))
            gpu4 = max(8.0, fp4_wall - spp * fp4_miss)
            deq_t = float(np.clip((max(gpu4, oq2h_wall - spp * 2.8) / gpu4) - 1.0, 0.25, 1.25))
        if eg_iso is not None and float(eg_iso.get("kl_mean", 0.0)) > 0.0:
            kl_nll = float(np.clip((float(eg_iso["mean_nll"]) - fp4_nll) / float(eg_iso["kl_mean"]), 0.20, 0.65))
        return QuantizationCalibration(fp4_ppl, fp4_nll, fp4_wall, fp4_miss, oq2h_ppl, oq2h_nll, oq2h_wall, float(oe["delta_ppl_pct_vs_fp4"]), max(1e-6, oq2h_nll - fp4_nll), d.byte_ratio_affine_2bit, d.byte_ratio_trellis_2bit, deq_t, 0.5 * deq_t, kl_nll, d.quant_nll_scale_affine, d.quant_nll_scale_trellis)
    except Exception: return d


def load_layer_sensitivity_from_artifact(spec: ModelTierSpec, repo_root: Path = REPO_ROOT) -> Tuple[np.ndarray, Dict[str, Any]]:
    gen_dir, meta = repo_root / "artifacts/generalization", {"source": "zero_shot_proxy"}
    if spec.trace_filename and (gen_dir / spec.trace_filename).exists():
        data = json.loads((gen_dir / spec.trace_filename).read_text()); ds = data.get("depth_sensitivity", {}); layers = ds.get("layers", [])
        if len(layers) == spec.n_layers:
            raw = np.array([max(float(r["kl"]), 1e-8) for r in layers], dtype=np.float64)
            return raw / float(np.mean(raw)), {"source": spec.trace_filename, "max_min_ratio": float(ds.get("max_min_ratio", np.max(raw) / np.min(raw))), "shallow_to_deep_ratio": float(ds.get("shallow_to_deep_ratio", 1.0)), "exact_miss_rate": float(data.get("pareto", {}).get("exact", {}).get("miss_rate", 0.0)), "margin_p50": float(data.get("margin_skew", {}).get("p50", spec.margin_p50)), "layer_miss_rates": [float(r.get("layer_miss_rate", 0.0)) for r in layers]}
    ds_path = repo_root / "artifacts/deepseek_v41_profiles.json"
    if spec.key.startswith("deepseek_v41") and ds_path.exists():
        layers = json.loads(ds_path.read_text()).get("layer_sensitivity", [])
        if len(layers) == spec.n_layers:
            raw = np.array([max(float(r.get("probe_kl_est", r.get("kl", 1e-8))), 1e-8) for r in layers], dtype=np.float64)
            return raw / float(np.mean(raw)), {"source": ds_path.name, "max_min_ratio": float(np.max(raw) / np.min(raw)), "shallow_to_deep_ratio": float(np.mean(raw[:6]) / np.mean(raw[-6:])), "margin_p50": spec.margin_p50}
    est = ZeroShotSensitivityProxy(spec.n_layers, decoder_block_indices=spec.decoder_block_indices, n_decoder_blocks=spec.n_decoder_blocks, cfg=ZeroShotSensitivityConfig()).estimate_sensitivity(normalize=True)
    k = max(1, spec.n_layers // 6)
    meta.update({"max_min_ratio": float(np.max(est) / np.min(est)), "shallow_to_deep_ratio": float(np.mean(est[:k]) / np.mean(est[-k:]))})
    return est, meta


def build_default_model_specs() -> Dict[str, ModelTierSpec]:
    P2, P5 = "mac_studio_m2_ultra_192gb", "mac_mini_m5_pro_64gb"
    return {
        "deepseek_v41_m2ultra": ModelTierSpec("deepseek_v41_m2ultra", "DeepSeek-V4.1-Flash (192GB M2 Ultra, r=0.50)", P2, 40, 384, 6, 18.80, 0.50, "score", 59.0, 1.85, 0.55, 4, 0.82, 0.68, 0.38, 0.26, 0.92, 0.055, 0.0042, scenario_label="Flagship 475 GiB Offload (146 GiB RAM)"),
        "glm53_flash_m2ultra": ModelTierSpec("glm53_flash_m2ultra", "GLM-5.3-Flash 320B (192GB M2 Ultra, r=0.48)", P2, 42, 288, 8, 14.16, 0.48, "score", 50.0, 1.70, 0.65, 3, 0.74, 0.62, 0.36, 0.30, 0.74, 0.0417, 0.0026, tuple(range(3, 45)), 45, "gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json", "High-Churn 174 GiB Offload"),
        "mistral5_flash_m2ultra": ModelTierSpec("mistral5_flash_m2ultra", "Mistral-5-Flash 422B (192GB M2 Ultra, r=0.50)", P2, 36, 512, 10, 10.50, 0.50, "score", 56.0, 1.95, 0.60, 3, 0.72, 0.66, 0.34, 0.25, 0.88, 0.045, 0.0024, scenario_label="Zero-Shot 226 GiB Offload"),
        "mistral5_nano_m5pro_r65": ModelTierSpec("mistral5_nano_m5pro_r65", "Mistral-5-Nano 95B (64GB M5 Pro, r=0.65 default)", P5, 28, 512, 10, 3.34, 0.65, "score", 34.0, 1.20, 0.50, 3, 0.62, 0.64, 0.34, 0.25, 0.86, 0.0357, 0.0022, trace_filename="gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json", scenario_label="Consumer 48 GiB Wired Cap"),
        "mistral5_nano_m5pro_r72": ModelTierSpec("mistral5_nano_m5pro_r72", "Mistral-5-Nano 95B (64GB M5 Pro, r=0.72 high-hit)", P5, 28, 512, 10, 3.34, 0.72, "score", 34.0, 1.20, 0.50, 3, 0.62, 0.74, 0.34, 0.25, 0.98, 0.0357, 0.0018, trace_filename="gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_ext1024_r072.json", scenario_label="56 GiB Tuned Wired Cap (Near-Break-Even)"),
        "qwen4_35b_m5pro_r48": ModelTierSpec("qwen4_35b_m5pro_r48", "Qwen4-35B-A3B (64GB M5 Pro, r=0.48 constrained)", P5, 40, 256, 8, 1.77, 0.48, "softmax", 29.0, 1.05, 0.45, 3, 0.68, 0.64, 0.36, 0.25, 0.86, 0.1562, 0.0032, trace_filename="gen_Qwen4-35B-A3B-oQ4e-mtp.json", scenario_label="Multi-Tenant / Long-Context 64 GB"),
        "qwen4_35b_m5pro_r85_breakeven": ModelTierSpec("qwen4_35b_m5pro_r85_breakeven", "Qwen4-35B-A3B (64GB M5 Pro, r=0.85 saturated)", P5, 40, 256, 8, 1.77, 0.85, "softmax", 29.0, 1.05, 0.45, 3, 0.68, 0.82, 0.36, 0.25, 1.05, 0.1562, 0.0032, trace_filename="gen_Qwen4-35B-A3B-oQ4e-mtp.json", scenario_label="Saturated Cache Break-Even Boundary (>98.5% Hit)"),
    }


