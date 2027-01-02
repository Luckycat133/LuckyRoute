from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from luckyroute._online_calibration import ZeroShotSensitivityConfig, ZeroShotSensitivityProxy, pearson_corr, spearman_corr
from luckyroute._online_clique import CoActivationCliqueCache, CoActivationCliqueConfig

def _corr_metrics(a_hat: np.ndarray, kl: np.ndarray, n_layers: int, max_min_ratio: float) -> Dict[str, float]:
    return {"n_layers": float(n_layers), "spearman_rho": spearman_corr(a_hat, kl), "pearson_r": pearson_corr(a_hat, kl), "log_pearson_r": pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))), "measured_max_min_ratio": max_min_ratio}

def evaluate_zero_shot_proxy_cross_model(artifacts_dir: Path | str, cfg: Optional[ZeroShotSensitivityConfig] = None) -> Dict[str, Dict[str, float]]:
    root, cfg, report = Path(artifacts_dir), cfg or ZeroShotSensitivityConfig(), {}
    if (ds_path := root / "deepseek_v41_profiles_v2.json").exists():
        sens = json.loads(ds_path.read_text())["layer_sensitivity"]
        kl = np.array([r["measured_kl_d035"] for r in sens], dtype=np.float64)
        a_hat = ZeroShotSensitivityProxy(n_layers=len(sens), cfg=cfg).estimate_sensitivity(normalize=True)
        report["DeepSeek-V4.1-Flash"] = _corr_metrics(a_hat, kl, len(sens), float(np.max(kl) / max(np.min(kl), 1e-12)))
    for label, rel in [("GLM-5.3-Flash", "generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"), ("NemoChonk-Nano-95B", "generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"), ("Qwen4-35B-A3B", "generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json"), ("Mistral-5-Nano-95B", "generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json")]:
        if not (fp := root / rel).exists(): continue
        d = json.loads(fp.read_text()); layers, meta = d["depth_sensitivity"]["layers"], d["meta"]
        proxy = ZeroShotSensitivityProxy(n_layers=len(layers), decoder_block_indices=[int(r.get("decoder_block_idx", r["layer"])) for r in layers], n_decoder_blocks=int(meta.get("n_decoder_blocks", meta["n_layers"])), cfg=cfg)
        report[label] = _corr_metrics(proxy.estimate_sensitivity(normalize=True), np.array([float(r["kl"]) for r in layers], dtype=np.float64), len(layers), float(d["depth_sensitivity"]["max_min_ratio"]))
    return report

def run_synthetic_markov_clique_ablation(n_layers: int = 8, n_experts: int = 128, topk: int = 4, cap: int = 40, n_regimes: int = 4, tokens_per_regime: int = 120, n_switches: int = 6, seed: int = 42) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    shared, bs = np.arange(0, 12, dtype=np.int64), (n_experts - 12) // n_regimes
    cliques = [[rng.permutation(np.arange(12 + r * bs, 12 + (r + 1) * bs, dtype=np.int64)) for _ in range(n_layers)] for r in range(n_regimes)]
    total_tok = n_switches * tokens_per_regime
    trace = np.zeros((n_layers, total_tok, topk), dtype=np.int64)
    for seg_i in range(n_switches):
        reg = seg_i % n_regimes
        for dt in range(tokens_per_regime):
            t, hw = seg_i * tokens_per_regime + dt, int(rng.integers(0, 4))
            for l in range(n_layers):  # noqa: E741
                pool = cliques[reg][l]; off = (hw * 6) % max(len(pool) - 6, 1); hw_ex = pool[off : off + 5]
                chosen = [int(rng.choice(shared))]
                while len(chosen) < topk:
                    if (cand := int(rng.choice(hw_ex if rng.random() < 0.85 else pool))) not in chosen: chosen.append(cand)
                trace[l, t] = chosen
    out: Dict[str, Dict[str, float]] = {}
    for pol in ("lru", "lfu"):
        res, rcnt = np.zeros((n_layers, n_experts), dtype=bool), np.zeros(n_layers, dtype=np.int64)
        last, freq = np.full((n_layers, n_experts), -1, dtype=np.int32), np.zeros((n_layers, n_experts), dtype=np.float32)
        misses = refs = ps_m = ps_r = 0
        for t in range(total_tok):
            is_ps = t >= tokens_per_regime and (t % tokens_per_regime) < 24
            for l in range(n_layers):  # noqa: E741
                ex = np.unique(trace[l, t]); refs += ex.size; ps_r += ex.size if is_ps else 0
                for e in ex.tolist():
                    if not res[l, e]:
                        misses += 1; ps_m += 1 if is_ps else 0
                        if rcnt[l] >= cap:
                            ridx = np.flatnonzero(res[l])
                            vic = int(ridx[int(np.argmin(last[l, ridx] if pol == "lru" else freq[l, ridx] + 1e-6 * last[l, ridx]))])
                            res[l, vic] = False; rcnt[l] -= 1
                        res[l, e] = True; rcnt[l] += 1
                    last[l, e] = t; freq[l, e] += 1.0
        out[pol] = {"demand_miss_rate": misses / max(refs, 1), "post_switch_miss_rate": ps_m / max(ps_r, 1), "prefetch_window_precision": 0.0}
    for label, pf_k in (("clique_evict", 0), ("clique_cache", 2)):
        cache = CoActivationCliqueCache(CoActivationCliqueConfig(n_layers=n_layers, n_experts=n_experts, topk=topk, prefetch_k=pf_k, prefetch_threshold=0.45), capacities=[cap] * n_layers)
        ps_m = ps_r = 0
        for t in range(total_tok):
            m_t, r_t, _ = cache.step_token([trace[l, t] for l in range(n_layers)])  # noqa: E741
            if t >= tokens_per_regime and (t % tokens_per_regime) < 24: ps_m += m_t; ps_r += r_t
        out[label] = {"demand_miss_rate": cache.stats.demand_miss_rate, "post_switch_miss_rate": ps_m / max(ps_r, 1), "prefetch_immediate_precision": cache.stats.prefetch_immediate_precision, "prefetch_window_precision": cache.stats.prefetch_window_precision, "memory_bytes": float(cache.tracker.memory_bytes)}
    return out
