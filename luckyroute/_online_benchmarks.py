from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from luckyroute._online_calibration import ZeroShotSensitivityConfig

import numpy as np

from luckyroute._online_calibration import ZeroShotSensitivityProxy, pearson_corr, spearman_corr
from luckyroute._online_clique import CoActivationCliqueCache, CoActivationCliqueConfig, OnlineCoActivationTracker

def evaluate_zero_shot_proxy_cross_model(
    artifacts_dir: Path | str,
    cfg: Optional[ZeroShotSensitivityConfig] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate ZeroShotSensitivityProxy (Tier 0 cold-start) against ALL measured models.

    Reads:
      - `artifacts/deepseek_v41_profiles_v2.json`
      - `artifacts/generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json`
      - `artifacts/generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json`
      - `artifacts/generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json`
      - `artifacts/generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json`
    """
    root = Path(artifacts_dir)
    cfg = cfg or ZeroShotSensitivityConfig()
    report: Dict[str, Dict[str, float]] = {}

    # 1. DeepSeek-V4.1
    ds_path = root / "deepseek_v41_profiles_v2.json"
    if ds_path.exists():
        d = json.loads(ds_path.read_text())
        sens = d["layer_sensitivity"]
        kl = np.array([r["measured_kl_d035"] for r in sens], dtype=np.float64)
        proxy = ZeroShotSensitivityProxy(n_layers=len(sens), cfg=cfg)
        a_hat = proxy.estimate_sensitivity(normalize=True)
        report["DeepSeek-V4.1-Flash"] = {
            "n_layers": float(len(sens)),
            "spearman_rho": spearman_corr(a_hat, kl),
            "pearson_r": pearson_corr(a_hat, kl),
            "log_pearson_r": pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))),
            "measured_max_min_ratio": float(np.max(kl) / max(np.min(kl), 1e-12)),
        }

    # 2. Generalization JSONs
    gen_files = [
        ("GLM-5.3-Flash", "generalization/gen_Jundot-GLM-5.3-Flash-oQ4e-mtp.json"),
        ("NemoChonk-Nano-95B", "generalization/gen_NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp.json"),
        ("Qwen4-35B-A3B", "generalization/gen_Qwen4-35B-A3B-oQ4e-mtp.json"),
        ("Mistral-5-Nano-95B", "generalization/gen_Mistral-5-Nano-95B-MLX-Lossless.json"),
    ]
    for label, rel in gen_files:
        fp = root / rel
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        layers = d["depth_sensitivity"]["layers"]
        meta = d["meta"]
        n_blk = int(meta.get("n_decoder_blocks", meta["n_layers"]))
        bidx = [int(r.get("decoder_block_idx", r["layer"])) for r in layers]
        kl = np.array([float(r["kl"]) for r in layers], dtype=np.float64)
        proxy = ZeroShotSensitivityProxy(
            n_layers=len(layers),
            decoder_block_indices=bidx,
            n_decoder_blocks=n_blk,
            cfg=cfg,
        )
        a_hat = proxy.estimate_sensitivity(normalize=True)
        report[label] = {
            "n_layers": float(len(layers)),
            "spearman_rho": spearman_corr(a_hat, kl),
            "pearson_r": pearson_corr(a_hat, kl),
            "log_pearson_r": pearson_corr(np.log(a_hat), np.log(np.maximum(kl, 1e-9))),
            "measured_max_min_ratio": float(d["depth_sensitivity"]["max_min_ratio"]),
        }

    return report


def run_synthetic_markov_clique_ablation(
    n_layers: int = 8,
    n_experts: int = 128,
    topk: int = 4,
    cap: int = 40,
    n_regimes: int = 4,
    tokens_per_regime: int = 120,
    n_switches: int = 6,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Deterministic planted cross-layer clique benchmark comparing LRU, LFU, and CliqueCache."""
    rng = np.random.default_rng(seed)
    # Build n_regimes distinct multi-layer expert highways (disjoint core + shared syntax)
    shared_experts = np.arange(0, 12, dtype=np.int64)
    cliques: List[List[np.ndarray]] = []
    block_size = (n_experts - 12) // n_regimes
    for r in range(n_regimes):
        base = 12 + r * block_size
        # Each regime has 2 sub-highways per layer with strong L -> L+1 transitions
        reg_layers = []
        for l in range(n_layers):  # noqa: E741
            perm = rng.permutation(np.arange(base, base + block_size, dtype=np.int64))
            reg_layers.append(perm)
        cliques.append(reg_layers)

    # Generate multi-regime trace with topic switches (A -> B -> C -> D -> A -> B)
    regime_seq = [i % n_regimes for i in range(n_switches)]
    total_tok = len(regime_seq) * tokens_per_regime
    trace = np.zeros((n_layers, total_tok, topk), dtype=np.int64)
    for seg_i, reg in enumerate(regime_seq):
        for dt in range(tokens_per_regime):
            t = seg_i * tokens_per_regime + dt
            # Pick a sub-highway id h in {0..3} that stays correlated across L=0..n_layers-1!
            hw = int(rng.integers(0, 4))
            for l in range(n_layers):  # noqa: E741
                pool = cliques[reg][l]
                sub_start = (hw * 6) % max(len(pool) - 6, 1)
                highway_ex = pool[sub_start : sub_start + 5]
                # 1 shared syntax expert + (topk - 1) highway experts (85% highway, 15% regime tail)
                chosen = [int(rng.choice(shared_experts))]
                while len(chosen) < topk:
                    if rng.random() < 0.85:
                        cand = int(rng.choice(highway_ex))
                    else:
                        cand = int(rng.choice(pool))
                    if cand not in chosen:
                        chosen.append(cand)
                trace[l, t] = chosen

    # Evaluate LRU, LFU, CliqueEvict (pf=0), and CliqueCache (pf=2)
    out: Dict[str, Dict[str, float]] = {}

    # 1. Baseline LRU and LFU
    for pol in ("lru", "lfu"):
        res = np.zeros((n_layers, n_experts), dtype=bool)
        rcnt = np.zeros(n_layers, dtype=np.int64)
        last = np.full((n_layers, n_experts), -1, dtype=np.int32)
        freq = np.zeros((n_layers, n_experts), dtype=np.float32)
        misses = refs = ps_m = ps_r = 0
        for t in range(total_tok):
            is_ps = (t >= tokens_per_regime) and ((t % tokens_per_regime) < 24)
            for l in range(n_layers):  # noqa: E741
                ex = np.unique(trace[l, t])
                refs += ex.size
                if is_ps:
                    ps_r += ex.size
                for e_raw in ex:
                    e = int(e_raw)
                    if not res[l, e]:
                        misses += 1
                        if is_ps:
                            ps_m += 1
                        if rcnt[l] >= cap:
                            ridx = np.flatnonzero(res[l])
                            if pol == "lru":
                                vic = int(ridx[int(np.argmin(last[l, ridx]))])
                            else:
                                vic = int(ridx[int(np.argmin(freq[l, ridx] + 1e-6 * last[l, ridx]))])
                            res[l, vic] = False
                            rcnt[l] -= 1
                        res[l, e] = True
                        rcnt[l] += 1
                    last[l, e] = t
                    freq[l, e] += 1.0
        out[pol] = {
            "demand_miss_rate": misses / max(refs, 1),
            "post_switch_miss_rate": ps_m / max(ps_r, 1),
            "prefetch_window_precision": 0.0,
        }

    # 2. CliqueEvict (prefetch_k=0) and CliqueCache (prefetch_k=2)
    for label, pf_k in (("clique_evict", 0), ("clique_cache", 2)):
        ccfg = CoActivationCliqueConfig(
            n_layers=n_layers,
            n_experts=n_experts,
            topk=topk,
            prefetch_k=pf_k,
            prefetch_threshold=0.45,
        )
        cache = CoActivationCliqueCache(ccfg, capacities=[cap] * n_layers)
        ps_m = ps_r = 0
        for t in range(total_tok):
            is_ps = (t >= tokens_per_regime) and ((t % tokens_per_regime) < 24)
            m_t, r_t, _ = cache.step_token([trace[l, t] for l in range(n_layers)])  # noqa: E741
            if is_ps:
                ps_m += m_t
                ps_r += r_t
        out[label] = {
            "demand_miss_rate": cache.stats.demand_miss_rate,
            "post_switch_miss_rate": ps_m / max(ps_r, 1),
            "prefetch_immediate_precision": cache.stats.prefetch_immediate_precision,
            "prefetch_window_precision": cache.stats.prefetch_window_precision,
            "memory_bytes": float(cache.tracker.memory_bytes),
        }

    return out
