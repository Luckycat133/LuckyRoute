"""Evaluation helpers, bundle export, and frontier model loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn

from .joint_allocator import fit_empirical_kl_exponent, solve_model_joint_profiles
from ._generalize_store import (
    _Mistral5TensorStore,
    _infer_m5_quant_spec,
    _require_mlx,
)

def _compute_layer_hot_and_embs(
    idxs: np.ndarray,
    scs: np.ndarray,
    gate_w: np.ndarray,
    router_bias: Optional[np.ndarray],
    resident_k: int,
    n_experts: int,
    bias_on_score: bool,
) -> Tuple[np.ndarray, List[float], np.ndarray]:
    """Compute Zipf hot_mask, exact selection margins, and 32-d spectral functional embeddings for one layer."""
    counts = np.bincount(idxs.reshape(-1), minlength=n_experts)
    top_hot = np.argsort(-counts)[:resident_k]
    hm = np.zeros((n_experts,), dtype=np.bool_)
    hm[top_hot] = True

    keys = scs + router_bias[None, :] if (router_bias is not None and bias_on_score) else scs
    margins: List[float] = []
    n_check = min(len(keys), 512)
    for t in range(n_check):
        sel = idxs[t]
        cold_sel = [int(e) for e in sel if not hm[e]]
        if not cold_sel:
            continue
        sel_set = set(sel.tolist())
        best_hot = max((keys[t, e] for e in range(n_experts) if hm[e] and e not in sel_set), default=0.0)
        for ce in cold_sel:
            margins.append(float(keys[t, ce] - best_hot))

    gw = gate_w.astype(np.float32)
    gw_n = gw / np.maximum(np.linalg.norm(gw, axis=-1, keepdims=True), 1e-8)
    sc_c = (scs - scs.mean(axis=0, keepdims=True)).T
    sc_n = sc_c / np.maximum(np.linalg.norm(sc_c, axis=-1, keepdims=True), 1e-8)
    sim = 0.5 * (gw_n @ gw_n.T) + 0.5 * (sc_n @ sc_n.T)
    ev, evec = np.linalg.eigh(sim)
    ei = np.argsort(ev)[::-1][:32]
    u = evec[:, ei] * np.sqrt(np.maximum(ev[ei], 1e-6))[None, :]
    emb = (u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
    return hm, margins, emb


def _run_head2_v2_eval(
    family: str,
    n_layers: int,
    n_experts: int,
    topk: int,
    score_func: str,
    sample_srcs: List[int],
    x_by_layer: Dict[int, np.ndarray],
    sc_by_layer: Dict[int, np.ndarray],
    w_by_layer: Dict[int, np.ndarray],
    b_by_layer: Dict[int, np.ndarray],
    hot_mask: np.ndarray,
    block_indices: Optional[List[int]] = None,
    return_weights: bool = False,
) -> Any:
    """Evaluate Head 2 v2 DirectLogitRes (m=1) with score-std-calibrated temp_kl and lr."""
    mx, _ = _require_mlx()
    from .prefetch_head import train_single_pair_dlr
    head2_rows: List[Dict[str, Any]] = []
    kept_weights: List[Tuple[int, int, Dict[str, np.ndarray]]] = []
    if not sample_srcs or sample_srcs[0] not in x_by_layer:
        return (head2_rows, kept_weights) if return_weights else head2_rows
    n_tok_cap = int(x_by_layer[sample_srcs[0]].shape[0])
    split_idx = int(n_tok_cap * 0.8)
    if split_idx < 128 or (n_tok_cap - split_idx) < 32:
        return (head2_rows, kept_weights) if return_weights else head2_rows

    for src in sample_srcs:
        dst = src + 1
        x_all = x_by_layer[src]
        sc_raw = sc_by_layer[dst].astype(np.float32)
        if family == "qwen4_moe":
            m_max = sc_raw.max(axis=-1, keepdims=True)
            ex = np.exp(sc_raw - m_max)
            sc_all = (ex / (ex.sum(axis=-1, keepdims=True) + 1e-20)).astype(np.float16)
            b_dst = np.zeros((n_experts,), dtype=np.float32)
            sf = "softmax"
        else:
            sc_all = sc_raw.astype(np.float16)
            b_dst = b_by_layer[dst].astype(np.float32)
            sf = score_func
        w_dst = w_by_layer[dst].astype(np.float16)

        eff_all = sc_all.astype(np.float32) + b_dst[None, :]
        eff_std = float(np.std(eff_all))
        temp_kl = max(0.01, eff_std * 0.25)
        lr_scaled = min(3.0e-3, max(5.0e-4, 3.0e-3 * (temp_kl / 0.08)))

        weights, h2m = train_single_pair_dlr(
            x_tr=x_all[:split_idx],
            sc_tr=sc_all[:split_idx],
            x_va=x_all[split_idx:],
            sc_va=sc_all[split_idx:],
            w_dst=w_dst,
            b_dst=b_dst,
            hot_dst=hot_mask[dst],
            score_func=sf,
            gate_temp=1.0,
            topk=topk,
            hidden=64,
            temp_kl=temp_kl,
            epochs=20,
            lr=lr_scaled,
            min_gain=0.005,
            seed=100 + src,
        )
        kept = weights is not None and float(h2m["gain_f1"]) > 0.005
        if kept and return_weights:
            kept_weights.append((src, dst, weights))
        row: Dict[str, Any] = {
            "src": src,
            "dst": dst,
            "zs_f1": round(h2m["zs_f1"], 4),
            "dlr_f1": round(h2m["tr_f1"], 4),
            "gain_f1": round(h2m["gain_f1"], 4),
            "temp_kl": round(temp_kl, 5),
            "lr": round(lr_scaled, 6),
        }
        if return_weights:
            row["exported"] = bool(kept)
        if block_indices is not None:
            row["src_block_idx"] = int(block_indices[src])
            row["dst_block_idx"] = int(block_indices[dst])
        head2_rows.append(row)
        tag = "KEEP" if kept else "SKIP"
        suffix = f" [{tag}]" if return_weights else ""
        print(
            f"  [Head2 v2] L{src:02d}->L{dst:02d} (T={temp_kl:.4f}, lr={lr_scaled:.1e}): "
            f"ZShot={h2m['zs_f1']*100:5.1f}% -> DLR={h2m['tr_f1']*100:5.1f}% ({h2m['gain_f1']*100:+5.1f}%){suffix}",
            flush=True,
        )
        mx.clear_cache()
    return (head2_rows, kept_weights) if return_weights else head2_rows


def _build_pareto_schedules(
    n_layers: int,
    kls_arr: np.ndarray,
    probe_delta: float,
    include_kl_sweep: bool = False,
) -> List[Tuple[str, np.ndarray, float]]:
    """Build smooth inverse-sensitivity taper schedules protecting top-2 sensitive layers."""
    inv_sens = 1.0 / np.sqrt(np.maximum(kls_arr, 1e-5))
    inv_sens = inv_sens / np.mean(inv_sens)
    inv_sens = np.clip(inv_sens, 0.0, 2.2)
    for top_l in np.argsort(-kls_arr)[:2]:
        inv_sens[top_l] = 0.0

    schedules: List[Tuple[str, np.ndarray, float]] = [
        ("uniform_mid", np.full(n_layers, probe_delta, dtype=np.float32), 0.0),
        ("taper_bal", (inv_sens * probe_delta * 0.95).astype(np.float32), 0.0),
        ("taper_bal_red", (inv_sens * probe_delta * 1.15).astype(np.float32), 0.50),
        ("taper_fast_red", (inv_sens * probe_delta * 1.65).astype(np.float32), 0.50),
    ]
    if include_kl_sweep:
        schedules.extend([
            ("uniform_low", np.full(n_layers, probe_delta * 0.5, dtype=np.float32), 0.0),
            ("uniform_high", np.full(n_layers, probe_delta * 1.5, dtype=np.float32), 0.0),
        ])
    return schedules


def _export_luckyroute_bundle(
    export_dir: Path,
    model_dir: Path,
    meta: Dict[str, Any],
    resident_fraction: float,
    probe_delta: float,
    base_miss_rate: float,
    layer_kls: List[Dict[str, Any]],
    pareto_results: Dict[str, Any],
    val_effs: List[np.ndarray],
    train_ranks: List[np.ndarray],
    expert_embs: np.ndarray,
    head2_rows: List[Dict[str, Any]],
    head2_kept_weights: List[Tuple[int, int, Dict[str, np.ndarray]]],
) -> Dict[str, Any]:
    """Export self-contained runnable LuckyRoute bundle (`head2.safetensors`, `head2_manifest.json`, `profiles.json`)."""
    mx, _ = _require_mlx()
    bundle_dir = Path(export_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, mx.array] = {
        "expert_embeddings": mx.array(expert_embs.astype(np.float16)),
    }
    for src, dst, wdict in head2_kept_weights:
        pref = f"dlr_L{src:02d}_to_L{dst:02d}"
        tensors[f"{pref}_w1"] = mx.array(wdict["w1"])
        tensors[f"{pref}_b1"] = mx.array(wdict["b1"])
        tensors[f"{pref}_w2"] = mx.array(wdict["w2"])
        tensors[f"{pref}_b2"] = mx.array(wdict["b2"])

    head2_path = bundle_dir / "head2.safetensors"
    mx.save_safetensors(str(head2_path), tensors)
    head2_mb = head2_path.stat().st_size / (1024 * 1024)

    manifest = {
        "version": "0.3.0-universal-dlr",
        "model_type": str(meta.get("family", "unknown")),
        "model_name": model_dir.name,
        "meta": meta,
        "weights_file": head2_path.name,
        "weights_path": str(head2_path.resolve()),
        "weights_size_mb": round(head2_mb, 3),
        "min_gain_f1": 0.005,
        "n_total_pairs": len(head2_rows),
        "n_kept_pairs": len(head2_kept_weights),
        "kept_src_layers": [int(s) for s, _, _ in head2_kept_weights],
        "layers": head2_rows,
    }
    manifest_path = bundle_dir / "head2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    u_keys = ("uniform_low", "uniform_mid", "uniform_high")
    u_subs = [max(0.0, base_miss_rate - float(pareto_results[k]["miss_rate"])) for k in u_keys if k in pareto_results]
    u_kls = [float(pareto_results[k]["kl"]) for k in u_keys if k in pareto_results]
    kl_fit = fit_empirical_kl_exponent(subs=u_subs, kls=u_kls, clamp=(1.3, 3.0), fallback=2.0)
    gamma = float(kl_fit["gamma"])

    model_meta = {
        "model_type": str(meta.get("family", "unknown")),
        "model_name": model_dir.name,
        "score_func": str(meta.get("score_func", "sigmoid")),
        "penalty_space": str(meta.get("penalty_space", "score")),
        "probe_delta": float(probe_delta),
        "head2_weights": str(head2_path.resolve()),
    }
    profiles_doc = solve_model_joint_profiles(
        layer_kls=layer_kls,
        val_effs=val_effs,
        train_ranks=train_ranks,
        n_experts=int(meta["n_experts"]),
        topk=int(meta["topk"]),
        resident_fraction=float(resident_fraction),
        gamma=gamma,
        model_meta=model_meta,
    )
    profiles_path = bundle_dir / "profiles.json"
    profiles_path.write_text(json.dumps(profiles_doc, indent=2, ensure_ascii=False))

    lp_stats = profiles_doc["profiles"]["lucky_pareto"]["stats"]
    ls_stats = profiles_doc["profiles"]["lucky_speed"]["stats"]
    print(
        f"[ExportBundle] Ready: {profiles_path}\n"
        f"  head2={head2_path} ({head2_mb:.2f} MB, kept={len(head2_kept_weights)}/{len(head2_rows)} pairs, gain_f1>0.005)\n"
        f"  kl_gamma={gamma:.3f} (R2={kl_fit['r2']:.4f}) | "
        f"lucky_pareto: miss_cut={lp_stats['miss_reduction_pct']}% caps(S/M/D)={lp_stats['caps_S_M_D']} | "
        f"lucky_speed: miss_cut={ls_stats['miss_reduction_pct']}% caps(S/M/D)={ls_stats['caps_S_M_D']}",
        flush=True,
    )
    return {
        "dir": str(bundle_dir.resolve()),
        "profiles_path": str(profiles_path.resolve()),
        "head2_path": str(head2_path.resolve()),
        "head2_manifest_path": str(manifest_path.resolve()),
        "kl_fit": kl_fit,
        "n_head2_kept": len(head2_kept_weights),
        "n_head2_total": len(head2_rows),
    }


def load_frontier_model(model_dir: Path) -> Tuple[str, Any, Any, List[Any], Dict[str, Any]]:
    """Load Qwen4 or Mistral-5 via oMLX native patches and return (family, model, tokenizer, moe_blocks, meta)."""
    cfg = json.loads((model_dir / "config.json").read_text())
    mtype = str(cfg.get("model_type", "")).lower()

    if mtype in ("qwen4_moe", "qwen4_exp"):
        import sys
        import types
        sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
        apply_mlx_vlm_qwen4_exp_compat_patch()
        from mlx_vlm.utils import load_model as vlm_load_model
        from transformers import AutoTokenizer
        model = vlm_load_model(model_dir)
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        lm = model.language_model
        blocks = [layer.mlp for layer in lm.model.layers]
        tc = cfg["text_config"]
        meta = {
            "family": "qwen4_moe",
            "n_layers": len(blocks),
            "dim": int(tc["hidden_size"]),
            "n_experts": int(tc["num_experts"]),
            "topk": int(tc["num_experts_per_tok"]),
            "score_func": "softmax",
            "penalty_space": "logit",
        }
        return "qwen4_moe", model, tok, blocks, meta

    if mtype in ("nemochonk", "mistral_large5"):
        from omlx.patches.mistral_large5.model import Model as M5Model
        from omlx.patches.mistral_large5.processing import load_tokenizer as m5_load_tokenizer

        store = _Mistral5TensorStore(model_dir, cfg)
        if store.is_native_nemochonk:
            mx, nn = _require_mlx()
            model = M5Model(store.config)
            trunk_w = store.load_trunk_weights()
            all_w: Dict[str, mx.array] = {f"language_model.{k}": v for k, v in trunk_w.items()}
            del trunk_w
            for bidx in range(store.n_blocks):
                bw = store.load_block_weights(bidx)
                for k, v in bw.items():
                    all_w[f"language_model.model.layers.{bidx}.{k}"] = v
                del bw

            def pred(path: str, _mod: nn.Module) -> Any:
                if f"{path}.scales" not in all_w:
                    return False
                return _infer_m5_quant_spec(
                    tuple(all_w[f"{path}.weight"].shape),
                    tuple(all_w[f"{path}.scales"].shape),
                    store.default_quant,
                )

            nn.quantize(model, class_predicate=pred)
            model.load_weights(list(all_w.items()), strict=True)
            mx.eval(model.parameters())
            model.eval()
            del all_w
            mx.clear_cache()
            tok = m5_load_tokenizer(model_dir)
        else:
            from omlx.patches.mistral_large5.loading import load as m5_load
            model, processor = m5_load(model_dir, load_vision=False, load_mtp=False)
            tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor

        lm = model.language_model
        blocks = [
            layer.mlp
            for layer in lm.layers
            if layer.mlp is not None and hasattr(layer.mlp, "gate") and hasattr(layer.mlp, "switch_mlp")
        ]
        meta = {
            "family": "mistral_large5",
            "n_layers": len(blocks),
            "n_decoder_blocks": len(lm.layers),
            "n_sublayers": int(cfg.get("n_layers", len(lm.layers))),
            "dim": int(store.text_cfg.hidden_size),
            "n_experts": int(store.text_cfg.n_routed_experts),
            "topk": int(store.text_cfg.num_experts_per_tok),
            "score_func": str(blocks[0].scoring_func),
            "penalty_space": str(blocks[0].router_bias_space),
        }
        return "mistral_large5", model, tok, blocks, meta

    raise ValueError(f"Unsupported model_type={mtype} in {model_dir}")
