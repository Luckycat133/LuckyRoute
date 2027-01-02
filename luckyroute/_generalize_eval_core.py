"""Shared calibration, Pareto, bundle export, and model loading helpers."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .joint_allocator import fit_empirical_kl_exponent, solve_model_joint_profiles
from ._generalize_store import _Mistral5TensorStore, _infer_m5_quant_spec, _require_mlx
def _compute_layer_hot_and_embs(idxs, scs, gate_w, router_bias, resident_k, n_experts, bias_on_score):
    counts = np.bincount(idxs.reshape(-1), minlength=n_experts)
    hm = np.zeros((n_experts,), dtype=np.bool_); hm[np.argsort(-counts)[:resident_k]] = True
    keys = scs + router_bias[None, :] if (router_bias is not None and bias_on_score) else scs
    margins = []
    for t in range(min(len(keys), 512)):
        sel = idxs[t]; cold_sel = [int(e) for e in sel if not hm[e]]
        if not cold_sel: continue
        sel_set = set(sel.tolist())
        best_hot = max((keys[t, e] for e in range(n_experts) if hm[e] and e not in sel_set), default=0.0)
        margins.extend(float(keys[t, ce] - best_hot) for ce in cold_sel)
    gw = gate_w.astype(np.float32); gw_n = gw / np.maximum(np.linalg.norm(gw, axis=-1, keepdims=True), 1e-8)
    sc_c = (scs - scs.mean(axis=0, keepdims=True)).T; sc_n = sc_c / np.maximum(np.linalg.norm(sc_c, axis=-1, keepdims=True), 1e-8)
    ev, evec = np.linalg.eigh(0.5 * (gw_n @ gw_n.T) + 0.5 * (sc_n @ sc_n.T))
    ei = np.argsort(ev)[::-1][:32]; u = evec[:, ei] * np.sqrt(np.maximum(ev[ei], 1e-6))[None, :]
    return hm, margins, (u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
def _summarize_margins_and_sensitivity(margins_all, sens_delta, layer_kls, n_layers):
    m_np = np.array(margins_all, dtype=np.float32)
    p25, p50, p75 = [float(np.percentile(m_np, q)) for q in (25, 50, 75)] if len(m_np) else [0.05, 0.1, 0.2]
    probe_delta = float(sens_delta) if sens_delta is not None else max(0.02, round(p75 * 1.5, 4))
    kls = np.array([r["kl"] for r in layer_kls], dtype=np.float64)
    ratio = float(np.max(kls)) / max(float(np.min(np.maximum(kls, 1e-6))), 1e-6)
    shallow = float(np.mean(kls[: max(2, n_layers // 5)])); deep = float(np.mean(kls[(3 * n_layers) // 5 :]))
    return p25, p50, p75, probe_delta, kls, {"max_min_ratio": round(ratio, 2), "shallow_to_deep_ratio": round(shallow / max(deep, 1e-6), 2), "layers": layer_kls}
def _build_pareto_penalties(eval_modes, hot_mask, expert_embs, red_fn):
    mx, _ = _require_mlx(); out = {}
    for name, deltas, red_alpha in eval_modes:
        pens = []
        for lid, d in enumerate(deltas):
            if float(d) <= 0.0: pens.append(None); continue
            hm = hot_mask[lid]; scale = ((1.0 - red_alpha) + red_alpha * red_fn(expert_embs[lid], hm)) if red_alpha > 0.0 else 1.0
            pens.append(mx.array(np.where(hm, 0.0, float(d) * scale).astype(np.float32)))
        out[name] = pens
    return out
def _run_head2_v2_eval(family, n_layers, n_experts, topk, score_func, sample_srcs, x_by_layer, sc_by_layer, w_by_layer, b_by_layer, hot_mask, block_indices=None, return_weights=False):
    mx, _ = _require_mlx()
    from .prefetch_head import train_single_pair_dlr
    rows, kept_w = [], []
    if not sample_srcs or sample_srcs[0] not in x_by_layer: return (rows, kept_w) if return_weights else rows
    n_cap = int(x_by_layer[sample_srcs[0]].shape[0]); split = int(n_cap * 0.8)
    if split < 128 or (n_cap - split) < 32: return (rows, kept_w) if return_weights else rows
    for src in sample_srcs:
        dst = src + 1; x_all = x_by_layer[src]; sc_raw = sc_by_layer[dst].astype(np.float32)
        if family == "qwen4_moe":
            ex = np.exp(sc_raw - sc_raw.max(axis=-1, keepdims=True)); sc_all = (ex / (ex.sum(axis=-1, keepdims=True) + 1e-20)).astype(np.float16)
            b_dst = np.zeros((n_experts,), dtype=np.float32); sf = "softmax"
        else:
            sc_all = sc_raw.astype(np.float16); b_dst = b_by_layer[dst].astype(np.float32); sf = score_func
        temp_kl = max(0.01, float(np.std(sc_all.astype(np.float32) + b_dst[None, :])) * 0.25)
        lr_s = min(3e-3, max(5e-4, 3e-3 * (temp_kl / 0.08)))
        weights, h2m = train_single_pair_dlr(x_all[:split], sc_all[:split], x_all[split:], sc_all[split:], w_by_layer[dst].astype(np.float16), b_dst, hot_mask[dst], sf, 1.0, topk, 64, temp_kl, 20, lr_s, 0.005, 100 + src)
        kept = weights is not None and float(h2m["gain_f1"]) > 0.005
        if kept and return_weights: kept_w.append((src, dst, weights))
        row = {"src": src, "dst": dst, "zs_f1": round(h2m["zs_f1"], 4), "dlr_f1": round(h2m["tr_f1"], 4), "gain_f1": round(h2m["gain_f1"], 4), "temp_kl": round(temp_kl, 5), "lr": round(lr_s, 6)}
        if return_weights: row["exported"] = bool(kept)
        if block_indices is not None: row["src_block_idx"], row["dst_block_idx"] = int(block_indices[src]), int(block_indices[dst])
        rows.append(row); mx.clear_cache()
    return (rows, kept_w) if return_weights else rows
def _build_pareto_schedules(n_layers, kls_arr, probe_delta, include_kl_sweep=False):
    inv = np.clip(1.0 / np.sqrt(np.maximum(kls_arr, 1e-5)), 0.0, 2.2); inv = inv / np.mean(inv)
    for top_l in np.argsort(-kls_arr)[:2]: inv[top_l] = 0.0
    sched = [("uniform_mid", np.full(n_layers, probe_delta, dtype=np.float32), 0.0), ("taper_bal", (inv * probe_delta * 0.95).astype(np.float32), 0.0), ("taper_bal_red", (inv * probe_delta * 1.15).astype(np.float32), 0.5), ("taper_fast_red", (inv * probe_delta * 1.65).astype(np.float32), 0.5)]
    if include_kl_sweep: sched += [("uniform_low", np.full(n_layers, probe_delta * 0.5, dtype=np.float32), 0.0), ("uniform_high", np.full(n_layers, probe_delta * 1.5, dtype=np.float32), 0.0)]
    return sched
def _export_luckyroute_bundle(export_dir, model_dir, meta, resident_fraction, probe_delta, base_miss_rate, layer_kls, pareto_results, val_effs, train_ranks, expert_embs, head2_rows, head2_kept_weights):
    mx, _ = _require_mlx(); bdir = Path(export_dir); bdir.mkdir(parents=True, exist_ok=True)
    tensors = {"expert_embeddings": mx.array(expert_embs.astype(np.float16))}
    for src, dst, wd in head2_kept_weights:
        p = f"dlr_L{src:02d}_to_L{dst:02d}"
        for k in ("w1", "b1", "w2", "b2"): tensors[f"{p}_{k}"] = mx.array(wd[k])
    hpath = bdir / "head2.safetensors"; mx.save_safetensors(str(hpath), tensors)
    manifest = {"version": "0.3.0-universal-dlr", "model_type": str(meta.get("family", "unknown")), "model_name": model_dir.name, "meta": meta, "weights_file": hpath.name, "weights_path": str(hpath.resolve()), "weights_size_mb": round(hpath.stat().st_size / (1024 * 1024), 3), "min_gain_f1": 0.005, "n_total_pairs": len(head2_rows), "n_kept_pairs": len(head2_kept_weights), "kept_src_layers": [int(s) for s, _, _ in head2_kept_weights], "layers": head2_rows}
    mpath = bdir / "head2_manifest.json"; mpath.write_text(json.dumps(manifest, indent=2))
    kl_fit = fit_empirical_kl_exponent([max(0.0, base_miss_rate - float(pareto_results[k]["miss_rate"])) for k in ("uniform_low", "uniform_mid", "uniform_high") if k in pareto_results], [float(pareto_results[k]["kl"]) for k in ("uniform_low", "uniform_mid", "uniform_high") if k in pareto_results], clamp=(1.3, 3.0), fallback=2.0)
    doc = solve_model_joint_profiles(layer_kls, val_effs, train_ranks, int(meta["n_experts"]), int(meta["topk"]), float(resident_fraction), float(kl_fit["gamma"]), {"model_type": str(meta.get("family", "unknown")), "model_name": model_dir.name, "score_func": str(meta.get("score_func", "sigmoid")), "penalty_space": str(meta.get("penalty_space", "score")), "probe_delta": float(probe_delta), "head2_weights": str(hpath.resolve())})
    ppath = bdir / "profiles.json"; ppath.write_text(json.dumps(doc, indent=2))
    return {"dir": str(bdir.resolve()), "profiles_path": str(ppath.resolve()), "head2_path": str(hpath.resolve()), "head2_manifest_path": str(mpath.resolve()), "kl_fit": kl_fit, "n_head2_kept": len(head2_kept_weights), "n_head2_total": len(head2_rows)}
def load_frontier_model(model_dir: Path):
    cfg = json.loads((model_dir / "config.json").read_text()); mtype = str(cfg.get("model_type", "")).lower()
    if mtype in ("qwen4_moe", "qwen4_exp"):
        import sys, types; sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch
        from mlx_vlm.utils import load_model as vlm_load_model; from transformers import AutoTokenizer
        apply_mlx_vlm_qwen4_exp_compat_patch(); model = vlm_load_model(model_dir); tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        blocks = [l.mlp for l in model.language_model.model.layers]; tc = cfg["text_config"]
        return "qwen4_moe", model, tok, blocks, {"family": "qwen4_moe", "n_layers": len(blocks), "dim": int(tc["hidden_size"]), "n_experts": int(tc["num_experts"]), "topk": int(tc["num_experts_per_tok"]), "score_func": "softmax", "penalty_space": "logit"}
    if mtype in ("nemochonk", "mistral_large5"):
        from omlx.patches.mistral_large5.model import Model as M5Model
        from omlx.patches.mistral_large5.processing import load_tokenizer as m5_load_tokenizer
        store = _Mistral5TensorStore(model_dir, cfg)
        if store.is_native_nemochonk:
            mx, nn = _require_mlx(); model = M5Model(store.config); tw = store.load_trunk_weights()
            all_w = {f"language_model.{k}": v for k, v in tw.items()}
            for b in range(store.n_blocks):
                for k, v in store.load_block_weights(b).items(): all_w[f"language_model.model.layers.{b}.{k}"] = v
            nn.quantize(model, class_predicate=lambda p, _m: False if f"{p}.scales" not in all_w else _infer_m5_quant_spec(tuple(all_w[f"{p}.weight"].shape), tuple(all_w[f"{p}.scales"].shape), store.default_quant))
            model.load_weights(list(all_w.items()), strict=True); mx.eval(model.parameters()); model.eval(); tok = m5_load_tokenizer(model_dir)
        else:
            from omlx.patches.mistral_large5.loading import load as m5_load
            model, proc = m5_load(model_dir, load_vision=False, load_mtp=False); tok = getattr(proc, "tokenizer", proc)
        blocks = [l.mlp for l in model.language_model.layers if l.mlp is not None and hasattr(l.mlp, "gate") and hasattr(l.mlp, "switch_mlp")]
        return "mistral_large5", model, tok, blocks, {"family": "mistral_large5", "n_layers": len(blocks), "n_decoder_blocks": len(model.language_model.layers), "n_sublayers": int(cfg.get("n_layers", len(model.language_model.layers))), "dim": int(store.text_cfg.hidden_size), "n_experts": int(store.text_cfg.n_routed_experts), "topk": int(store.text_cfg.num_experts_per_tok), "score_func": str(blocks[0].scoring_func), "penalty_space": str(blocks[0].router_bias_space)}
    raise ValueError(f"Unsupported model_type={mtype} in {model_dir}")
