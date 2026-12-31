"""Streaming generalization study for Mistral-5."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._generalize_eval_core import (
    _build_pareto_schedules,
    _compute_layer_hot_and_embs,
    _export_luckyroute_bundle,
    _run_head2_v2_eval,
    load_frontier_model,
)
from .hot_router import compute_dynamic_redundancy
from ._generalize_store import (
    mx,
    nn,
    EVAL_CORPUS_TEXTS,
    OUT_DIR,
    REPO_ROOT,
    _Mistral5TensorStore,
    _build_corpus_ids,
    _infer_m5_quant_spec,
    _kl_and_agree,
    _next_token_ppl,
    _pread_tensor_nocache,
)

def _run_mistral5_streaming_study(
    model_dir: Path,
    resident_fraction: float,
    n_calib_tokens: int,
    n_eval_tokens: int,
    sens_delta: Optional[float],
    out_suffix: str,
    export_bundle: Optional[Path] = None,
) -> Dict[str, Any]:
    """Exact block-by-block F_NOCACHE streaming evaluation for Mistral-5 / NemoChonk (~3.5 GB peak RAM)."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from omlx.patches.mistral_large5.moe import MistralLatentMoE, _route_scores, _scale_route_weights
    from omlx.patches.mistral_large5.processing import load_tokenizer as m5_load_tokenizer

    mx.set_cache_limit(128 * 1024 * 1024)
    t0 = time.perf_counter()
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    store = _Mistral5TensorStore(model_dir, raw_cfg)
    tok = m5_load_tokenizer(model_dir)
    tc = store.text_cfg

    moe_block_indices = [s.layer_idx for s in store.specs if s.is_moe]
    block_to_moe = {bidx: lid for lid, bidx in enumerate(moe_block_indices)}
    n_layers = len(moe_block_indices)
    n_experts = int(tc.n_routed_experts)
    topk = int(tc.num_experts_per_tok)
    resident_k = max(topk, int(round(n_experts * resident_fraction)))
    meta = {
        "family": "mistral_large5",
        "n_layers": n_layers,
        "n_decoder_blocks": store.n_blocks,
        "n_sublayers": int(raw_cfg.get("n_layers", store.n_blocks)),
        "dim": int(tc.hidden_size),
        "n_experts": n_experts,
        "topk": topk,
        "score_func": str(tc.scoring_func),
        "penalty_space": str(tc.router_bias_space),
    }
    print(
        f"[GenEval-Stream] Indexed {model_dir.name} (mistral_large5, F_NOCACHE): "
        f"MoE_L={n_layers} (blocks={store.n_blocks}, sublayers={meta['n_sublayers']}) "
        f"E={n_experts} topk={topk} resident={resident_k}/{n_experts} ({resident_fraction*100:.0f}%) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    calib_ids, eval_inp, eval_tgt = _build_corpus_ids(tok, n_calib_tokens, n_eval_tokens)
    chunk_sz = 256
    calib_chunks = [
        mx.array([calib_ids[s : s + chunk_sz]], dtype=mx.int32)
        for s in range(0, len(calib_ids), chunk_sz)
        if len(calib_ids[s : s + chunk_sz]) >= 8
    ]
    if export_bundle is not None:
        sample_srcs = list(range(n_layers - 1))
    else:
        sample_srcs = sorted({0, 1, 2, n_layers // 4, n_layers // 2, n_layers - 2})
        sample_srcs = [s for s in sample_srcs if 0 <= s < n_layers - 1]
    keep_x_layers = set(sample_srcs)
    keep_sc_layers = {s + 1 for s in sample_srcs}

    # Reversible monkey-patch on MistralLatentMoE._route
    orig_route = MistralLatentMoE._route
    hook: Dict[str, Any] = {
        "mode": "none",  # "calib" | "count" | "none"
        "penalty": None,
        "hot_mask": None,
        "x_list": [],
        "sc_list": [],
        "idx_list": [],
        "capture_val_eff": False,
        "val_eff": None,
        "miss": 0,
        "route": 0,
    }

    def _hooked_m5_route(self: MistralLatentMoE, router_input: mx.array) -> Tuple[mx.array, mx.array]:
        raw_logits = self.gate(router_input)
        scores, neg_keys = _route_scores(
            raw_logits,
            self.router_biases,
            self.scoring_func == "sigmoid",
            self.router_bias_space == "logit",
        )
        pen = hook["penalty"]
        if pen is not None:
            neg_keys = neg_keys + pen
        inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = _scale_route_weights(
            mx.take_along_axis(scores, inds, axis=-1),
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )
        if hook["mode"] == "calib":
            hook["x_list"].append(router_input.reshape(-1, router_input.shape[-1]).astype(mx.float16))
            hook["sc_list"].append(scores.reshape(-1, self.num_experts).astype(mx.float16))
            hook["idx_list"].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
        elif hook["mode"] == "count" and hook["hot_mask"] is not None:
            if hook["capture_val_eff"]:
                hook["val_eff"] = (-neg_keys).reshape(-1, self.num_experts).astype(mx.float16)
            idx_np = np.asarray(inds).reshape(-1)
            hook["miss"] += int(np.sum(~hook["hot_mask"][idx_np]))
            hook["route"] += int(idx_np.size)
        return inds, weights

    def _init_streams(emb: nn.Embedding, inp: mx.array) -> Tuple[mx.array, Any, Any, Any]:
        h = emb(inp)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)
        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], tc.num_residual_streams, h.shape[2]),
        )
        mx.eval(streams)
        return streams, None, fa_mask, ssm_mask

    MistralLatentMoE._route = _hooked_m5_route
    try:
        # ------------------------------------------------------------------
        # PASS 1: Calibration (2048 tokens) + Exact Baseline (255 tokens)
        # ------------------------------------------------------------------
        t_p1 = time.perf_counter()
        emb = store.build_embed_module()
        calib_states: List[Tuple[mx.array, Any, Any, Any]] = [_init_streams(emb, ch) for ch in calib_chunks]
        eval_ref_streams, eval_ref_topk, eval_fa_mask, eval_ssm_mask = _init_streams(emb, eval_inp)
        eval_init_streams = eval_ref_streams  # keep (4.7 MB) for Pass 2 & Pass 3!
        del emb
        gc.collect()
        mx.clear_cache()

        hot_mask = np.zeros((n_layers, n_experts), dtype=np.bool_)
        expert_embs = np.zeros((n_layers, n_experts, 32), dtype=np.float32)
        train_ranks: List[Optional[np.ndarray]] = [None] * n_layers
        val_effs: List[Optional[np.ndarray]] = [None] * n_layers
        margins_all: List[float] = []
        x_by_layer: Dict[int, np.ndarray] = {}
        sc_by_layer: Dict[int, np.ndarray] = {}
        w_by_layer: Dict[int, np.ndarray] = {}
        b_by_layer: Dict[int, np.ndarray] = {}
        base_miss_total = 0
        base_route_total = 0

        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx)
            lid = block_to_moe.get(bidx, -1)
            is_lin = layer.is_linear_attention

            # Run calibration chunks
            hook["penalty"] = None
            hook["x_list"], hook["sc_list"], hook["idx_list"] = [], [], []
            hook["mode"] = "calib" if lid >= 0 else "none"
            new_calib_states = []
            for st, topk_idx, fa_m, ssm_m in calib_states:
                st_out, topk_out = layer(st, mask=ssm_m if is_lin else fa_m, shared_topk_idx=topk_idx)
                to_eval = [st_out]
                if lid >= 0:
                    to_eval.extend([hook["x_list"][-1], hook["sc_list"][-1], hook["idx_list"][-1]])
                mx.eval(*to_eval)
                new_calib_states.append((st_out, topk_out, fa_m, ssm_m))
            calib_states = new_calib_states

            # Process captured routing statistics for MoE layer immediately (keeps RAM flat!)
            if lid >= 0:
                idxs = np.concatenate([np.asarray(a) for a in hook["idx_list"]], axis=0)
                scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in hook["sc_list"]], axis=0)
                gw = np.asarray(layer.mlp.gate.weight.astype(mx.float32))
                rb_mx = getattr(layer.mlp, "router_biases", None)
                rb = np.asarray(rb_mx.astype(mx.float32)) if rb_mx is not None else None
                hm, layer_margins, emb_l = _compute_layer_hot_and_embs(
                    idxs=idxs,
                    scs=scs,
                    gate_w=gw,
                    router_bias=rb,
                    resident_k=resident_k,
                    n_experts=n_experts,
                    bias_on_score=(tc.router_bias_space != "logit"),
                )
                hot_mask[lid] = hm
                expert_embs[lid] = emb_l
                if export_bundle is not None:
                    counts_l = np.bincount(idxs.reshape(-1), minlength=n_experts)
                    train_ranks[lid] = np.argsort(-counts_l).astype(np.int32)
                margins_all.extend(layer_margins)
                if lid in keep_x_layers:
                    x_by_layer[lid] = np.concatenate([np.asarray(a, dtype=np.float16) for a in hook["x_list"]], axis=0)
                if lid in keep_sc_layers:
                    sc_by_layer[lid] = scs.astype(np.float16)
                    w_by_layer[lid] = gw.astype(np.float16)
                    b_by_layer[lid] = rb if rb is not None else np.zeros((n_experts,), dtype=np.float32)
                hook["x_list"], hook["sc_list"], hook["idx_list"] = [], [], []

            # Run eval_inp baseline through the same block
            hook["mode"] = "count" if lid >= 0 else "none"
            hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None
            hook["capture_val_eff"] = bool(export_bundle is not None and lid >= 0)
            hook["val_eff"] = None
            hook["miss"] = 0
            hook["route"] = 0
            eval_ref_streams, eval_ref_topk = layer(
                eval_ref_streams,
                mask=eval_ssm_mask if is_lin else eval_fa_mask,
                shared_topk_idx=eval_ref_topk,
            )
            if hook["val_eff"] is not None:
                mx.eval(eval_ref_streams, hook["val_eff"])
                val_effs[lid] = np.asarray(hook["val_eff"], dtype=np.float16)
                hook["val_eff"] = None
            else:
                mx.eval(eval_ref_streams)
            hook["capture_val_eff"] = False
            if lid >= 0:
                base_miss_total += hook["miss"]
                base_route_total += hook["route"]

            del layer
            gc.collect()
            mx.clear_cache()
            if bidx in (0, 9, 19, 29, store.n_blocks - 1):
                print(f"  [Pass1 Calib+Base] block {bidx+1}/{store.n_blocks} ({time.perf_counter()-t_p1:.1f}s)", flush=True)

        del calib_states
        gc.collect()
        mx.clear_cache()

        # Project exact baseline logits
        readout, norm, lm_head = store.build_head_modules()
        ref_h = readout.read_normed(eval_ref_streams, norm)
        if tc.unemb_logits_in_fp32:
            ref_h = ref_h.astype(mx.float32)
        ref_logits_mx = lm_head(ref_h)[0]
        mx.eval(ref_logits_mx)
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32))
        ref_ppl = _next_token_ppl(ref_logits, eval_tgt)
        base_miss_rate = base_miss_total / max(base_route_total, 1)
        del readout, norm, lm_head, ref_h, ref_logits_mx, eval_ref_streams
        gc.collect()
        mx.clear_cache()

        margins_np = np.array(margins_all, dtype=np.float32)
        p25, p50, p75 = (
            [float(np.percentile(margins_np, q)) for q in (25, 50, 75)]
            if len(margins_np)
            else [0.05, 0.1, 0.2]
        )
        probe_delta = float(sens_delta) if sens_delta is not None else max(0.02, round(p75 * 1.5, 4))
        print(
            f"[GenEval-Stream] Routing margin skew: p25={p25:.4f} p50={p50:.4f} p75={p75:.4f} | probe_delta={probe_delta}",
            flush=True,
        )
        print(
            f"[GenEval-Stream] Exact baseline: PPL={ref_ppl:.3f} | miss_rate={base_miss_rate*100:.2f}% "
            f"(Pass1 {time.perf_counter()-t_p1:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # PASS 2: ALL 28 single-layer KL sensitivity perturbations in 1 scan!
        # ------------------------------------------------------------------
        t_p2 = time.perf_counter()
        ref_cur: Tuple[mx.array, Any] = (eval_init_streams, None)
        pert_states: Dict[int, Tuple[mx.array, Any]] = {}
        pert_layer_miss: Dict[int, float] = {}

        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx)
            lid = block_to_moe.get(bidx, -1)
            mask = eval_ssm_mask if layer.is_linear_attention else eval_fa_mask

            # 1. Advance all previously-forked branches with zero penalty
            hook["mode"] = "none"
            hook["penalty"] = None
            for prev_lid in sorted(pert_states.keys()):
                st_p, tk_p = pert_states[prev_lid]
                st_out, tk_out = layer(st_p, mask=mask, shared_topk_idx=tk_p)
                mx.eval(st_out)
                pert_states[prev_lid] = (st_out, tk_out)

            # 2. If this block is MoE, fork new perturbed branch from clean ref_cur
            if lid >= 0:
                hm_mx = mx.array(hot_mask[lid])
                hook["mode"] = "count"
                hook["hot_mask"] = hot_mask[lid]
                hook["miss"] = 0
                hook["route"] = 0
                hook["penalty"] = mx.where(hm_mx, 0.0, probe_delta)
                st_fork, tk_fork = layer(ref_cur[0], mask=mask, shared_topk_idx=ref_cur[1])
                mx.eval(st_fork)
                pert_states[lid] = (st_fork, tk_fork)
                pert_layer_miss[lid] = hook["miss"] / max(hook["route"], 1)
                hook["penalty"] = None

            # 3. Advance clean ref_cur (only needed until the last MoE block!)
            if bidx < moe_block_indices[-1]:
                hook["mode"] = "none"
                hook["penalty"] = None
                st_r, tk_r = layer(ref_cur[0], mask=mask, shared_topk_idx=ref_cur[1])
                mx.eval(st_r)
                ref_cur = (st_r, tk_r)

            del layer
            gc.collect()
            mx.clear_cache()
            if bidx in (0, 9, 19, 29, store.n_blocks - 1):
                print(
                    f"  [Pass2 Sens] block {bidx+1}/{store.n_blocks} "
                    f"(active_branches={len(pert_states)}, {time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )

        # Project all 28 perturbed final streams one-by-one (~267 MB peak logits)
        readout, norm, lm_head = store.build_head_modules()
        layer_kls: List[Dict[str, Any]] = []
        for lid in range(n_layers):
            st_p, _ = pert_states.pop(lid)
            h_p = readout.read_normed(st_p, norm)
            if tc.unemb_logits_in_fp32:
                h_p = h_p.astype(mx.float32)
            lg_mx = lm_head(h_p)[0]
            mx.eval(lg_mx)
            m = _kl_and_agree(ref_logits, np.asarray(lg_mx.astype(mx.float32)))
            layer_kls.append({
                "layer": lid,
                "decoder_block_idx": int(moe_block_indices[lid]),
                "kl": round(m["kl"], 6),
                "kl_ci95": m["kl_ci95"],
                "top1": round(m["top1"], 4),
                "layer_miss_rate": round(pert_layer_miss[lid], 4),
            })
            del st_p, h_p, lg_mx
            mx.clear_cache()
            if lid in (0, 1, 2, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1):
                print(f"  [Sens] L{lid:02d} (blk {moe_block_indices[lid]:02d}): KL={m['kl']:.5f} | Top1={m['top1']*100:.1f}%", flush=True)

        del readout, norm, lm_head, ref_cur
        gc.collect()
        mx.clear_cache()

        kls_arr = np.array([r["kl"] for r in layer_kls], dtype=np.float64)
        max_kl = float(np.max(kls_arr))
        min_kl = float(np.min(np.maximum(kls_arr, 1e-6)))
        decay_ratio = max_kl / max(min_kl, 1e-6)
        shallow_mean = float(np.mean(kls_arr[: max(2, n_layers // 5)]))
        deep_mean = float(np.mean(kls_arr[(3 * n_layers) // 5 :]))
        print(
            f"[GenEval-Stream] DEPTH-SENSITIVITY LAW: max/min={decay_ratio:.1f}x "
            f"(shallow_mean={shallow_mean:.5f} vs deep_mean={deep_mean:.5f}, "
            f"ratio={shallow_mean/max(deep_mean,1e-6):.1f}x) (Pass2 {time.perf_counter()-t_p2:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # PASS 3: ALL Head 1 Pareto modes (+ uniform KL convexity sweep when exporting bundle) in ONE scan!
        # ------------------------------------------------------------------
        t_p3 = time.perf_counter()
        eval_modes = _build_pareto_schedules(
            n_layers, kls_arr, probe_delta, include_kl_sweep=(export_bundle is not None)
        )
        mode_penalties: Dict[str, List[Optional[mx.array]]] = {}
        for name, deltas, red_alpha in eval_modes:
            pens: List[Optional[mx.array]] = []
            for lid in range(n_layers):
                d = float(deltas[lid])
                if d <= 0.0:
                    pens.append(None)
                    continue
                hm = hot_mask[lid]
                if red_alpha > 0.0:
                    red = compute_dynamic_redundancy(expert_embs[lid], hm)
                    scale = (1.0 - red_alpha) + red_alpha * red
                    p_np = np.where(hm, 0.0, d * scale).astype(np.float32)
                else:
                    p_np = np.where(hm, 0.0, d).astype(np.float32)
                pens.append(mx.array(p_np))
            mode_penalties[name] = pens

        mode_states: Dict[str, Tuple[mx.array, Any]] = {
            name: (eval_init_streams, None) for name, _, _ in eval_modes
        }
        mode_miss = {name: 0 for name, _, _ in eval_modes}
        mode_route = {name: 0 for name, _, _ in eval_modes}

        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx)
            lid = block_to_moe.get(bidx, -1)
            mask = eval_ssm_mask if layer.is_linear_attention else eval_fa_mask
            for name, _, _ in eval_modes:
                st_m, tk_m = mode_states[name]
                hook["penalty"] = mode_penalties[name][lid] if lid >= 0 else None
                hook["mode"] = "count" if lid >= 0 else "none"
                hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None
                hook["miss"] = 0
                hook["route"] = 0
                st_out, tk_out = layer(st_m, mask=mask, shared_topk_idx=tk_m)
                mx.eval(st_out)
                mode_states[name] = (st_out, tk_out)
                if lid >= 0:
                    mode_miss[name] += hook["miss"]
                    mode_route[name] += hook["route"]
            del layer
            gc.collect()
            mx.clear_cache()

        readout, norm, lm_head = store.build_head_modules()
        pareto_results: Dict[str, Any] = {
            "exact": {
                "ppl": round(ref_ppl, 3),
                "kl": 0.0,
                "top1": 1.0,
                "top5": 1.0,
                "miss_rate": round(base_miss_rate, 4),
                "miss_reduction_pct": 0.0,
            }
        }
        for name, _, _ in eval_modes:
            st_m, _ = mode_states.pop(name)
            h_m = readout.read_normed(st_m, norm)
            if tc.unemb_logits_in_fp32:
                h_m = h_m.astype(mx.float32)
            lg_mx = lm_head(h_m)[0]
            mx.eval(lg_mx)
            lg_np = np.asarray(lg_mx.astype(mx.float32))
            m = _kl_and_agree(ref_logits, lg_np)
            ppl = _next_token_ppl(lg_np, eval_tgt)
            mr = mode_miss[name] / max(mode_route[name], 1)
            red_pct = (1.0 - mr / max(base_miss_rate, 1e-9)) * 100.0
            pareto_results[name] = {
                "ppl": round(ppl, 3),
                "ppl_delta_pct": round((ppl - ref_ppl) / ref_ppl * 100.0, 2),
                "kl": round(m["kl"], 5),
                "kl_ci95": m["kl_ci95"],
                "top1": round(m["top1"], 4),
                "top5": round(m["top5"], 4),
                "miss_rate": round(mr, 4),
                "miss_reduction_pct": round(red_pct, 1),
            }
            print(
                f"  [Pareto] {name:16s}: miss_red={red_pct:5.1f}% | KL={m['kl']:.4f} "
                f"| Top1={m['top1']*100:5.1f}% | Top5={m['top5']*100:5.1f}% | PPL={ppl:.3f} ({(ppl-ref_ppl)/ref_ppl*100:+.2f}%)",
                flush=True,
            )
            del st_m, h_m, lg_mx, lg_np
            mx.clear_cache()

        del readout, norm, lm_head, eval_init_streams, ref_logits
        gc.collect()
        mx.clear_cache()
        print(f"  [Pass3 Pareto] completed in {time.perf_counter()-t_p3:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # STEP 5: Head 2 v2 DirectLogitRes (m=1) with calibrated temp_kl
        # ------------------------------------------------------------------
        h2_out = _run_head2_v2_eval(
            family="mistral_large5",
            n_layers=n_layers,
            n_experts=n_experts,
            topk=topk,
            score_func=str(meta["score_func"]),
            sample_srcs=sample_srcs,
            x_by_layer=x_by_layer,
            sc_by_layer=sc_by_layer,
            w_by_layer=w_by_layer,
            b_by_layer=b_by_layer,
            hot_mask=hot_mask,
            block_indices=moe_block_indices,
            return_weights=(export_bundle is not None),
        )
        if export_bundle is not None:
            head2_rows, head2_kept = h2_out
        else:
            head2_rows, head2_kept = h2_out, []

        bundle_info = None
        if export_bundle is not None:
            bundle_info = _export_luckyroute_bundle(
                export_dir=export_bundle,
                model_dir=model_dir,
                meta=meta,
                resident_fraction=resident_fraction,
                probe_delta=probe_delta,
                base_miss_rate=base_miss_rate,
                layer_kls=layer_kls,
                pareto_results=pareto_results,
                val_effs=[v for v in val_effs if v is not None],
                train_ranks=[r for r in train_ranks if r is not None],
                expert_embs=expert_embs,
                head2_rows=head2_rows,
                head2_kept_weights=head2_kept,
            )

        report = {
            "model_dir": str(model_dir),
            "execution_mode": "low_mem_stream_nocache",
            "n_calib_tokens": len(calib_ids),
            "n_eval_tokens": len(eval_tgt) + 1,
            "meta": meta,
            "resident_fraction": resident_fraction,
            "margin_skew": {"p25": round(p25, 4), "p50": round(p50, 4), "p75": round(p75, 4), "probe_delta": probe_delta},
            "depth_sensitivity": {
                "max_min_ratio": round(decay_ratio, 2),
                "shallow_to_deep_ratio": round(shallow_mean / max(deep_mean, 1e-6), 2),
                "layers": layer_kls,
            },
            "pareto": pareto_results,
            "head2_dlr_m1": head2_rows,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        if bundle_info is not None:
            report["export_bundle"] = bundle_info
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"gen_{model_dir.name}{out_suffix}.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[GenEval-Stream] Saved report to {out_path} in {report['elapsed_sec']}s", flush=True)
        return report
    finally:
        MistralLatentMoE._route = orig_route
        mx.clear_cache()
