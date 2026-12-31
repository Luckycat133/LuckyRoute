"""Top-level generalization study runner and CLI entrypoint."""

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
from ._generalize_glm import _Glm5NextTensorStore, _run_glm5_next_streaming_study
from ._generalize_mistral import _run_mistral5_streaming_study
import argparse

from .hot_router import compute_dynamic_redundancy
from ._generalize_store import (
    mx,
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

def run_generalization_study(
    model_dir: Path,
    resident_fraction: float = 0.48,
    n_calib_tokens: int = 2048,
    n_eval_tokens: int = 256,
    sens_delta: Optional[float] = None,
    low_mem_stream: bool = False,
    out_suffix: str = "",
    export_bundle: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text())
    mtype = str(cfg.get("model_type", "")).lower()
    if low_mem_stream and mtype in ("nemochonk", "mistral_large5"):
        return _run_mistral5_streaming_study(
            model_dir=model_dir,
            resident_fraction=resident_fraction,
            n_calib_tokens=n_calib_tokens,
            n_eval_tokens=n_eval_tokens,
            sens_delta=sens_delta,
            out_suffix=out_suffix,
            export_bundle=export_bundle,
        )
    if mtype in ("glm5_next", "glm5_next_text"):
        return _run_glm5_next_streaming_study(
            model_dir=model_dir,
            resident_fraction=resident_fraction,
            n_calib_tokens=n_calib_tokens,
            n_eval_tokens=n_eval_tokens,
            sens_delta=sens_delta,
            out_suffix=out_suffix,
            export_bundle=export_bundle,
        )

    mx.set_cache_limit(128 * 1024 * 1024)
    t0 = time.perf_counter()
    family, model, tok, blocks, meta = load_frontier_model(model_dir)
    n_layers, n_experts, topk = meta["n_layers"], meta["n_experts"], meta["topk"]
    resident_k = max(topk, int(round(n_experts * resident_fraction)))
    print(
        f"[GenEval] Loaded {model_dir.name} ({family}): L={n_layers} E={n_experts} topk={topk} "
        f"resident={resident_k}/{n_experts} ({resident_fraction*100:.0f}%) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    calib_ids, eval_inp, eval_tgt = _build_corpus_ids(tok, n_calib_tokens, n_eval_tokens)

    # Active hook state
    state: Dict[str, Any] = {
        "capture": False,
        "capture_val_eff": False,
        "val_eff_buf": [None] * n_layers,
        "penalties": [None] * n_layers,  # Optional[mx.array] of shape [E]
        "x_buf": [[] for _ in range(n_layers)],
        "sc_buf": [[] for _ in range(n_layers)],
        "idx_buf": [[] for _ in range(n_layers)],
        "miss_counts": [0] * n_layers,
        "route_counts": [0] * n_layers,
        "hot_mask": None,
    }

    for lid, blk in enumerate(blocks):
        object.__setattr__(blk, "_hr_lid", lid)

    # Install clean reversible monkey-patch per model family
    orig_fn = None
    blk_cls = type(blocks[0])

    if family == "qwen4_moe":
        orig_fn = blk_cls.__call__

        def _hooked_qwen4(self, x: mx.array) -> mx.array:
            lid = getattr(self, "_hr_lid", -1)
            logits = self.gate(x).astype(mx.float32)
            probs = mx.softmax(logits, axis=-1, precise=True)
            pen = state["penalties"][lid] if 0 <= lid < n_layers else None
            sel_keys = logits if pen is None else (logits - pen)
            k = self.top_k
            inds = mx.argpartition(sel_keys, kth=-k, axis=-1)[..., -k:]
            inds = mx.stop_gradient(inds)
            scores = mx.take_along_axis(probs, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
            if state["capture"] and 0 <= lid < n_layers:
                state["x_buf"][lid].append(x.reshape(-1, x.shape[-1]).astype(mx.float16))
                state["sc_buf"][lid].append(logits.reshape(-1, self.num_experts).astype(mx.float16))
                state["idx_buf"][lid].append(inds.reshape(-1, k).astype(mx.uint16))
            elif state["hot_mask"] is not None and 0 <= lid < n_layers:
                if state["capture_val_eff"]:
                    state["val_eff_buf"][lid] = logits.reshape(-1, self.num_experts).astype(mx.float16)
                hm = state["hot_mask"][lid]
                idx_np = np.asarray(inds).reshape(-1)
                state["miss_counts"][lid] += int(np.sum(~hm[idx_np]))
                state["route_counts"][lid] += int(idx_np.size)
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)
            shared_y = self._shared_expert_scale(x) * self.shared_expert(x)
            return y + shared_y

        blk_cls.__call__ = _hooked_qwen4
        def _run_lm(inp: mx.array) -> mx.array:
            out = model.language_model(inp)
            return out.logits if hasattr(out, "logits") else out

    elif family == "mistral_large5":
        from omlx.patches.mistral_large5.moe import _route_scores, _scale_route_weights
        orig_fn = blk_cls._route

        def _hooked_m5_route(self, router_input: mx.array) -> Tuple[mx.array, mx.array]:
            lid = getattr(self, "_hr_lid", -1)
            raw_logits = self.gate(router_input)
            scores, neg_keys = _route_scores(
                raw_logits,
                self.router_biases,
                self.scoring_func == "sigmoid",
                self.router_bias_space == "logit",
            )
            pen = state["penalties"][lid] if 0 <= lid < n_layers else None
            if pen is not None:
                neg_keys = neg_keys + pen  # subtracting penalty from keys == adding to neg_keys
            inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
            weights = _scale_route_weights(
                mx.take_along_axis(scores, inds, axis=-1),
                self.routed_scaling_factor,
                self.norm_topk_prob,
            )
            if state["capture"] and 0 <= lid < n_layers:
                state["x_buf"][lid].append(router_input.reshape(-1, router_input.shape[-1]).astype(mx.float16))
                state["sc_buf"][lid].append(scores.reshape(-1, self.num_experts).astype(mx.float16))
                state["idx_buf"][lid].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
            elif state["hot_mask"] is not None and 0 <= lid < n_layers:
                if state["capture_val_eff"]:
                    state["val_eff_buf"][lid] = (-neg_keys).reshape(-1, self.num_experts).astype(mx.float16)
                hm = state["hot_mask"][lid]
                idx_np = np.asarray(inds).reshape(-1)
                state["miss_counts"][lid] += int(np.sum(~hm[idx_np]))
                state["route_counts"][lid] += int(idx_np.size)
            return inds, weights

        blk_cls._route = _hooked_m5_route
        def _run_lm(inp: mx.array) -> mx.array:
            out = model.language_model(inp)
            return out.logits if hasattr(out, "logits") else out

    try:
        # 1. Calibration pass: collect trajectories & build hot_mask + margin skew
        state["capture"] = True
        chunk_sz = 256
        for s in range(0, len(calib_ids), chunk_sz):
            sub = calib_ids[s : s + chunk_sz]
            if len(sub) < 8:
                continue
            out = _run_lm(mx.array([sub], dtype=mx.int32))
            mx.eval(out, *[b[-1] for b in state["x_buf"]], *[b[-1] for b in state["sc_buf"]], *[b[-1] for b in state["idx_buf"]])
            mx.clear_cache()
        state["capture"] = False

        hot_mask = np.zeros((n_layers, n_experts), dtype=np.bool_)
        margins_all: List[float] = []
        expert_embs = np.zeros((n_layers, n_experts, 32), dtype=np.float32)
        train_ranks: List[np.ndarray] = []
        for lid in range(n_layers):
            idxs = np.concatenate([np.asarray(a) for a in state["idx_buf"][lid]], axis=0)
            scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in state["sc_buf"][lid]], axis=0)
            gw = np.asarray(blocks[lid].gate.weight.astype(mx.float32))
            rb_mx = getattr(blocks[lid], "router_biases", None)
            rb = np.asarray(rb_mx.astype(mx.float32)) if rb_mx is not None else None
            bias_on_score = (family == "mistral_large5" and str(meta.get("penalty_space", "score")) != "logit")
            hm, layer_margins, emb_l = _compute_layer_hot_and_embs(
                idxs=idxs,
                scs=scs,
                gate_w=gw,
                router_bias=rb,
                resident_k=resident_k,
                n_experts=n_experts,
                bias_on_score=bias_on_score,
            )
            hot_mask[lid] = hm
            expert_embs[lid] = emb_l
            if export_bundle is not None:
                counts_l = np.bincount(idxs.reshape(-1), minlength=n_experts)
                train_ranks.append(np.argsort(-counts_l).astype(np.int32))
            margins_all.extend(layer_margins)

        state["hot_mask"] = hot_mask
        margins_np = np.array(margins_all, dtype=np.float32)
        p25, p50, p75 = [float(np.percentile(margins_np, q)) for q in (25, 50, 75)] if len(margins_np) else [0.1, 0.2, 0.4]
        probe_delta = float(sens_delta) if sens_delta is not None else max(0.02, round(p75 * 1.5, 4))
        print(f"[GenEval] Routing margin skew: p25={p25:.4f} p50={p50:.4f} p75={p75:.4f} | probe_delta={probe_delta}", flush=True)

        # 2. Exact baseline logits on held-out eval block
        state["miss_counts"] = [0] * n_layers
        state["route_counts"] = [0] * n_layers
        state["capture_val_eff"] = bool(export_bundle is not None)
        state["val_eff_buf"] = [None] * n_layers
        ref_logits_mx = _run_lm(eval_inp)[0]
        if export_bundle is not None:
            bufs = [b for b in state["val_eff_buf"] if b is not None]
            mx.eval(ref_logits_mx, *bufs)
            val_effs: List[np.ndarray] = [np.asarray(b, dtype=np.float16) for b in state["val_eff_buf"]]
        else:
            mx.eval(ref_logits_mx)
            val_effs = []
        state["capture_val_eff"] = False
        state["val_eff_buf"] = [None] * n_layers
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32))
        ref_ppl = _next_token_ppl(ref_logits, eval_tgt)
        base_miss_rate = sum(state["miss_counts"]) / max(sum(state["route_counts"]), 1)
        mx.clear_cache()
        print(f"[GenEval] Exact baseline: PPL={ref_ppl:.3f} | miss_rate={base_miss_rate*100:.2f}%", flush=True)

        # 3. Layer-Wise KL Sensitivity Law (single-layer perturbation across ALL layers!)
        layer_kls: List[Dict[str, Any]] = []
        for lid in range(n_layers):
            hm_mx = mx.array(hot_mask[lid])
            state["penalties"] = [None] * n_layers
            state["penalties"][lid] = mx.where(hm_mx, 0.0, probe_delta)
            state["miss_counts"] = [0] * n_layers
            state["route_counts"] = [0] * n_layers
            lg_mx = _run_lm(eval_inp)[0]
            mx.eval(lg_mx)
            m = _kl_and_agree(ref_logits, np.asarray(lg_mx.astype(mx.float32)))
            layer_kls.append({
                "layer": lid,
                "kl": round(m["kl"], 6),
                "kl_ci95": m["kl_ci95"],
                "top1": round(m["top1"], 4),
                "layer_miss_rate": round(state["miss_counts"][lid] / max(state["route_counts"][lid], 1), 4),
            })
            mx.clear_cache()
            if lid in (0, 1, 2, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1):
                print(f"  [Sens] L{lid:02d}: KL={m['kl']:.5f} | Top1={m['top1']*100:.1f}%", flush=True)

        kls_arr = np.array([r["kl"] for r in layer_kls], dtype=np.float64)
        max_kl = float(np.max(kls_arr))
        min_kl = float(np.min(np.maximum(kls_arr, 1e-6)))
        decay_ratio = max_kl / max(min_kl, 1e-6)
        shallow_mean = float(np.mean(kls_arr[: max(2, n_layers // 5)]))
        deep_mean = float(np.mean(kls_arr[(3 * n_layers) // 5 :]))
        print(
            f"[GenEval] DEPTH-SENSITIVITY LAW: max/min={decay_ratio:.1f}x "
            f"(shallow_mean={shallow_mean:.5f} vs deep_mean={deep_mean:.5f}, ratio={shallow_mean/max(deep_mean,1e-6):.1f}x)",
            flush=True,
        )

        # 4. Head 1 Pareto Evaluation: Uniform vs Sensitivity-Tapered vs Tapered+Redundancy
        eval_modes = _build_pareto_schedules(
            n_layers, kls_arr, probe_delta, include_kl_sweep=(export_bundle is not None)
        )
        pareto_results: Dict[str, Any] = {
            "exact": {"ppl": round(ref_ppl, 3), "kl": 0.0, "top1": 1.0, "top5": 1.0, "miss_rate": round(base_miss_rate, 4), "miss_reduction_pct": 0.0}
        }
        for name, deltas, red_alpha in eval_modes:
            pens = []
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
            state["penalties"] = pens
            state["miss_counts"] = [0] * n_layers
            state["route_counts"] = [0] * n_layers
            lg_mx = _run_lm(eval_inp)[0]
            mx.eval(lg_mx)
            lg_np = np.asarray(lg_mx.astype(mx.float32))
            m = _kl_and_agree(ref_logits, lg_np)
            ppl = _next_token_ppl(lg_np, eval_tgt)
            mr = sum(state["miss_counts"]) / max(sum(state["route_counts"]), 1)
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
            mx.clear_cache()

        # 5. Cross-Architecture Head 2 v2 (DirectLogitRes, m=1)
        if export_bundle is not None:
            sample_srcs = list(range(n_layers - 1))
        else:
            sample_srcs = sorted({0, 1, 2, n_layers // 4, n_layers // 2, n_layers - 2})
            sample_srcs = [s for s in sample_srcs if 0 <= s < n_layers - 1]
        x_by_layer = {
            src: np.concatenate([np.asarray(a, dtype=np.float16) for a in state["x_buf"][src]], axis=0)
            for src in sample_srcs
        }
        sc_by_layer = {
            src + 1: np.concatenate([np.asarray(a, dtype=np.float32) for a in state["sc_buf"][src + 1]], axis=0)
            for src in sample_srcs
        }
        w_by_layer = {
            src + 1: np.asarray(blocks[src + 1].gate.weight.astype(mx.float16))
            for src in sample_srcs
        }
        b_by_layer = {}
        for src in sample_srcs:
            dst = src + 1
            rb = getattr(blocks[dst], "router_biases", None)
            b_by_layer[dst] = np.asarray(rb.astype(mx.float32)) if rb is not None else np.zeros((n_experts,), dtype=np.float32)

        h2_out = _run_head2_v2_eval(
            family=family,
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
                val_effs=val_effs,
                train_ranks=train_ranks,
                expert_embs=expert_embs,
                head2_rows=head2_rows,
                head2_kept_weights=head2_kept,
            )

        report = {
            "model_dir": str(model_dir),
            "execution_mode": "in_ram_full",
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
        print(f"[GenEval] Saved report to {out_path}", flush=True)
        return report
    finally:
        if family == "qwen4_moe" and orig_fn is not None:
            blk_cls.__call__ = orig_fn
        elif family == "mistral_large5" and orig_fn is not None:
            blk_cls._route = orig_fn


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-architecture HotRoute generalization study")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--resident-fraction", type=float, default=0.48)
    ap.add_argument("--n-calib-tokens", type=int, default=2048)
    ap.add_argument("--n-eval-tokens", type=int, default=1024)
    ap.add_argument("--sens-delta", type=float, default=None)
    ap.add_argument(
        "--low-mem-stream",
        action="store_true",
        help="Exact block-by-block F_NOCACHE streaming for mistral_large5/nemochonk (~3.5 GB peak RAM, 0 page-cache pollution)",
    )
    ap.add_argument("--out-suffix", type=str, default="")
    ap.add_argument(
        "--export-bundle",
        type=Path,
        default=None,
        help="Optional directory to export runnable LuckyRoute bundle (profiles.json + head2.safetensors + head2_manifest.json)",
    )
    args = ap.parse_args()
    run_generalization_study(
        model_dir=args.model_dir,
        resident_fraction=args.resident_fraction,
        n_calib_tokens=args.n_calib_tokens,
        n_eval_tokens=args.n_eval_tokens,
        sens_delta=args.sens_delta,
        low_mem_stream=args.low_mem_stream,
        out_suffix=args.out_suffix,
        export_bundle=args.export_bundle,
    )


if __name__ == "__main__":
    main()
