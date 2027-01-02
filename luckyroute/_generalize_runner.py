"""Top-level generalization study runner and CLI entrypoint."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from .hot_router import compute_dynamic_redundancy
from ._generalize_eval_core import _build_pareto_penalties, _build_pareto_schedules, _compute_layer_hot_and_embs, _export_luckyroute_bundle, _run_head2_v2_eval, _summarize_margins_and_sensitivity, load_frontier_model
from ._generalize_glm import _run_glm5_next_streaming_study
from ._generalize_mistral import _run_mistral5_streaming_study
from ._generalize_store import OUT_DIR, _build_corpus_ids, _kl_and_agree, _next_token_ppl, _require_mlx
def run_generalization_study(model_dir: Path, resident_fraction: float = 0.48, n_calib_tokens: int = 2048, n_eval_tokens: int = 256, sens_delta: Optional[float] = None, low_mem_stream: bool = False, out_suffix: str = "", export_bundle: Optional[Path] = None) -> Dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text()); mtype = str(cfg.get("model_type", "")).lower()
    if low_mem_stream and mtype in ("nemochonk", "mistral_large5"): return _run_mistral5_streaming_study(model_dir, resident_fraction, n_calib_tokens, n_eval_tokens, sens_delta, out_suffix, export_bundle)
    if mtype in ("glm5_next", "glm5_next_text"): return _run_glm5_next_streaming_study(model_dir, resident_fraction, n_calib_tokens, n_eval_tokens, sens_delta, out_suffix, export_bundle)
    mx, _ = _require_mlx(); mx.set_cache_limit(128 * 1024 * 1024); t0 = time.perf_counter()
    family, model, tok, blocks, meta = load_frontier_model(model_dir)
    n_layers, n_experts, topk = meta["n_layers"], meta["n_experts"], meta["topk"]
    resident_k = max(topk, int(round(n_experts * resident_fraction)))
    calib_ids, eval_inp, eval_tgt = _build_corpus_ids(tok, n_calib_tokens, n_eval_tokens)
    state = {"capture": False, "capture_val_eff": False, "val_eff_buf": [None] * n_layers, "penalties": [None] * n_layers, "x_buf": [[] for _ in range(n_layers)], "sc_buf": [[] for _ in range(n_layers)], "idx_buf": [[] for _ in range(n_layers)], "miss_counts": [0] * n_layers, "route_counts": [0] * n_layers, "hot_mask": None}
    for lid, blk in enumerate(blocks): object.__setattr__(blk, "_hr_lid", lid)
    orig_fn, blk_cls = None, type(blocks[0])
    if family == "qwen4_moe":
        orig_fn = blk_cls.__call__
        def _q4(self, x):
            lid = getattr(self, "_hr_lid", -1); logits = self.gate(x).astype(mx.float32); probs = mx.softmax(logits, axis=-1, precise=True)
            pen = state["penalties"][lid] if 0 <= lid < n_layers else None
            inds = mx.stop_gradient(mx.argpartition(logits if pen is None else (logits - pen), kth=-self.top_k, axis=-1)[..., -self.top_k:])
            scores = mx.take_along_axis(probs, inds, axis=-1)
            if self.norm_topk_prob: scores = scores / (scores.sum(axis=-1, keepdims=True) + 1e-20)
            if state["capture"] and 0 <= lid < n_layers:
                state["x_buf"][lid].append(x.reshape(-1, x.shape[-1]).astype(mx.float16)); state["sc_buf"][lid].append(logits.reshape(-1, self.num_experts).astype(mx.float16)); state["idx_buf"][lid].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
            elif state["hot_mask"] is not None and 0 <= lid < n_layers:
                if state["capture_val_eff"]: state["val_eff_buf"][lid] = logits.reshape(-1, self.num_experts).astype(mx.float16)
                idx_np = np.asarray(inds).reshape(-1); state["miss_counts"][lid] += int(np.sum(~state["hot_mask"][lid][idx_np])); state["route_counts"][lid] += int(idx_np.size)
            return (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2) + self._shared_expert_scale(x) * self.shared_expert(x)
        blk_cls.__call__ = _q4
    elif family == "mistral_large5":
        from omlx.patches.mistral_large5.moe import _route_scores, _scale_route_weights
        orig_fn = blk_cls._route
        def _m5(self, router_input):
            lid = getattr(self, "_hr_lid", -1); scores, neg_keys = _route_scores(self.gate(router_input), self.router_biases, self.scoring_func == "sigmoid", self.router_bias_space == "logit")
            pen = state["penalties"][lid] if 0 <= lid < n_layers else None
            if pen is not None: neg_keys = neg_keys + pen
            inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
            weights = _scale_route_weights(mx.take_along_axis(scores, inds, axis=-1), self.routed_scaling_factor, self.norm_topk_prob)
            if state["capture"] and 0 <= lid < n_layers:
                state["x_buf"][lid].append(router_input.reshape(-1, router_input.shape[-1]).astype(mx.float16)); state["sc_buf"][lid].append(scores.reshape(-1, self.num_experts).astype(mx.float16)); state["idx_buf"][lid].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
            elif state["hot_mask"] is not None and 0 <= lid < n_layers:
                if state["capture_val_eff"]: state["val_eff_buf"][lid] = (-neg_keys).reshape(-1, self.num_experts).astype(mx.float16)
                idx_np = np.asarray(inds).reshape(-1); state["miss_counts"][lid] += int(np.sum(~state["hot_mask"][lid][idx_np])); state["route_counts"][lid] += int(idx_np.size)
            return inds, weights
        blk_cls._route = _m5
    def _run_lm(inp): out = model.language_model(inp); return out.logits if hasattr(out, "logits") else out
    try:
        state["capture"] = True
        for s in range(0, len(calib_ids), 256):
            if len(calib_ids[s:s + 256]) >= 8: out = _run_lm(mx.array([calib_ids[s:s + 256]], dtype=mx.int32)); mx.eval(out); mx.clear_cache()
        state["capture"] = False
        hot_mask = np.zeros((n_layers, n_experts), dtype=np.bool_); expert_embs = np.zeros((n_layers, n_experts, 32), dtype=np.float32); margins_all, train_ranks = [], []
        for lid in range(n_layers):
            idxs = np.concatenate([np.asarray(a) for a in state["idx_buf"][lid]], axis=0); scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in state["sc_buf"][lid]], axis=0)
            gw = np.asarray(blocks[lid].gate.weight.astype(mx.float32)); rb_mx = getattr(blocks[lid], "router_biases", None); rb = np.asarray(rb_mx.astype(mx.float32)) if rb_mx is not None else None
            hm, lm, emb_l = _compute_layer_hot_and_embs(idxs, scs, gw, rb, resident_k, n_experts, family == "mistral_large5" and str(meta.get("penalty_space", "score")) != "logit")
            hot_mask[lid], expert_embs[lid] = hm, emb_l; margins_all.extend(lm)
            if export_bundle is not None: train_ranks.append(np.argsort(-np.bincount(idxs.reshape(-1), minlength=n_experts)).astype(np.int32))
        state["hot_mask"] = hot_mask; state["miss_counts"] = [0] * n_layers; state["route_counts"] = [0] * n_layers; state["capture_val_eff"] = bool(export_bundle is not None)
        ref_logits_mx = _run_lm(eval_inp)[0]; mx.eval(ref_logits_mx); val_effs = [np.asarray(b, dtype=np.float16) for b in state["val_eff_buf"] if b is not None] if export_bundle is not None else []
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32)); ref_ppl = _next_token_ppl(ref_logits, eval_tgt); base_miss_rate = sum(state["miss_counts"]) / max(sum(state["route_counts"]), 1)
        layer_kls = []
        for lid in range(n_layers):
            state["penalties"] = [None] * n_layers; state["penalties"][lid] = mx.where(mx.array(hot_mask[lid]), 0.0, float(sens_delta) if sens_delta is not None else max(0.02, round(float(np.percentile(np.array(margins_all, dtype=np.float32), 75)) * 1.5, 4)) if margins_all else 0.05)
            state["miss_counts"] = [0] * n_layers; state["route_counts"] = [0] * n_layers; m = _kl_and_agree(ref_logits, np.asarray(_run_lm(eval_inp)[0].astype(mx.float32)))
            layer_kls.append({"layer": lid, "kl": round(m["kl"], 6), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "layer_miss_rate": round(state["miss_counts"][lid] / max(state["route_counts"][lid], 1), 4)})
        p25, p50, p75, probe_delta, kls_arr, depth_sens = _summarize_margins_and_sensitivity(margins_all, sens_delta, layer_kls, n_layers)
        eval_modes = _build_pareto_schedules(n_layers, kls_arr, probe_delta, include_kl_sweep=(export_bundle is not None))
        mode_pen = _build_pareto_penalties(eval_modes, hot_mask, expert_embs, compute_dynamic_redundancy)
        pareto = {"exact": {"ppl": round(ref_ppl, 3), "kl": 0.0, "top1": 1.0, "top5": 1.0, "miss_rate": round(base_miss_rate, 4), "miss_reduction_pct": 0.0}}
        for name, _, _ in eval_modes:
            state["penalties"] = mode_pen[name]; state["miss_counts"] = [0] * n_layers; state["route_counts"] = [0] * n_layers
            lg_np = np.asarray(_run_lm(eval_inp)[0].astype(mx.float32)); m = _kl_and_agree(ref_logits, lg_np); ppl = _next_token_ppl(lg_np, eval_tgt)
            mr = sum(state["miss_counts"]) / max(sum(state["route_counts"]), 1); red = (1.0 - mr / max(base_miss_rate, 1e-9)) * 100.0
            pareto[name] = {"ppl": round(ppl, 3), "ppl_delta_pct": round((ppl - ref_ppl) / ref_ppl * 100.0, 2), "kl": round(m["kl"], 5), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "top5": round(m["top5"], 4), "miss_rate": round(mr, 4), "miss_reduction_pct": round(red, 1)}
        sample_srcs = list(range(n_layers - 1)) if export_bundle is not None else [s for s in sorted({0, 1, 2, n_layers // 4, n_layers // 2, n_layers - 2}) if 0 <= s < n_layers - 1]
        x_by = {s: np.concatenate([np.asarray(a, dtype=np.float16) for a in state["x_buf"][s]], axis=0) for s in sample_srcs}
        sc_by = {s + 1: np.concatenate([np.asarray(a, dtype=np.float32) for a in state["sc_buf"][s + 1]], axis=0) for s in sample_srcs}
        w_by = {s + 1: np.asarray(blocks[s + 1].gate.weight.astype(mx.float16)) for s in sample_srcs}
        b_by = {s + 1: (np.asarray(getattr(blocks[s + 1], "router_biases").astype(mx.float32)) if getattr(blocks[s + 1], "router_biases", None) is not None else np.zeros((n_experts,), dtype=np.float32)) for s in sample_srcs}
        h2_out = _run_head2_v2_eval(family, n_layers, n_experts, topk, str(meta["score_func"]), sample_srcs, x_by, sc_by, w_by, b_by, hot_mask, return_weights=(export_bundle is not None))
        head2_rows, head2_kept = h2_out if export_bundle is not None else (h2_out, [])
        report = {"model_dir": str(model_dir), "execution_mode": "in_ram_full", "n_calib_tokens": len(calib_ids), "n_eval_tokens": len(eval_tgt) + 1, "meta": meta, "resident_fraction": resident_fraction, "margin_skew": {"p25": round(p25, 4), "p50": round(p50, 4), "p75": round(p75, 4), "probe_delta": probe_delta}, "depth_sensitivity": depth_sens, "pareto": pareto, "head2_dlr_m1": head2_rows, "elapsed_sec": round(time.perf_counter() - t0, 1)}
        if export_bundle is not None: report["export_bundle"] = _export_luckyroute_bundle(export_bundle, model_dir, meta, resident_fraction, probe_delta, base_miss_rate, layer_kls, pareto, val_effs, train_ranks, expert_embs, head2_rows, head2_kept)
        OUT_DIR.mkdir(parents=True, exist_ok=True); (OUT_DIR / f"gen_{model_dir.name}{out_suffix}.json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        if family == "qwen4_moe" and orig_fn is not None: blk_cls.__call__ = orig_fn
        elif family == "mistral_large5" and orig_fn is not None: blk_cls._route = orig_fn
def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-architecture HotRoute generalization study")
    ap.add_argument("--model-dir", type=Path, required=True); ap.add_argument("--resident-fraction", type=float, default=0.48)
    ap.add_argument("--n-calib-tokens", type=int, default=2048); ap.add_argument("--n-eval-tokens", type=int, default=1024)
    ap.add_argument("--sens-delta", type=float, default=None); ap.add_argument("--low-mem-stream", action="store_true")
    ap.add_argument("--out-suffix", type=str, default=""); ap.add_argument("--export-bundle", type=Path, default=None)
    args = ap.parse_args()
    run_generalization_study(args.model_dir, args.resident_fraction, args.n_calib_tokens, args.n_eval_tokens, args.sens_delta, args.low_mem_stream, args.out_suffix, args.export_bundle)
if __name__ == "__main__": main()
