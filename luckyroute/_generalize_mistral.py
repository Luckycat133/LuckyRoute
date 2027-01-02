"""Streaming generalization study for Mistral-5."""
from __future__ import annotations
import gc, json, time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from .hot_router import compute_dynamic_redundancy
from ._generalize_eval_core import _build_pareto_penalties, _build_pareto_schedules, _compute_layer_hot_and_embs, _export_luckyroute_bundle, _run_head2_v2_eval, _summarize_margins_and_sensitivity
from ._generalize_store import OUT_DIR, _Mistral5TensorStore, _build_corpus_ids, _kl_and_agree, _next_token_ppl, _require_mlx
def _run_mistral5_streaming_study(model_dir: Path, resident_fraction: float, n_calib_tokens: int, n_eval_tokens: int, sens_delta: Optional[float], out_suffix: str, export_bundle: Optional[Path] = None) -> Dict[str, Any]:
    mx, _ = _require_mlx()
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    from omlx.patches.mistral_large5.moe import MistralLatentMoE, _route_scores, _scale_route_weights
    from omlx.patches.mistral_large5.processing import load_tokenizer as m5_load_tokenizer
    mx.set_cache_limit(128 * 1024 * 1024); t0 = time.perf_counter()
    raw_cfg = json.loads((model_dir / "config.json").read_text()); store = _Mistral5TensorStore(model_dir, raw_cfg); tc = store.text_cfg
    tok = m5_load_tokenizer(model_dir); moe_idx = [s.layer_idx for s in store.specs if s.is_moe]; b2m = {b: l for l, b in enumerate(moe_idx)}
    n_layers, n_experts, topk = len(moe_idx), int(tc.n_routed_experts), int(tc.num_experts_per_tok)
    meta = {"family": "mistral_large5", "n_layers": n_layers, "n_decoder_blocks": store.n_blocks, "n_sublayers": int(raw_cfg.get("n_layers", store.n_blocks)), "dim": int(tc.hidden_size), "n_experts": n_experts, "topk": topk, "score_func": str(tc.scoring_func), "penalty_space": str(tc.router_bias_space)}
    calib_ids, eval_inp, eval_tgt = _build_corpus_ids(tok, n_calib_tokens, n_eval_tokens)
    chunks = [mx.array([calib_ids[s:s + 256]], dtype=mx.int32) for s in range(0, len(calib_ids), 256) if len(calib_ids[s:s + 256]) >= 8]
    sample_srcs = list(range(n_layers - 1)) if export_bundle is not None else [s for s in sorted({0, 1, 2, n_layers // 4, n_layers // 2, n_layers - 2}) if 0 <= s < n_layers - 1]
    orig_route = MistralLatentMoE._route
    hook = {"mode": "none", "penalty": None, "hot_mask": None, "x_list": [], "sc_list": [], "idx_list": [], "capture_val_eff": False, "val_eff": None, "miss": 0, "route": 0}
    def _hooked(self, router_input):
        scores, neg_keys = _route_scores(self.gate(router_input), self.router_biases, self.scoring_func == "sigmoid", self.router_bias_space == "logit")
        if hook["penalty"] is not None: neg_keys = neg_keys + hook["penalty"]
        inds = mx.argpartition(neg_keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = _scale_route_weights(mx.take_along_axis(scores, inds, axis=-1), self.routed_scaling_factor, self.norm_topk_prob)
        if hook["mode"] == "calib":
            hook["x_list"].append(router_input.reshape(-1, router_input.shape[-1]).astype(mx.float16)); hook["sc_list"].append(scores.reshape(-1, self.num_experts).astype(mx.float16)); hook["idx_list"].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
        elif hook["mode"] == "count" and hook["hot_mask"] is not None:
            if hook["capture_val_eff"]: hook["val_eff"] = (-neg_keys).reshape(-1, self.num_experts).astype(mx.float16)
            idx_np = np.asarray(inds).reshape(-1); hook["miss"] += int(np.sum(~hook["hot_mask"][idx_np])); hook["route"] += int(idx_np.size)
        return inds, weights
    def _init_streams(emb, inp):
        h = emb(inp); st = mx.broadcast_to(mx.expand_dims(h, axis=-2), (h.shape[0], h.shape[1], tc.num_residual_streams, h.shape[2])); mx.eval(st)
        return st, None, create_attention_mask(h, None), create_ssm_mask(h, None)
    MistralLatentMoE._route = _hooked
    try:
        emb = store.build_embed_module(); calib_st = [_init_streams(emb, c) for c in chunks]; eval_ref_st, eval_ref_tk, eval_fa, eval_ssm = _init_streams(emb, eval_inp); eval_init_st = eval_ref_st; del emb; gc.collect(); mx.clear_cache()
        resident_k = max(topk, int(round(n_experts * resident_fraction)))
        hot_mask = np.zeros((n_layers, n_experts), dtype=np.bool_); expert_embs = np.zeros((n_layers, n_experts, 32), dtype=np.float32)
        train_ranks, val_effs, margins_all = [None] * n_layers, [None] * n_layers, []
        x_by, sc_by, w_by, b_by = {}, {}, {}, {}; base_m = base_r = 0
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); hook["penalty"] = None; hook["x_list"] = hook["sc_list"] = hook["idx_list"] = []; hook["mode"] = "calib" if lid >= 0 else "none"
            calib_st = [(*layer(st, mask=ssm if layer.is_linear_attention else fa, shared_topk_idx=tk), fa, ssm) for st, tk, fa, ssm in calib_st]
            mx.eval(*[s for s, _, _, _ in calib_st])
            if lid >= 0:
                idxs = np.concatenate([np.asarray(a) for a in hook["idx_list"]], axis=0); scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in hook["sc_list"]], axis=0)
                gw = np.asarray(layer.mlp.gate.weight.astype(mx.float32)); rb_mx = getattr(layer.mlp, "router_biases", None); rb = np.asarray(rb_mx.astype(mx.float32)) if rb_mx is not None else None
                hm, lm, emb_l = _compute_layer_hot_and_embs(idxs, scs, gw, rb, resident_k, n_experts, tc.router_bias_space != "logit")
                hot_mask[lid], expert_embs[lid] = hm, emb_l; margins_all.extend(lm)
                if export_bundle is not None: train_ranks[lid] = np.argsort(-np.bincount(idxs.reshape(-1), minlength=n_experts)).astype(np.int32)
                if lid in set(sample_srcs): x_by[lid] = np.concatenate([np.asarray(a, dtype=np.float16) for a in hook["x_list"]], axis=0)
                if lid in {s + 1 for s in sample_srcs}: sc_by[lid], w_by[lid], b_by[lid] = scs.astype(np.float16), gw.astype(np.float16), rb if rb is not None else np.zeros((n_experts,), dtype=np.float32)
            hook["mode"] = "count" if lid >= 0 else "none"; hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None; hook["capture_val_eff"] = bool(export_bundle is not None and lid >= 0); hook["miss"] = hook["route"] = 0
            eval_ref_st, eval_ref_tk = layer(eval_ref_st, mask=eval_ssm if layer.is_linear_attention else eval_fa, shared_topk_idx=eval_ref_tk); mx.eval(eval_ref_st)
            if hook["val_eff"] is not None: val_effs[lid] = np.asarray(hook["val_eff"], dtype=np.float16); hook["val_eff"] = None
            if lid >= 0: base_m += hook["miss"]; base_r += hook["route"]
            del layer; gc.collect(); mx.clear_cache()
        del calib_st; readout, norm, lm_head = store.build_head_modules(); h = readout.read_normed(eval_ref_st, norm)
        if tc.unemb_logits_in_fp32: h = h.astype(mx.float32)
        ref_logits_mx = lm_head(h)[0]; mx.eval(ref_logits_mx); ref_logits = np.asarray(ref_logits_mx.astype(mx.float32)); ref_ppl = _next_token_ppl(ref_logits, eval_tgt); base_miss_rate = base_m / max(base_r, 1)
        ref_cur, pert_states, pert_miss = (eval_init_st, None), {}, {}
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); mask = eval_ssm if layer.is_linear_attention else eval_fa; hook["mode"] = "none"; hook["penalty"] = None
            for pl in sorted(pert_states): pert_states[pl] = layer(pert_states[pl][0], mask=mask, shared_topk_idx=pert_states[pl][1]); mx.eval(pert_states[pl][0])
            if lid >= 0:
                hook["mode"] = "count"; hook["hot_mask"] = hot_mask[lid]; hook["miss"] = hook["route"] = 0; hook["penalty"] = mx.where(mx.array(hot_mask[lid]), 0.0, float(sens_delta) if sens_delta is not None else max(0.02, round(float(np.percentile(np.array(margins_all, dtype=np.float32), 75)) * 1.5, 4)) if margins_all else 0.05)
                pert_states[lid] = layer(ref_cur[0], mask=mask, shared_topk_idx=ref_cur[1]); mx.eval(pert_states[lid][0]); pert_miss[lid] = hook["miss"] / max(hook["route"], 1); hook["penalty"] = None
            if bidx < (moe_idx[-1] if moe_idx else -1): ref_cur = layer(ref_cur[0], mask=mask, shared_topk_idx=ref_cur[1]); mx.eval(ref_cur[0])
            del layer; gc.collect(); mx.clear_cache()
        readout, norm, lm_head = store.build_head_modules(); layer_kls = []
        for lid in range(n_layers):
            st_p, _ = pert_states.pop(lid); h_p = readout.read_normed(st_p, norm)
            if tc.unemb_logits_in_fp32: h_p = h_p.astype(mx.float32)
            lg_np = np.asarray(lm_head(h_p)[0].astype(mx.float32)); m = _kl_and_agree(ref_logits, lg_np)
            layer_kls.append({"layer": lid, "decoder_block_idx": int(moe_idx[lid]), "kl": round(m["kl"], 6), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "layer_miss_rate": round(pert_miss[lid], 4)})
        p25, p50, p75, probe_delta, kls_arr, depth_sens = _summarize_margins_and_sensitivity(margins_all, sens_delta, layer_kls, n_layers)
        eval_modes = _build_pareto_schedules(n_layers, kls_arr, probe_delta, include_kl_sweep=(export_bundle is not None))
        mode_pen = _build_pareto_penalties(eval_modes, hot_mask, expert_embs, compute_dynamic_redundancy)
        mode_st = {n: (eval_init_st, None) for n, _, _ in eval_modes}; mode_m = {n: 0 for n, _, _ in eval_modes}; mode_r = {n: 0 for n, _, _ in eval_modes}
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); mask = eval_ssm if layer.is_linear_attention else eval_fa
            for n, _, _ in eval_modes:
                hook["penalty"] = mode_pen[n][lid] if lid >= 0 else None; hook["mode"] = "count" if lid >= 0 else "none"; hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None; hook["miss"] = hook["route"] = 0
                mode_st[n] = layer(mode_st[n][0], mask=mask, shared_topk_idx=mode_st[n][1]); mx.eval(mode_st[n][0])
                if lid >= 0: mode_m[n] += hook["miss"]; mode_r[n] += hook["route"]
            del layer; gc.collect(); mx.clear_cache()
        readout, norm, lm_head = store.build_head_modules()
        pareto = {"exact": {"ppl": round(ref_ppl, 3), "kl": 0.0, "top1": 1.0, "top5": 1.0, "miss_rate": round(base_miss_rate, 4), "miss_reduction_pct": 0.0}}
        for n, _, _ in eval_modes:
            h_m = readout.read_normed(mode_st.pop(n)[0], norm)
            if tc.unemb_logits_in_fp32: h_m = h_m.astype(mx.float32)
            lg_np = np.asarray(lm_head(h_m)[0].astype(mx.float32)); m = _kl_and_agree(ref_logits, lg_np); ppl = _next_token_ppl(lg_np, eval_tgt); mr = mode_m[n] / max(mode_r[n], 1); red = (1.0 - mr / max(base_miss_rate, 1e-9)) * 100.0
            pareto[n] = {"ppl": round(ppl, 3), "ppl_delta_pct": round((ppl - ref_ppl) / ref_ppl * 100.0, 2), "kl": round(m["kl"], 5), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "top5": round(m["top5"], 4), "miss_rate": round(mr, 4), "miss_reduction_pct": round(red, 1)}
        h2_out = _run_head2_v2_eval("mistral_large5", n_layers, n_experts, topk, str(meta["score_func"]), sample_srcs, x_by, sc_by, w_by, b_by, hot_mask, moe_idx, return_weights=(export_bundle is not None))
        head2_rows, head2_kept = h2_out if export_bundle is not None else (h2_out, [])
        report = {"model_dir": str(model_dir), "execution_mode": "low_mem_stream_nocache", "n_calib_tokens": len(calib_ids), "n_eval_tokens": len(eval_tgt) + 1, "meta": meta, "resident_fraction": resident_fraction, "margin_skew": {"p25": round(p25, 4), "p50": round(p50, 4), "p75": round(p75, 4), "probe_delta": probe_delta}, "depth_sensitivity": depth_sens, "pareto": pareto, "head2_dlr_m1": head2_rows, "elapsed_sec": round(time.perf_counter() - t0, 1)}
        if export_bundle is not None: report["export_bundle"] = _export_luckyroute_bundle(export_bundle, model_dir, meta, resident_fraction, probe_delta, base_miss_rate, layer_kls, pareto, [v for v in val_effs if v is not None], [r for r in train_ranks if r is not None], expert_embs, head2_rows, head2_kept)
        OUT_DIR.mkdir(parents=True, exist_ok=True); (OUT_DIR / f"gen_{model_dir.name}{out_suffix}.json").write_text(json.dumps(report, indent=2))
        return report
    finally: MistralLatentMoE._route = orig_route; mx.clear_cache()
