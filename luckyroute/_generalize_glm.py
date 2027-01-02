"""Streaming generalization study for GLM-5-Next."""
from __future__ import annotations
import gc, json, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .hot_router import compute_dynamic_redundancy
from ._generalize_eval_core import _build_pareto_penalties, _build_pareto_schedules, _compute_layer_hot_and_embs, _export_luckyroute_bundle, _run_head2_v2_eval, _summarize_margins_and_sensitivity
from ._generalize_store import OUT_DIR, _build_corpus_ids, _index_safetensors, _kl_and_agree, _next_token_ppl, _pread_tensor_nocache, _require_mlx
class _Glm5NextTensorStore:
    def __init__(self, model_dir: Path, raw_cfg: Dict[str, Any]) -> None:
        import re
        from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch
        apply_mlx_vlm_glm5_next_compat_patch()
        from mlx_vlm.models.glm5_next.config import ModelConfig, TextConfig
        self.model_dir, self.raw_cfg = model_dir, raw_cfg; self.config = ModelConfig.from_dict(raw_cfg)
        self.text_cfg = TextConfig.from_dict(raw_cfg["text_config"]); self.config.text_config = self.text_cfg; self.config.vision_config = None
        self.n_blocks = int(self.text_cfg.num_hidden_layers); self.raw_quant = dict(raw_cfg.get("quantization") or {})
        self.default_quant = {k: self.raw_quant[k] for k in ("group_size", "bits", "mode") if k in self.raw_quant} or {"group_size": 64, "bits": 4, "mode": "affine"}
        self._raw_index = _index_safetensors(model_dir); self._trunk_raw, self._block_raw = [], [[] for _ in range(self.n_blocks)]
        layer_re = re.compile(r"(?:model\.)?language_model\.model\.layers\.(\d+)\.(.+)")
        for k in self._raw_index:
            if k.startswith(("vision_model.", "vision_tower.", "visual.", "language_model.mtp.", "mtp.")): continue
            if (m := layer_re.fullmatch(k)): self._block_raw[int(m[1])].append(k)
            elif k.startswith(("language_model.", "model.language_model.")): self._trunk_raw.append(k)
    def _quant_spec(self, full_key, weights, rel_path):
        if f"{rel_path}.scales" not in weights: return False
        ov = self.raw_quant.get(full_key)
        return {k: ov[k] for k in ("group_size", "bits", "mode") if k in ov} if isinstance(ov, dict) else dict(self.default_quant)
    def build_block(self, block_idx: int):
        import re; mx, nn = _require_mlx()
        from mlx_vlm.models.glm5_next.language import Glm5NextDecoderLayer, glm5_next_cast_predicate
        layer = Glm5NextDecoderLayer(self.text_cfg, block_idx); weights = {}
        rx = re.compile(rf"(?:model\.)?language_model\.model\.layers\.{block_idx}\.(.+)")
        for k in self._block_raw[block_idx]:
            rel = rx.fullmatch(k)[1]; s, d, sh, o, n = self._raw_index[k]; val = _pread_tensor_nocache(s, d, sh, o, n)
            if not glm5_next_cast_predicate(rel) and mx.issubdtype(val.dtype, mx.floating) and val.dtype != mx.float32: val = val.astype(mx.float32)
            weights[rel] = val
        nn.quantize(layer, class_predicate=lambda p, _m, _w=weights: self._quant_spec(f"language_model.model.layers.{block_idx}.{p}", _w, p))
        layer.load_weights(list(weights.items()), strict=True); mx.eval(layer.parameters()); layer.eval(); return layer
    def build_embed_module(self):
        mx, nn = _require_mlx(); w = {}
        for k in self._trunk_raw:
            if ".embed_tokens." in k:
                s, d, sh, o, n = self._raw_index[k]; w[k.rsplit(".embed_tokens.", 1)[1]] = _pread_tensor_nocache(s, d, sh, o, n)
        spec = self._quant_spec("language_model.model.embed_tokens", w, "")
        emb = nn.QuantizedEmbedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size, **spec) if spec else nn.Embedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size)
        emb.load_weights(list(w.items()), strict=True); mx.eval(emb.parameters()); emb.eval(); return emb
    def build_head_modules(self):
        mx, nn = _require_mlx(); norm = nn.RMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps); nw, hw = {}, {}
        for k in self._trunk_raw:
            s, d, sh, o, n = self._raw_index[k]
            if k.endswith(".model.norm.weight"): nw["weight"] = _pread_tensor_nocache(s, d, sh, o, n)
            elif ".lm_head." in k: hw[k.rsplit(".lm_head.", 1)[1]] = _pread_tensor_nocache(s, d, sh, o, n)
        norm.load_weights(list(nw.items()), strict=True); spec = self._quant_spec("language_model.lm_head", hw, "")
        lm_head = nn.QuantizedLinear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False, **spec) if spec else nn.Linear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False)
        lm_head.load_weights(list(hw.items()), strict=True); mx.eval(norm.parameters(), lm_head.parameters()); norm.eval(); lm_head.eval(); return norm, lm_head
def _run_glm5_next_streaming_study(model_dir: Path, resident_fraction: float, n_calib_tokens: int, n_eval_tokens: int, sens_delta: Optional[float], out_suffix: str, export_bundle: Optional[Path] = None) -> Dict[str, Any]:
    mx, _ = _require_mlx()
    from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch
    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.base import create_attention_mask, create_ssm_mask
    from mlx_vlm.models.glm5_next.language import Glm5NextMoEGate, group_expert_select
    from transformers import AutoTokenizer
    mx.set_cache_limit(128 * 1024 * 1024); t0 = time.perf_counter()
    raw_cfg = json.loads((model_dir / "config.json").read_text()); store = _Glm5NextTensorStore(model_dir, raw_cfg); tc = store.text_cfg
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    moe_idx = [i for i in range(store.n_blocks) if tc.n_routed_experts is not None and i >= tc.first_k_dense_replace and tc.mlp_layer_types[i] == "sparse"]
    b2m = {b: l for l, b in enumerate(moe_idx)}; n_layers, n_experts, topk = len(moe_idx), int(tc.n_routed_experts), int(tc.num_experts_per_tok)
    meta = {"family": "glm5_next", "n_layers": n_layers, "n_decoder_blocks": store.n_blocks, "first_k_dense_replace": int(tc.first_k_dense_replace), "dim": int(tc.hidden_size), "n_experts": n_experts, "topk": topk, "score_func": str(getattr(tc, "scoring_func", "sigmoid")), "penalty_space": "score"}
    calib_ids, eval_inp, eval_tgt = _build_corpus_ids(tok, n_calib_tokens, n_eval_tokens)
    chunks = [mx.array([calib_ids[s:s + 256]], dtype=mx.int32) for s in range(0, len(calib_ids), 256) if len(calib_ids[s:s + 256]) >= 8]
    sample_srcs = list(range(n_layers - 1)) if export_bundle is not None else [s for s in sorted({0, 1, 2, n_layers // 4, n_layers // 2, n_layers - 2}) if 0 <= s < n_layers - 1]
    orig_gate = Glm5NextMoEGate.__call__
    hook = {"mode": "none", "penalty": None, "hot_mask": None, "x_list": [], "sc_list": [], "idx_list": [], "capture_val_eff": False, "val_eff": None, "miss": 0, "route": 0}
    def _hooked(self, x):
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T; scores = mx.sigmoid(logits)
        bias = self.e_score_correction_bias if hook["penalty"] is None else (self.e_score_correction_bias - hook["penalty"])
        inds, weights = group_expert_select(logits, bias, self.top_k, self.n_group, self.topk_group, self.routed_scaling_factor, self.norm_topk_prob)
        if hook["mode"] == "calib":
            hook["x_list"].append(x.reshape(-1, x.shape[-1]).astype(mx.float16)); hook["sc_list"].append(scores.reshape(-1, n_experts).astype(mx.float16)); hook["idx_list"].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
        elif hook["mode"] == "count" and hook["hot_mask"] is not None:
            if hook["capture_val_eff"]: hook["val_eff"] = (scores + self.e_score_correction_bias).reshape(-1, n_experts).astype(mx.float16)
            idx_np = np.asarray(inds).reshape(-1); hook["miss"] += int(np.sum(~hook["hot_mask"][idx_np])); hook["route"] += int(idx_np.size)
        return inds, weights
    def _init_hc(emb, inp):
        h = emb(inp); hc = mx.contiguous(mx.broadcast_to(h[:, :, None, :], (h.shape[0], h.shape[1], int(tc.hc_mult), h.shape[2]))); mx.eval(hc)
        return hc, create_attention_mask(h, None, return_array=True), create_ssm_mask(h, None)
    Glm5NextMoEGate.__call__ = _hooked
    try:
        emb = store.build_embed_module(); calib_st = [_init_hc(emb, c) for c in chunks]; eval_ref_h, eval_fa, eval_ssm = _init_hc(emb, eval_inp); eval_init_h = eval_ref_h; del emb; gc.collect(); mx.clear_cache()
        resident_k = max(topk, int(round(n_experts * resident_fraction)))
        hot_mask = np.zeros((n_layers, n_experts), dtype=np.bool_); expert_embs = np.zeros((n_layers, n_experts, 32), dtype=np.float32)
        train_ranks, val_effs, margins_all = [None] * n_layers, [None] * n_layers, []
        x_by, sc_by, w_by, b_by = {}, {}, {}, {}; base_m = base_r = 0
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); hook["penalty"] = None; hook["x_list"] = hook["sc_list"] = hook["idx_list"] = []; hook["mode"] = "calib" if lid >= 0 else "none"
            calib_st = [(layer(st, mask=ssm if layer.is_linear else fa, cache=None), fa, ssm) for st, fa, ssm in calib_st]
            mx.eval(*[s for s, _, _ in calib_st])
            if lid >= 0:
                idxs = np.concatenate([np.asarray(a) for a in hook["idx_list"]], axis=0); scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in hook["sc_list"]], axis=0)
                gw = np.asarray(layer.mlp.gate.weight.astype(mx.float32)); rb = np.asarray(layer.mlp.gate.e_score_correction_bias.astype(mx.float32))
                hm, lm, emb_l = _compute_layer_hot_and_embs(idxs, scs, gw, rb, resident_k, n_experts, True)
                hot_mask[lid], expert_embs[lid] = hm, emb_l; margins_all.extend(lm)
                if export_bundle is not None: train_ranks[lid] = np.argsort(-np.bincount(idxs.reshape(-1), minlength=n_experts)).astype(np.int32)
                if lid in set(sample_srcs): x_by[lid] = np.concatenate([np.asarray(a, dtype=np.float16) for a in hook["x_list"]], axis=0)
                if lid in {s + 1 for s in sample_srcs}: sc_by[lid], w_by[lid], b_by[lid] = scs.astype(np.float16), gw.astype(np.float16), rb
            hook["mode"] = "count" if lid >= 0 else "none"; hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None; hook["capture_val_eff"] = bool(export_bundle is not None and lid >= 0); hook["miss"] = hook["route"] = 0
            eval_ref_h = layer(eval_ref_h, mask=eval_ssm if layer.is_linear else eval_fa, cache=None); mx.eval(eval_ref_h)
            if hook["val_eff"] is not None: val_effs[lid] = np.asarray(hook["val_eff"], dtype=np.float16); hook["val_eff"] = None
            if lid >= 0: base_m += hook["miss"]; base_r += hook["route"]
            del layer; gc.collect(); mx.clear_cache()
        del calib_st; norm, lm_head = store.build_head_modules(); ref_logits_mx = lm_head(norm(eval_ref_h.mean(axis=2)))[0]; mx.eval(ref_logits_mx)
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32)); ref_ppl = _next_token_ppl(ref_logits, eval_tgt); base_miss_rate = base_m / max(base_r, 1)
        p25, p50, p75, probe_delta, kls_arr, depth_sens = _summarize_margins_and_sensitivity(margins_all, sens_delta, [], n_layers)
        ref_cur, pert_states, pert_miss = eval_init_h, {}, {}
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); mask = eval_ssm if layer.is_linear else eval_fa; hook["mode"] = "none"; hook["penalty"] = None
            for pl in sorted(pert_states): pert_states[pl] = layer(pert_states[pl], mask=mask, cache=None); mx.eval(pert_states[pl])
            if lid >= 0:
                hook["mode"] = "count"; hook["hot_mask"] = hot_mask[lid]; hook["miss"] = hook["route"] = 0; hook["penalty"] = mx.where(mx.array(hot_mask[lid]), 0.0, probe_delta)
                pert_states[lid] = layer(ref_cur, mask=mask, cache=None); mx.eval(pert_states[lid]); pert_miss[lid] = hook["miss"] / max(hook["route"], 1); hook["penalty"] = None
            if bidx < moe_block_indices_last(moe_idx): ref_cur = layer(ref_cur, mask=mask, cache=None); mx.eval(ref_cur)
            del layer; gc.collect(); mx.clear_cache()
        norm, lm_head = store.build_head_modules(); layer_kls = []
        for lid in range(n_layers):
            st_p = pert_states.pop(lid); lg_mx = lm_head(norm(st_p.mean(axis=2)))[0]; mx.eval(lg_mx); m = _kl_and_agree(ref_logits, np.asarray(lg_mx.astype(mx.float32)))
            layer_kls.append({"layer": lid, "decoder_block_idx": int(moe_idx[lid]), "kl": round(m["kl"], 6), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "layer_miss_rate": round(pert_miss[lid], 4)})
        p25, p50, p75, probe_delta, kls_arr, depth_sens = _summarize_margins_and_sensitivity(margins_all, sens_delta, layer_kls, n_layers)
        eval_modes = _build_pareto_schedules(n_layers, kls_arr, probe_delta, include_kl_sweep=(export_bundle is not None))
        mode_pen = _build_pareto_penalties(eval_modes, hot_mask, expert_embs, compute_dynamic_redundancy)
        mode_st = {n: eval_init_h for n, _, _ in eval_modes}; mode_m = {n: 0 for n, _, _ in eval_modes}; mode_r = {n: 0 for n, _, _ in eval_modes}
        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx); lid = b2m.get(bidx, -1); mask = eval_ssm if layer.is_linear else eval_fa
            for n, _, _ in eval_modes:
                hook["penalty"] = mode_pen[n][lid] if lid >= 0 else None; hook["mode"] = "count" if lid >= 0 else "none"; hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None; hook["miss"] = hook["route"] = 0
                mode_st[n] = layer(mode_st[n], mask=mask, cache=None); mx.eval(mode_st[n])
                if lid >= 0: mode_m[n] += hook["miss"]; mode_r[n] += hook["route"]
            del layer; gc.collect(); mx.clear_cache()
        norm, lm_head = store.build_head_modules()
        pareto = {"exact": {"ppl": round(ref_ppl, 3), "kl": 0.0, "top1": 1.0, "top5": 1.0, "miss_rate": round(base_miss_rate, 4), "miss_reduction_pct": 0.0}}
        for n, _, _ in eval_modes:
            lg_np = np.asarray(lm_head(norm(mode_st.pop(n).mean(axis=2)))[0].astype(mx.float32)); m = _kl_and_agree(ref_logits, lg_np); ppl = _next_token_ppl(lg_np, eval_tgt); mr = mode_m[n] / max(mode_r[n], 1); red = (1.0 - mr / max(base_miss_rate, 1e-9)) * 100.0
            pareto[n] = {"ppl": round(ppl, 3), "ppl_delta_pct": round((ppl - ref_ppl) / ref_ppl * 100.0, 2), "kl": round(m["kl"], 5), "kl_ci95": m["kl_ci95"], "top1": round(m["top1"], 4), "top5": round(m["top5"], 4), "miss_rate": round(mr, 4), "miss_reduction_pct": round(red, 1)}
        h2_out = _run_head2_v2_eval("glm5_next", n_layers, n_experts, topk, str(meta["score_func"]), sample_srcs, x_by, sc_by, w_by, b_by, hot_mask, moe_idx, return_weights=(export_bundle is not None))
        head2_rows, head2_kept = h2_out if export_bundle is not None else (h2_out, [])
        report = {"model_dir": str(model_dir), "execution_mode": "low_mem_stream_nocache", "n_calib_tokens": len(calib_ids), "n_eval_tokens": len(eval_tgt) + 1, "meta": meta, "resident_fraction": resident_fraction, "margin_skew": {"p25": round(p25, 4), "p50": round(p50, 4), "p75": round(p75, 4), "probe_delta": probe_delta}, "depth_sensitivity": depth_sens, "pareto": pareto, "head2_dlr_m1": head2_rows, "elapsed_sec": round(time.perf_counter() - t0, 1)}
        if export_bundle is not None: report["export_bundle"] = _export_luckyroute_bundle(export_bundle, model_dir, meta, resident_fraction, probe_delta, base_miss_rate, layer_kls, pareto, [v for v in val_effs if v is not None], [r for r in train_ranks if r is not None], expert_embs, head2_rows, head2_kept)
        OUT_DIR.mkdir(parents=True, exist_ok=True); (OUT_DIR / f"gen_{model_dir.name}{out_suffix}.json").write_text(json.dumps(report, indent=2))
        return report
    finally: Glm5NextMoEGate.__call__ = orig_gate; mx.clear_cache()
def moe_block_indices_last(moe_idx): return moe_idx[-1] if moe_idx else -1
