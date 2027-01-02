"""Streaming generalization study for GLM-5-Next."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn

from ._generalize_eval_core import (
    _build_pareto_schedules,
    _compute_layer_hot_and_embs,
    _export_luckyroute_bundle,
    _run_head2_v2_eval,
)
import fcntl
import re
import struct

from .hot_router import compute_dynamic_redundancy
from ._generalize_store import (
    OUT_DIR,
    _build_corpus_ids,
    _kl_and_agree,
    _next_token_ppl,
    _pread_tensor_nocache,
    _require_mlx,
)

class _Glm5NextTensorStore:
    """Zero-copy-header safetensors indexer for `glm5_next` (`Jundot/GLM-5.3-Flash-oQ4e-mtp`).

    Maps every text tensor onto `mlx_vlm.models.glm5_next.language.Glm5NextDecoderLayer`
    parameter names and loads single decoder layers via `F_NOCACHE` pread (<6 GB peak RAM,
    zero OS page-cache pollution).
    """

    def __init__(self, model_dir: Path, raw_cfg: Dict[str, Any]) -> None:
        from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch

        apply_mlx_vlm_glm5_next_compat_patch()
        from mlx_vlm.models.glm5_next.config import ModelConfig, TextConfig

        self.model_dir = model_dir
        self.raw_cfg = raw_cfg
        self.config = ModelConfig.from_dict(raw_cfg)
        self.text_cfg = TextConfig.from_dict(raw_cfg["text_config"])
        self.config.text_config = self.text_cfg
        self.config.vision_config = None
        self.n_blocks = int(self.text_cfg.num_hidden_layers)
        self.raw_quant: Dict[str, Any] = dict(raw_cfg.get("quantization") or {})
        self.default_quant = {
            k: self.raw_quant[k] for k in ("group_size", "bits", "mode") if k in self.raw_quant
        } or {"group_size": 64, "bits": 4, "mode": "affine"}

        self._raw_index: Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]] = {}
        for shard in sorted(model_dir.glob("*.safetensors")):
            fd = os.open(str(shard), os.O_RDONLY)
            try:
                try:
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                except OSError:
                    pass
                hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hdr_len, 8))
            finally:
                os.close(fd)
            data_base = 8 + hdr_len
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                s, e = v["data_offsets"]
                self._raw_index[k] = (shard, v["dtype"], tuple(v["shape"]), data_base + s, e - s)

        self._trunk_raw: List[str] = []
        self._block_raw: List[List[str]] = [[] for _ in range(self.n_blocks)]
        layer_re = re.compile(r"(?:model\.)?language_model\.model\.layers\.(\d+)\.(.+)")
        for k in self._raw_index:
            if k.startswith(("vision_model.", "vision_tower.", "visual.", "language_model.mtp.", "mtp.")):
                continue
            m = layer_re.fullmatch(k)
            if m:
                self._block_raw[int(m[1])].append(k)
            elif k.startswith(("language_model.", "model.language_model.")):
                self._trunk_raw.append(k)

    def _read_raw(self, key: str) -> mx.array:
        shard, dtype_str, shape, off, nbytes = self._raw_index[key]
        return _pread_tensor_nocache(shard, dtype_str, shape, off, nbytes)

    def _quant_spec(self, full_key: str, weights: Dict[str, mx.array], rel_path: str) -> Any:
        scale_key = f"{rel_path}.scales" if rel_path else "scales"
        if scale_key not in weights:
            return False
        ov = self.raw_quant.get(full_key)
        if isinstance(ov, dict):
            return {k: ov[k] for k in ("group_size", "bits", "mode") if k in ov}
        return dict(self.default_quant)

    def build_block(self, block_idx: int) -> nn.Module:
        mx, nn = _require_mlx()
        from mlx_vlm.models.glm5_next.language import Glm5NextDecoderLayer, glm5_next_cast_predicate

        layer = Glm5NextDecoderLayer(self.text_cfg, block_idx)
        weights: Dict[str, mx.array] = {}
        layer_re = re.compile(rf"(?:model\.)?language_model\.model\.layers\.{block_idx}\.(.+)")
        for k in self._block_raw[block_idx]:
            m = layer_re.fullmatch(k)
            assert m is not None
            rel = m[1]
            val = self._read_raw(k)
            if not glm5_next_cast_predicate(rel) and mx.issubdtype(val.dtype, mx.floating) and val.dtype != mx.float32:
                val = val.astype(mx.float32)
            weights[rel] = val

        def pred(path: str, _mod: nn.Module, _weights: Dict[str, mx.array] = weights) -> Any:
            return self._quant_spec(f"language_model.model.layers.{block_idx}.{path}", _weights, path)

        nn.quantize(layer, class_predicate=pred)
        layer.load_weights(list(weights.items()), strict=True)
        mx.eval(layer.parameters())
        layer.eval()
        del weights
        return layer

    def build_embed_module(self) -> nn.Module:
        mx, nn = _require_mlx()
        w: Dict[str, mx.array] = {}
        for k in self._trunk_raw:
            if ".embed_tokens." in k:
                rel = k.rsplit(".embed_tokens.", 1)[1]
                w[rel] = self._read_raw(k)
        spec = self._quant_spec("language_model.model.embed_tokens", w, "")
        if spec:
            emb: nn.Module = nn.QuantizedEmbedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size, **spec)
        else:
            emb = nn.Embedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size)
        emb.load_weights(list(w.items()), strict=True)
        mx.eval(emb.parameters())
        emb.eval()
        del w
        return emb

    def build_head_modules(self) -> Tuple[nn.RMSNorm, nn.Module]:
        mx, nn = _require_mlx()
        norm = nn.RMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps)
        norm_w: Dict[str, mx.array] = {}
        head_w: Dict[str, mx.array] = {}
        for k in self._trunk_raw:
            if k.endswith(".model.norm.weight"):
                norm_w["weight"] = self._read_raw(k)
            elif ".lm_head." in k:
                head_w[k.rsplit(".lm_head.", 1)[1]] = self._read_raw(k)
        norm.load_weights(list(norm_w.items()), strict=True)
        spec = self._quant_spec("language_model.lm_head", head_w, "")
        if spec:
            lm_head: nn.Module = nn.QuantizedLinear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False, **spec)
        else:
            lm_head = nn.Linear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False)
        lm_head.load_weights(list(head_w.items()), strict=True)
        mx.eval(norm.parameters(), lm_head.parameters())
        norm.eval()
        lm_head.eval()
        del norm_w, head_w
        return norm, lm_head


def _run_glm5_next_streaming_study(
    model_dir: Path,
    resident_fraction: float,
    n_calib_tokens: int,
    n_eval_tokens: int,
    sens_delta: Optional[float],
    out_suffix: str,
    export_bundle: Optional[Path] = None,
) -> Dict[str, Any]:
    """Exact block-by-block F_NOCACHE streaming evaluation for GLM-5.3-Flash (`glm5_next`, <6 GB RAM)."""
    mx, nn = _require_mlx()
    from omlx.patches.mlx_vlm_glm5_next_compat import apply_mlx_vlm_glm5_next_compat_patch

    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.base import create_attention_mask, create_ssm_mask
    from mlx_vlm.models.glm5_next.language import Glm5NextMoEGate, group_expert_select
    from transformers import AutoTokenizer

    mx.set_cache_limit(128 * 1024 * 1024)
    t0 = time.perf_counter()
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    store = _Glm5NextTensorStore(model_dir, raw_cfg)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tc = store.text_cfg

    moe_block_indices = [
        idx
        for idx in range(store.n_blocks)
        if tc.n_routed_experts is not None
        and idx >= tc.first_k_dense_replace
        and tc.mlp_layer_types[idx] == "sparse"
    ]
    block_to_moe = {bidx: lid for lid, bidx in enumerate(moe_block_indices)}
    n_layers = len(moe_block_indices)
    n_experts = int(tc.n_routed_experts)
    topk = int(tc.num_experts_per_tok)
    resident_k = max(topk, int(round(n_experts * resident_fraction)))
    meta = {
        "family": "glm5_next",
        "n_layers": n_layers,
        "n_decoder_blocks": store.n_blocks,
        "first_k_dense_replace": int(tc.first_k_dense_replace),
        "dim": int(tc.hidden_size),
        "n_experts": n_experts,
        "topk": topk,
        "score_func": str(getattr(tc, "scoring_func", "sigmoid")),
        "penalty_space": "score",
    }
    print(
        f"[GenEval-Stream] Indexed {model_dir.name} (glm5_next, F_NOCACHE): "
        f"MoE_L={n_layers} (blocks={store.n_blocks}) E={n_experts} topk={topk} "
        f"resident={resident_k}/{n_experts} ({resident_fraction*100:.0f}%) in {time.perf_counter()-t0:.1f}s",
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

    orig_gate_call = Glm5NextMoEGate.__call__
    hook: Dict[str, Any] = {
        "mode": "none",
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

    def _hooked_glm5_gate(self: Glm5NextMoEGate, x: mx.array) -> Tuple[mx.array, mx.array]:
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        pen = hook["penalty"]
        eff_bias = self.e_score_correction_bias if pen is None else (self.e_score_correction_bias - pen)
        inds, weights = group_expert_select(
            logits,
            eff_bias,
            self.top_k,
            self.n_group,
            self.topk_group,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )
        if hook["mode"] == "calib":
            hook["x_list"].append(x.reshape(-1, x.shape[-1]).astype(mx.float16))
            hook["sc_list"].append(scores.reshape(-1, n_experts).astype(mx.float16))
            hook["idx_list"].append(inds.reshape(-1, self.top_k).astype(mx.uint16))
        elif hook["mode"] == "count" and hook["hot_mask"] is not None:
            if hook["capture_val_eff"]:
                hook["val_eff"] = (scores + self.e_score_correction_bias).reshape(-1, n_experts).astype(mx.float16)
            idx_np = np.asarray(inds).reshape(-1)
            hook["miss"] += int(np.sum(~hook["hot_mask"][idx_np]))
            hook["route"] += int(idx_np.size)
        return inds, weights

    def _init_hc(emb: nn.Embedding, inp: mx.array) -> Tuple[mx.array, Any, Any]:
        h = emb(inp)
        fa_mask = create_attention_mask(h, None, return_array=True)
        ssm_mask = create_ssm_mask(h, None)
        hc = mx.contiguous(mx.broadcast_to(h[:, :, None, :], (h.shape[0], h.shape[1], int(tc.hc_mult), h.shape[2])))
        mx.eval(hc)
        return hc, fa_mask, ssm_mask

    Glm5NextMoEGate.__call__ = _hooked_glm5_gate
    try:
        # PASS 1: Calibration + Exact Baseline
        t_p1 = time.perf_counter()
        emb = store.build_embed_module()
        calib_states = [_init_hc(emb, ch) for ch in calib_chunks]
        eval_ref_h, eval_fa_mask, eval_ssm_mask = _init_hc(emb, eval_inp)
        eval_init_h = eval_ref_h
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
            is_lin = layer.is_linear

            hook["penalty"] = None
            hook["x_list"], hook["sc_list"], hook["idx_list"] = [], [], []
            hook["mode"] = "calib" if lid >= 0 else "none"
            new_calib = []
            for st, fa_m, ssm_m in calib_states:
                st_out = layer(st, mask=ssm_m if is_lin else fa_m, cache=None)
                to_eval = [st_out]
                if lid >= 0:
                    to_eval.extend([hook["x_list"][-1], hook["sc_list"][-1], hook["idx_list"][-1]])
                mx.eval(*to_eval)
                new_calib.append((st_out, fa_m, ssm_m))
            calib_states = new_calib

            if lid >= 0:
                idxs = np.concatenate([np.asarray(a) for a in hook["idx_list"]], axis=0)
                scs = np.concatenate([np.asarray(a, dtype=np.float32) for a in hook["sc_list"]], axis=0)
                gw = np.asarray(layer.mlp.gate.weight.astype(mx.float32))
                rb = np.asarray(layer.mlp.gate.e_score_correction_bias.astype(mx.float32))
                hm, layer_margins, emb_l = _compute_layer_hot_and_embs(
                    idxs=idxs,
                    scs=scs,
                    gate_w=gw,
                    router_bias=rb,
                    resident_k=resident_k,
                    n_experts=n_experts,
                    bias_on_score=True,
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
                    b_by_layer[lid] = rb
                hook["x_list"], hook["sc_list"], hook["idx_list"] = [], [], []

            hook["mode"] = "count" if lid >= 0 else "none"
            hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None
            hook["capture_val_eff"] = bool(export_bundle is not None and lid >= 0)
            hook["val_eff"] = None
            hook["miss"] = 0
            hook["route"] = 0
            eval_ref_h = layer(eval_ref_h, mask=eval_ssm_mask if is_lin else eval_fa_mask, cache=None)
            if hook["val_eff"] is not None:
                mx.eval(eval_ref_h, hook["val_eff"])
                val_effs[lid] = np.asarray(hook["val_eff"], dtype=np.float16)
                hook["val_eff"] = None
            else:
                mx.eval(eval_ref_h)
            hook["capture_val_eff"] = False
            if lid >= 0:
                base_miss_total += hook["miss"]
                base_route_total += hook["route"]

            del layer
            gc.collect()
            mx.clear_cache()
            if bidx in (0, 10, 22, 33, store.n_blocks - 1):
                print(f"  [Pass1 Calib+Base] block {bidx+1}/{store.n_blocks} ({time.perf_counter()-t_p1:.1f}s)", flush=True)

        del calib_states
        gc.collect()
        mx.clear_cache()

        norm, lm_head = store.build_head_modules()
        ref_h = norm(eval_ref_h.mean(axis=2))
        ref_logits_mx = lm_head(ref_h)[0]
        mx.eval(ref_logits_mx)
        ref_logits = np.asarray(ref_logits_mx.astype(mx.float32))
        ref_ppl = _next_token_ppl(ref_logits, eval_tgt)
        base_miss_rate = base_miss_total / max(base_route_total, 1)
        del norm, lm_head, ref_h, ref_logits_mx, eval_ref_h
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

        # PASS 2: All 42 single-layer KL sensitivity perturbations in 1 scan
        t_p2 = time.perf_counter()
        ref_cur = eval_init_h
        pert_states: Dict[int, mx.array] = {}
        pert_layer_miss: Dict[int, float] = {}

        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx)
            lid = block_to_moe.get(bidx, -1)
            mask = eval_ssm_mask if layer.is_linear else eval_fa_mask

            hook["mode"] = "none"
            hook["penalty"] = None
            for prev_lid in sorted(pert_states.keys()):
                st_out = layer(pert_states[prev_lid], mask=mask, cache=None)
                mx.eval(st_out)
                pert_states[prev_lid] = st_out

            if lid >= 0:
                hm_mx = mx.array(hot_mask[lid])
                hook["mode"] = "count"
                hook["hot_mask"] = hot_mask[lid]
                hook["miss"] = 0
                hook["route"] = 0
                hook["penalty"] = mx.where(hm_mx, 0.0, probe_delta)
                st_fork = layer(ref_cur, mask=mask, cache=None)
                mx.eval(st_fork)
                pert_states[lid] = st_fork
                pert_layer_miss[lid] = hook["miss"] / max(hook["route"], 1)
                hook["penalty"] = None

            if bidx < moe_block_indices[-1]:
                hook["mode"] = "none"
                hook["penalty"] = None
                ref_cur = layer(ref_cur, mask=mask, cache=None)
                mx.eval(ref_cur)

            del layer
            gc.collect()
            mx.clear_cache()
            if bidx in (0, 10, 22, 33, store.n_blocks - 1):
                print(
                    f"  [Pass2 Sens] block {bidx+1}/{store.n_blocks} "
                    f"(active_branches={len(pert_states)}, {time.perf_counter()-t_p2:.1f}s)",
                    flush=True,
                )

        norm, lm_head = store.build_head_modules()
        layer_kls: List[Dict[str, Any]] = []
        for lid in range(n_layers):
            st_p = pert_states.pop(lid)
            lg_mx = lm_head(norm(st_p.mean(axis=2)))[0]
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
            del st_p, lg_mx
            mx.clear_cache()
            if lid in (0, 1, 2, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1):
                print(f"  [Sens] L{lid:02d} (blk {moe_block_indices[lid]:02d}): KL={m['kl']:.5f} | Top1={m['top1']*100:.1f}%", flush=True)

        del norm, lm_head, ref_cur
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

        # PASS 3: All Head 1 Pareto modes (+ uniform KL convexity sweep when exporting bundle) in 1 scan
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

        mode_states: Dict[str, mx.array] = {name: eval_init_h for name, _, _ in eval_modes}
        mode_miss = {name: 0 for name, _, _ in eval_modes}
        mode_route = {name: 0 for name, _, _ in eval_modes}

        for bidx in range(store.n_blocks):
            layer = store.build_block(bidx)
            lid = block_to_moe.get(bidx, -1)
            mask = eval_ssm_mask if layer.is_linear else eval_fa_mask
            for name, _, _ in eval_modes:
                hook["penalty"] = mode_penalties[name][lid] if lid >= 0 else None
                hook["mode"] = "count" if lid >= 0 else "none"
                hook["hot_mask"] = hot_mask[lid] if lid >= 0 else None
                hook["miss"] = 0
                hook["route"] = 0
                st_out = layer(mode_states[name], mask=mask, cache=None)
                mx.eval(st_out)
                mode_states[name] = st_out
                if lid >= 0:
                    mode_miss[name] += hook["miss"]
                    mode_route[name] += hook["route"]
            del layer
            gc.collect()
            mx.clear_cache()

        norm, lm_head = store.build_head_modules()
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
            st_m = mode_states.pop(name)
            lg_mx = lm_head(norm(st_m.mean(axis=2)))[0]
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
            del st_m, lg_mx, lg_np
            mx.clear_cache()

        del norm, lm_head, eval_init_h, ref_logits
        gc.collect()
        mx.clear_cache()
        print(f"  [Pass3 Pareto] completed in {time.perf_counter()-t_p3:.1f}s", flush=True)

        h2_out = _run_head2_v2_eval(
            family="glm5_next",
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
        Glm5NextMoEGate.__call__ = orig_gate_call
        mx.clear_cache()
