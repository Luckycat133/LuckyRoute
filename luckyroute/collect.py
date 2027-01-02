"""Reusable local trajectory collector for MLX/oMLX MoE models."""
from __future__ import annotations
import json, os, time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, TYPE_CHECKING
import numpy as np
if TYPE_CHECKING:
    import mlx.core as mx

def pack_token_blocks(tokenizer, file_paths: Sequence[Path], target_tokens: int, block_len: int = 1024, max_chars_per_file: int = 9000, max_tokens_per_file: int = 1200) -> List[List[int]]:
    stream: List[int] = []
    for p in file_paths:
        if not p.exists() or not p.is_file(): continue
        try: ids = tokenizer.encode(p.read_text(encoding="utf-8", errors="replace")[:max_chars_per_file])
        except OSError: continue
        stream.extend(ids[:max_tokens_per_file])
        if len(stream) >= target_tokens: break
    return [stream[s : s + block_len] for s in range(0, min(len(stream), target_tokens), block_len) if len(stream[s : s + block_len]) >= 256]

def discover_corpus_files(roots: Iterable[Path], max_files: int = 40) -> List[Path]:
    exts = {".py", ".js", ".ts", ".mjs", ".sh", ".md", ".c", ".h", ".rs", ".go", ".json"}; found: List[Path] = []
    for root in roots:
        if not root.exists(): continue
        if root.is_file(): found.append(root); continue
        for p in sorted(root.rglob("*")):
            if len(found) >= max_files: return found
            if p.is_file() and p.suffix in exts and not any(part.startswith(".") for part in p.parts):
                try:
                    if 500 <= p.stat().st_size <= 250_000: found.append(p)
                except OSError: continue
    return found

def collect_deepseek_v41_trajectories(model_dir: str, out_dir: Path, train_files: Sequence[Path], val_files: Sequence[Path], n_train_tokens: int = 10240, n_val_tokens: int = 2048, resident_fraction: float = 0.48, hot_experts_file: Optional[Path] = None) -> Path:
    import mlx.core as mx
    out_dir.mkdir(parents=True, exist_ok=True); (out_dir / "train").mkdir(exist_ok=True); (out_dir / "val_prefill").mkdir(exist_ok=True)
    for k, v in (("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000"), ("OMLX_V41_OFFLOAD_OPT", "1"), ("OMLX_V41_PREFILL_STREAM", "1"), ("OMLX_V41_PREFILL_RING2", "1"), ("OMLX_V41_PREFILL_INTERLAYER", "1"), ("OMLX_V41_EVICT_POLICY", "lfu")): os.environ.setdefault(k, v)
    from omlx.patches.deepseek_v41.loading import load as load_v41
    model, processor = load_v41(model_dir, engram_ssd_offload=True, preserve_mtp=False, moe_expert_offload_resident_fraction=resident_fraction, ced_prefill=False, a8_prefill=False)
    tok, lm = processor.tokenizer, model.language_model; c = lm._config; n_layers = c.n_layers
    np.save(out_dir / "gate_weights_fp16.npy", np.stack([np.asarray(lm.layers[i].ffn.gate.weight.astype(mx.float16)) for i in range(n_layers)], axis=0))
    np.save(out_dir / "gate_biases_fp32.npy", np.stack([np.asarray(lm.layers[i].ffn.gate.routing_bias().astype(mx.float32)) for i in range(n_layers)], axis=0))
    hot_mask = np.zeros((n_layers, c.n_routed_experts), dtype=np.bool_)
    if hot_experts_file and hot_experts_file.exists():
        hot_data = json.loads(hot_experts_file.read_text()); rk = int(round(c.n_routed_experts * resident_fraction))
        for i in range(n_layers):
            ranked = hot_data.get(f"language_model.layers.{i}.ffn.experts") or hot_data.get(str(i))
            ids = ranked[:rk] if isinstance(ranked, list) else ([e for e, _ in sorted(ranked.items(), key=lambda kv: float(kv[1]), reverse=True)[:rk]] if isinstance(ranked, dict) else [])
            for eid in ids:
                if 0 <= int(eid) < c.n_routed_experts: hot_mask[i, int(eid)] = True
    else:
        for i in range(n_layers): st_mx = lm.layers[i].ffn.experts.slots._slot_table_mx; mx.eval(st_mx); hot_mask[i] = np.asarray(st_mx >= 0, dtype=np.bool_)
    np.save(out_dir / "hot_mask_048.npy", hot_mask)
    gate_cls = type(lm.layers[0].ffn.gate); orig_call = gate_cls.__call__
    for lid in range(n_layers): object.__setattr__(lm.layers[lid].ffn.gate, "_collect_lid", lid)
    pending = {"x2": [None] * n_layers, "sc": [None] * n_layers, "idx": [None] * n_layers}; capturing = {"active": False}
    def _hooked_call(g_obj, x, image_mask, sequence_start=False):
        gc_cfg = g_obj._config; raw = (x.astype(mx.float32) @ g_obj.weight.astype(mx.float32).T) / gc_cfg.gate_temp
        scores = mx.softmax(raw, -1) if gc_cfg.score_func == "softmax" else (mx.sigmoid(raw) if gc_cfg.score_func == "sigmoid" else mx.sqrt(mx.logaddexp(raw, 0)))
        bias = g_obj.bias + (g_obj._sink_penalty if "_sink_penalty" in g_obj else 0.0)
        idx = mx.argsort(-(scores + bias), axis=-1)[..., : gc_cfg.n_activated_experts]; weights = mx.take_along_axis(scores, idx, -1)
        if gc_cfg.norm_topk_prob and gc_cfg.n_activated_experts > 1: weights /= mx.sum(weights, -1, keepdims=True) + 1e-20
        if capturing["active"]:
            lid = getattr(g_obj, "_collect_lid", -1)
            if 0 <= lid < n_layers: pending["x2"][lid] = x.reshape(-1, gc_cfg.dim).astype(mx.float16); pending["sc"][lid] = scores.reshape(-1, gc_cfg.n_routed_experts).astype(mx.float16); pending["idx"][lid] = idx.reshape(-1, gc_cfg.n_activated_experts).astype(mx.uint16)
        return idx, weights * gc_cfg.route_scale
    gate_cls.__call__ = _hooked_call; counts = {}
    try:
        for split_name, blocks in (("train", pack_token_blocks(tok, train_files, n_train_tokens)), ("val_prefill", pack_token_blocks(tok, val_files, n_val_tokens))):
            bx, bs, bt, tot = [[] for _ in range(n_layers)], [[] for _ in range(n_layers)], [[] for _ in range(n_layers)], 0
            for blk in blocks:
                capturing["active"] = True; cache = lm.make_cache(); out = model(mx.array([blk], dtype=mx.int32), cache=cache)
                mx.eval(out, *[t for k in ("x2", "sc", "idx") for t in pending[k] if t is not None]); capturing["active"] = False
                for lid in range(n_layers):
                    bx[lid].append(np.asarray(pending["x2"][lid])); bs[lid].append(np.asarray(pending["sc"][lid])); bt[lid].append(np.asarray(pending["idx"][lid]))
                    pending["x2"][lid] = pending["sc"][lid] = pending["idx"][lid] = None
                tot += len(blk); del cache, out
            for lid in range(n_layers):
                np.save(out_dir / split_name / f"x2_L{lid:02d}.npy", np.concatenate(bx[lid], axis=0)); np.save(out_dir / split_name / f"scores_L{lid:02d}.npy", np.concatenate(bs[lid], axis=0)); np.save(out_dir / split_name / f"top8_L{lid:02d}.npy", np.concatenate(bt[lid], axis=0))
            counts[split_name] = tot
    finally: gate_cls.__call__ = orig_call
    (out_dir / "meta.json").write_text(json.dumps({"n_layers": n_layers, "dim": c.dim, "n_experts": c.n_routed_experts, "topk": c.n_activated_experts, "score_func": c.score_func, "gate_temp": c.gate_temp, "n_train": counts.get("train", 0), "n_val_prefill": counts.get("val_prefill", 0), "n_val_decode": 0}, indent=2))
    return out_dir
