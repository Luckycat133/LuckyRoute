"""Reusable local trajectory collector for any MLX/oMLX MoE model.

Captures per-layer pre-router hidden states (x2), router scores, and top-k indices
into a compact numpy dataset (`train/`, `val_prefill/`, `gate_weights_fp16.npy`,
`gate_biases_fp32.npy`, `hot_mask.npy`, `meta.json`) with zero per-layer GPU syncs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx


def pack_token_blocks(
    tokenizer,
    file_paths: Sequence[Path],
    target_tokens: int,
    block_len: int = 1024,
    max_chars_per_file: int = 9000,
    max_tokens_per_file: int = 1200,
) -> List[List[int]]:
    """Tokenize diverse local source/doc files into fixed-length non-overlapping blocks."""
    stream: List[int] = []
    for p in file_paths:
        if not p.exists() or not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")[:max_chars_per_file]
        except OSError:
            continue
        ids = tokenizer.encode(txt)
        stream.extend(ids[:max_tokens_per_file])
        if len(stream) >= target_tokens:
            break
    blocks: List[List[int]] = []
    for start in range(0, min(len(stream), target_tokens), block_len):
        seg = stream[start : start + block_len]
        if len(seg) >= 256:
            blocks.append(seg)
    return blocks


def discover_corpus_files(roots: Iterable[Path], max_files: int = 40) -> List[Path]:
    """Discover code & documentation files from given local directories."""
    exts = {".py", ".js", ".ts", ".mjs", ".sh", ".md", ".c", ".h", ".rs", ".go", ".json"}
    found: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            found.append(root)
            continue
        for p in sorted(root.rglob("*")):
            if len(found) >= max_files:
                return found
            if p.is_file() and p.suffix in exts and not any(part.startswith(".") for part in p.parts):
                try:
                    if 500 <= p.stat().st_size <= 250_000:
                        found.append(p)
                except OSError:
                    continue
    return found


def collect_deepseek_v41_trajectories(
    model_dir: str,
    out_dir: Path,
    train_files: Sequence[Path],
    val_files: Sequence[Path],
    n_train_tokens: int = 10240,
    n_val_tokens: int = 2048,
    resident_fraction: float = 0.48,
    hot_experts_file: Optional[Path] = None,
) -> Path:
    """Collect exact 40-layer routing trajectories from a local DeepSeek-V4.1 checkpoint."""
    import mlx.core as mx
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train").mkdir(exist_ok=True)
    (out_dir / "val_prefill").mkdir(exist_ok=True)

    os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
    os.environ.setdefault("OMLX_V41_OFFLOAD_OPT", "1")
    os.environ.setdefault("OMLX_V41_PREFILL_STREAM", "1")
    os.environ.setdefault("OMLX_V41_PREFILL_RING2", "1")
    os.environ.setdefault("OMLX_V41_PREFILL_INTERLAYER", "1")
    os.environ.setdefault("OMLX_V41_EVICT_POLICY", "lfu")

    from omlx.patches.deepseek_v41.loading import load as load_v41

    model, processor = load_v41(
        model_dir,
        engram_ssd_offload=True,
        preserve_mtp=False,
        moe_expert_offload_resident_fraction=resident_fraction,
        ced_prefill=False,
        a8_prefill=False,
    )
    tok = processor.tokenizer
    lm = model.language_model
    c = lm._config
    n_layers = c.n_layers

    # Export gate weights & routing biases
    gate_w = np.stack([np.asarray(lm.layers[i].ffn.gate.weight.astype(mx.float16)) for i in range(n_layers)], axis=0)
    gate_b = np.stack([np.asarray(lm.layers[i].ffn.gate.routing_bias().astype(mx.float32)) for i in range(n_layers)], axis=0)
    np.save(out_dir / "gate_weights_fp16.npy", gate_w)
    np.save(out_dir / "gate_biases_fp32.npy", gate_b)

    # Export hot mask
    hot_mask = np.zeros((n_layers, c.n_routed_experts), dtype=np.bool_)
    if hot_experts_file is not None and hot_experts_file.exists():
        hot_data = json.loads(hot_experts_file.read_text())
        resident_k = int(round(c.n_routed_experts * resident_fraction))
        for i in range(n_layers):
            prefix = f"language_model.layers.{i}.ffn.experts"
            ranked = hot_data.get(prefix) or hot_data.get(str(i))
            if isinstance(ranked, list):
                for eid in ranked[:resident_k]:
                    if 0 <= int(eid) < c.n_routed_experts:
                        hot_mask[i, int(eid)] = True
            elif isinstance(ranked, dict):
                top = sorted(ranked.items(), key=lambda kv: float(kv[1]), reverse=True)[:resident_k]
                for eid, _ in top:
                    hot_mask[i, int(eid)] = True
    else:
        for i in range(n_layers):
            st_mx = lm.layers[i].ffn.experts.slots._slot_table_mx
            mx.eval(st_mx)
            hot_mask[i] = np.asarray(st_mx >= 0, dtype=np.bool_)
    np.save(out_dir / "hot_mask_048.npy", hot_mask)

    train_blocks = pack_token_blocks(tok, train_files, target_tokens=n_train_tokens)
    val_blocks = pack_token_blocks(tok, val_files, target_tokens=n_val_tokens)

    gate_cls = type(lm.layers[0].ffn.gate)
    orig_call = gate_cls.__call__
    for lid in range(n_layers):
        object.__setattr__(lm.layers[lid].ffn.gate, "_collect_lid", lid)

    pending = {"x2": [None] * n_layers, "sc": [None] * n_layers, "idx": [None] * n_layers}
    capturing = {"active": False}

    def _hooked_call(g_obj, x, image_mask, sequence_start=False):
        gc_cfg = g_obj._config
        raw = (x.astype(mx.float32) @ g_obj.weight.astype(mx.float32).T) / gc_cfg.gate_temp
        scores = (
            mx.softmax(raw, -1)
            if gc_cfg.score_func == "softmax"
            else (mx.sigmoid(raw) if gc_cfg.score_func == "sigmoid" else mx.sqrt(mx.logaddexp(raw, 0)))
        )
        bias = g_obj.bias
        if image_mask is not None and "bias_vl" in g_obj:
            bias = mx.where(image_mask[..., None], g_obj.bias_vl, bias)
        if "_sink_penalty" in g_obj:
            penalty = g_obj._sink_penalty
            if sequence_start:
                penalty = mx.where(mx.arange(x.shape[-2])[:, None] > 0, penalty, 0.0)
            bias = bias + penalty
        idx = mx.argsort(-(scores + bias), axis=-1)[..., : gc_cfg.n_activated_experts]
        weights = mx.take_along_axis(scores, idx, -1)
        if gc_cfg.norm_topk_prob and gc_cfg.n_activated_experts > 1:
            weights /= mx.sum(weights, -1, keepdims=True) + 1e-20
        if capturing["active"]:
            lid = getattr(g_obj, "_collect_lid", -1)
            if 0 <= lid < n_layers:
                pending["x2"][lid] = x.reshape(-1, gc_cfg.dim).astype(mx.float16)
                pending["sc"][lid] = scores.reshape(-1, gc_cfg.n_routed_experts).astype(mx.float16)
                pending["idx"][lid] = idx.reshape(-1, gc_cfg.n_activated_experts).astype(mx.uint16)
        return idx, weights * gc_cfg.route_scale

    gate_cls.__call__ = _hooked_call
    try:
        counts = {}
        for split_name, blocks in (("train", train_blocks), ("val_prefill", val_blocks)):
            buf_x2 = [[] for _ in range(n_layers)]
            buf_sc = [[] for _ in range(n_layers)]
            buf_top = [[] for _ in range(n_layers)]
            total_tok = 0
            for bi, blk in enumerate(blocks):
                capturing["active"] = True
                cache = lm.make_cache()
                out = model(mx.array([blk], dtype=mx.int32), cache=cache)
                mx.eval(out, *[t for t in pending["x2"] if t is not None], *[t for t in pending["sc"] if t is not None], *[t for t in pending["idx"] if t is not None])
                capturing["active"] = False
                for lid in range(n_layers):
                    buf_x2[lid].append(np.asarray(pending["x2"][lid]))
                    buf_sc[lid].append(np.asarray(pending["sc"][lid]))
                    buf_top[lid].append(np.asarray(pending["idx"][lid]))
                    pending["x2"][lid] = pending["sc"][lid] = pending["idx"][lid] = None
                total_tok += len(blk)
                del cache, out
                print(f"[Collect] {split_name} block {bi+1}/{len(blocks)} ({total_tok} tok, {time.perf_counter()-t0:.1f}s)", flush=True)
            for lid in range(n_layers):
                np.save(out_dir / split_name / f"x2_L{lid:02d}.npy", np.concatenate(buf_x2[lid], axis=0))
                np.save(out_dir / split_name / f"scores_L{lid:02d}.npy", np.concatenate(buf_sc[lid], axis=0))
                np.save(out_dir / split_name / f"top8_L{lid:02d}.npy", np.concatenate(buf_top[lid], axis=0))
            counts[split_name] = total_tok
    finally:
        gate_cls.__call__ = orig_call

    meta = {
        "n_layers": n_layers,
        "dim": c.dim,
        "n_experts": c.n_routed_experts,
        "topk": c.n_activated_experts,
        "score_func": c.score_func,
        "gate_temp": c.gate_temp,
        "n_train": counts.get("train", 0),
        "n_val_prefill": counts.get("val_prefill", 0),
        "n_val_decode": 0,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir
