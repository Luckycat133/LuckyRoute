"""Cross-Architecture Generalization Evaluator for moe-hotroute (Dec 2026 Frontier MoE Families).

Supports zero-weight-mutation characterization across distinct MoE paradigms:
  1. `qwen4_moe`       (e.g. Qwen4-35B-A3B: 40L, 256E / top-8, softmax, Gated DeltaNet + QSA + PLE + MTP)
  2. `mistral_large5`  (e.g. Mistral-5-Nano-95B / Flash-422B: 512E / top-10, Normalized Sigmoid,
                        Shortcut Latent Clamped-ReLU2 MoE + GDP/DSA + 3-step MTP)

Measures on any target checkpoint (without modifying a single base weight):
  * Empirical routing margin skew (p25 / p50 / p75) & Zipf hot-set concentration at resident_fraction
  * Exact Layer-Wise Full-Vocab KL Sensitivity Law (proving whether exponential depth decay holds!)
  * Controlled Head 1 Pareto comparison: Exact vs. Uniform Penalty vs. Depth-Tapered + Functional Redundancy
  * Head 2 v2 DirectLogitRes (m=1) cross-layer cold-miss F1 vs. Zero-Shot lookahead

Includes an exact block-by-block `F_NOCACHE` streaming path (`--low-mem-stream`) for
`mistral_large5` / `nemochonk` checkpoints that reproduces full-model logits bit-for-bit
while keeping peak RAM under ~4.5 GB and causing zero OS page-cache pollution or swap.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hot_router import compute_dynamic_redundancy
from .joint_allocator import fit_empirical_kl_exponent, solve_model_joint_profiles
from .prefetch_head import train_single_pair_dlr

REPO_ROOT = Path("/Users/Shared/projects/moe-hotroute")
OUT_DIR = REPO_ROOT / "artifacts" / "generalization"

EVAL_CORPUS_TEXTS = [
    # Code / Systems
    (
        "def dijkstra(graph, start):\n"
        "    import heapq\n"
        "    dist = {start: 0.0}\n"
        "    pq = [(0.0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    # Technical English
    (
        "Deploying sparse Mixture-of-Experts language models whose checkpoints exceed unified RAM "
        "requires streaming cold experts from NVMe SSD. Speculative verification evaluates multiple "
        "draft tokens in parallel, fanning out across dozens of distinct cold experts per layer and "
        "starving the GPU compute pipeline unless residency-aware routing filters low-margin misses."
    ),
    # Technical Chinese
    (
        "在苹果统一内存工作站上运行超大参数量稀疏专家模型时，投机解码批验证会显著放大每一层的冷专家集合并集，"
        "导致 NVMe 固态硬盘带宽成为唯一瓶颈。通过按层 KL 敏感度衰减规律分配差异化驻留偏置，并结合功能冗余度"
        "调节与跨层直接残差预取，可以在保持几乎无损输出质量的前提下将吞吐提升两倍以上。"
    ),
    # Math / Reasoning
    (
        "Theorem: Let S_L(delta) denote the expected full-vocabulary KL divergence induced by adding "
        "a residency penalty delta to non-resident experts at layer L, and let M_L(delta) be the "
        "resulting cold-miss rate. Minimizing sum_L S_L(delta_L) subject to sum_L M_L(delta_L) <= B "
        "equalizes marginal KL cost per avoided SSD read across all layers via a convex knapsack."
    ),
]

_ST_DTYPE_TO_NP = {
    "F16": np.float16,
    "F32": np.float32,
    "U8": np.uint8,
    "U16": np.uint16,
    "U32": np.uint32,
    "I32": np.int32,
    "I64": np.int64,
}
_M5_FLOAT32_SUFFIXES = ("_logit", ".A_log", ".dt_bias", ".router_biases")
_M5_SUBLAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")
_M5_FUSED_PART_RE = re.compile(
    r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.(weight|scales)"
)
_M5_PACKED_EXPERT_RE = re.compile(r"experts\.(w[12])\.(weight|scales)")
_M5_SKIP_PREFIXES = (
    "mtp_layers.",
    "mtp_",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "vision_tower.",
    "multi_modal_projector.",
    "language_model.mtp.",
)


def _kl_and_agree(ref_logits: np.ndarray, test_logits: np.ndarray, n_boot: int = 400) -> Dict[str, Any]:
    """Compute exact full-vocab KL(ref || test), Top-1/Top-5 agreement, and block-bootstrap 95% CI."""
    def _log_softmax(x: np.ndarray) -> np.ndarray:
        m = x.max(axis=-1, keepdims=True)
        ex = np.exp(x - m)
        return (x - m) - np.log(np.sum(ex, axis=-1, keepdims=True) + 1e-20)

    lr = _log_softmax(ref_logits.astype(np.float32))
    lt = _log_softmax(test_logits.astype(np.float32))
    pr = np.exp(lr)
    tok_kl = np.sum(pr * (lr - lt), axis=-1)
    kl = float(np.mean(tok_kl))
    # Contiguous block bootstrap (block=16 tokens) to respect sequential autocorrelation
    n = len(tok_kl)
    blk = min(16, max(1, n // 8))
    rng = np.random.default_rng(42)
    n_blk = max(1, n // blk)
    trimmed = tok_kl[: n_blk * blk].reshape(n_blk, blk).mean(axis=-1)
    if n_blk >= 2 and n_boot > 0:
        idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
        boots = trimmed[idx].mean(axis=-1)
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        ci_lo, ci_hi = kl, kl
    r1 = np.argmax(ref_logits, axis=-1)
    t1 = np.argmax(test_logits, axis=-1)
    top1 = float(np.mean(r1 == t1))
    t5 = np.argpartition(-test_logits, 5, axis=-1)[..., :5]
    top5 = float(np.mean([int(r1[i]) in set(t5[i].tolist()) for i in range(len(r1))]))
    return {"kl": kl, "kl_ci95": [round(ci_lo, 6), round(ci_hi, 6)], "top1": top1, "top5": top5}


def _next_token_ppl(logits: np.ndarray, targets: np.ndarray) -> float:
    x = logits.astype(np.float32)
    m = x.max(axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.sum(np.exp(x - m), axis=-1) + 1e-20)
    nll = -(x[np.arange(len(targets)), targets] - lse)
    return float(np.exp(np.mean(nll)))


def _infer_m5_quant_spec(
    w_shape: Tuple[int, ...],
    s_shape: Tuple[int, ...],
    default_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Infer exact MXFP4 / MXFP8 / affine quant spec from packed weight and scales shapes."""
    if w_shape[-1] == s_shape[-1] * 4:
        return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    if w_shape[-1] == s_shape[-1] * 8:
        return {"bits": 8, "group_size": 32, "mode": "mxfp8"}
    if default_spec:
        return dict(default_spec)
    return {"bits": 4, "group_size": 32, "mode": "mxfp4"}


def _pread_tensor_nocache(path: Path, dtype_str: str, shape: Tuple[int, ...], abs_offset: int, nbytes: int) -> mx.array:
    """Read one safetensor payload using F_NOCACHE pread so OS page cache is never polluted."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        except OSError:
            pass
        chunks: List[bytes] = []
        rem = nbytes
        off = abs_offset
        while rem > 0:
            step = min(rem, 256 * 1024 * 1024)
            buf = os.pread(fd, step, off)
            if not buf:
                raise EOFError(f"Short pread on {path} at {off}")
            chunks.append(buf)
            rem -= len(buf)
            off += len(buf)
        raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    finally:
        os.close(fd)

    if dtype_str == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return mx.array(arr).view(mx.bfloat16)
    np_dt = _ST_DTYPE_TO_NP.get(dtype_str)
    if np_dt is None:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
    return mx.array(arr)


class _Mistral5TensorStore:
    """Zero-copy-header safetensors indexer supporting BOTH oMLX and native NemoChonk layouts.

    Maps every text tensor onto `omlx.patches.mistral_large5.model.Model` parameter names
    and loads either individual decoder blocks (low-memory streaming) or the full model
    using `F_NOCACHE` pread.
    """

    def __init__(self, model_dir: Path, raw_cfg: Dict[str, Any]) -> None:
        from omlx.patches.mistral_large5.config import ModelConfig, blocks_of_sublayers
        from omlx.patches.mistral_large5 import oq as m5_oq

        self.model_dir = model_dir
        self.raw_cfg = raw_cfg
        self.config = ModelConfig.from_dict(raw_cfg)
        self.config.vision_config = None
        self.text_cfg = self.config.text_config
        self.specs = self.text_cfg.layer_specs()
        self.n_blocks = len(self.specs)
        self.default_quant = None
        self.quant_cfg: Dict[str, Any] = {}
        if isinstance(raw_cfg.get("quantization"), dict):
            q = raw_cfg["quantization"]
            self.quant_cfg = q
            self.default_quant = {k: q[k] for k in ("group_size", "bits", "mode") if k in q}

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

        self.is_native_nemochonk = not any(k.startswith("language_model.") for k in self._raw_index)
        self._blocks_map = blocks_of_sublayers(self.text_cfg.hybrid_layer_pattern)
        self._linear_blocks = {
            i for i, t in enumerate(self.text_cfg.layer_types) if t == "linear_attention"
        }

        # Group raw keys by target: "trunk" or integer block index 0..n_blocks-1
        self._trunk_raw: List[str] = []
        self._block_raw: List[List[str]] = [[] for _ in range(self.n_blocks)]
        self._m5_oq = m5_oq

        for k in self._raw_index:
            if k.startswith(_M5_SKIP_PREFIXES) or k.endswith((".qscale_weight", ".qscale_act")):
                continue
            if self.is_native_nemochonk:
                m = _M5_SUBLAYER_RE.fullmatch(k)
                if m:
                    bidx = self._blocks_map[int(m[1])]
                    self._block_raw[bidx].append(k)
                else:
                    self._trunk_raw.append(k)
            else:
                m = re.fullmatch(r"language_model\.model\.layers\.(\d+)\.(.+)", k)
                if m:
                    self._block_raw[int(m[1])].append(k)
                elif k.startswith("language_model."):
                    self._trunk_raw.append(k)

    def _read_raw(self, key: str) -> mx.array:
        shard, dtype_str, shape, off, nbytes = self._raw_index[key]
        return _pread_tensor_nocache(shard, dtype_str, shape, off, nbytes)

    def load_trunk_weights(self) -> Dict[str, mx.array]:
        """Return dict keyed relative to `LanguageModel` (e.g. `model.embed_tokens.weight`, `lm_head.weight`)."""
        out: Dict[str, mx.array] = {}
        for k in self._trunk_raw:
            val = self._read_raw(k)
            if self.is_native_nemochonk:
                mapped = self._m5_oq._TOP[k]
            else:
                mapped = k.removeprefix("language_model.")
            if mapped.endswith(_M5_FLOAT32_SUFFIXES):
                val = val.astype(mx.float32)
            out[mapped] = val
        return out

    def load_block_weights(self, block_idx: int) -> Dict[str, mx.array]:
        """Return dict keyed relative to `MistralLarge5DecoderLayer` for decoder block `block_idx`."""
        out: Dict[str, mx.array] = {}
        if not self.is_native_nemochonk:
            prefix = f"language_model.model.layers.{block_idx}."
            for k in self._block_raw[block_idx]:
                mapped = k.removeprefix(prefix)
                val = self._read_raw(k)
                if mapped.endswith(_M5_FLOAT32_SUFFIXES):
                    val = val.astype(mx.float32)
                out[mapped] = val
            return out

        parts: Dict[str, Dict[str, mx.array]] = {}
        for k in self._block_raw[block_idx]:
            m = _M5_SUBLAYER_RE.fullmatch(k)
            assert m is not None
            rest = m[2]
            val = self._read_raw(k)
            pe = _M5_PACKED_EXPERT_RE.fullmatch(rest)
            if pe:
                out[f"mlp.switch_mlp.{pe[1]}.{pe[2]}"] = val
                continue
            fp = _M5_FUSED_PART_RE.fullmatch(rest)
            if fp:
                parts.setdefault(fp[2], {})[fp[1]] = val
                continue
            mapped = self._m5_oq._rename(rest)
            if mapped.endswith(_M5_FLOAT32_SUFFIXES):
                val = val.astype(mx.float32)
            out[mapped] = val

        fusions = self._m5_oq._GDP_FUSIONS if block_idx in self._linear_blocks else self._m5_oq._MQA_FUSIONS
        for suffix, found in parts.items():
            for fused, names in fusions:
                if all(n in found for n in names):
                    tensors = [found.pop(n) for n in names]
                    if fused == "conv1d":
                        tensors = [mx.expand_dims(t, -1) for t in tensors]
                    out[f"self_attn.{fused}.{suffix}"] = mx.concatenate(tensors, axis=0)
            if found:
                raise ValueError(f"Unmapped Mistral-5 parts in block {block_idx} ({suffix}): {list(found.keys())}")
        return out

    def _resolve_quant_spec(
        self,
        full_key: str,
        w_shape: Tuple[int, ...],
        s_shape: Tuple[int, ...],
        has_biases: bool,
    ) -> Dict[str, Any]:
        override = self.quant_cfg.get(full_key)
        if isinstance(override, dict):
            return {k: override[k] for k in ("bits", "group_size", "mode") if k in override}
        if has_biases or (self.default_quant and self.default_quant.get("mode") == "affine"):
            gs = int((self.default_quant or {}).get("group_size", 64))
            bits = int(round((w_shape[-1] * 32) / max(1, s_shape[-1] * gs)))
            return {"bits": bits, "group_size": gs, "mode": "affine"}
        return _infer_m5_quant_spec(w_shape, s_shape, self.default_quant)

    def build_block(self, block_idx: int) -> nn.Module:
        """Instantiate, quantize, and load one `MistralLarge5DecoderLayer` cleanly."""
        from omlx.patches.mistral_large5.language import MistralLarge5DecoderLayer

        weights = self.load_block_weights(block_idx)
        layer = MistralLarge5DecoderLayer(self.text_cfg, self.specs[block_idx])
        layer_prefix = f"language_model.model.layers.{block_idx}."

        def pred(path: str, _mod: nn.Module, _weights: Dict[str, Any] = weights) -> Any:
            if f"{path}.scales" not in _weights:
                return False
            return self._resolve_quant_spec(
                layer_prefix + path,
                tuple(_weights[f"{path}.weight"].shape),
                tuple(_weights[f"{path}.scales"].shape),
                has_biases=(f"{path}.biases" in _weights),
            )

        nn.quantize(layer, class_predicate=pred)
        layer.load_weights(list(weights.items()), strict=True)
        mx.eval(layer.parameters())
        layer.eval()
        del weights
        return layer

    def build_embed_module(self) -> nn.Module:
        """Load only `embed_tokens` (~1.6 GB) and return it evaluated (handles BF16 & quantized embeddings)."""
        prefix = "tok_embeddings" if self.is_native_nemochonk else "language_model.model.embed_tokens"
        w = self._read_raw(f"{prefix}.weight")
        if f"{prefix}.scales" in self._raw_index:
            s = self._read_raw(f"{prefix}.scales")
            has_b = f"{prefix}.biases" in self._raw_index
            spec = self._resolve_quant_spec(prefix, tuple(w.shape), tuple(s.shape), has_biases=has_b)
            emb: nn.Module = nn.QuantizedEmbedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size, **spec)
            items = [("weight", w), ("scales", s)]
            if has_b:
                items.append(("biases", self._read_raw(f"{prefix}.biases")))
            emb.load_weights(items, strict=True)
        else:
            emb = nn.Embedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size)
            emb.load_weights([("weight", w)], strict=True)
        mx.eval(emb.parameters())
        emb.eval()
        return emb

    def build_head_modules(self) -> Tuple[Any, nn.RMSNorm, nn.Module]:
        """Load only `wide_residual_readout`, `norm`, and `lm_head` (~1.6 GB)."""
        from omlx.patches.mistral_large5.moe import WideResidualReadout

        trunk = self.load_trunk_weights()
        readout = WideResidualReadout(self.text_cfg.num_residual_streams)
        readout.load_weights([("read_logit", trunk["model.wide_residual_readout.read_logit"])], strict=True)
        norm = nn.RMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps)
        norm.load_weights([("weight", trunk["model.norm.weight"])], strict=True)
        head_w = {k.removeprefix("lm_head."): v for k, v in trunk.items() if k.startswith("lm_head.")}
        if "scales" in head_w:
            spec = self._resolve_quant_spec(
                "language_model.lm_head",
                tuple(head_w["weight"].shape),
                tuple(head_w["scales"].shape),
                has_biases=("biases" in head_w),
            )
            lm_head: nn.Module = nn.QuantizedLinear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False, **spec)
        else:
            lm_head = nn.Linear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False)
        lm_head.load_weights(list(head_w.items()), strict=True)
        mx.eval(readout.parameters(), norm.parameters(), lm_head.parameters())
        readout.eval()
        norm.eval()
        lm_head.eval()
        del trunk, head_w
        return readout, norm, lm_head


def _build_corpus_ids(
    tok: Any,
    n_calib_tokens: int,
    n_eval_tokens: int,
    external_eval: bool = True,
) -> Tuple[List[int], mx.array, np.ndarray]:
    """Build strictly disjoint calibration and held-out external evaluation token splits.

    Avoids self-referential repo leakage by sourcing held-out eval tokens from standard
    external benchmarks (`openai/openai_humaneval` + `openai/gsm8k` cached locally, or
    disjoint public-domain algorithmic/scientific prose when offline).
    """
    calib_parts: List[str] = list(EVAL_CORPUS_TEXTS)
    eval_parts: List[str] = []

    if external_eval:
        ext_cache = REPO_ROOT / "artifacts" / "external_eval_splits.json"
        if ext_cache.exists():
            ext = json.loads(ext_cache.read_text(encoding="utf-8"))
            calib_parts.append(ext["calib_text"])
            eval_parts.append(ext["eval_text"])
        else:
            try:
                from datasets import load_dataset  # type: ignore

                he = load_dataset("openai/openai_humaneval", split="test")
                gsm = load_dataset("openai/gsm8k", "main", split="test")
                for i in range(40):
                    calib_parts.append(he[i]["prompt"] + he[i]["canonical_solution"])
                    calib_parts.append(gsm[i]["question"] + "\n" + gsm[i]["answer"])
                for i in range(60, 140):
                    eval_parts.append(he[i]["prompt"] + he[i]["canonical_solution"])
                    eval_parts.append(gsm[i]["question"] + "\n" + gsm[i]["answer"])
            except Exception:
                external_eval = False

    if not eval_parts:
        # Clean deterministic fallback: strictly disjoint stdlib Python files (zero moe_hotroute leakage!)
        import inspect
        import collections
        import heapq
        import json as _json
        import statistics
        import urllib.parse

        for mod in (collections, heapq):
            calib_parts.append(inspect.getsource(mod)[:8000])
        for mod in (statistics, urllib.parse, _json):
            eval_parts.append(inspect.getsource(mod)[:12000])

    calib_ids = tok.encode("\n\n".join(calib_parts))[:n_calib_tokens]
    eval_ids = tok.encode("\n\n".join(eval_parts))[:n_eval_tokens]
    eval_inp = mx.array([eval_ids[:-1]], dtype=mx.int32)
    eval_tgt = np.array(eval_ids[1:], dtype=np.int64)
    return calib_ids, eval_inp, eval_tgt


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
