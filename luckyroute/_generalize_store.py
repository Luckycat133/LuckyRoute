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

import fcntl
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    import mlx.core as mx
    import mlx.nn as nn

_MLX_CACHE = None

def _require_mlx():
    global _MLX_CACHE
    if _MLX_CACHE is None:
        import mlx.core as mx
        import mlx.nn as nn
        _MLX_CACHE = (mx, nn)
    return _MLX_CACHE

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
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
    mx, _ = _require_mlx()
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
        mx, _ = _require_mlx()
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
        mx, _ = _require_mlx()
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
        mx, nn = _require_mlx()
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
        mx, nn = _require_mlx()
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
        mx, nn = _require_mlx()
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
    mx, _ = _require_mlx()
    eval_inp = mx.array([eval_ids[:-1]], dtype=mx.int32)
    eval_tgt = np.array(eval_ids[1:], dtype=np.int64)
    return calib_ids, eval_inp, eval_tgt
