"""Safetensors stores and corpus helpers for generalization eval."""
from __future__ import annotations
import fcntl, json, os, re, struct
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING, Tuple
import numpy as np
if TYPE_CHECKING:
    import mlx.core as mx, mlx.nn as nn
_MLX_CACHE = None
def _require_mlx():
    global _MLX_CACHE
    if _MLX_CACHE is None:
        import mlx.core as mx, mlx.nn as nn
        _MLX_CACHE = (mx, nn)
    return _MLX_CACHE
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts" / "generalization"
EVAL_CORPUS_TEXTS = [
    "def dijkstra(graph, start): return {}",
    "Deploying sparse Mixture-of-Experts models with NVMe streaming.",
    "在统一内存上运行稀疏专家模型需按层敏感度分配驻留偏置。",
    "Theorem: KL sensitivity law across MoE layers.",
]
_ST_DTYPE_TO_NP = {"F16": np.float16, "F32": np.float32, "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "I32": np.int32, "I64": np.int64}
_M5_FLOAT32_SUFFIXES = ("_logit", ".A_log", ".dt_bias", ".router_biases")
_M5_SUBLAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")
_M5_FUSED_PART_RE = re.compile(r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.(weight|scales)")
_M5_PACKED_EXPERT_RE = re.compile(r"experts\.(w[12])\.(weight|scales)")
_M5_SKIP_PREFIXES = ("mtp_layers.", "mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.", "vision_tower.", "multi_modal_projector.", "language_model.mtp.")
def _kl_and_agree(ref_logits: np.ndarray, test_logits: np.ndarray, n_boot: int = 400) -> Dict[str, Any]:
    def _lsm(x): m = x.max(axis=-1, keepdims=True); ex = np.exp(x - m); return (x - m) - np.log(ex.sum(axis=-1, keepdims=True) + 1e-20)
    lr, lt = _lsm(ref_logits.astype(np.float32)), _lsm(test_logits.astype(np.float32))
    tok_kl = np.sum(np.exp(lr) * (lr - lt), axis=-1); kl = float(np.mean(tok_kl))
    n = len(tok_kl); blk = min(16, max(1, n // 8)); n_blk = max(1, n // blk)
    trimmed = tok_kl[: n_blk * blk].reshape(n_blk, blk).mean(axis=-1)
    if n_blk >= 2 and n_boot > 0:
        boots = trimmed[np.random.default_rng(42).integers(0, n_blk, size=(n_boot, n_blk))].mean(axis=-1)
        ci = [round(float(np.percentile(boots, 2.5)), 6), round(float(np.percentile(boots, 97.5)), 6)]
    else:
        ci = [round(kl, 6), round(kl, 6)]
    r1, t1 = np.argmax(ref_logits, axis=-1), np.argmax(test_logits, axis=-1)
    t5 = np.argpartition(-test_logits, 5, axis=-1)[..., :5]
    top5 = float(np.mean([int(r1[i]) in set(t5[i].tolist()) for i in range(len(r1))]))
    return {"kl": kl, "kl_ci95": ci, "top1": float(np.mean(r1 == t1)), "top5": top5}
def _next_token_ppl(logits: np.ndarray, targets: np.ndarray) -> float:
    x = logits.astype(np.float32); m = x.max(axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.sum(np.exp(x - m), axis=-1) + 1e-20)
    return float(np.exp(np.mean(-(x[np.arange(len(targets)), targets] - lse))))
def _infer_m5_quant_spec(w_shape, s_shape, default_spec=None) -> Dict[str, Any]:
    if w_shape[-1] == s_shape[-1] * 4: return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    if w_shape[-1] == s_shape[-1] * 8: return {"bits": 8, "group_size": 32, "mode": "mxfp8"}
    return dict(default_spec) if default_spec else {"bits": 4, "group_size": 32, "mode": "mxfp4"}
def _index_safetensors(model_dir: Path):
    idx = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        fd = os.open(str(shard), os.O_RDONLY)
        try:
            try: fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            except OSError: pass
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hdr_len, 8))
        finally: os.close(fd)
        base = 8 + hdr_len
        for k, v in hdr.items():
            if k != "__metadata__":
                s, e = v["data_offsets"]
                idx[k] = (shard, v["dtype"], tuple(v["shape"]), base + s, e - s)
    return idx
def _pread_tensor_nocache(path: Path, dtype_str: str, shape: Tuple[int, ...], abs_offset: int, nbytes: int):
    mx, _ = _require_mlx()
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try: fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        except OSError: pass
        chunks, rem, off = [], nbytes, abs_offset
        while rem > 0:
            buf = os.pread(fd, min(rem, 256 * 1024 * 1024), off)
            if not buf: raise EOFError(f"Short pread on {path}")
            chunks.append(buf); rem -= len(buf); off += len(buf)
        raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    finally: os.close(fd)
    if dtype_str == "BF16": return mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    dt = _ST_DTYPE_TO_NP.get(dtype_str)
    if dt is None: raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mx.array(np.frombuffer(raw, dtype=dt).reshape(shape))
class _Mistral5TensorStore:
    def __init__(self, model_dir: Path, raw_cfg: Dict[str, Any]) -> None:
        from omlx.patches.mistral_large5.config import ModelConfig, blocks_of_sublayers
        from omlx.patches.mistral_large5 import oq as m5_oq
        self.model_dir, self.raw_cfg = model_dir, raw_cfg
        self.config = ModelConfig.from_dict(raw_cfg); self.config.vision_config = None
        self.text_cfg = self.config.text_config; self.specs = self.text_cfg.layer_specs(); self.n_blocks = len(self.specs)
        q = raw_cfg.get("quantization") if isinstance(raw_cfg.get("quantization"), dict) else {}
        self.quant_cfg = q; self.default_quant = {k: q[k] for k in ("group_size", "bits", "mode") if k in q} or None
        self._raw_index = _index_safetensors(model_dir)
        self.is_native_nemochonk = not any(k.startswith("language_model.") for k in self._raw_index)
        self._blocks_map = blocks_of_sublayers(self.text_cfg.hybrid_layer_pattern)
        self._linear_blocks = {i for i, t in enumerate(self.text_cfg.layer_types) if t == "linear_attention"}
        self._trunk_raw, self._block_raw, self._m5_oq = [], [[] for _ in range(self.n_blocks)], m5_oq
        for k in self._raw_index:
            if k.startswith(_M5_SKIP_PREFIXES) or k.endswith((".qscale_weight", ".qscale_act")): continue
            m = _M5_SUBLAYER_RE.fullmatch(k) if self.is_native_nemochonk else re.fullmatch(r"language_model\.model\.layers\.(\d+)\.(.+)", k)
            if m: self._block_raw[self._blocks_map[int(m[1])] if self.is_native_nemochonk else int(m[1])].append(k)
            elif not self.is_native_nemochonk and k.startswith("language_model.") or self.is_native_nemochonk: self._trunk_raw.append(k)
    def _read_raw(self, key: str): s, d, sh, o, n = self._raw_index[key]; return _pread_tensor_nocache(s, d, sh, o, n)
    def load_trunk_weights(self):
        mx, _ = _require_mlx(); out = {}
        for k in self._trunk_raw:
            mapped = self._m5_oq._TOP[k] if self.is_native_nemochonk else k.removeprefix("language_model.")
            val = self._read_raw(k); out[mapped] = val.astype(mx.float32) if mapped.endswith(_M5_FLOAT32_SUFFIXES) else val
        return out
    def load_block_weights(self, block_idx: int):
        mx, _ = _require_mlx(); out = {}
        if not self.is_native_nemochonk:
            pfx = f"language_model.model.layers.{block_idx}."
            for k in self._block_raw[block_idx]:
                m = k.removeprefix(pfx); v = self._read_raw(k); out[m] = v.astype(mx.float32) if m.endswith(_M5_FLOAT32_SUFFIXES) else v
            return out
        parts = {}
        for k in self._block_raw[block_idx]:
            rest = _M5_SUBLAYER_RE.fullmatch(k)[2]; val = self._read_raw(k)
            if (pe := _M5_PACKED_EXPERT_RE.fullmatch(rest)): out[f"mlp.switch_mlp.{pe[1]}.{pe[2]}"] = val
            elif (fp := _M5_FUSED_PART_RE.fullmatch(rest)): parts.setdefault(fp[2], {})[fp[1]] = val
            else:
                m = self._m5_oq._rename(rest); out[m] = val.astype(mx.float32) if m.endswith(_M5_FLOAT32_SUFFIXES) else val
        fusions = self._m5_oq._GDP_FUSIONS if block_idx in self._linear_blocks else self._m5_oq._MQA_FUSIONS
        for suf, found in parts.items():
            for fused, names in fusions:
                if all(n in found for n in names):
                    ts = [mx.expand_dims(found.pop(n), -1) if fused == "conv1d" else found.pop(n) for n in names]
                    out[f"self_attn.{fused}.{suf}"] = mx.concatenate(ts, axis=0)
        return out
    def _resolve_quant_spec(self, full_key, w_shape, s_shape, has_biases):
        if isinstance(ov := self.quant_cfg.get(full_key), dict): return {k: ov[k] for k in ("bits", "group_size", "mode") if k in ov}
        if has_biases or (self.default_quant and self.default_quant.get("mode") == "affine"):
            gs = int((self.default_quant or {}).get("group_size", 64))
            return {"bits": int(round((w_shape[-1] * 32) / max(1, s_shape[-1] * gs))), "group_size": gs, "mode": "affine"}
        return _infer_m5_quant_spec(w_shape, s_shape, self.default_quant)
    def build_block(self, block_idx: int):
        mx, nn = _require_mlx()
        from omlx.patches.mistral_large5.language import MistralLarge5DecoderLayer
        weights = self.load_block_weights(block_idx); layer = MistralLarge5DecoderLayer(self.text_cfg, self.specs[block_idx])
        pfx = f"language_model.model.layers.{block_idx}."
        nn.quantize(layer, class_predicate=lambda p, _m, _w=weights: False if f"{p}.scales" not in _w else self._resolve_quant_spec(pfx + p, tuple(_w[f"{p}.weight"].shape), tuple(_w[f"{p}.scales"].shape), f"{p}.biases" in _w))
        layer.load_weights(list(weights.items()), strict=True); mx.eval(layer.parameters()); layer.eval(); return layer
    def build_embed_module(self):
        mx, nn = _require_mlx()
        pfx = "tok_embeddings" if self.is_native_nemochonk else "language_model.model.embed_tokens"
        w = self._read_raw(f"{pfx}.weight")
        if f"{pfx}.scales" in self._raw_index:
            s = self._read_raw(f"{pfx}.scales"); hb = f"{pfx}.biases" in self._raw_index
            emb = nn.QuantizedEmbedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size, **self._resolve_quant_spec(pfx, tuple(w.shape), tuple(s.shape), hb))
            items = [("weight", w), ("scales", s)] + ([("biases", self._read_raw(f"{pfx}.biases"))] if hb else [])
            emb.load_weights(items, strict=True)
        else:
            emb = nn.Embedding(self.text_cfg.vocab_size, self.text_cfg.hidden_size); emb.load_weights([("weight", w)], strict=True)
        mx.eval(emb.parameters()); emb.eval(); return emb
    def build_head_modules(self):
        mx, nn = _require_mlx()
        from omlx.patches.mistral_large5.moe import WideResidualReadout
        trunk = self.load_trunk_weights(); readout = WideResidualReadout(self.text_cfg.num_residual_streams)
        readout.load_weights([("read_logit", trunk["model.wide_residual_readout.read_logit"])], strict=True)
        norm = nn.RMSNorm(self.text_cfg.hidden_size, eps=self.text_cfg.rms_norm_eps); norm.load_weights([("weight", trunk["model.norm.weight"])], strict=True)
        hw = {k.removeprefix("lm_head."): v for k, v in trunk.items() if k.startswith("lm_head.")}
        if "scales" in hw:
            lm_head = nn.QuantizedLinear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False, **self._resolve_quant_spec("language_model.lm_head", tuple(hw["weight"].shape), tuple(hw["scales"].shape), "biases" in hw))
        else:
            lm_head = nn.Linear(self.text_cfg.hidden_size, self.text_cfg.vocab_size, bias=False)
        lm_head.load_weights(list(hw.items()), strict=True); mx.eval(readout.parameters(), norm.parameters(), lm_head.parameters())
        readout.eval(); norm.eval(); lm_head.eval(); return readout, norm, lm_head
def _build_corpus_ids(tok: Any, n_calib_tokens: int, n_eval_tokens: int, external_eval: bool = True):
    calib_parts, eval_parts = list(EVAL_CORPUS_TEXTS), []
    ext_cache = REPO_ROOT / "artifacts" / "external_eval_splits.json"
    if external_eval and ext_cache.exists():
        ext = json.loads(ext_cache.read_text(encoding="utf-8"))
        calib_parts.append(ext["calib_text"])
        eval_parts.append(ext["eval_text"])
    if not eval_parts:
        import collections, heapq, inspect, json as _json, statistics, urllib.parse
        calib_parts += [inspect.getsource(m)[:8000] for m in (collections, heapq)]
        eval_parts += [inspect.getsource(m)[:12000] for m in (statistics, urllib.parse, _json)]
    sep = chr(10) + chr(10)
    calib_ids = tok.encode(sep.join(calib_parts))[:n_calib_tokens]
    eval_ids = tok.encode(sep.join(eval_parts))[:n_eval_tokens]
    mx, _ = _require_mlx()
    return calib_ids, mx.array([eval_ids[:-1]], dtype=mx.int32), np.array(eval_ids[1:], dtype=np.int64)
