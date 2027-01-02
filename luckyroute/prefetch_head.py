"""Head 2 v2: Direct-Logit-Residual Multi-Horizon Lookahead Prefetcher."""
from __future__ import annotations
import json, math, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from ._safety import atomic_write_text, read_text_bounded, require_positive_int, safe_topk_indices

try:
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    _HAS_MLX = True
except ImportError:
    mx = nn = optim = None; _HAS_MLX = False

def _require_mlx() -> None:
    if not _HAS_MLX: raise RuntimeError("MLX is required for GPU/MLX predictor modules and Head 2 training")

def score_activation_np(raw: np.ndarray, score_func: str) -> np.ndarray:
    raw32 = np.asarray(raw, dtype=np.float32)
    if score_func == "sqrtsoftplus": return np.sqrt(np.logaddexp(raw32, 0.0))
    if score_func == "sigmoid": return 1.0 / (1.0 + np.exp(-np.clip(raw32, -40.0, 40.0)))
    if score_func == "softmax":
        e = np.exp(raw32 - raw32.max(axis=-1, keepdims=True))
        return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-20)
    raise ValueError(f"Unsupported score_func: {score_func}")

_BaseModule = nn.Module if _HAS_MLX else object

class LowRankResidualPredictor(_BaseModule):
    def __init__(self, dim: int, rank: int = 32, dropout: float = 0.25):
        _require_mlx(); super().__init__()
        self.a = nn.Linear(dim, rank, bias=False); self.b = nn.Linear(rank, dim, bias=False); self.drop = nn.Dropout(p=dropout)
        self.b.weight = mx.zeros_like(self.b.weight)
    def __call__(self, x: Any, training: bool = False) -> Any:
        h = nn.silu(self.a(x))
        return x + self.b(self.drop(h) if training else h)

class DirectLogitResidualPredictor(_BaseModule):
    def __init__(self, dim: int, n_experts: int, hidden: int = 64, dropout: float = 0.30):
        _require_mlx(); super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=True); self.w2 = nn.Linear(hidden, n_experts, bias=True); self.drop = nn.Dropout(p=dropout)
        self.w2.weight = mx.zeros_like(self.w2.weight); self.w2.bias = mx.zeros_like(self.w2.bias)
    def __call__(self, x: Any, zs_eff: Any, training: bool = False) -> Any:
        h = nn.silu(self.w1(x))
        return zs_eff + self.w2(self.drop(h) if training else h)

def cold_miss_metrics(pred_eff: np.ndarray, true_eff: np.ndarray, hot_mask: np.ndarray, topk: int = 6, pred_k: int = 6, margin_delta: float = 0.0) -> Dict[str, float]:
    true_arr, pred_arr = np.asarray(true_eff, dtype=np.float32), np.asarray(pred_eff, dtype=np.float32)
    if true_arr.ndim != 2 or pred_arr.shape != true_arr.shape: raise ValueError("shape mismatch")
    n = int(true_arr.shape[0])
    if n == 0: return {"recall": 0.0, "precision": 0.0, "f1": 0.0, "true_cold": 0, "pred_cold": 0, "tp": 0, "miss_rate": 0.0}
    hot = np.asarray(hot_mask, dtype=bool)
    adj_true = true_arr - np.where(hot[None, :], 0.0, margin_delta) if margin_delta > 0.0 else true_arr
    adj_pred = pred_arr - np.where(hot[None, :], 0.0, margin_delta) if margin_delta > 0.0 else pred_arr
    true_top, pred_top = safe_topk_indices(adj_true, topk, axis=-1), safe_topk_indices(adj_pred, pred_k, axis=-1)
    tp = tot_t = tot_p = 0
    for i in range(n):
        tc = {int(e) for e in true_top[i] if not hot[e]}; pc = {int(e) for e in pred_top[i] if not hot[e]}
        tot_t += len(tc); tot_p += len(pc); tp += len(tc & pc)
    rec, prec = tp / max(tot_t, 1), tp / max(tot_p, 1)
    return {"recall": float(rec), "precision": float(prec), "f1": float(2.0 * rec * prec / max(rec + prec, 1e-12)),
            "true_cold": int(tot_t), "pred_cold": int(tot_p), "tp": int(tp), "miss_rate": float(tot_t / max(n * topk, 1))}

@dataclass
class LayerHead2Result:
    src_layer: int; dst_layer: int; horizon: int; used_trained: bool
    zs_recall: float; zs_precision: float; zs_f1: float; tr_recall: float; tr_precision: float; tr_f1: float; gain_f1: float
    surv_d020_zs_f1: float; surv_d020_tr_f1: float; surv_d040_zs_f1: float; surv_d040_tr_f1: float; train_sec: float

def train_single_pair_dlr(x_tr: np.ndarray, sc_tr: np.ndarray, x_va: np.ndarray, sc_va: np.ndarray, w_dst: np.ndarray, b_dst: np.ndarray, hot_dst: np.ndarray, score_func: str, gate_temp: float, topk: int, hidden: int = 64, dropout: float = 0.30, temp_kl: float = 0.08, epochs: int = 20, batch_size: int = 256, lr: float = 3.0e-3, wd: float = 8e-2, min_gain: float = 0.008, seed: int = 42) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, float]]:
    _require_mlx(); t0 = time.perf_counter(); mx.random.seed(seed); rng = np.random.default_rng(seed)
    n_tr, dim = x_tr.shape; n_experts = w_dst.shape[0]; w_dst32, b_dst32 = w_dst.astype(np.float32), b_dst.astype(np.float32)
    zs_tr_eff = score_activation_np((x_tr.astype(np.float32) @ w_dst32.T) / gate_temp, score_func) + b_dst32[None, :]
    zs_va_eff = score_activation_np((x_va.astype(np.float32) @ w_dst32.T) / gate_temp, score_func) + b_dst32[None, :]
    true_tr_eff, true_va_eff = sc_tr.astype(np.float32) + b_dst32[None, :], sc_va.astype(np.float32) + b_dst32[None, :]
    zs_m0 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk, topk, 0.0)
    zs_m02 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk, topk, 0.20)
    zs_m04 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk, topk, 0.40)
    x_tr_mx, zs_tr_mx = mx.array(x_tr.astype(np.float32)), mx.array(zs_tr_eff)
    p_tr_mx = mx.softmax(mx.array(true_tr_eff) / temp_kl, axis=-1); x_va_mx, zs_va_mx = mx.array(x_va.astype(np.float32)), mx.array(zs_va_eff)
    model = DirectLogitResidualPredictor(dim, n_experts, hidden, dropout); opt = optim.AdamW(learning_rate=lr, weight_decay=wd)
    lg = nn.value_and_grad(model, lambda m, xb, zsb, pb: -mx.mean(mx.sum(pb * nn.log_softmax(m(xb, zsb, training=True) / temp_kl, axis=-1), axis=-1)))
    best_obj = 0.5 * zs_m0["f1"] + 0.5 * zs_m02["f1"]; best_eff_va = zs_va_eff; best_weights = None
    for ep in range(epochs):
        opt.learning_rate = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))); perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = mx.array(perm[s : s + batch_size]); _, grads = lg(model, x_tr_mx[idx], zs_tr_mx[idx], p_tr_mx[idx])
            opt.update(model, grads); mx.eval(model.parameters(), opt.state)
        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            ev = np.array(model(x_va_mx, zs_va_mx, training=False))
            m0, m2 = cold_miss_metrics(ev, true_va_eff, hot_dst, topk, topk, 0.0), cold_miss_metrics(ev, true_va_eff, hot_dst, topk, topk, 0.20)
            if 0.5 * m0["f1"] + 0.5 * m2["f1"] > best_obj:
                best_obj = 0.5 * m0["f1"] + 0.5 * m2["f1"]; best_eff_va = ev
                best_weights = {k: np.array(v, dtype=np.float16) for k, v in (("w1", model.w1.weight), ("b1", model.w1.bias), ("w2", model.w2.weight), ("b2", model.w2.bias))}
    tr_m0 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk, topk, 0.0)
    tr_m02 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk, topk, 0.20)
    tr_m04 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk, topk, 0.40)
    use_trained = best_weights is not None and ((0.5 * tr_m0["f1"] + 0.5 * tr_m02["f1"]) - (0.5 * zs_m0["f1"] + 0.5 * zs_m02["f1"])) >= min_gain
    if not use_trained: best_weights = None; tr_m0, tr_m02, tr_m04 = zs_m0, zs_m02, zs_m04
    return best_weights, {"used_trained": use_trained, "zs_recall": zs_m0["recall"], "zs_precision": zs_m0["precision"], "zs_f1": zs_m0["f1"], "tr_recall": tr_m0["recall"], "tr_precision": tr_m0["precision"], "tr_f1": tr_m0["f1"], "gain_f1": tr_m0["f1"] - zs_m0["f1"], "surv_d020_zs_f1": zs_m02["f1"], "surv_d020_tr_f1": tr_m02["f1"], "surv_d040_zs_f1": zs_m04["f1"], "surv_d040_tr_f1": tr_m04["f1"], "train_sec": time.perf_counter() - t0}

def compute_expert_embeddings(data_dir: Path, n_layers: int, n_experts: int, emb_dim: int = 32) -> np.ndarray:
    n_l, n_e, d_emb = require_positive_int(n_layers, "n_layers"), require_positive_int(n_experts, "n_experts"), require_positive_int(emb_dim, "emb_dim")
    gate_w = np.load(Path(data_dir) / "gate_weights_fp16.npy").astype(np.float32); embs = np.zeros((n_l, n_e, d_emb), dtype=np.float16); k_eig = min(d_emb, n_e)
    for lid in range(n_l):
        w = gate_w[lid]; wn = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
        sc = np.load(Path(data_dir) / "train" / f"scores_L{lid:02d}.npy").astype(np.float32); sct = (sc - sc.mean(axis=0, keepdims=True)).T
        scn = sct / np.maximum(np.linalg.norm(sct, axis=-1, keepdims=True), 1e-8)
        ev, evec = np.linalg.eigh(0.5 * (wn @ wn.T) + 0.5 * (scn @ scn.T)); idx = np.argsort(ev)[::-1][:k_eig]
        u = evec[:, idx] * np.sqrt(np.maximum(ev[idx], 1e-6))[None, :]; u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
        embs[lid, :, :k_eig] = u.astype(np.float16)
    return embs

def train_head2_suite(data_dir: Path, out_dir: Path, horizons: Tuple[int, ...] = (1, 2), rank: int = 64, epochs: int = 20, min_gain: float = 0.008) -> Dict:
    _require_mlx(); data_dir, out_dir = Path(data_dir), Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); t_all = time.perf_counter()
    meta = json.loads(read_text_bounded(data_dir / "meta.json"))
    n_layers, dim, n_experts, topk = require_positive_int(meta["n_layers"], "n_layers"), require_positive_int(meta["dim"], "dim"), require_positive_int(meta["n_experts"], "n_experts"), require_positive_int(meta["topk"], "topk")
    gate_w, gate_b, hot_mask = np.load(data_dir / "gate_weights_fp16.npy"), np.load(data_dir / "gate_biases_fp32.npy"), np.load(data_dir / "hot_mask_048.npy")
    tensors: Dict[str, Any] = {"expert_embeddings": mx.array(compute_expert_embeddings(data_dir, n_layers, n_experts, 32))}; results: List[LayerHead2Result] = []
    for m in horizons:
        for src in range(n_layers - m):
            dst = src + m
            weights, met = train_single_pair_dlr(np.load(data_dir / "train" / f"x2_L{src:02d}.npy"), np.load(data_dir / "train" / f"scores_L{dst:02d}.npy"), np.load(data_dir / "val_prefill" / f"x2_L{src:02d}.npy"), np.load(data_dir / "val_prefill" / f"scores_L{dst:02d}.npy"), gate_w[dst], gate_b[dst], hot_mask[dst], str(meta["score_func"]), float(meta["gate_temp"]), topk, rank, epochs=epochs, min_gain=min_gain, seed=200 * m + src)
            if weights is not None:
                for k, v in weights.items(): tensors[f"head2_dlr.m{m}.L{src:02d}.{k}"] = mx.array(v)
            results.append(LayerHead2Result(src_layer=src, dst_layer=dst, horizon=m, **met))
    weights_path = out_dir / "hotroute_head2.safetensors"; mx.save_safetensors(str(weights_path), tensors)
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    manifest = {"version": "0.2.0-dlr", "meta": meta, "hidden": rank, "horizons": list(horizons), "weights_file": weights_path.name, "weights_size_mb": round(size_mb, 3), "total_train_sec": round(time.perf_counter() - t_all, 1), "layers": [asdict(r) for r in results]}
    atomic_write_text(out_dir / "head2_manifest.json", json.dumps(manifest, indent=2)); return manifest
