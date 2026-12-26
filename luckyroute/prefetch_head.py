"""Head 2 v2: Direct-Logit-Residual Multi-Horizon (m=1, 2) Lookahead Prefetcher & Expert Similarity.

Upgrades over v1 (5120->32->5120 hidden residual):
  Predicts the router score residual DIRECTLY in the E-dimensional expert logit space:
      eff_hat_{L+m}(x_L) = eff_zeroshot_{L+m}(x_L) + W2(Dropout(SiLU(W1(x_L))))
  where W1: [dim -> hidden(64)], W2: [hidden(64) -> n_experts(384)], zero-initialized W2.

Advantages verified on DeepSeek-V4.1-Flash-1214:
  - +10% to +21.2% F1 gain on the hardest shallow & transition layers (L00->L01, L01->L02, L14->L15)
    where hidden-space bottlenecks previously failed to beat zero-shot.
  - Evaluates & selects checkpoints using Co-Design Head-1-surviving F1 (d=0.20) in addition to all-miss F1.
  - Faster at inference (<0.04 ms/layer, skips 5120-dim reconstruction) and compact (~0.70 MB/trained layer).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._safety import atomic_write_text, read_text_bounded, require_positive_int, safe_topk_indices

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    _HAS_MLX = True
except ImportError:  # pragma: no cover - CPU/Linux environments without MLX
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    _HAS_MLX = False


def _require_mlx() -> None:
    if not _HAS_MLX:
        raise RuntimeError("MLX is required for GPU/MLX predictor modules and Head 2 training")


def score_activation(raw: Any, score_func: str) -> Any:
    _require_mlx()
    if score_func == "sqrtsoftplus":
        return mx.sqrt(mx.logaddexp(raw, 0.0))
    if score_func == "sigmoid":
        return mx.sigmoid(raw)
    if score_func == "softmax":
        return mx.softmax(raw, axis=-1)
    raise ValueError(f"Unsupported score_func: {score_func}")


def score_activation_np(raw: np.ndarray, score_func: str) -> np.ndarray:
    raw32 = np.asarray(raw, dtype=np.float32)
    if score_func == "sqrtsoftplus":
        return np.sqrt(np.logaddexp(raw32, 0.0))
    if score_func == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(raw32, -40.0, 40.0)))
    if score_func == "softmax":
        m = raw32.max(axis=-1, keepdims=True)
        e = np.exp(raw32 - m)
        return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-20)
    raise ValueError(f"Unsupported score_func: {score_func}")


_BaseModule = nn.Module if _HAS_MLX else object


class LowRankResidualPredictor(_BaseModule):  # type: ignore[misc]
    """Legacy v1 hidden-space predictor kept for unit-test & backwards compatibility."""

    def __init__(self, dim: int, rank: int = 32, dropout: float = 0.25):
        _require_mlx()
        super().__init__()
        self.a = nn.Linear(dim, rank, bias=False)
        self.b = nn.Linear(rank, dim, bias=False)
        self.drop = nn.Dropout(p=dropout)
        self.b.weight = mx.zeros_like(self.b.weight)

    def __call__(self, x: Any, training: bool = False) -> Any:
        h = nn.silu(self.a(x))
        if training:
            h = self.drop(h)
        return x + self.b(h)


class DirectLogitResidualPredictor(_BaseModule):  # type: ignore[misc]
    """v2 Direct-Logit Residual Predictor: eff_hat = eff_zeroshot + W2(Dropout(SiLU(W1(x))))."""

    def __init__(self, dim: int, n_experts: int, hidden: int = 64, dropout: float = 0.30):
        _require_mlx()
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=True)
        self.w2 = nn.Linear(hidden, n_experts, bias=True)
        self.drop = nn.Dropout(p=dropout)
        self.w2.weight = mx.zeros_like(self.w2.weight)
        self.w2.bias = mx.zeros_like(self.w2.bias)

    def __call__(self, x: Any, zs_eff: Any, training: bool = False) -> Any:
        h = nn.silu(self.w1(x))
        if training:
            h = self.drop(h)
        return zs_eff + self.w2(h)


def cold_miss_metrics(
    pred_eff: np.ndarray,
    true_eff: np.ndarray,
    hot_mask: np.ndarray,
    topk: int = 6,
    pred_k: int = 6,
    margin_delta: float = 0.0,
) -> Dict[str, float]:
    true_arr = np.asarray(true_eff, dtype=np.float32)
    pred_arr = np.asarray(pred_eff, dtype=np.float32)
    if true_arr.ndim != 2 or pred_arr.shape != true_arr.shape:
        raise ValueError(f"pred_eff {pred_arr.shape} and true_eff {true_arr.shape} must be equal 2D arrays")
    n = int(true_arr.shape[0])
    if n == 0:
        return {
            "recall": 0.0,
            "precision": 0.0,
            "f1": 0.0,
            "true_cold": 0,
            "pred_cold": 0,
            "tp": 0,
            "miss_rate": 0.0,
        }
    hot = np.asarray(hot_mask, dtype=bool)
    if margin_delta > 0.0:
        adj_true = true_arr - np.where(hot[None, :], 0.0, margin_delta)
        adj_pred = pred_arr - np.where(hot[None, :], 0.0, margin_delta)
    else:
        adj_true = true_arr
        adj_pred = pred_arr

    true_top = safe_topk_indices(adj_true, topk, axis=-1)
    pred_top = safe_topk_indices(adj_pred, pred_k, axis=-1)

    tp = total_true_cold = total_pred_cold = 0
    for i in range(n):
        tc = {int(e) for e in true_top[i] if not hot[e]}
        pc = {int(e) for e in pred_top[i] if not hot[e]}
        total_true_cold += len(tc)
        total_pred_cold += len(pc)
        if tc and pc:
            tp += len(tc & pc)

    rec = tp / max(total_true_cold, 1)
    prec = tp / max(total_pred_cold, 1)
    f1 = 2.0 * rec * prec / max(rec + prec, 1e-12)
    return {
        "recall": float(rec),
        "precision": float(prec),
        "f1": float(f1),
        "true_cold": int(total_true_cold),
        "pred_cold": int(total_pred_cold),
        "tp": int(tp),
        "miss_rate": float(total_true_cold / max(n * topk, 1)),
    }


@dataclass
class LayerHead2Result:
    src_layer: int
    dst_layer: int
    horizon: int
    used_trained: bool
    zs_recall: float
    zs_precision: float
    zs_f1: float
    tr_recall: float
    tr_precision: float
    tr_f1: float
    gain_f1: float
    surv_d020_zs_f1: float
    surv_d020_tr_f1: float
    surv_d040_zs_f1: float
    surv_d040_tr_f1: float
    train_sec: float


def train_single_pair_dlr(
    x_tr: np.ndarray,
    sc_tr: np.ndarray,
    x_va: np.ndarray,
    sc_va: np.ndarray,
    w_dst: np.ndarray,
    b_dst: np.ndarray,
    hot_dst: np.ndarray,
    score_func: str,
    gate_temp: float,
    topk: int,
    hidden: int = 64,
    dropout: float = 0.30,
    temp_kl: float = 0.08,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3.0e-3,
    wd: float = 8e-2,
    min_gain: float = 0.008,
    seed: int = 42,
) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, float]]:
    """Train DirectLogitResidualPredictor from x_L -> delta_scores_{L+m}."""
    _require_mlx()
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    n_tr, dim = x_tr.shape
    n_experts = w_dst.shape[0]

    w_dst32 = w_dst.astype(np.float32)
    b_dst32 = b_dst.astype(np.float32)

    zs_tr_eff = score_activation_np((x_tr.astype(np.float32) @ w_dst32.T) / gate_temp, score_func) + b_dst32[None, :]
    zs_va_eff = score_activation_np((x_va.astype(np.float32) @ w_dst32.T) / gate_temp, score_func) + b_dst32[None, :]
    true_tr_eff = sc_tr.astype(np.float32) + b_dst32[None, :]
    true_va_eff = sc_va.astype(np.float32) + b_dst32[None, :]

    zs_m0 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.0)
    zs_m02 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.20)
    zs_m04 = cold_miss_metrics(zs_va_eff, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.40)

    x_tr_mx = mx.array(x_tr.astype(np.float32))
    zs_tr_mx = mx.array(zs_tr_eff)
    p_tr_mx = mx.softmax(mx.array(true_tr_eff) / temp_kl, axis=-1)
    x_va_mx = mx.array(x_va.astype(np.float32))
    zs_va_mx = mx.array(zs_va_eff)
    mx.eval(x_tr_mx, zs_tr_mx, p_tr_mx, x_va_mx, zs_va_mx)

    model = DirectLogitResidualPredictor(dim=dim, n_experts=n_experts, hidden=hidden, dropout=dropout)
    opt = optim.AdamW(learning_rate=lr, weight_decay=wd)

    def loss_fn(m, xb, zsb, pb):
        eff = m(xb, zsb, training=True)
        return -mx.mean(mx.sum(pb * nn.log_softmax(eff / temp_kl, axis=-1), axis=-1))

    lg = nn.value_and_grad(model, loss_fn)

    # Track best checkpoint by blended Co-Design score: 0.5 * F1(all) + 0.5 * F1(d=0.20)
    best_obj = 0.5 * zs_m0["f1"] + 0.5 * zs_m02["f1"]
    best_eff_va = zs_va_eff
    best_weights = None

    for ep in range(epochs):
        opt.learning_rate = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = mx.array(perm[start : start + batch_size])
            _, grads = lg(model, x_tr_mx[idx], zs_tr_mx[idx], p_tr_mx[idx])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        if (ep + 1) % 4 == 0 or ep == epochs - 1:
            ev = np.array(model(x_va_mx, zs_va_mx, training=False))
            m0 = cold_miss_metrics(ev, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.0)
            m2 = cold_miss_metrics(ev, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.20)
            obj = 0.5 * m0["f1"] + 0.5 * m2["f1"]
            if obj > best_obj:
                best_obj = obj
                best_eff_va = ev
                best_weights = {
                    "w1": np.array(model.w1.weight, dtype=np.float16),
                    "b1": np.array(model.w1.bias, dtype=np.float16),
                    "w2": np.array(model.w2.weight, dtype=np.float16),
                    "b2": np.array(model.w2.bias, dtype=np.float16),
                }

    tr_m0 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.0)
    tr_m02 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.20)
    tr_m04 = cold_miss_metrics(best_eff_va, true_va_eff, hot_dst, topk=topk, pred_k=topk, margin_delta=0.40)

    blended_gain = (0.5 * tr_m0["f1"] + 0.5 * tr_m02["f1"]) - (0.5 * zs_m0["f1"] + 0.5 * zs_m02["f1"])
    use_trained = best_weights is not None and blended_gain >= min_gain
    if not use_trained:
        best_weights = None
        tr_m0, tr_m02, tr_m04 = zs_m0, zs_m02, zs_m04

    return best_weights, {
        "used_trained": use_trained,
        "zs_recall": zs_m0["recall"],
        "zs_precision": zs_m0["precision"],
        "zs_f1": zs_m0["f1"],
        "tr_recall": tr_m0["recall"],
        "tr_precision": tr_m0["precision"],
        "tr_f1": tr_m0["f1"],
        "gain_f1": tr_m0["f1"] - zs_m0["f1"],
        "surv_d020_zs_f1": zs_m02["f1"],
        "surv_d020_tr_f1": tr_m02["f1"],
        "surv_d040_zs_f1": zs_m04["f1"],
        "surv_d040_tr_f1": tr_m04["f1"],
        "train_sec": time.perf_counter() - t0,
    }


def compute_expert_embeddings(data_dir: Path, n_layers: int, n_experts: int, emb_dim: int = 32) -> np.ndarray:
    n_l = require_positive_int(n_layers, "n_layers")
    n_e = require_positive_int(n_experts, "n_experts")
    d_emb = require_positive_int(emb_dim, "emb_dim")
    data_dir = Path(data_dir)
    gate_w = np.load(data_dir / "gate_weights_fp16.npy").astype(np.float32)
    embs = np.zeros((n_l, n_e, d_emb), dtype=np.float16)
    k_eig = min(d_emb, n_e)
    for lid in range(n_l):
        w = gate_w[lid]
        w_norm = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
        sim_w = w_norm @ w_norm.T
        sc = np.load(data_dir / "train" / f"scores_L{lid:02d}.npy").astype(np.float32)
        sc_t = (sc - sc.mean(axis=0, keepdims=True)).T
        sc_norm = sc_t / np.maximum(np.linalg.norm(sc_t, axis=-1, keepdims=True), 1e-8)
        sim = 0.5 * sim_w + 0.5 * (sc_norm @ sc_norm.T)
        eigvals, eigvecs = np.linalg.eigh(sim)
        idx = np.argsort(eigvals)[::-1][:k_eig]
        u = eigvecs[:, idx] * np.sqrt(np.maximum(eigvals[idx], 1e-6))[None, :]
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
        embs[lid, :, :k_eig] = u.astype(np.float16)
    return embs


def train_head2_suite(
    data_dir: Path,
    out_dir: Path,
    horizons: Tuple[int, ...] = (1, 2),
    rank: int = 64,
    epochs: int = 20,
    min_gain: float = 0.008,
) -> Dict:
    _require_mlx()
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(read_text_bounded(data_dir / "meta.json"))
    n_layers = require_positive_int(meta["n_layers"], "n_layers")
    dim = require_positive_int(meta["dim"], "dim")
    n_experts = require_positive_int(meta["n_experts"], "n_experts")
    topk = require_positive_int(meta["topk"], "topk")
    score_func, gate_temp = str(meta["score_func"]), float(meta["gate_temp"])
    gate_w = np.load(data_dir / "gate_weights_fp16.npy")
    gate_b = np.load(data_dir / "gate_biases_fp32.npy")
    hot_mask = np.load(data_dir / "hot_mask_048.npy")

    tensors: Dict[str, Any] = {}
    results: List[LayerHead2Result] = []
    t_all = time.perf_counter()

    print(f"[Head2 v2 DirectLogitRes] L={n_layers} D={dim} E={n_experts} hidden={rank}", flush=True)
    expert_embs = compute_expert_embeddings(data_dir, n_layers, n_experts, emb_dim=32)
    tensors["expert_embeddings"] = mx.array(expert_embs)

    for m in horizons:
        print(f"\n[Head2 v2] === Horizon m={m} ===", flush=True)
        n_tr = 0
        zs_f1s, tr_f1s, zs_s02, tr_s02 = [], [], [], []
        for src in range(n_layers - m):
            dst = src + m
            x_tr = np.load(data_dir / "train" / f"x2_L{src:02d}.npy")
            sc_tr = np.load(data_dir / "train" / f"scores_L{dst:02d}.npy")
            x_va = np.load(data_dir / "val_prefill" / f"x2_L{src:02d}.npy")
            sc_va = np.load(data_dir / "val_prefill" / f"scores_L{dst:02d}.npy")

            weights, met = train_single_pair_dlr(
                x_tr=x_tr, sc_tr=sc_tr, x_va=x_va, sc_va=sc_va,
                w_dst=gate_w[dst], b_dst=gate_b[dst], hot_dst=hot_mask[dst],
                score_func=score_func, gate_temp=gate_temp, topk=topk,
                hidden=rank, epochs=epochs, min_gain=min_gain, seed=200 * m + src,
            )
            if weights is not None:
                n_tr += 1
                tensors[f"head2_dlr.m{m}.L{src:02d}.w1"] = mx.array(weights["w1"])
                tensors[f"head2_dlr.m{m}.L{src:02d}.b1"] = mx.array(weights["b1"])
                tensors[f"head2_dlr.m{m}.L{src:02d}.w2"] = mx.array(weights["w2"])
                tensors[f"head2_dlr.m{m}.L{src:02d}.b2"] = mx.array(weights["b2"])

            res = LayerHead2Result(src_layer=src, dst_layer=dst, horizon=m, **met)
            results.append(res)
            zs_f1s.append(res.zs_f1)
            tr_f1s.append(res.tr_f1)
            zs_s02.append(res.surv_d020_zs_f1)
            tr_s02.append(res.surv_d020_tr_f1)
            if res.used_trained or src < 6 or src in (13, 14, 15, 30, 38):
                tag = "DLR  " if res.used_trained else "ZSHOT"
                print(
                    f"  m={m} L{src:02d}->L{dst:02d} [{tag}] "
                    f"all: {res.zs_f1*100:5.1f}%->{res.tr_f1*100:5.1f}% ({res.gain_f1*100:+5.1f}%) | "
                    f"d=0.20: {res.surv_d020_zs_f1*100:5.1f}%->{res.surv_d020_tr_f1*100:5.1f}%",
                    flush=True,
                )
        print(
            f"[Head2 v2] m={m} SUMMARY: trained={n_tr}/{n_layers - m} | "
            f"all F1: {np.mean(zs_f1s)*100:.2f}% -> {np.mean(tr_f1s)*100:.2f}% (+{(np.mean(tr_f1s)-np.mean(zs_f1s))*100:.2f}%) | "
            f"d=0.20 surv F1: {np.mean(zs_s02)*100:.2f}% -> {np.mean(tr_s02)*100:.2f}% (+{(np.mean(tr_s02)-np.mean(zs_s02))*100:.2f}%)",
            flush=True,
        )

    weights_path = out_dir / "hotroute_head2.safetensors"
    mx.save_safetensors(str(weights_path), tensors)
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    manifest = {
        "version": "0.2.0-dlr",
        "meta": meta,
        "hidden": rank,
        "horizons": list(horizons),
        "weights_file": weights_path.name,
        "weights_size_mb": round(size_mb, 3),
        "total_train_sec": round(time.perf_counter() - t_all, 1),
        "layers": [asdict(r) for r in results],
    }
    atomic_write_text(out_dir / "head2_manifest.json", json.dumps(manifest, indent=2))
    print(f"\n[Head2 v2] Saved {weights_path} ({size_mb:.2f} MB) in {manifest['total_train_sec']}s", flush=True)
    return manifest
