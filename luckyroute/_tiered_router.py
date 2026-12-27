from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from luckyroute.dynamic_router import (
    EntropyGateConfig,
    compute_entropy_concentration_gate,
    compute_softmax_entropy_gate,
)
from luckyroute._tiered_types import (
    TIER_COLD_SSD,
    TIER_HOT_4BIT,
    TIER_WARM_2BIT,
)

import numpy as np

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    mx = None

# 2. Three-Tier Entropy-Gated & Batch-Union Router (Pure CPU + Metal Kernels)
# ---------------------------------------------------------------------------


def route_three_tier_scores_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    tier_map: np.ndarray,
    delta_2bit: np.ndarray | float,
    delta_ssd: np.ndarray | float,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    gate_cfg: Optional[EntropyGateConfig] = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float32 reference for 3-Tier Entropy-Gated + Batch-Union score+bias routing.

    Implements:
        ``s'_e(x_t) = (scores[b, e] + bias[e]) - rank_scale[k] * pen(b, e)``
    where:
      - ``tier_map[e] == 0`` (4-bit Hot RAM): ``pen(b, e) = 0.0``
      - ``tier_map[e] == 1`` (2-bit Warm RAM): ``pen(b, e) = delta_2bit[e] * pos_scale[b] * g(x_t, e)``
      - ``tier_map[e] == 2`` (4-bit Cold SSD): ``pen(b, e) = delta_ssd[e] * pos_scale[b] * g(x_t, e)``

    Stage-2 Batch-Union Free-Ride:
      If any token in the verify batch commits a Tier-2 SSD expert ``e in P_1``,
      that expert is fetched from SSD into RAM in 4-bit for the batch, so Stage 2
      zeroes its penalty to ``0.0f`` across the batch while leaving all unpicked
      Tier-2 penalties unchanged -> guarantees ``U_2 cap Tier2 subseteq U_1 cap Tier2``
      (strictly zero extra SSD reads!).

    Exact 0.0-ULP Parity:
      When ``delta_2bit == 0`` and ``delta_ssd == 0``, every penalty is exact ``0.0f``
      and both selected indices and normalized output weights match exact unperturbed
      routing bit-for-bit.
    """
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    nb, ne = sc.shape
    b_vec = np.asarray(bias, dtype=np.float32)
    tm = np.asarray(tier_map, dtype=np.uint8)
    if tm.shape != (ne,):
        raise ValueError(f"tier_map shape {tm.shape} != ({ne},)")

    d2 = np.broadcast_to(np.asarray(delta_2bit, dtype=np.float32), (ne,)).copy()
    dssd = np.broadcast_to(np.asarray(delta_ssd, dtype=np.float32), (ne,)).copy()
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    if use_entropy_gate:
        gate, _, _ = compute_entropy_concentration_gate(sc, bias=b_vec, cfg=gate_cfg or EntropyGateConfig())
    else:
        gate = np.ones((nb, ne), dtype=np.float32)

    is_t1 = tm == np.uint8(TIER_WARM_2BIT)
    is_t2 = tm == np.uint8(TIER_COLD_SSD)

    base_pen = np.zeros(ne, dtype=np.float32)
    base_pen = np.where(is_t1 & (d2 > np.float32(0.0)), d2, base_pen)
    base_pen = np.where(is_t2 & (dssd > np.float32(0.0)), dssd, base_pen)

    pen1 = np.where(
        base_pen[None, :] > np.float32(0.0),
        base_pen[None, :] * ps[:, None] * gate,
        np.float32(0.0),
    ).astype(np.float32)

    base_v = (sc + b_vec[None, :]).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            bv = base_v[b]
            pv = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), bv - rs[k] * pv)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        picked_ssd = picked & is_t2
        if bool(np.any(picked_ssd)):
            # Committed Tier-2 SSD experts are fetched into 4-bit RAM -> free-ride at 0 penalty
            pen2 = np.where(picked_ssd[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    rscale = np.float32(route_scale)
    eps = np.float32(1e-20)
    for b in range(nb):
        wsum = np.float32(0.0)
        for j in range(topk):
            wsum = np.float32(wsum + sc[b, int(chosen[b, j])])
        inv = np.float32(rscale / np.float32(wsum + eps))
        for j in range(topk):
            out_w[b, j] = np.float32(sc[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


def route_three_tier_softmax_numpy(
    logits: np.ndarray,
    tier_map: np.ndarray,
    delta_2bit: np.ndarray | float,
    delta_ssd: np.ndarray | float,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    gate_cfg: Optional[EntropyGateConfig] = None,
    use_entropy_gate: bool = True,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact float32 reference for 3-Tier Entropy-Gated + Batch-Union logit-space softmax routing."""
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]
    nb, ne = lg.shape
    tm = np.asarray(tier_map, dtype=np.uint8)
    if tm.shape != (ne,):
        raise ValueError(f"tier_map shape {tm.shape} != ({ne},)")

    d2 = np.broadcast_to(np.asarray(delta_2bit, dtype=np.float32), (ne,)).copy()
    dssd = np.broadcast_to(np.asarray(delta_ssd, dtype=np.float32), (ne,)).copy()
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    if use_entropy_gate:
        gate, _, probs, _ = compute_softmax_entropy_gate(
            lg, cfg=gate_cfg or EntropyGateConfig.for_softmax_router()
        )
    else:
        max_l = np.max(lg, axis=-1, keepdims=True)
        ex = np.exp(np.maximum(lg - max_l, np.float32(-80.0))).astype(np.float32)
        probs = (ex / (np.sum(ex, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)
        gate = np.ones((nb, ne), dtype=np.float32)

    is_t1 = tm == np.uint8(TIER_WARM_2BIT)
    is_t2 = tm == np.uint8(TIER_COLD_SSD)

    base_pen = np.zeros(ne, dtype=np.float32)
    base_pen = np.where(is_t1 & (d2 > np.float32(0.0)), d2, base_pen)
    base_pen = np.where(is_t2 & (dssd > np.float32(0.0)), dssd, base_pen)

    pen1 = np.where(
        base_pen[None, :] > np.float32(0.0),
        base_pen[None, :] * ps[:, None] * gate,
        np.float32(0.0),
    ).astype(np.float32)

    def _run_stage(pen_mat: np.ndarray) -> np.ndarray:
        chosen = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            taken = np.zeros(ne, dtype=bool)
            lv = lg[b]
            pv = pen_mat[b]
            for k in range(topk):
                eff = np.where(taken, np.float32(-np.inf), lv - rs[k] * pv)
                bi = int(np.argmax(eff))
                chosen[b, k] = np.uint32(bi)
                taken[bi] = True
        return chosen

    chosen1 = _run_stage(pen1)
    if batch_union and nb > 1:
        picked = np.zeros(ne, dtype=bool)
        picked[chosen1.reshape(-1)] = True
        picked_ssd = picked & is_t2
        if bool(np.any(picked_ssd)):
            pen2 = np.where(picked_ssd[None, :], np.float32(0.0), pen1).astype(np.float32)
            chosen = _run_stage(pen2)
        else:
            chosen = chosen1
    else:
        chosen = chosen1

    out_w = np.empty((nb, topk), dtype=np.float32)
    eps = np.float32(1e-20)
    for b in range(nb):
        if norm_topk_prob:
            wsum = np.float32(0.0)
            for j in range(topk):
                wsum = np.float32(wsum + probs[b, int(chosen[b, j])])
            inv = np.float32(np.float32(1.0) / np.float32(wsum + eps))
        else:
            inv = np.float32(1.0)
        for j in range(topk):
            out_w[b, j] = np.float32(probs[b, int(chosen[b, j])] * inv)

    if squeeze:
        return chosen[0], out_w[0]
    return chosen, out_w


class ThreeTierLuckyRouter:
    """High-level 3-Tier Entropy-Gated + Batch-Union LuckyRoute Router."""

    def __init__(
        self,
        router_space: str = "score",
        gate_cfg: Optional[EntropyGateConfig] = None,
        use_entropy_gate: bool = True,
        batch_union: bool = True,
        rank0_scale: float = 0.65,
        route_scale: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> None:
        if router_space not in ("score", "softmax"):
            raise ValueError(f"Unsupported router_space={router_space!r}")
        self.router_space = router_space
        self.gate_cfg = gate_cfg or (
            EntropyGateConfig.for_softmax_router() if router_space == "softmax" else EntropyGateConfig()
        )
        self.use_entropy_gate = bool(use_entropy_gate)
        self.batch_union = bool(batch_union)
        self.rank0_scale = float(rank0_scale)
        self.route_scale = float(route_scale)
        self.norm_topk_prob = bool(norm_topk_prob)

    def _rank_scale(self, topk: int) -> np.ndarray:
        return np.array([self.rank0_scale] + [1.0] * (int(topk) - 1), dtype=np.float32)

    def route(
        self,
        scores_or_logits: np.ndarray,
        tier_map: np.ndarray,
        delta_2bit: np.ndarray | float,
        delta_ssd: np.ndarray | float,
        topk: int,
        bias: Optional[np.ndarray] = None,
        pos_scale: Optional[np.ndarray] = None,
        rank_scale: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Route one token or a speculative verify batch across Tiers 0, 1, and 2."""
        rs = self._rank_scale(topk) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)
        if self.router_space == "score":
            ne = int(scores_or_logits.shape[-1])
            b_vec = np.zeros(ne, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
            return route_three_tier_scores_numpy(
                scores=scores_or_logits,
                bias=b_vec,
                tier_map=tier_map,
                delta_2bit=delta_2bit,
                delta_ssd=delta_ssd,
                topk=topk,
                pos_scale=pos_scale,
                rank_scale=rs,
                route_scale=self.route_scale,
                gate_cfg=self.gate_cfg,
                use_entropy_gate=self.use_entropy_gate,
                batch_union=self.batch_union,
            )
        return route_three_tier_softmax_numpy(
            logits=scores_or_logits,
            tier_map=tier_map,
            delta_2bit=delta_2bit,
            delta_ssd=delta_ssd,
            topk=topk,
            pos_scale=pos_scale,
            rank_scale=rs,
            gate_cfg=self.gate_cfg,
            use_entropy_gate=self.use_entropy_gate,
            batch_union=self.batch_union,
            norm_topk_prob=self.norm_topk_prob,
        )


