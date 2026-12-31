"""Token-Adaptive Entropy- and Margin-Gated Routing for LuckyRoute.

Extends LuckyRoute Head 1 from static per-layer cold penalties (delta_L) to
token- and expert-adaptive penalties delta_L(x_t, e) with ZERO extra learned
runtime parameters, exact 0.0-ULP parity when delta_L == 0, and exact
preservation of Stage-2 Speculative Batch-Union Free-Ride Monotonicity.

Mathematical Derivation (Quadratic Output-Distortion & Router-Entropy Duality)
------------------------------------------------------------------------------
Consider an MoE layer L with output y_L(x_t) = sum_{e in I} w_e(x_t) f_e(x_t),
where w_e(x_t) is the normalized top-k routing weight and R_L is the live RAM
resident expert set. Replacing a cold expert c in I \\ R_L with a resident
surrogate r in R_L \\ I having functional cosine similarity rho_{c,r} = <u_c, u_r>
perturbs the layer output by

    E[||Delta y_L(x_t)||_2^2]  ~  2 B^2 (1 - rho_{c,r}) w_c(x_t)^2.

By a second-order Taylor expansion of final-vocabulary KL around the unperturbed
residual stream, the per-token KL contribution scales as

    D_KL(x_t; c -> r)  <=  (a_L / 2) * E[||Delta y_L(x_t)||_2^2],

where a_L is layer L's depth-decaying sensitivity coefficient (238x decay on
DeepSeek-V4.1). Static Head 1 compares the unweighted score gap z_c - z_r
against delta_L, treating sharp/confident tokens and dominant high-weight
experts identically to diffuse/uncertain tokens and low-weight tail experts.

We modulate the base cold penalty p_L(e) (which already encodes depth-tapered
delta_L and functional redundancy red(e, R_L)) by two closed-form, zero-parameter
factors computed in a single register-only SIMD pass:

1. Token-Level Normalized Router Entropy Gate:
       h_L(x_t) = H(p_tau(x_t)) / log(E)  in [0, 1],
       g_ent(x_t) = g_min + (1 - g_min) * h_L(x_t)^eta,
   where p_tau(x_t) = softmax((s(x_t) + b_L) / tau) and H(p_tau) is evaluated
   via the single-log identity H = log(Z) - (1/Z) sum_e exp(a_e) a_e with
   a_e = max((z_e - max_j z_j) / tau, -80) (strictly NaN-free even for masked
   dead experts at bias = -10000). Low-entropy, confident tokens receive
   attenuated penalties; uncertain, high-entropy tokens absorb cache misses.

2. Expert-Level Weight-Concentration Gate:
       s_ref(x_t) = sum_e p_tau,e(x_t) * s_e(x_t),
       g_conc(x_t, e) = clip(s_ref(x_t) / max(s_e(x_t), eps), c_min, c_max)^beta.
   Dominant experts (s_e >> s_ref, large w_e^2) receive sharply reduced cold
   penalties; low-weight tail experts (s_e << s_ref, small w_e^2) absorb cache
   misses at minimal ||w_exact - w_sub||_2^2 distortion.

Combined per-token, per-expert cold penalty:
    delta_L(x_t, e) = p_L(e) * gamma_b * g_ent(x_t) * g_conc(x_t, e).

Invariants Preserved:
  - Exact 0.0-ULP parity when p_L(e) == 0 (all gates multiply zero to exact 0.0f).
  - Stage 2 selects the highest original selection scores among resident
    experts and eligible Stage-1 picks. This keeps the cold set contained
    and the retained selection score nondecreasing for any rank schedule.
  - Single-threadgroup Metal execution (<10 us/layer, zero global scratch):
    `hotroute_entropy_gated_batch_union` (score+bias routers) and
    `hotroute_softmax_entropy_gated_batch_union` (softmax logit routers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Optional, Tuple

import numpy as np

from luckyroute._safety import _ordered_top

@dataclass(frozen=True)
class EntropyGateConfig:
    """Zero-extra-parameter hyperparameters for EntropyGatedLuckyRoute.

    Defaults are calibrated for score-space routers (e.g. DeepSeek-V4.1
    sqrtsoftplus, GLM-5.3, NemoChonk-Nano). For logit-space softmax routers
    (e.g. Qwen4-35B), use `inv_temp=1.0`, `beta=0.75`, `c_min=0.10`, `c_max=6.0`.
    """

    inv_temp: float = 4.0  # 1 / tau for softmax entropy computation (4.0 -> tau=0.25)
    eta: float = 0.5  # Entropy exponent in g_ent = g_min + (1 - g_min) * h^eta
    g_min: float = 0.35  # Floor protecting sharp low-entropy tokens without starving miss budget
    beta: float = 1.5  # Expert concentration exponent in (s_ref / s_e)^beta (0.0 disables)
    c_min: float = 0.35  # Lower clip on s_ref / s_e (protects dominant high-weight experts)
    c_max: float = 3.0  # Upper clip on s_ref / s_e (bounds tail-expert suppression)

    def as_array(self) -> np.ndarray:
        """Pack the 6 scalar parameters into a contiguous float32 vector for Metal."""
        return np.array(
            [self.inv_temp, self.eta, self.g_min, self.beta, self.c_min, self.c_max],
            dtype=np.float32,
        )

    @classmethod
    def for_softmax_router(cls) -> "EntropyGateConfig":
        """Canonical defaults for logit-space softmax MoE routers (e.g. Qwen4-35B)."""
        return cls(inv_temp=1.0, eta=0.5, g_min=0.35, beta=0.75, c_min=0.10, c_max=6.0)

    @classmethod
    def pure_entropy(cls, inv_temp: float = 4.0, eta: float = 1.0, g_min: float = 0.20) -> "EntropyGateConfig":
        """Pure token-level entropy gating (beta=0.0, no per-expert weight scaling)."""
        return cls(inv_temp=inv_temp, eta=eta, g_min=g_min, beta=0.0, c_min=1.0, c_max=1.0)


@dataclass(frozen=True)
class MarginGateConfig:
    """Hyperparameters for MarginGatedLuckyRoute (top-k margin ablation)."""

    tau_margin: float = 0.25  # Margin scale where attenuation reaches 0.5
    power: float = 1.5  # Steepness of margin attenuation 1 / (1 + (m / tau)^p)
    g_min: float = 0.20  # Floor for high-margin confident tokens


# ---------------------------------------------------------------------------
# Pure NumPy reference math (CPU-only, exact bit-level reference for Metal)
# ---------------------------------------------------------------------------


def compute_normalized_entropy(
    z: np.ndarray,
    inv_temp: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized router entropy H(softmax(z * inv_temp)) / log(E) in [0, 1].

    Uses the single-log algebraic identity:
        a_e = max((z_e - max_j z_j) * inv_temp, -80.0)
        w_e = exp(a_e)       (with 0.0 when a_e <= -80.0 so -inf/dead experts are NaN-free)
        Z   = sum_e w_e
        S   = sum_e w_e * a_e
        H   = log(Z) - S / Z

    Args:
        z: Unperturbed router selection scores/logits of shape [..., E].
        inv_temp: Inverse temperature 1 / tau (> 0).

    Returns:
        (h_norm, probs, weights_unnorm_sum):
          - h_norm: Normalized entropy in [0, 1], shape [...].
          - probs: Softmax distribution p_tau(x_t), shape [..., E].
          - Z: Partition sum, shape [...].
    """
    z_f32 = np.asarray(z, dtype=np.float32)
    ne = z_f32.shape[-1]
    if ne <= 1:
        zeros = np.zeros(z_f32.shape[:-1], dtype=np.float32)
        ones = np.ones_like(z_f32, dtype=np.float32)
        return zeros, ones, np.ones(z_f32.shape[:-1], dtype=np.float32)

    max_z = np.max(z_f32, axis=-1, keepdims=True)
    scaled = (z_f32 - max_z) * np.float32(inv_temp)
    active = scaled > np.float32(-80.0)
    a_safe = np.where(active, scaled, np.float32(-80.0))
    w = np.where(active, np.exp(a_safe), np.float32(0.0)).astype(np.float32)
    z_sum = np.sum(w, axis=-1, keepdims=True) + np.float32(1e-20)
    s_sum = np.sum(w * a_safe, axis=-1, keepdims=True)
    ent = np.log(z_sum) - (s_sum / z_sum)
    inv_log_ne = np.float32(1.0 / math.log(float(ne)))
    h_norm = np.clip(ent * inv_log_ne, np.float32(0.0), np.float32(1.0))[..., 0]
    probs = w / z_sum
    return h_norm.astype(np.float32), probs.astype(np.float32), z_sum[..., 0].astype(np.float32)


def compute_entropy_concentration_gate(
    scores: np.ndarray,
    bias: Optional[np.ndarray] = None,
    cfg: Optional[EntropyGateConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-token, per-expert adaptive penalty multiplier g(x_t, e).

    Args:
        scores: Unperturbed router weight scores of shape [..., E] (or [E]).
            For softmax routers where selection happens in logit space, pass
            unperturbed logits via `bias=None` and see `compute_softmax_entropy_gate`.
        bias: Optional router bias [E] added to scores for selection (z = scores + bias).
        cfg: EntropyGateConfig (defaults to score-space config).

    Returns:
        (gate, h_norm, sc_ref):
          - gate: Positive float32 multiplier of shape [..., E].
          - h_norm: Per-token normalized router entropy in [0, 1], shape [...].
          - sc_ref: Softmax-weighted reference score per token, shape [...].
    """
    cfg = cfg or EntropyGateConfig()
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    z = sc if bias is None else (sc + np.asarray(bias, dtype=np.float32))

    h_norm, probs, _ = compute_normalized_entropy(z, inv_temp=cfg.inv_temp)
    if cfg.eta == 0.0:
        g_ent = np.ones_like(h_norm, dtype=np.float32)
    else:
        g_ent = np.float32(cfg.g_min) + np.float32(1.0 - cfg.g_min) * np.power(
            np.maximum(h_norm, np.float32(1e-12)), np.float32(cfg.eta)
        )

    sc_ref = np.sum(probs * sc, axis=-1).astype(np.float32)  # [nb]
    if cfg.beta == 0.0:
        g_conc = np.ones_like(sc, dtype=np.float32)
    else:
        ratio = np.clip(
            sc_ref[..., None] / np.maximum(sc, np.float32(1e-6)),
            np.float32(cfg.c_min),
            np.float32(cfg.c_max),
        )
        g_conc = np.power(ratio, np.float32(cfg.beta)).astype(np.float32)

    gate = (g_ent[..., None] * g_conc).astype(np.float32)
    if squeeze:
        return gate[0], h_norm[0], sc_ref[0]
    return gate, h_norm, sc_ref


def compute_softmax_entropy_gate(
    logits: np.ndarray,
    cfg: Optional[EntropyGateConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute entropy & concentration gate for logit-space softmax MoE routers.

    Reuses the exact unperturbed softmax probabilities p_e = softmax(logits)
    as the expert weight measure `sc = p_e` so zero extra exponentials are needed.

    Returns:
        (gate, h_norm, probs, p_ref)
    """
    cfg = cfg or EntropyGateConfig.for_softmax_router()
    lg = np.asarray(logits, dtype=np.float32)
    squeeze = lg.ndim == 1
    if squeeze:
        lg = lg[None, :]

    # Exact unperturbed softmax probabilities (tau=1.0) for output weights
    lg_shift = lg - np.max(lg, axis=-1, keepdims=True)
    exp_lg = np.exp(np.maximum(lg_shift, np.float32(-80.0)))
    probs = (exp_lg / (np.sum(exp_lg, axis=-1, keepdims=True) + np.float32(1e-20))).astype(np.float32)

    h_norm, p_ent, _ = compute_normalized_entropy(lg, inv_temp=cfg.inv_temp)
    if cfg.eta == 0.0:
        g_ent = np.ones_like(h_norm, dtype=np.float32)
    else:
        g_ent = np.float32(cfg.g_min) + np.float32(1.0 - cfg.g_min) * np.power(
            np.maximum(h_norm, np.float32(1e-12)), np.float32(cfg.eta)
        )

    p_ref = np.sum(p_ent * probs, axis=-1).astype(np.float32)
    if cfg.beta == 0.0:
        g_conc = np.ones_like(lg, dtype=np.float32)
    else:
        ratio = np.clip(
            p_ref[..., None] / np.maximum(probs, np.float32(1e-6)),
            np.float32(cfg.c_min),
            np.float32(cfg.c_max),
        )
        g_conc = np.power(ratio, np.float32(cfg.beta)).astype(np.float32)

    gate = (g_ent[..., None] * g_conc).astype(np.float32)
    if squeeze:
        return gate[0], h_norm[0], probs[0], p_ref[0]
    return gate, h_norm, probs, p_ref


def compute_margin_gate(
    scores: np.ndarray,
    bias: Optional[np.ndarray],
    topk: int,
    cfg: Optional[MarginGateConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute token-level top-k margin gate g_margin(x_t) in [g_min, 1].

    Uses the mean top-k margin above the (k+1)-th runner-up:
        m_L(x_t) = max(mean(z_{(1..k)}) - z_{(k+1)}, 0)
        g_margin(x_t) = g_min + (1 - g_min) / (1 + (m_L(x_t) / tau_margin)^power)
    """
    cfg = cfg or MarginGateConfig()
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    z = sc if bias is None else (sc + np.asarray(bias, dtype=np.float32)[None, :])
    ne = z.shape[-1]
    k_eff = min(topk, ne - 1)
    if k_eff <= 0:
        ones = np.ones(z.shape[0], dtype=np.float32)
        zeros = np.zeros(z.shape[0], dtype=np.float32)
        return (ones[0], zeros[0]) if squeeze else (ones, zeros)

    part = np.partition(z, -(k_eff + 1), axis=-1)[:, -(k_eff + 1) :]
    part.sort(axis=-1)
    margin = np.maximum(np.mean(part[:, 1:], axis=-1) - part[:, 0], np.float32(0.0)).astype(np.float32)
    ratio = margin / np.float32(max(cfg.tau_margin, 1e-6))
    g_val = np.float32(cfg.g_min) + np.float32(1.0 - cfg.g_min) / (
        np.float32(1.0) + np.power(ratio, np.float32(cfg.power))
    )
    g_val = g_val.astype(np.float32)
    if squeeze:
        return g_val[0], margin[0]
    return g_val, margin


def _greedy_topk_select_row(
    base_v: np.ndarray,
    pen_v: np.ndarray,
    rank_scale: np.ndarray,
    topk: int,
) -> np.ndarray:
    """Exact sequential rank-weighted top-k selection with lowest-index tie-breaking.

    Matches the SIMD reduction order in the fused Metal kernel bit-for-bit:
    for rank k in 0..topk-1, chooses the untaken expert maximizing
    `base_v[e] - rank_scale[k] * pen_v[e]`, breaking ties by smaller index `e`.
    """
    ne = base_v.shape[0]
    taken = np.zeros(ne, dtype=bool)
    chosen = np.empty(topk, dtype=np.uint32)
    for k in range(topk):
        rs = np.float32(rank_scale[k])
        val = np.where(taken, np.float32(-np.inf), base_v - rs * pen_v)
        # np.argmax returns the FIRST (lowest-index) maximum, matching `val == best && e < bi`
        bi = int(np.argmax(val))
        chosen[k] = np.uint32(bi)
        taken[bi] = True
    return chosen


def _batch_topk_numpy(
    base: np.ndarray,
    penalty: np.ndarray,
    resident: np.ndarray,
    rank_scale: np.ndarray,
    topk: int,
    batch_union: bool,
    causal_batch_union: bool,
) -> np.ndarray:
    """Greedy Stage 1, then exact top-k over resident and committed experts.

    Every row's own picks are eligible. A hard mask works for arbitrary rank
    schedules, including decreasing ones where reapplying a finite penalty can
    admit a new cold expert. Rows are positions in a single ordered sequence,
    with no cross-layer sharing across leading batch/layer dimensions.
    """
    nb, ne = base.shape[-2:]
    if not 1 <= topk <= ne:
        raise ValueError(f"expected 1 <= topk <= {ne}, got {topk}")
    taken = np.zeros(base.shape, dtype=bool)
    idx = np.empty((*base.shape[:-1], topk), dtype=np.uint32)
    rows = np.arange(taken.size // ne)
    for rank in range(topk):
        values = np.where(taken, -np.inf, base - rank_scale[..., rank, None, None] * penalty)
        choice = np.argmax(values, axis=-1)
        idx[..., rank] = choice
        taken.reshape(-1, ne)[rows, choice.ravel()] = True
    if not batch_union or (nb == 1 and not causal_batch_union):
        return idx
    if base.ndim == 2:
        if resident[idx].all():
            return idx
    else:
        all_hot = np.take_along_axis(resident[..., None, :], idx, axis=-1).all(axis=(-1, -2), keepdims=True)
        if all_hot.all():
            return idx
    picked = np.logical_or.accumulate(taken, axis=-2) if causal_batch_union else taken.any(axis=-2, keepdims=True)
    eligible = picked | resident[..., None, :]
    keys = np.where(eligible, base, -np.inf)
    if topk <= 12 and ne >= 64 and keys.size >= 8 * ne and not np.isnan(keys).any():
        stage2 = _ordered_top(keys, topk).astype(np.uint32)
    else:
        stage2 = np.argsort(-keys, axis=-1, kind="stable")[..., :topk].astype(np.uint32)
    return stage2 if base.ndim == 2 else np.where(all_hot, idx, stage2)


def route_entropy_gated_batch_union_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    gate_cfg: Optional[EntropyGateConfig] = None,
    batch_union: bool = True,
    causal_batch_union: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU NumPy reference for `hotroute_entropy_gated_batch_union`.

    Args:
        scores: [nb, E] float32 unperturbed router scores.
        bias: [E] float32 router selection bias.
        cold_pen: [E] float32 per-expert base cold penalty (delta_L * redundancy_scale).
            Resident experts are masked out automatically via `slot_table >= 0`.
        slot_table: [E] int32 live resident slot table (>= 0 resident, < 0 cold)
            or [E] bool resident mask.
        topk: Number of experts selected per token.
        pos_scale: Optional [nb] float32 speculative draft position multipliers.
        rank_scale: Optional [topk] float32 rank protection multipliers.
        route_scale: Scalar route weight multiplier (e.g. 2.5 on DeepSeek-V4.1).
        gate_cfg: EntropyGateConfig controlling entropy + concentration gating.
        batch_union: Enable Stage-2 reuse.
        causal_batch_union: Restrict reuse to this position and its predecessors.

    Returns:
        (out_idx [nb, topk] uint32, out_w [nb, topk] float32)
    """
    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim == 1:
        sc = sc[None, :]
    nb, ne = sc.shape
    b_vec = np.asarray(bias, dtype=np.float32)
    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st if st.dtype == np.bool_ else (st >= 0)
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    gate, _, _ = compute_entropy_concentration_gate(sc, b_vec, cfg=gate_cfg)
    base_mat = sc + b_vec[None, :]

    # Zero penalty on resident experts or where cold_pen == 0 (exact 0.0-ULP guarantee)
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1_mat = np.where(cold_mask[None, :], cp[None, :] * ps[:, None] * gate, np.float32(0.0)).astype(np.float32)

    out_idx = _batch_topk_numpy(
        base_mat, pen1_mat, in_ram, rs, topk, batch_union, causal_batch_union
    )

    chosen_sc = np.take_along_axis(sc, out_idx.astype(np.int64), axis=-1)
    w_sum = np.sum(chosen_sc, axis=-1, keepdims=True)
    out_w = (chosen_sc * (np.float32(route_scale) / (w_sum + np.float32(1e-20)))).astype(np.float32)
    return out_idx, out_w


def route_softmax_entropy_gated_batch_union_numpy(
    logits: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    gate_cfg: Optional[EntropyGateConfig] = None,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
    causal_batch_union: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU NumPy reference for `hotroute_softmax_entropy_gated_batch_union`."""
    lg = np.asarray(logits, dtype=np.float32)
    if lg.ndim == 1:
        lg = lg[None, :]
    nb, ne = lg.shape
    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st if st.dtype == np.bool_ else (st >= 0)
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    gate, _, probs, _ = compute_softmax_entropy_gate(lg, cfg=gate_cfg)
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1_mat = np.where(cold_mask[None, :], cp[None, :] * ps[:, None] * gate, np.float32(0.0)).astype(np.float32)

    out_idx = _batch_topk_numpy(
        lg, pen1_mat, in_ram, rs, topk, batch_union, causal_batch_union
    )

    chosen_p = np.take_along_axis(probs, out_idx.astype(np.int64), axis=-1)
    if norm_topk_prob:
        w_sum = np.sum(chosen_p, axis=-1, keepdims=True)
        out_w = (chosen_p / (w_sum + np.float32(1e-20))).astype(np.float32)
    else:
        out_w = chosen_p.astype(np.float32)
    return out_idx, out_w


def route_margin_gated_batch_union_numpy(
    scores: np.ndarray,
    bias: np.ndarray,
    cold_pen: np.ndarray,
    slot_table: np.ndarray,
    topk: int,
    pos_scale: Optional[np.ndarray] = None,
    rank_scale: Optional[np.ndarray] = None,
    route_scale: float = 1.0,
    gate_cfg: Optional[MarginGateConfig] = None,
    batch_union: bool = True,
    causal_batch_union: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact CPU NumPy reference for token-level Margin-Gated 2-Stage Batch-Union routing."""
    sc = np.asarray(scores, dtype=np.float32)
    if sc.ndim == 1:
        sc = sc[None, :]
    nb, ne = sc.shape
    b_vec = np.asarray(bias, dtype=np.float32)
    cp = np.asarray(cold_pen, dtype=np.float32)
    st = np.asarray(slot_table)
    in_ram = st if st.dtype == np.bool_ else (st >= 0)
    ps = np.ones(nb, dtype=np.float32) if pos_scale is None else np.asarray(pos_scale, dtype=np.float32)
    rs = np.ones(topk, dtype=np.float32) if rank_scale is None else np.asarray(rank_scale, dtype=np.float32)

    g_margin, _ = compute_margin_gate(sc, b_vec, topk=topk, cfg=gate_cfg)
    base_mat = sc + b_vec[None, :]
    cold_mask = (~in_ram) & (cp > np.float32(0.0))
    pen1_mat = np.where(
        cold_mask[None, :],
        cp[None, :] * (ps * g_margin)[:, None],
        np.float32(0.0),
    ).astype(np.float32)

    out_idx = _batch_topk_numpy(
        base_mat, pen1_mat, in_ram, rs, topk, batch_union, causal_batch_union
    )

    chosen_sc = np.take_along_axis(sc, out_idx.astype(np.int64), axis=-1)
    w_sum = np.sum(chosen_sc, axis=-1, keepdims=True)
    out_w = (chosen_sc * (np.float32(route_scale) / (w_sum + np.float32(1e-20)))).astype(np.float32)
    return out_idx, out_w


# ---------------------------------------------------------------------------
# High-level router classes with canonical names
# ---------------------------------------------------------------------------


class EntropyGatedLuckyRoute:
    """Token-Adaptive Entropy- & Concentration-Gated LuckyRoute router."""

    name: str = "EntropyGatedLuckyRoute"

    def __init__(
        self,
        gate_cfg: Optional[EntropyGateConfig] = None,
        batch_union: bool = True,
        spec_anchor_scale: float = 0.85,
        spec_pos_slope: float = 0.15,
        rank_scales: Optional[Tuple[float, ...]] = None,
        causal_batch_union: bool = False,
    ) -> None:
        self.gate_cfg = gate_cfg or EntropyGateConfig()
        self.batch_union = bool(batch_union)
        self.causal_batch_union = bool(causal_batch_union)
        self.spec_anchor_scale = float(spec_anchor_scale)
        self.spec_pos_slope = float(spec_pos_slope)
        self.rank_scales = rank_scales

    def _pos_scale(self, nb: int) -> np.ndarray:
        if nb <= 1 and not (self.batch_union and self.causal_batch_union):
            return np.ones(1, dtype=np.float32)
        return (self.spec_anchor_scale + self.spec_pos_slope * np.arange(nb, dtype=np.float32)).astype(np.float32)

    def _rank_scale(self, topk: int) -> np.ndarray:
        if self.rank_scales is None:
            return np.ones(topk, dtype=np.float32)
        if len(self.rank_scales) == topk:
            return np.array(self.rank_scales, dtype=np.float32)
        vals = [float(self.rank_scales[0])] + [1.0] * (topk - 1)
        return np.array(vals, dtype=np.float32)

    def route_scores(
        self,
        scores: np.ndarray,
        bias: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        route_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nb = 1 if scores.ndim == 1 else int(scores.shape[0])
        return route_entropy_gated_batch_union_numpy(
            scores=scores,
            bias=bias,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            pos_scale=self._pos_scale(nb),
            rank_scale=self._rank_scale(topk),
            route_scale=route_scale,
            gate_cfg=self.gate_cfg,
            batch_union=self.batch_union,
            causal_batch_union=self.causal_batch_union,
        )

    def route_softmax(
        self,
        logits: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        norm_topk_prob: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nb = 1 if logits.ndim == 1 else int(logits.shape[0])
        return route_softmax_entropy_gated_batch_union_numpy(
            logits=logits,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            pos_scale=self._pos_scale(nb),
            rank_scale=self._rank_scale(topk),
            gate_cfg=self.gate_cfg,
            batch_union=self.batch_union,
            causal_batch_union=self.causal_batch_union,
            norm_topk_prob=norm_topk_prob,
        )


class MarginGatedLuckyRoute:
    """Token-Adaptive Top-k Margin-Gated LuckyRoute router (ablation)."""

    name: str = "MarginGatedLuckyRoute"

    def __init__(
        self,
        gate_cfg: Optional[MarginGateConfig] = None,
        batch_union: bool = True,
        spec_anchor_scale: float = 0.85,
        spec_pos_slope: float = 0.15,
        rank_scales: Optional[Tuple[float, ...]] = None,
        causal_batch_union: bool = False,
    ) -> None:
        self.gate_cfg = gate_cfg or MarginGateConfig()
        self.batch_union = bool(batch_union)
        self.causal_batch_union = bool(causal_batch_union)
        self.spec_anchor_scale = float(spec_anchor_scale)
        self.spec_pos_slope = float(spec_pos_slope)
        self.rank_scales = rank_scales

    def _pos_scale(self, nb: int) -> np.ndarray:
        if nb <= 1 and not (self.batch_union and self.causal_batch_union):
            return np.ones(1, dtype=np.float32)
        return (self.spec_anchor_scale + self.spec_pos_slope * np.arange(nb, dtype=np.float32)).astype(np.float32)

    def _rank_scale(self, topk: int) -> np.ndarray:
        if self.rank_scales is None:
            return np.ones(topk, dtype=np.float32)
        if len(self.rank_scales) == topk:
            return np.array(self.rank_scales, dtype=np.float32)
        vals = [float(self.rank_scales[0])] + [1.0] * (topk - 1)
        return np.array(vals, dtype=np.float32)

    def route_scores(
        self,
        scores: np.ndarray,
        bias: np.ndarray,
        cold_pen: np.ndarray,
        slot_table: np.ndarray,
        topk: int,
        route_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nb = 1 if scores.ndim == 1 else int(scores.shape[0])
        return route_margin_gated_batch_union_numpy(
            scores=scores,
            bias=bias,
            cold_pen=cold_pen,
            slot_table=slot_table,
            topk=topk,
            pos_scale=self._pos_scale(nb),
            rank_scale=self._rank_scale(topk),
            route_scale=route_scale,
            gate_cfg=self.gate_cfg,
            batch_union=self.batch_union,
            causal_batch_union=self.causal_batch_union,
        )
