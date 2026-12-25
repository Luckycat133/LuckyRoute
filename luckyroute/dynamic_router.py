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
  - Exact Stage-2 Batch-Union Free-Ride Monotonicity (Theorem 2): because
    g_ent(x_t) >= 0 and g_conc(x_t, e) >= 0 depend ONLY on unperturbed router
    outputs (never on Stage-1 choices P_1), Stage 2 zeroes penalties strictly
    on e in R_L U P_1 while holding all other penalties unchanged, guaranteeing
    U_2 \\ R_L subseteq U_1 \\ R_L (zero extra SSD reads).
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

# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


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
        scores: Unperturbed router weight scores of shape [nb, E] (or [E]).
            For softmax routers where selection happens in logit space, pass
            unperturbed logits via `bias=None` and see `compute_softmax_entropy_gate`.
        bias: Optional router bias [E] added to scores for selection (z = scores + bias).
        cfg: EntropyGateConfig (defaults to score-space config).

    Returns:
        (gate, h_norm, sc_ref):
          - gate: Positive float32 multiplier of shape [nb, E].
          - h_norm: Per-token normalized router entropy in [0, 1], shape [nb].
          - sc_ref: Softmax-weighted reference score per token, shape [nb].
    """
    cfg = cfg or EntropyGateConfig()
    sc = np.asarray(scores, dtype=np.float32)
    squeeze = sc.ndim == 1
    if squeeze:
        sc = sc[None, :]
    z = sc if bias is None else (sc + np.asarray(bias, dtype=np.float32)[None, :])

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
            sc_ref[:, None] / np.maximum(sc, np.float32(1e-6)),
            np.float32(cfg.c_min),
            np.float32(cfg.c_max),
        )
        g_conc = np.power(ratio, np.float32(cfg.beta)).astype(np.float32)

    gate = (g_ent[:, None] * g_conc).astype(np.float32)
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
            p_ref[:, None] / np.maximum(probs, np.float32(1e-6)),
            np.float32(cfg.c_min),
            np.float32(cfg.c_max),
        )
        g_conc = np.power(ratio, np.float32(cfg.beta)).astype(np.float32)

    gate = (g_ent[:, None] * g_conc).astype(np.float32)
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
        batch_union: If True and nb > 1, runs Stage-2 Batch-Union Free-Ride.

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

    stage1_idx = np.empty((nb, topk), dtype=np.uint32)
    picked = np.zeros(ne, dtype=bool)
    has_cold = False
    for b in range(nb):
        chosen = _greedy_topk_select_row(base_mat[b], pen1_mat[b], rs, topk)
        stage1_idx[b] = chosen
        picked[chosen] = True
        if np.any(~in_ram[chosen]):
            has_cold = True

    if batch_union and nb > 1 and has_cold:
        free_mask = in_ram | picked
        pen2_mat = np.where(free_mask[None, :], np.float32(0.0), pen1_mat)
        out_idx = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            out_idx[b] = _greedy_topk_select_row(base_mat[b], pen2_mat[b], rs, topk)
    else:
        out_idx = stage1_idx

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

    stage1_idx = np.empty((nb, topk), dtype=np.uint32)
    picked = np.zeros(ne, dtype=bool)
    has_cold = False
    for b in range(nb):
        chosen = _greedy_topk_select_row(lg[b], pen1_mat[b], rs, topk)
        stage1_idx[b] = chosen
        picked[chosen] = True
        if np.any(~in_ram[chosen]):
            has_cold = True

    if batch_union and nb > 1 and has_cold:
        free_mask = in_ram | picked
        pen2_mat = np.where(free_mask[None, :], np.float32(0.0), pen1_mat)
        out_idx = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            out_idx[b] = _greedy_topk_select_row(lg[b], pen2_mat[b], rs, topk)
    else:
        out_idx = stage1_idx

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

    stage1_idx = np.empty((nb, topk), dtype=np.uint32)
    picked = np.zeros(ne, dtype=bool)
    has_cold = False
    for b in range(nb):
        chosen = _greedy_topk_select_row(base_mat[b], pen1_mat[b], rs, topk)
        stage1_idx[b] = chosen
        picked[chosen] = True
        if np.any(~in_ram[chosen]):
            has_cold = True

    if batch_union and nb > 1 and has_cold:
        free_mask = in_ram | picked
        pen2_mat = np.where(free_mask[None, :], np.float32(0.0), pen1_mat)
        out_idx = np.empty((nb, topk), dtype=np.uint32)
        for b in range(nb):
            out_idx[b] = _greedy_topk_select_row(base_mat[b], pen2_mat[b], rs, topk)
    else:
        out_idx = stage1_idx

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
    ) -> None:
        self.gate_cfg = gate_cfg or EntropyGateConfig()
        self.batch_union = bool(batch_union)
        self.spec_anchor_scale = float(spec_anchor_scale)
        self.spec_pos_slope = float(spec_pos_slope)
        self.rank_scales = rank_scales

    def _pos_scale(self, nb: int) -> np.ndarray:
        if nb <= 1:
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
    ) -> None:
        self.gate_cfg = gate_cfg or MarginGateConfig()
        self.batch_union = bool(batch_union)
        self.spec_anchor_scale = float(spec_anchor_scale)
        self.spec_pos_slope = float(spec_pos_slope)
        self.rank_scales = rank_scales

    def _pos_scale(self, nb: int) -> np.ndarray:
        if nb <= 1:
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
        )


# ---------------------------------------------------------------------------
# Fused Apple Silicon Metal Kernels (single-threadgroup, <10 us/layer)
# ---------------------------------------------------------------------------

HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* sc = scores + b * NE;
    const float ps = pos_scale[b];
    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float base_v[PER];
    float sc_v[PER];
    float pen1[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float s_val = sc[e];
            const float bv = s_val + bias[e];
            sc_v[i] = s_val;
            base_v[i] = bv;
            if (bv > local_max) local_max = bv;
        } else {
            sc_v[i] = 0.0f;
            base_v[i] = -INFINITY;
        }
        taken[i] = false;
    }

    // Register-only SIMD pass: normalized router entropy H(p_tau)/log(E) & softmax-weighted s_ref
    // Uses H = log(Z) - S / Z (one metal::log per token, zero per-expert logs, NaN-free on -10000 bias)
    const float max_v = simd_max(local_max);
    float local_Z = 0.0f;
    float local_S = 0.0f;
    float local_sc_num = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float a = (base_v[i] - max_v) * inv_temp;
            if (a > -80.0f) {
                const float w = metal::exp(a);
                local_Z += w;
                local_S += w * a;
                local_sc_num += w * sc_v[i];
            }
        }
    }

    const float Z = simd_sum(local_Z) + 1e-20f;
    const float S = simd_sum(local_S);
    const float sc_ref = simd_sum(local_sc_num) / Z;

    const float inv_log_ne = (NE > 1) ? (1.0f / metal::log(float(NE))) : 0.0f;
    const float h_norm = metal::clamp((metal::log(Z) - (S / Z)) * inv_log_ne, 0.0f, 1.0f);
    const float g_ent = (eta == 0.0f)
        ? 1.0f
        : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float cp = cold_pen[e];
            if (slot_table[e] >= 0 || cp <= 0.0f) {
                pen1[i] = 0.0f;
            } else {
                float g_conc = 1.0f;
                if (beta != 0.0f) {
                    const float ratio = metal::clamp(sc_ref / metal::max(sc_v[i], 1e-6f), c_min, c_max);
                    g_conc = metal::pow(ratio, beta);
                }
                pen1[i] = cp * ps * g_ent * g_conc;
            }
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    // Stage 1: Entropy/concentration-, position- & rank-weighted selection
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = base_v[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                }
            }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
            }
        }
        chosen[k] = bi;
        if (lane == 0 && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast exit: if NO token in the verify batch picked a cold expert, Stage 2 is identical
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }

            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = base_v[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                        }
                    }
                }
                for (uint off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                    }
                }
                chosen[k] = bi;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) {
            wsum += sc[chosen[j]];
        }
        const float inv = route_scale[0] / (wsum + 1e-20f);
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * TOPK + j] = uint(chosen[j]);
            out_w[b * TOPK + j] = sc[chosen[j]] * inv;
        }
    }
"""


HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC = r"""
    constexpr int PER = (NE + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint b = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint nthreads = threads_per_threadgroup.x;

    threadgroup uint picked[NE];
    threadgroup uint has_cold;
    for (uint e = tid; e < uint(NE); e += nthreads) {
        picked[e] = 0u;
    }
    if (tid == 0) has_cold = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* lg = logits + b * NE;
    const float ps = pos_scale[b];
    const float inv_temp = gate_params[0];
    const float eta = gate_params[1];
    const float g_min = gate_params[2];
    const float beta = gate_params[3];
    const float c_min = gate_params[4];
    const float c_max = gate_params[5];

    float lval[PER];
    float pval[PER];
    float pen1[PER];
    bool taken[PER];
    float local_max = -INFINITY;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float v = lg[e];
            lval[i] = v;
            if (v > local_max) local_max = v;
        } else {
            lval[i] = -INFINITY;
        }
        taken[i] = false;
    }

    const float max_l = simd_max(local_max);
    float local_sum = 0.0f;
    float local_Z = 0.0f;
    float local_S = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float d0 = lval[i] - max_l;
            const float ex = (d0 > -80.0f) ? metal::exp(d0) : 0.0f;
            pval[i] = ex;
            local_sum += ex;
            const float a = d0 * inv_temp;
            if (a > -80.0f) {
                const float wt = (inv_temp == 1.0f) ? ex : metal::exp(a);
                local_Z += wt;
                local_S += wt * a;
            }
        } else {
            pval[i] = 0.0f;
        }
    }

    const float inv_sum = 1.0f / (simd_sum(local_sum) + 1e-20f);
    const float Z = simd_sum(local_Z) + 1e-20f;
    const float S = simd_sum(local_S);
    float local_p_ref = 0.0f;

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        pval[i] *= inv_sum;
        if (e < uint(NE)) {
            const float a = (lval[i] - max_l) * inv_temp;
            if (a > -80.0f) {
                const float wt = (inv_temp == 1.0f) ? (pval[i] / inv_sum) : metal::exp(a);
                local_p_ref += wt * pval[i];
            }
        }
    }

    const float p_ref = simd_sum(local_p_ref) / Z;
    const float inv_log_ne = (NE > 1) ? (1.0f / metal::log(float(NE))) : 0.0f;
    const float h_norm = metal::clamp((metal::log(Z) - (S / Z)) * inv_log_ne, 0.0f, 1.0f);
    const float g_ent = (eta == 0.0f)
        ? 1.0f
        : (g_min + (1.0f - g_min) * metal::pow(metal::max(h_norm, 1e-12f), eta));

    #pragma clang loop unroll(full)
    for (int i = 0; i < PER; ++i) {
        const uint e = lane + 32u * uint(i);
        if (e < uint(NE)) {
            const float cp = cold_pen[e];
            if (slot_table[e] >= 0 || cp <= 0.0f) {
                pen1[i] = 0.0f;
            } else {
                float g_conc = 1.0f;
                if (beta != 0.0f) {
                    const float ratio = metal::clamp(p_ref / metal::max(pval[i], 1e-6f), c_min, c_max);
                    g_conc = metal::pow(ratio, beta);
                }
                pen1[i] = cp * ps * g_ent * g_conc;
            }
        } else {
            pen1[i] = 0.0f;
        }
    }

    int chosen[TOPK];
    float chosen_p[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        const float rs = rank_scale[k];
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        float bp = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            const int e = int(lane) + 32 * i;
            if (e < NE && !taken[i]) {
                const float val = lval[i] - rs * pen1[i];
                if (val > best || (val == best && e < bi)) {
                    best = val;
                    bi = e;
                    bp = pval[i];
                }
            }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(best, off);
            const int oi = simd_shuffle_xor(bi, off);
            const float op = simd_shuffle_xor(bp, off);
            if (ov > best || (ov == best && oi < bi)) {
                best = ov;
                bi = oi;
                bp = op;
            }
        }
        chosen[k] = bi;
        chosen_p[k] = bp;
        if (lane == 0 && bi < NE) {
            picked[bi] = 1u;
            if (slot_table[bi] < 0) has_cold = 1u;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            if (int(lane) + 32 * i == bi) taken[i] = true;
        }
    }

    if (BATCH_UNION != 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_cold != 0u) {
            float pen2[PER];
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                const uint e = lane + 32u * uint(i);
                if (e < uint(NE)) {
                    pen2[i] = (slot_table[e] >= 0 || picked[e] != 0u) ? 0.0f : pen1[i];
                } else {
                    pen2[i] = 0.0f;
                }
                taken[i] = false;
            }
            for (int k = 0; k < TOPK; ++k) {
                const float rs = rank_scale[k];
                float best = -INFINITY;
                int bi = 0x7FFFFFFF;
                float bp = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    const int e = int(lane) + 32 * i;
                    if (e < NE && !taken[i]) {
                        const float val = lval[i] - rs * pen2[i];
                        if (val > best || (val == best && e < bi)) {
                            best = val;
                            bi = e;
                            bp = pval[i];
                        }
                    }
                }
                for (uint off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(best, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    const float op = simd_shuffle_xor(bp, off);
                    if (ov > best || (ov == best && oi < bi)) {
                        best = ov;
                        bi = oi;
                        bp = op;
                    }
                }
                chosen[k] = bi;
                chosen_p[k] = bp;
                #pragma clang loop unroll(full)
                for (int i = 0; i < PER; ++i) {
                    if (int(lane) + 32 * i == bi) taken[i] = true;
                }
            }
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
        if (NORM_TOPK != 0) {
            for (int j = 0; j < TOPK; ++j) {
                wsum += chosen_p[j];
            }
        }
        const float inv = (NORM_TOPK != 0) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * TOPK + j] = uint(chosen[j]);
            out_w[b * TOPK + j] = chosen_p[j] * inv;
        }
    }
"""


def build_standalone_metal_source(
    kind: str = "score",
    ne: int = 384,
    topk: int = 6,
    batch_union: int = 1,
    norm_topk: int = 1,
) -> str:
    """Wrap MLX Metal kernel body into a standalone .metal translation unit for offline `xcrun metal` checks."""
    if kind == "score":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int BATCH_UNION = {int(batch_union)};

kernel void hotroute_entropy_gated_batch_union(
    const device float* scores [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    const device float* cold_pen [[buffer(2)]],
    const device int* slot_table [[buffer(3)]],
    const device float* pos_scale [[buffer(4)]],
    const device float* rank_scale [[buffer(5)]],
    const device float* route_scale [[buffer(6)]],
    const device float* gate_params [[buffer(7)]],
    device uint* out_idx [[buffer(8)]],
    device float* out_w [[buffer(9)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC}
}}
"""
    if kind == "softmax":
        return f"""#include <metal_stdlib>
using namespace metal;
constant int NE = {int(ne)};
constant int TOPK = {int(topk)};
constant int BATCH_UNION = {int(batch_union)};
constant int NORM_TOPK = {int(norm_topk)};

kernel void hotroute_softmax_entropy_gated_batch_union(
    const device float* logits [[buffer(0)]],
    const device float* cold_pen [[buffer(1)]],
    const device int* slot_table [[buffer(2)]],
    const device float* pos_scale [[buffer(3)]],
    const device float* rank_scale [[buffer(4)]],
    const device float* gate_params [[buffer(5)]],
    device uint* out_idx [[buffer(6)]],
    device float* out_w [[buffer(7)]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC}
}}
"""
    raise ValueError(f"Unknown Metal kernel kind: {kind!r} (expected 'score' or 'softmax')")


@cache
def _entropy_gated_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_entropy_gated_batch_union",
        input_names=[
            "scores",
            "bias",
            "cold_pen",
            "slot_table",
            "pos_scale",
            "rank_scale",
            "route_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_ENTROPY_GATED_BATCH_UNION_SRC,
    )


def route_entropy_gated_batch_union_metal(
    scores_flat: Any,
    bias: Any,
    cold_pen: Any,
    slot_table: Any,
    pos_scale: Any,
    rank_scale: Any,
    route_scale_arr: Any,
    gate_params_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    batch_union: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_entropy_gated_batch_union` (NB <= 16, <10 us/layer)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_entropy_gated_batch_union requires nb <= 16, got {nb}")
    k = _entropy_gated_batch_union_metal_kernel()
    return k(
        inputs=[
            scores_flat,
            bias,
            cold_pen,
            slot_table,
            pos_scale,
            rank_scale,
            route_scale_arr,
            gate_params_arr,
        ],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )


@cache
def _softmax_entropy_gated_batch_union_metal_kernel() -> Any:
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="hotroute_softmax_entropy_gated_batch_union",
        input_names=[
            "logits",
            "cold_pen",
            "slot_table",
            "pos_scale",
            "rank_scale",
            "gate_params",
        ],
        output_names=["out_idx", "out_w"],
        source=HOTROUTE_SOFTMAX_ENTROPY_GATED_BATCH_UNION_SRC,
    )


def route_softmax_entropy_gated_batch_union_metal(
    logits_flat: Any,
    cold_pen: Any,
    slot_table: Any,
    pos_scale: Any,
    rank_scale: Any,
    gate_params_arr: Any,
    nb: int,
    ne: int,
    topk: int,
    batch_union: bool = True,
    norm_topk_prob: bool = True,
) -> Tuple[Any, Any]:
    """Launch fused 1-TG Metal kernel `hotroute_softmax_entropy_gated_batch_union` (NB <= 16)."""
    import mlx.core as mx

    if nb > 16:
        raise ValueError(f"hotroute_softmax_entropy_gated_batch_union requires nb <= 16, got {nb}")
    k = _softmax_entropy_gated_batch_union_metal_kernel()
    return k(
        inputs=[logits_flat, cold_pen, slot_table, pos_scale, rank_scale, gate_params_arr],
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("BATCH_UNION", 1 if (batch_union and nb > 1) else 0),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
        ],
        grid=(nb * 32, 1, 1),
        threadgroup=(nb * 32, 1, 1),
        output_shapes=[(nb, topk), (nb, topk)],
        output_dtypes=[mx.uint32, mx.float32],
    )
