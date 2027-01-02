"""LuckyRoute v2 Pillar A: 1-2% Async Shadow-Probe SafeOpt Online RSI Controller.

Implements a production-grade, mathematically certified online self-improving
routing controller that closes four control-theory gaps over unconstrained
bandit / short-window heuristic loops:

1. **Pessimistic SafeOpt Safety Barrier (`SafeOptKLPosterior`)**:
   Maintains a regularized Bayesian linear-feature / RBF-kernel GP posterior
   ``(mu_kl(theta), sigma_kl(theta))`` anchored at exact zero-penalty routing
   ``mu_kl(0) = 0, sigma_kl(0) = 0``, and restricts candidate exploration
   strictly to the certified safe set:

       S_t = { theta : mu_kl(theta) + beta_t * sigma_kl(theta) <= tau_kl }.

   Unlike unconstrained LinUCB, candidates outside ``S_t`` are never selected.

2. **1-2% Async Shadow-Probe Counterfactual Estimator (`AsyncShadowProbeEstimator`)**:
   At idle NVMe windows with probability ``p_probe in [0.01, 0.02]``, scores
   an unbiased Horvitz-Thompson importance-weighted counterfactual KL gradient:

       g_hat_{L,t} = (I[probed_t] / p_probe) * K_L'(s_{L,t}),

   eliminating censored-feedback drift caused by only observing routed choices.

3. **SPRT / Min-Token Replay Gate (`SPRTReplayGate`)**:
   Enforces a strict minimum ``>= 2,048`` scored tokens AND Sequential
   Probability Ratio Test (Wald SPRT) stopping boundaries before promoting or
   rejecting any candidate profile, eliminating 256-token high-variance false
   negatives and false promotions. Supports both token-level KL streams and
   paired full-vocabulary logit chunks ``(exact_logits, candidate_logits, labels)``
   using the repository's ``KL(exact || candidate)`` direction.

4. **Regime-Clustered TTL Blacklist + Decode-Step-Boundary Atomic Double-Buffer Commit**:
   - ``RegimeTTLBlacklist`` keys quarantine entries by
     ``(fingerprint, regime_cluster, theta_key)`` with exponential backoff and
     exponential time-decay of failure strikes, preventing global permanent bans
     across workload shifts.
   - ``AtomicDoubleBufferConfig`` stages updates strictly into a back buffer and
     commits atomically ONLY at decode-step boundaries (``begin_decode_step()``
     / ``commit_staged_config()``), making mid-forward layer slot-table mismatch
     structurally impossible.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data Structures & Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateConfig:
    """Immutable routing candidate configuration explored by SafeOpt."""

    theta_key: str
    deltas: Tuple[float, ...]
    caps: Tuple[int, ...]
    rank0_scale: float = 0.70
    draft_len: int = 7
    metadata: Tuple[Tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.theta_key, str) or not self.theta_key.strip():
            raise ValueError("theta_key must be a non-empty string")
        if not self.deltas or len(self.deltas) != len(self.caps):
            raise ValueError("deltas and caps must be non-empty and equal length")
        for d in self.deltas:
            if not math.isfinite(float(d)) or float(d) < 0.0:
                raise ValueError(f"deltas must be finite and >= 0, got {d!r}")
        for c in self.caps:
            if isinstance(c, bool) or not isinstance(c, int) or c < 1:
                raise ValueError(f"caps must be positive ints, got {c!r}")
        if not (0.0 <= float(self.rank0_scale) <= 1.0):
            raise ValueError(f"rank0_scale must be in [0, 1], got {self.rank0_scale!r}")
        if isinstance(self.draft_len, bool) or not isinstance(self.draft_len, int) or not (1 <= self.draft_len <= 15):
            raise ValueError(f"draft_len must be an int in [1, 15], got {self.draft_len!r}")

    @property
    def n_layers(self) -> int:
        return len(self.deltas)

    @property
    def is_exact(self) -> bool:
        return all(float(d) == 0.0 for d in self.deltas)

    def feature_vector(self, base_caps: Optional[Sequence[int]] = None) -> np.ndarray:
        """Deterministic zero-anchored feature map phi(theta) with phi(exact) == 0.

        Features capture shallow/mid/deep penalty intensity, quadratic convexity,
        rank-0 protection pressure, and normalized slot reallocation magnitude.
        """
        d = np.asarray(self.deltas, dtype=np.float64)
        n = d.size
        q1 = max(1, n // 3)
        q2 = max(q1 + 1, (2 * n) // 3) if n >= 3 else n

        shallow_mean = float(np.mean(d[:q1]))
        mid_mean = float(np.mean(d[q1:q2])) if q2 > q1 else shallow_mean
        deep_mean = float(np.mean(d[q2:])) if n > q2 else mid_mean
        d_mean = float(np.mean(d))
        d_l2 = float(math.sqrt(np.mean(d * d)))
        d_max = float(np.max(d))

        if base_caps is not None and len(base_caps) == n:
            bc = np.asarray(base_caps, dtype=np.float64)
            cap_shift = float(np.mean(np.abs(np.asarray(self.caps, dtype=np.float64) - bc) / np.maximum(bc, 1.0)))
        else:
            cap_shift = 0.0

        # Penalty-weighted rank0 exposure: zero when deltas == 0
        rank0_exposure = d_mean * float(self.rank0_scale)
        return np.array(
            [
                shallow_mean,
                mid_mean,
                deep_mean,
                d_l2,
                d_max,
                shallow_mean * shallow_mean,
                d_l2 * d_l2,
                rank0_exposure,
                cap_shift,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SafeOptPosteriorEstimate:
    """Posterior prediction for one candidate config under SafeOpt."""

    theta_key: str
    mu_kl: float
    sigma_kl: float
    ucb_kl: float
    lcb_kl: float
    is_safe: bool
    beta_t: float
    mu_tps: float
    sigma_tps: float
    ucb_tps: float


@dataclass(frozen=True)
class ShadowProbeSample:
    """Result of one idle-window shadow-probe Bernoulli trial."""

    step: int
    nvme_idle: bool
    probed: bool
    p_probe: float
    raw_kl_grad: Optional[np.ndarray]
    ht_kl_grad: np.ndarray  # Unbiased Horvitz-Thompson estimate (0 if not probed)
    shadow_kl: Optional[float] = None


@dataclass(frozen=True)
class SPRTDecision:
    """State and stopping decision of the SPRT + Min-Token Replay Gate."""

    status: str  # "continue" | "promote" | "reject"
    n_tokens: int
    mean_kl: float
    std_kl: float
    llr: float
    upper_bound_reject: float
    lower_bound_promote: float
    min_tokens_met: bool
    ppl_increase: Optional[float] = None
    reason: str = ""


@dataclass(frozen=True)
class RuntimeConfigSnapshot:
    """Immutable decode-step snapshot shared atomically across all MoE layers."""

    revision: int
    step_id: int
    slot_table_version: int
    config: CandidateConfig
    regime_cluster: str
    fingerprint: str


@dataclass(frozen=True)
class SafeOptRSIConfig:
    """Unified configuration for the SafeOpt + Shadow-Probe RSI controller."""

    tau_kl: float = 0.015  # Hard KL safety ceiling (nats/token)
    beta_0: float = 2.0  # Base pessimistic confidence multiplier
    confidence_delta: float = 0.05  # Confidence level for time-varying beta_t
    kl_prior_lambda: float = 1.0  # Bayesian ridge precision prior on KL features
    kl_noise_std: float = 0.004  # Observation noise std on KL measurements
    tps_prior_lambda: float = 1.0  # Bayesian ridge precision prior on TPS gain
    tps_noise_std: float = 1.5  # Observation noise std on TPS measurements
    kernel: str = "linear_poly"  # "linear_poly" | "rbf"
    rbf_lengthscale: float = 0.35
    rbf_signal_std: float = 0.05
    p_probe: float = 0.015  # Async shadow-probe rate strictly in [0.01, 0.02]
    sprt_min_tokens: int = 2048  # Hard floor >= 2048 tokens before promote/reject
    sprt_max_tokens: int = 16384  # Truncated SPRT upper token cap
    sprt_alpha: float = 0.01  # Type-I error (false rejection of safe config)
    sprt_beta: float = 0.01  # Type-II error (false promotion of unsafe config)
    sprt_indifference_margin: float = 0.003  # tau_0 = tau_kl - margin, tau_1 = tau_kl + margin
    sprt_token_kl_std: float = 0.05  # Per-token KL dispersion scale for SPRT LLR
    max_ppl_increase: float = 0.02  # Optional fractional PPL ceiling during logit replay
    blacklist_base_ttl_steps: int = 512
    blacklist_backoff_factor: float = 2.0
    blacklist_max_ttl_steps: int = 8192
    blacklist_decay_half_life_steps: int = 2048

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau_kl) or self.tau_kl <= 0.0:
            raise ValueError(f"tau_kl must be finite and > 0, got {self.tau_kl!r}")
        if not math.isfinite(self.beta_0) or self.beta_0 <= 0.0:
            raise ValueError(f"beta_0 must be finite and > 0, got {self.beta_0!r}")
        if not (0.0 < self.confidence_delta < 1.0):
            raise ValueError(f"confidence_delta must be in (0, 1), got {self.confidence_delta!r}")
        if self.kernel not in ("linear_poly", "rbf"):
            raise ValueError(f"kernel must be 'linear_poly' or 'rbf', got {self.kernel!r}")
        if not (0.01 <= self.p_probe <= 0.02):
            raise ValueError(f"p_probe must lie in [0.01, 0.02] (1-2% async shadow-probe), got {self.p_probe!r}")
        if isinstance(self.sprt_min_tokens, bool) or self.sprt_min_tokens < 2048:
            raise ValueError(f"sprt_min_tokens must be >= 2048, got {self.sprt_min_tokens!r}")
        if self.sprt_max_tokens < self.sprt_min_tokens:
            raise ValueError("sprt_max_tokens must be >= sprt_min_tokens")
        if not (0.0 < self.sprt_alpha < 0.5 and 0.0 < self.sprt_beta < 0.5):
            raise ValueError("sprt_alpha and sprt_beta must lie in (0, 0.5)")
        if self.sprt_indifference_margin <= 0.0 or self.sprt_indifference_margin >= self.tau_kl:
            raise ValueError("sprt_indifference_margin must lie in (0, tau_kl)")
        if self.blacklist_base_ttl_steps < 1 or self.blacklist_max_ttl_steps < self.blacklist_base_ttl_steps:
            raise ValueError("Invalid blacklist TTL bounds")
        if self.blacklist_backoff_factor < 1.0:
            raise ValueError("blacklist_backoff_factor must be >= 1.0")
        if self.blacklist_decay_half_life_steps < 1:
            raise ValueError("blacklist_decay_half_life_steps must be >= 1")


# ---------------------------------------------------------------------------
# Gap (a): Pessimistic SafeOpt Safety Barrier (GP / Bayesian Linear Posterior)
# ---------------------------------------------------------------------------


class SafeOptKLPosterior:
    """Bayesian GP / regularized linear-feature posterior for KL and TPS.

    Enforces the pessimistic SafeOpt safety barrier:
        S_t = { theta : mu_kl(theta) + beta_t * sigma_kl(theta) <= tau_kl }.

    Exact zero-penalty routing (``phi(theta) == 0``) is anchored with exact
    ``mu_kl = 0.0, sigma_kl = 0.0``, guaranteeing ``S_t`` is always non-empty.
    """

    def __init__(
        self,
        cfg: SafeOptRSIConfig,
        feature_dim: int = 9,
        base_caps: Optional[Sequence[int]] = None,
    ) -> None:
        self.cfg = cfg
        self.feature_dim = int(feature_dim)
        self.base_caps = tuple(int(c) for c in base_caps) if base_caps is not None else None

        # Conjugate Bayesian linear-feature GP posterior for KL:
        # Prior w ~ N(0, (rbf_signal_std^2 / kl_prior_lambda) * I),
        # Likelihood y | w ~ N(phi^T w, kl_noise_std^2).
        self._kl_noise_var = float(cfg.kl_noise_std ** 2)
        self._tps_noise_var = float(cfg.tps_noise_std ** 2)
        kl_prior_prec = float(cfg.kl_prior_lambda) / max(float(cfg.rbf_signal_std ** 2), 1e-12)
        self._A_kl = np.eye(self.feature_dim, dtype=np.float64) * kl_prior_prec
        self._b_kl = np.zeros(self.feature_dim, dtype=np.float64)

        # Separate Bayesian linear posterior for throughput gain (with intercept)
        self._A_tps = np.eye(self.feature_dim + 1, dtype=np.float64) * float(cfg.tps_prior_lambda)
        self._b_tps = np.zeros(self.feature_dim + 1, dtype=np.float64)

        # Stored observations for optional RBF-kernel GP mode
        self._obs_X: List[np.ndarray] = []
        self._obs_kl: List[float] = []
        self._obs_tps: List[float] = []
        self.n_observations: int = 0

    def beta_t(self) -> float:
        """Time-varying pessimistic confidence radius beta_t."""
        t = max(1, self.n_observations)
        return float(self.cfg.beta_0 * math.sqrt(max(1.0, math.log(1.0 + t / self.cfg.confidence_delta))))

    def _phi(self, candidate: CandidateConfig) -> np.ndarray:
        return candidate.feature_vector(base_caps=self.base_caps)

    def _rbf_kernel(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        diff = x1[:, None, :] - x2[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
        ls2 = float(self.cfg.rbf_lengthscale ** 2)
        return float(self.cfg.rbf_signal_std ** 2) * np.exp(-0.5 * sq / max(ls2, 1e-12))

    def update(self, candidate: CandidateConfig, observed_kl: float, observed_tps: float) -> None:
        """Update KL and TPS posteriors with one verified observation."""
        kl_val = float(observed_kl)
        tps_val = float(observed_tps)
        if not (math.isfinite(kl_val) and kl_val >= 0.0 and math.isfinite(tps_val)):
            raise ValueError(f"Invalid observation kl={observed_kl!r}, tps={observed_tps!r}")

        phi = self._phi(candidate)
        if phi.size != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {phi.size}")

        inv_kl_var = 1.0 / max(self._kl_noise_var, 1e-12)
        self._A_kl += inv_kl_var * np.outer(phi, phi)
        self._b_kl += inv_kl_var * kl_val * phi

        phi_tps = np.concatenate([np.array([1.0], dtype=np.float64), phi])
        inv_tps_var = 1.0 / max(self._tps_noise_var, 1e-12)
        self._A_tps += inv_tps_var * np.outer(phi_tps, phi_tps)
        self._b_tps += inv_tps_var * tps_val * phi_tps

        self._obs_X.append(phi.copy())
        self._obs_kl.append(kl_val)
        self._obs_tps.append(tps_val)
        self.n_observations += 1

    def predict(self, candidate: CandidateConfig) -> SafeOptPosteriorEstimate:
        """Compute posterior (mu_kl, sigma_kl, ucb_kl) and TPS UCB for ``candidate``."""
        phi = self._phi(candidate)
        beta = self.beta_t()

        # Throughput posterior (linear Bayesian ridge with intercept)
        phi_tps = np.concatenate([np.array([1.0], dtype=np.float64), phi])
        w_tps = np.linalg.solve(self._A_tps, self._b_tps)
        v_tps = np.linalg.solve(self._A_tps, phi_tps)
        mu_tps = float(np.dot(phi_tps, w_tps))
        sigma_tps = float(math.sqrt(max(0.0, float(np.dot(phi_tps, v_tps)))))
        ucb_tps = mu_tps + beta * sigma_tps

        # Exact zero-penalty policy is analytically 0.0-ULP (KL == 0 with zero variance)
        if candidate.is_exact and float(np.linalg.norm(phi)) == 0.0:
            return SafeOptPosteriorEstimate(
                theta_key=candidate.theta_key,
                mu_kl=0.0,
                sigma_kl=0.0,
                ucb_kl=0.0,
                lcb_kl=0.0,
                is_safe=True,
                beta_t=beta,
                mu_tps=mu_tps,
                sigma_tps=sigma_tps,
                ucb_tps=ucb_tps,
            )

        if self.cfg.kernel == "rbf" and self._obs_X:
            # Anchor origin (0 -> KL=0) as a noiseless pseudo-observation
            X_obs = np.vstack([np.zeros((1, self.feature_dim), dtype=np.float64), np.asarray(self._obs_X)])
            y_obs = np.asarray([0.0] + self._obs_kl, dtype=np.float64)
            K = self._rbf_kernel(X_obs, X_obs)
            noise_diag = np.full(X_obs.shape[0], self._kl_noise_var, dtype=np.float64)
            noise_diag[0] = 1e-10
            K_reg = K + np.diag(noise_diag)
            k_star = self._rbf_kernel(phi[None, :], X_obs)[0]
            alpha = np.linalg.solve(K_reg, y_obs)
            v = np.linalg.solve(K_reg, k_star)
            mu_kl = max(0.0, float(np.dot(k_star, alpha)))
            k_ss = float(self.cfg.rbf_signal_std ** 2)
            sigma_kl = float(math.sqrt(max(0.0, k_ss - float(np.dot(k_star, v)))))
        elif self.cfg.kernel == "rbf":
            # Prior RBF GP conditioned only on exact origin (0 -> 0)
            origin = np.zeros((1, self.feature_dim), dtype=np.float64)
            k_ss = float(self.cfg.rbf_signal_std ** 2)
            k_0 = float(self._rbf_kernel(phi[None, :], origin)[0, 0])
            mu_kl = 0.0
            sigma_kl = float(math.sqrt(max(0.0, k_ss - (k_0 * k_0) / (k_ss + 1e-10))))
        else:
            # Exact conjugate Bayesian linear-feature GP posterior
            w_kl = np.linalg.solve(self._A_kl, self._b_kl)
            v_kl = np.linalg.solve(self._A_kl, phi)
            mu_kl = max(0.0, float(np.dot(phi, w_kl)))
            sigma_kl = float(math.sqrt(max(0.0, float(np.dot(phi, v_kl)))))

        ucb_kl = mu_kl + beta * sigma_kl
        lcb_kl = max(0.0, mu_kl - beta * sigma_kl)
        is_safe = ucb_kl <= float(self.cfg.tau_kl) + 1e-12
        return SafeOptPosteriorEstimate(
            theta_key=candidate.theta_key,
            mu_kl=mu_kl,
            sigma_kl=sigma_kl,
            ucb_kl=ucb_kl,
            lcb_kl=lcb_kl,
            is_safe=is_safe,
            beta_t=beta,
            mu_tps=mu_tps,
            sigma_tps=sigma_tps,
            ucb_tps=ucb_tps,
        )

    def certified_safe_set(
        self,
        candidates: Sequence[CandidateConfig],
    ) -> List[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]:
        """Return strictly those candidates satisfying mu_kl + beta_t * sigma_kl <= tau_kl."""
        safe: List[Tuple[CandidateConfig, SafeOptPosteriorEstimate]] = []
        for cand in candidates:
            est = self.predict(cand)
            if est.is_safe:
                safe.append((cand, est))
        return safe

    def select_safe_candidate(
        self,
        candidates: Sequence[CandidateConfig],
        *,
        blocked_keys: Optional[set[str]] = None,
        exploration_bonus: float = 0.25,
    ) -> Optional[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]:
        """Select the best certified-safe candidate maximizing safe TPS UCB + safe expansion.

        Never selects a candidate outside ``S_t`` or in ``blocked_keys``.
        """
        blocked = blocked_keys or set()
        safe = [
            (cand, est)
            for cand, est in self.certified_safe_set(candidates)
            if cand.theta_key not in blocked
        ]
        if not safe:
            return None

        # SafeOpt acquisition over certified safe set: prefer high throughput UCB
        # plus modest KL-uncertainty bonus (safe boundary expansion) while staying inside S_t.
        def _score(item: Tuple[CandidateConfig, SafeOptPosteriorEstimate]) -> Tuple[float, float, str]:
            cand, est = item
            acq = est.ucb_tps + float(exploration_bonus) * (est.sigma_kl / max(self.cfg.tau_kl, 1e-9))
            return (acq, -est.ucb_kl, cand.theta_key)

        return max(safe, key=_score)


# ---------------------------------------------------------------------------
# Gap (b): 1-2% Async Shadow-Probe Counterfactual Estimator
# ---------------------------------------------------------------------------


class AsyncShadowProbeEstimator:
    """1-2% idle-window shadow-probe Horvitz-Thompson counterfactual KL gradient estimator.

    On each idle NVMe window, fires an async shadow probe independently with
    probability ``p_probe in [0.01, 0.02]``. When probed, computes the exact
    counterfactual KL derivative ``K_L'(s_{L,t})`` and forms the unbiased
    Horvitz-Thompson estimator:

        g_hat_{L,t} = (I[probed_t] / p_probe) * K_L'(s_{L,t}),

    satisfying ``E[g_hat_{L,t}] = K_L'(s_{L,t})`` strictly on idle windows
    without censored-feedback bias.
    """

    def __init__(
        self,
        n_layers: int,
        p_probe: float = 0.015,
        seed: int = 2026,
    ) -> None:
        if isinstance(n_layers, bool) or n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers!r}")
        if not (0.01 <= float(p_probe) <= 0.02):
            raise ValueError(f"p_probe must lie in [0.01, 0.02], got {p_probe!r}")
        self.n_layers = int(n_layers)
        self.p_probe = float(p_probe)
        self._rng = np.random.default_rng(seed)

        self.idle_windows_seen: int = 0
        self.total_windows_seen: int = 0
        self.probes_executed: int = 0
        self._ht_sum: np.ndarray = np.zeros(self.n_layers, dtype=np.float64)
        self._ht_sq_sum: np.ndarray = np.zeros(self.n_layers, dtype=np.float64)
        self._shadow_kl_sum: float = 0.0

    @property
    def realized_probe_rate(self) -> float:
        if self.idle_windows_seen == 0:
            return 0.0
        return float(self.probes_executed) / float(self.idle_windows_seen)

    def mean_gradient_estimate(self) -> np.ndarray:
        """Unbiased Horvitz-Thompson running mean gradient across idle windows."""
        if self.idle_windows_seen == 0:
            return np.zeros(self.n_layers, dtype=np.float64)
        return self._ht_sum / float(self.idle_windows_seen)

    def gradient_standard_error(self) -> np.ndarray:
        """Empirical standard error of the Horvitz-Thompson running mean."""
        n = self.idle_windows_seen
        if n < 2:
            return np.full(self.n_layers, math.inf, dtype=np.float64)
        mean = self._ht_sum / float(n)
        var = np.maximum(0.0, (self._ht_sq_sum / float(n)) - mean * mean) * (float(n) / float(n - 1))
        return np.sqrt(var / float(n))

    def maybe_probe(
        self,
        step: int,
        nvme_idle: bool,
        counterfactual_grad_fn: Callable[[], Tuple[np.ndarray, float] | np.ndarray],
    ) -> ShadowProbeSample:
        """Conditionally run an async shadow probe at probability ``p_probe`` when NVMe is idle."""
        self.total_windows_seen += 1
        zeros = np.zeros(self.n_layers, dtype=np.float64)
        if not nvme_idle:
            return ShadowProbeSample(
                step=int(step),
                nvme_idle=False,
                probed=False,
                p_probe=self.p_probe,
                raw_kl_grad=None,
                ht_kl_grad=zeros,
                shadow_kl=None,
            )

        self.idle_windows_seen += 1
        probed = bool(self._rng.random() < self.p_probe)
        if not probed:
            return ShadowProbeSample(
                step=int(step),
                nvme_idle=True,
                probed=False,
                p_probe=self.p_probe,
                raw_kl_grad=None,
                ht_kl_grad=zeros,
                shadow_kl=None,
            )

        res = counterfactual_grad_fn()
        if isinstance(res, tuple):
            raw_grad_arr, shadow_kl = res
            shadow_kl_f: Optional[float] = float(shadow_kl)
        else:
            raw_grad_arr = res
            shadow_kl_f = None

        raw_grad = np.asarray(raw_grad_arr, dtype=np.float64).ravel()
        if raw_grad.size != self.n_layers or not np.all(np.isfinite(raw_grad)):
            raise ValueError(f"counterfactual_grad must be finite with shape ({self.n_layers},)")

        ht_grad = raw_grad / self.p_probe
        self.probes_executed += 1
        self._ht_sum += ht_grad
        self._ht_sq_sum += ht_grad * ht_grad
        if shadow_kl_f is not None and math.isfinite(shadow_kl_f):
            self._shadow_kl_sum += shadow_kl_f

        return ShadowProbeSample(
            step=int(step),
            nvme_idle=True,
            probed=True,
            p_probe=self.p_probe,
            raw_kl_grad=raw_grad,
            ht_kl_grad=ht_grad,
            shadow_kl=shadow_kl_f,
        )


# ---------------------------------------------------------------------------
# Gap (c): SPRT / Min-Token Replay Gate (>= 2,048 tokens)
# ---------------------------------------------------------------------------


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).copy()
    x -= np.max(x, axis=-1, keepdims=True)
    x -= np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
    return x


class SPRTReplayGate:
    """Sequential Probability Ratio Test + hard >=2,048-token replay gate.

    Tests:
      H0 (safe):   E[KL] <= tau_0 = tau_kl - margin
      H1 (unsafe): E[KL] >= tau_1 = tau_kl + margin

    Wald boundaries:
      A_reject  = log((1 - beta) / alpha)
      B_promote = log(beta / (1 - alpha))

    Guarantees:
      - Never promotes or rejects while ``n_tokens < min_tokens`` (with ``min_tokens >= 2048``).
      - Uses exact ``KL(exact || candidate)`` direction when streaming paired logits.
    """

    def __init__(self, cfg: SafeOptRSIConfig) -> None:
        self.cfg = cfg
        self.tau_0 = float(cfg.tau_kl - cfg.sprt_indifference_margin)
        self.tau_1 = float(cfg.tau_kl + cfg.sprt_indifference_margin)
        self.upper_bound_reject = float(math.log((1.0 - cfg.sprt_beta) / cfg.sprt_alpha))
        self.lower_bound_promote = float(math.log(cfg.sprt_beta / (1.0 - cfg.sprt_alpha)))

        self._n_tokens: int = 0
        self._sum_kl: float = 0.0
        self._sum_kl_sq: float = 0.0
        self._sum_nll_delta: float = 0.0
        self._has_nll: bool = False
        self._llr: float = 0.0

    def reset(self) -> None:
        self._n_tokens = 0
        self._sum_kl = 0.0
        self._sum_kl_sq = 0.0
        self._sum_nll_delta = 0.0
        self._has_nll = False
        self._llr = 0.0

    def observe_token_kls(self, token_kls: Sequence[float] | np.ndarray) -> SPRTDecision:
        """Stream a chunk of per-token KL(exact || candidate) values (in nats)."""
        arr = np.asarray(token_kls, dtype=np.float64).ravel()
        if arr.size == 0:
            return self.decision()
        if not np.all(np.isfinite(arr)) or np.any(arr < -1e-9):
            raise ValueError("token_kls must be finite and non-negative")
        arr = np.maximum(arr, 0.0)

        sigma2 = float(self.cfg.sprt_token_kl_std ** 2)
        midpoint = 0.5 * (self.tau_0 + self.tau_1)
        slope = (self.tau_1 - self.tau_0) / max(sigma2, 1e-12)

        self._n_tokens += int(arr.size)
        self._sum_kl += float(np.sum(arr))
        self._sum_kl_sq += float(np.sum(arr * arr))
        self._llr += float(slope * np.sum(arr - midpoint))
        return self.decision()

    def observe_logit_chunk(
        self,
        exact_logits: np.ndarray,
        candidate_logits: np.ndarray,
        labels: np.ndarray,
    ) -> SPRTDecision:
        """Stream paired full-vocabulary logits [T, V] and target labels [T]."""
        ex = np.asarray(exact_logits, dtype=np.float64)
        ca = np.asarray(candidate_logits, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64).ravel()
        if ex.ndim != 2 or ca.shape != ex.shape or y.size != ex.shape[0]:
            raise ValueError("Paired logits must have matching shape [T, V] and labels shape [T]")
        if not (np.all(np.isfinite(ex)) and np.all(np.isfinite(ca))):
            raise ValueError("Paired logits must be finite")
        if np.any(y < 0) or np.any(y >= ex.shape[1]):
            raise ValueError("Target labels out of vocabulary bounds")

        log_p = _log_softmax_f64(ex)
        log_q = _log_softmax_f64(ca)
        diff = log_p - log_q
        p = np.exp(log_p)
        tok_kls = np.maximum(0.0, np.einsum("ij,ij->i", p, diff))
        nll_delta = float(np.sum(diff[np.arange(y.size), y]))
        self._sum_nll_delta += nll_delta
        self._has_nll = True
        return self.observe_token_kls(tok_kls)

    def decision(self) -> SPRTDecision:
        """Evaluate current SPRT status enforcing the hard >=2,048 token floor."""
        n = self._n_tokens
        mean_kl = (self._sum_kl / float(n)) if n > 0 else 0.0
        if n > 1:
            var = max(0.0, (self._sum_kl_sq / float(n)) - mean_kl * mean_kl) * (float(n) / float(n - 1))
            std_kl = math.sqrt(var)
        else:
            std_kl = 0.0

        ppl_inc: Optional[float] = None
        if self._has_nll and n > 0:
            try:
                ppl_inc = float(math.expm1(self._sum_nll_delta / float(n)))
            except OverflowError:
                ppl_inc = math.inf

        min_met = n >= int(self.cfg.sprt_min_tokens)
        if not min_met:
            return SPRTDecision(
                status="continue",
                n_tokens=n,
                mean_kl=mean_kl,
                std_kl=std_kl,
                llr=self._llr,
                upper_bound_reject=self.upper_bound_reject,
                lower_bound_promote=self.lower_bound_promote,
                min_tokens_met=False,
                ppl_increase=ppl_inc,
                reason=f"min_tokens_not_met ({n} < {self.cfg.sprt_min_tokens})",
            )

        if ppl_inc is not None and ppl_inc > self.cfg.max_ppl_increase:
            return SPRTDecision(
                status="reject",
                n_tokens=n,
                mean_kl=mean_kl,
                std_kl=std_kl,
                llr=self._llr,
                upper_bound_reject=self.upper_bound_reject,
                lower_bound_promote=self.lower_bound_promote,
                min_tokens_met=True,
                ppl_increase=ppl_inc,
                reason="ppl_ceiling_exceeded",
            )

        if self._llr >= self.upper_bound_reject:
            return SPRTDecision(
                status="reject",
                n_tokens=n,
                mean_kl=mean_kl,
                std_kl=std_kl,
                llr=self._llr,
                upper_bound_reject=self.upper_bound_reject,
                lower_bound_promote=self.lower_bound_promote,
                min_tokens_met=True,
                ppl_increase=ppl_inc,
                reason="sprt_upper_reject_boundary",
            )

        if self._llr <= self.lower_bound_promote and mean_kl <= self.cfg.tau_kl:
            return SPRTDecision(
                status="promote",
                n_tokens=n,
                mean_kl=mean_kl,
                std_kl=std_kl,
                llr=self._llr,
                upper_bound_reject=self.upper_bound_reject,
                lower_bound_promote=self.lower_bound_promote,
                min_tokens_met=True,
                ppl_increase=ppl_inc,
                reason="sprt_lower_promote_boundary",
            )

        if n >= int(self.cfg.sprt_max_tokens):
            # Truncated SPRT conservative decision: require 99% normal UCB <= tau_kl
            se = std_kl / math.sqrt(float(n))
            if mean_kl + 2.326 * se <= self.cfg.tau_kl:
                status = "promote"
                reason = "truncated_sprt_safe_ucb"
            else:
                status = "reject"
                reason = "truncated_sprt_ucb_exceeds_tau"
            return SPRTDecision(
                status=status,
                n_tokens=n,
                mean_kl=mean_kl,
                std_kl=std_kl,
                llr=self._llr,
                upper_bound_reject=self.upper_bound_reject,
                lower_bound_promote=self.lower_bound_promote,
                min_tokens_met=True,
                ppl_increase=ppl_inc,
                reason=reason,
            )

        return SPRTDecision(
            status="continue",
            n_tokens=n,
            mean_kl=mean_kl,
            std_kl=std_kl,
            llr=self._llr,
            upper_bound_reject=self.upper_bound_reject,
            lower_bound_promote=self.lower_bound_promote,
            min_tokens_met=True,
            ppl_increase=ppl_inc,
            reason="sprt_indeterminate_continue",
        )


# ---------------------------------------------------------------------------
# Gap (d): Regime-Clustered TTL Blacklist + Atomic Double-Buffer Commit
# ---------------------------------------------------------------------------


@dataclass
class _BlacklistRecord:
    expires_step: int
    decayed_strikes: float
    last_failure_step: int
    last_ttl: int


class RegimeTTLBlacklist:
    """Quarantine table keyed by ``(fingerprint, regime_cluster, theta_key)`` with exponential TTL decay.

    Eliminates global permanent bans across workload regime shifts:
      - Failures in regime A never quarantine the config in regime B.
      - Repeated failures in the same regime back off exponentially up to ``max_ttl_steps``.
      - Failure strike count decays exponentially with half-life ``decay_half_life_steps``,
        so recovered configs are re-admitted cleanly after TTL expiration.
    """

    def __init__(
        self,
        base_ttl_steps: int = 512,
        backoff_factor: float = 2.0,
        max_ttl_steps: int = 8192,
        decay_half_life_steps: int = 2048,
    ) -> None:
        self.base_ttl_steps = int(base_ttl_steps)
        self.backoff_factor = float(backoff_factor)
        self.max_ttl_steps = int(max_ttl_steps)
        self.decay_half_life_steps = int(decay_half_life_steps)
        self._entries: Dict[Tuple[str, str, str], _BlacklistRecord] = {}

    def _effective_strikes(self, rec: _BlacklistRecord, step: int) -> float:
        dt = max(0, int(step) - rec.last_failure_step)
        decay = 0.5 ** (float(dt) / float(self.decay_half_life_steps))
        return rec.decayed_strikes * decay

    def record_failure(
        self,
        fingerprint: str,
        regime_cluster: str,
        theta_key: str,
        step: int,
    ) -> int:
        """Quarantine ``(fingerprint, regime_cluster, theta_key)`` and return assigned TTL steps."""
        key = (str(fingerprint), str(regime_cluster), str(theta_key))
        step_i = int(step)
        prev = self._entries.get(key)
        prev_strikes = self._effective_strikes(prev, step_i) if prev is not None else 0.0
        new_strikes = prev_strikes + 1.0
        exp_pow = max(0.0, new_strikes - 1.0)
        ttl = int(min(self.max_ttl_steps, round(self.base_ttl_steps * (self.backoff_factor ** exp_pow))))
        ttl = max(self.base_ttl_steps, ttl)
        self._entries[key] = _BlacklistRecord(
            expires_step=step_i + ttl,
            decayed_strikes=new_strikes,
            last_failure_step=step_i,
            last_ttl=ttl,
        )
        return ttl

    def is_blocked(
        self,
        fingerprint: str,
        regime_cluster: str,
        theta_key: str,
        step: int,
    ) -> bool:
        """Return True iff ``(fingerprint, regime_cluster, theta_key)`` is currently quarantined."""
        key = (str(fingerprint), str(regime_cluster), str(theta_key))
        rec = self._entries.get(key)
        if rec is None:
            return False
        if int(step) >= rec.expires_step:
            # Prune fully decayed expired entries
            if self._effective_strikes(rec, int(step)) < 0.05:
                del self._entries[key]
            return False
        return True

    def remaining_ttl(
        self,
        fingerprint: str,
        regime_cluster: str,
        theta_key: str,
        step: int,
    ) -> int:
        key = (str(fingerprint), str(regime_cluster), str(theta_key))
        rec = self._entries.get(key)
        if rec is None:
            return 0
        return max(0, rec.expires_step - int(step))

    def blocked_keys_for_regime(self, fingerprint: str, regime_cluster: str, step: int) -> set[str]:
        fp = str(fingerprint)
        rc = str(regime_cluster)
        step_i = int(step)
        return {
            theta_key
            for (k_fp, k_rc, theta_key), rec in self._entries.items()
            if k_fp == fp and k_rc == rc and step_i < rec.expires_step
        }


class AtomicDoubleBufferConfig:
    """Decode-step-boundary atomic double-buffer config manager.

    Invariant:
      - ``stage_config(...)`` writes ONLY to the back buffer.
      - ``commit_staged_config()`` refuses execution while inside an active decode
        forward pass (``in_decode_step == True``), preventing mid-forward layer
        slot-table mismatches.
      - ``begin_decode_step(step_id)`` atomically commits any staged back buffer
        before locking the step, returning one immutable ``RuntimeConfigSnapshot``
        that every layer ``0..N-1`` reads consistently throughout the forward pass.
    """

    def __init__(
        self,
        initial_config: CandidateConfig,
        *,
        fingerprint: str,
        regime_cluster: str = "default",
    ) -> None:
        self._lock = threading.Lock()
        self._revision: int = 0
        self._slot_table_version: int = 0
        self._step_id: int = 0
        self._in_decode_step: bool = False
        self._fingerprint = str(fingerprint)
        self._regime_cluster = str(regime_cluster)
        self._front = RuntimeConfigSnapshot(
            revision=0,
            step_id=0,
            slot_table_version=0,
            config=initial_config,
            regime_cluster=self._regime_cluster,
            fingerprint=self._fingerprint,
        )
        self._back: Optional[Tuple[CandidateConfig, str]] = None
        self._pinned_step_snapshot: Optional[RuntimeConfigSnapshot] = None

    @property
    def in_decode_step(self) -> bool:
        with self._lock:
            return self._in_decode_step

    @property
    def active_snapshot(self) -> RuntimeConfigSnapshot:
        with self._lock:
            return self._pinned_step_snapshot if self._pinned_step_snapshot is not None else self._front

    @property
    def has_staged_config(self) -> bool:
        with self._lock:
            return self._back is not None

    def stage_config(self, config: CandidateConfig, regime_cluster: Optional[str] = None) -> None:
        """Write candidate to the back buffer (safe to call mid-step; never mutates front)."""
        if not isinstance(config, CandidateConfig):
            raise TypeError("config must be a CandidateConfig")
        with self._lock:
            rc = self._regime_cluster if regime_cluster is None else str(regime_cluster)
            self._back = (config, rc)

    def commit_staged_config(self) -> bool:
        """Atomically swap back buffer -> front buffer strictly at a decode-step boundary."""
        with self._lock:
            if self._in_decode_step:
                raise RuntimeError(
                    "Cannot commit staged config mid-decode-step: wait until decode-step boundary"
                )
            if self._back is None:
                return False
            new_cfg, new_regime = self._back
            self._back = None
            caps_changed = new_cfg.caps != self._front.config.caps
            self._revision += 1
            if caps_changed:
                self._slot_table_version += 1
            self._regime_cluster = new_regime
            self._front = RuntimeConfigSnapshot(
                revision=self._revision,
                step_id=self._step_id,
                slot_table_version=self._slot_table_version,
                config=new_cfg,
                regime_cluster=self._regime_cluster,
                fingerprint=self._fingerprint,
            )
            return True

    def begin_decode_step(self, step_id: int) -> RuntimeConfigSnapshot:
        """Commit any staged config at the step boundary, then pin an immutable snapshot."""
        if isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 1:
            raise ValueError(f"step_id must be a positive int, got {step_id!r}")
        with self._lock:
            if self._in_decode_step:
                raise RuntimeError(
                    f"Previous decode step {self._step_id} was not ended before begin_decode_step({step_id})"
                )
            if step_id <= self._step_id:
                raise ValueError(f"step_id must strictly increase ({step_id} <= {self._step_id})")
            self._step_id = step_id
            if self._back is not None:
                new_cfg, new_regime = self._back
                self._back = None
                caps_changed = new_cfg.caps != self._front.config.caps
                self._revision += 1
                if caps_changed:
                    self._slot_table_version += 1
                self._regime_cluster = new_regime
                self._front = RuntimeConfigSnapshot(
                    revision=self._revision,
                    step_id=self._step_id,
                    slot_table_version=self._slot_table_version,
                    config=new_cfg,
                    regime_cluster=self._regime_cluster,
                    fingerprint=self._fingerprint,
                )
            else:
                self._front = replace(self._front, step_id=self._step_id)
            self._in_decode_step = True
            self._pinned_step_snapshot = self._front
            return self._pinned_step_snapshot

    def get_layer_config(self, layer_idx: int) -> Tuple[float, int, int, int]:
        """Return ``(delta_L, cap_L, revision, slot_table_version)`` from the pinned snapshot."""
        snap = self.active_snapshot
        if not (0 <= layer_idx < snap.config.n_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {snap.config.n_layers})")
        return (
            float(snap.config.deltas[layer_idx]),
            int(snap.config.caps[layer_idx]),
            snap.revision,
            snap.slot_table_version,
        )

    def end_decode_step(self, step_id: int) -> None:
        """Close the active decode step so the next boundary may commit staged updates."""
        with self._lock:
            if not self._in_decode_step or step_id != self._step_id:
                raise RuntimeError(
                    f"end_decode_step({step_id}) does not match active decode step {self._step_id}"
                )
            self._in_decode_step = False
            self._pinned_step_snapshot = None


# ---------------------------------------------------------------------------
# Unified SafeOpt + Shadow-Probe RSI Controller
# ---------------------------------------------------------------------------


class SafeOptRSIController:
    """Unified LuckyRoute v2 SafeOpt + 1-2% Async Shadow-Probe Online Controller."""

    def __init__(
        self,
        exact_config: CandidateConfig,
        cfg: SafeOptRSIConfig,
        *,
        fingerprint: str = "default-model-host",
        regime_cluster: str = "default",
        seed: int = 2026,
    ) -> None:
        if not exact_config.is_exact:
            raise ValueError("exact_config must have all-zero deltas (0.0-ULP safe anchor)")
        self.cfg = cfg
        self.exact_config = exact_config
        self.fingerprint = str(fingerprint)
        self.regime_cluster = str(regime_cluster)

        self.posterior = SafeOptKLPosterior(cfg, base_caps=exact_config.caps)
        self.shadow_probe = AsyncShadowProbeEstimator(
            n_layers=exact_config.n_layers,
            p_probe=cfg.p_probe,
            seed=seed,
        )
        self.blacklist = RegimeTTLBlacklist(
            base_ttl_steps=cfg.blacklist_base_ttl_steps,
            backoff_factor=cfg.blacklist_backoff_factor,
            max_ttl_steps=cfg.blacklist_max_ttl_steps,
            decay_half_life_steps=cfg.blacklist_decay_half_life_steps,
        )
        self.buffer = AtomicDoubleBufferConfig(
            exact_config,
            fingerprint=self.fingerprint,
            regime_cluster=self.regime_cluster,
        )
        self._active_step: int = 0
        self._pending_gate: Optional[Tuple[CandidateConfig, SPRTReplayGate]] = None
        self.promotions: int = 0
        self.rejections: int = 0
        self.rollbacks: int = 0

    def set_regime(self, regime_cluster: str) -> None:
        """Update current workload regime cluster without global ban leakage."""
        self.regime_cluster = str(regime_cluster)

    def begin_decode_step(self, step_id: int) -> RuntimeConfigSnapshot:
        self._active_step = int(step_id)
        return self.buffer.begin_decode_step(step_id)

    def end_decode_step(self, step_id: int) -> None:
        self.buffer.end_decode_step(step_id)

    def commit_staged_config(self) -> bool:
        return self.buffer.commit_staged_config()

    def propose_safe_candidate(
        self,
        candidates: Sequence[CandidateConfig],
        step: Optional[int] = None,
    ) -> Optional[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]:
        """Propose the highest-value candidate inside S_t excluding regime-blacklisted keys."""
        step_i = self._active_step if step is None else int(step)
        blocked = self.blacklist.blocked_keys_for_regime(self.fingerprint, self.regime_cluster, step_i)
        return self.posterior.select_safe_candidate(candidates, blocked_keys=blocked)

    def start_candidate_replay(self, candidate: CandidateConfig) -> SPRTReplayGate:
        """Start an SPRT (>= 2,048 token) verification replay for a SafeOpt-certified candidate."""
        est = self.posterior.predict(candidate)
        if not est.is_safe:
            raise ValueError(
                f"Candidate {candidate.theta_key!r} violates SafeOpt safety barrier "
                f"(ucb_kl={est.ucb_kl:.5f} > tau_kl={self.cfg.tau_kl:.5f})"
            )
        gate = SPRTReplayGate(self.cfg)
        self._pending_gate = (candidate, gate)
        return gate

    def feed_replay_tokens(
        self,
        token_kls: Sequence[float] | np.ndarray,
        *,
        measured_tps: float,
        step: Optional[int] = None,
    ) -> SPRTDecision:
        """Feed replay token KLs into active SPRT gate; stage into back buffer on promotion."""
        if self._pending_gate is None:
            raise RuntimeError("No active candidate replay; call start_candidate_replay first")
        candidate, gate = self._pending_gate
        dec = gate.observe_token_kls(token_kls)
        step_i = self._active_step if step is None else int(step)

        if dec.status == "promote":
            self.posterior.update(candidate, observed_kl=dec.mean_kl, observed_tps=measured_tps)
            self.buffer.stage_config(candidate, regime_cluster=self.regime_cluster)
            self.promotions += 1
            self._pending_gate = None
        elif dec.status == "reject":
            self.posterior.update(candidate, observed_kl=dec.mean_kl, observed_tps=measured_tps)
            self.blacklist.record_failure(self.fingerprint, self.regime_cluster, candidate.theta_key, step=step_i)
            self.rejections += 1
            self._pending_gate = None
        return dec

    def trigger_rollback(self, step: Optional[int] = None) -> int:
        """Blacklist current non-exact config for current regime and stage exact fallback."""
        step_i = self._active_step if step is None else int(step)
        cur_cfg = self.buffer.active_snapshot.config
        ttl = 0
        if not cur_cfg.is_exact:
            ttl = self.blacklist.record_failure(
                self.fingerprint, self.regime_cluster, cur_cfg.theta_key, step=step_i
            )
            self.buffer.stage_config(self.exact_config, regime_cluster=self.regime_cluster)
            self.rollbacks += 1
        return ttl


# ---------------------------------------------------------------------------
# Simulation Entrypoint: SafeOpt + Shadow-Probe + SPRT vs Unconstrained LinUCB
# ---------------------------------------------------------------------------


def simulate_safeopt_rsi(
    n_layers: int = 40,
    n_candidates: int = 24,
    n_rounds: int = 40,
    n_idle_windows: int = 4000,
    tau_kl: float = 0.015,
    p_probe: float = 0.015,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic CPU simulation comparing SafeOpt+Shadow-Probe+SPRT vs unconstrained LinUCB.

    Quantifies:
      1. Safety violation rate (fraction of selected trials with true KL > tau_kl).
      2. Best certified throughput gain achieved within ``tau_kl``.
      3. Horvitz-Thompson shadow-probe counterfactual gradient bias & realized probe rate.
      4. 256-token gate false-negative / false-decision rate vs 2,048-token SPRT gate.
    """
    rng = np.random.default_rng(seed)
    base_caps = tuple([192] * n_layers)
    exact = CandidateConfig(theta_key="exact_0", deltas=tuple([0.0] * n_layers), caps=base_caps)

    # Synthetic depth-tapered candidate ladder from safe (delta_scale=0.0..0.32) to unsafe (0.38..0.85)
    depth = np.linspace(0.0, 1.0, n_layers)
    taper = np.power(depth, 1.8)
    layer_sens = np.exp(-4.5 * depth)
    layer_sens = layer_sens / float(np.sum(layer_sens))

    candidates: List[CandidateConfig] = [exact]
    true_kl: Dict[str, float] = {"exact_0": 0.0}
    true_tps: Dict[str, float] = {"exact_0": 24.0}
    scales = np.linspace(0.04, 0.85, n_candidates - 1)
    for idx, sc in enumerate(scales, start=1):
        deltas = tuple(round(float(sc * t), 5) for t in taper)
        key = f"taper_{idx:02d}_s{sc:.2f}"
        candidates.append(CandidateConfig(theta_key=key, deltas=deltas, caps=base_caps))
        # Strictly convex true KL in penalty scale; crosses tau_kl=0.015 around sc ~= 0.36
        kl_v = float(0.115 * (sc ** 1.95))
        tps_v = float(24.0 + 26.0 * (1.0 - math.exp(-3.2 * sc)))
        true_kl[key] = kl_v
        true_tps[key] = tps_v

    cfg = SafeOptRSIConfig(
        tau_kl=tau_kl,
        beta_0=2.2,
        kl_noise_std=0.002,
        rbf_signal_std=0.06,
        p_probe=p_probe,
        sprt_min_tokens=2048,
        sprt_indifference_margin=0.0025,
        sprt_token_kl_std=0.030,
    )
    ctrl = SafeOptRSIController(exact, cfg, fingerprint="sim-dsv41", regime_cluster="coding", seed=seed)
    # Seed exact anchor + 2 conservative safe probes (standard SafeOpt initial safe seed set S_0)
    for seed_cand in candidates[:3]:
        ctrl.posterior.update(
            seed_cand,
            observed_kl=max(0.0, true_kl[seed_cand.theta_key] + float(rng.normal(0.0, 0.0003))),
            observed_tps=true_tps[seed_cand.theta_key] + float(rng.normal(0.0, 0.3)),
        )

    def _draw_token_kls(mean_kl: float, size: int, shape: float = 0.25) -> np.ndarray:
        """Right-skewed non-negative Gamma draws with exact expectation == mean_kl."""
        if mean_kl <= 0.0:
            return np.zeros(size, dtype=np.float64)
        return rng.gamma(shape=shape, scale=mean_kl / shape, size=size)

    safeopt_violations = 0
    safeopt_best_safe_tps = true_tps["exact_0"]
    step = 0
    for r in range(n_rounds):
        step += 1
        ctrl.begin_decode_step(step)
        prop = ctrl.propose_safe_candidate(candidates, step=step)
        if prop is not None:
            cand, _ = prop
            t_kl = true_kl[cand.theta_key]
            t_tps = true_tps[cand.theta_key]
            if t_kl > tau_kl:
                safeopt_violations += 1
            ctrl.start_candidate_replay(cand)
            # Stream 2048-token paired KL draws with exact expectation t_kl
            tok_draws = _draw_token_kls(t_kl, 2048, shape=0.40)
            dec = ctrl.feed_replay_tokens(tok_draws, measured_tps=t_tps + float(rng.normal(0.0, 0.3)), step=step)
            if dec.status == "continue":
                more = _draw_token_kls(t_kl, 2048, shape=0.40)
                dec = ctrl.feed_replay_tokens(more, measured_tps=t_tps, step=step)
            if dec.status == "promote" and t_kl <= tau_kl:
                safeopt_best_safe_tps = max(safeopt_best_safe_tps, t_tps)
        ctrl.end_decode_step(step)

    # Unconstrained LinUCB baseline (maximizes TPS UCB ignoring KL safety barrier)
    linucb_post = SafeOptKLPosterior(cfg, base_caps=base_caps)
    linucb_post.update(exact, 0.0, true_tps["exact_0"])
    linucb_violations = 0
    for _ in range(n_rounds):
        preds = [(c, linucb_post.predict(c)) for c in candidates]
        chosen, _ = max(preds, key=lambda x: x[1].ucb_tps)
        t_kl = true_kl[chosen.theta_key]
        t_tps = true_tps[chosen.theta_key]
        if t_kl > tau_kl:
            linucb_violations += 1
        linucb_post.update(
            chosen,
            observed_kl=max(0.0, t_kl + float(rng.normal(0.0, 0.001))),
            observed_tps=t_tps + float(rng.normal(0.0, 0.3)),
        )

    # Shadow-probe unbiased Horvitz-Thompson check over n_idle_windows
    true_grad = 0.08 * layer_sens * n_layers
    for w in range(n_idle_windows):
        ctrl.shadow_probe.maybe_probe(
            step=w + 1,
            nvme_idle=True,
            counterfactual_grad_fn=lambda: (true_grad + rng.normal(0.0, 0.002, size=n_layers), 0.008),
        )
    ht_mean = ctrl.shadow_probe.mean_gradient_estimate()
    ht_rel_err = float(np.linalg.norm(ht_mean - true_grad) / max(float(np.linalg.norm(true_grad)), 1e-12))

    # Compare 256-token naive gate vs >=2,048-token SPRT on a borderline safe config
    # (exact true mean KL = 0.0115 < tau_kl=0.015, right-skewed Gamma token KL)
    n_trials_gate = 200
    false_neg_256 = 0
    false_neg_sprt = 0
    borderline_kl = tau_kl - 0.0035
    for _ in range(n_trials_gate):
        draws_256 = _draw_token_kls(borderline_kl, 256, shape=0.12)
        if float(np.mean(draws_256)) > tau_kl:
            false_neg_256 += 1
        g = SPRTReplayGate(cfg)
        for _blk in range(6):
            d = g.observe_token_kls(_draw_token_kls(borderline_kl, 1024, shape=0.12))
            if d.status != "continue":
                break
        if d.status == "reject":
            false_neg_sprt += 1

    oracle_best_safe_tps = max(true_tps[c.theta_key] for c in candidates if true_kl[c.theta_key] <= tau_kl)
    return {
        "n_rounds": n_rounds,
        "tau_kl": tau_kl,
        "safeopt_violation_rate": safeopt_violations / float(n_rounds),
        "linucb_violation_rate": linucb_violations / float(n_rounds),
        "safeopt_best_safe_tps": round(safeopt_best_safe_tps, 3),
        "oracle_best_safe_tps": round(oracle_best_safe_tps, 3),
        "safeopt_tps_efficiency_pct": round(100.0 * safeopt_best_safe_tps / oracle_best_safe_tps, 2),
        "shadow_probe_realized_rate": round(ctrl.shadow_probe.realized_probe_rate, 5),
        "shadow_probe_ht_rel_l2_error": round(ht_rel_err, 4),
        "gate_256tok_false_reject_rate": round(false_neg_256 / float(n_trials_gate), 4),
        "gate_sprt_2048tok_false_reject_rate": round(false_neg_sprt / float(n_trials_gate), 4),
        "promotions": ctrl.promotions,
        "rejections": ctrl.rejections,
    }


__all__ = [
    "AsyncShadowProbeEstimator",
    "AtomicDoubleBufferConfig",
    "CandidateConfig",
    "RegimeTTLBlacklist",
    "RuntimeConfigSnapshot",
    "SPRTDecision",
    "SPRTReplayGate",
    "SafeOptKLPosterior",
    "SafeOptPosteriorEstimate",
    "SafeOptRSIConfig",
    "SafeOptRSIController",
    "ShadowProbeSample",
    "simulate_safeopt_rsi",
]
