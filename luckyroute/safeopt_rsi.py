"""LuckyRoute v2 Pillar A: 1-2% Async Shadow-Probe SafeOpt Online RSI Controller."""
from __future__ import annotations
import ctypes, math, threading
from collections import namedtuple
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from . import _fastcore

SafeOptPosteriorEstimate = namedtuple("SafeOptPosteriorEstimate", "theta_key mu_kl sigma_kl ucb_kl lcb_kl is_safe beta_t mu_tps sigma_tps ucb_tps")
ShadowProbeSample = namedtuple("ShadowProbeSample", "step nvme_idle probed p_probe raw_kl_grad ht_kl_grad shadow_kl", defaults=(None,))
SPRTDecision = namedtuple("SPRTDecision", "status n_tokens mean_kl std_kl llr upper_bound_reject lower_bound_promote min_tokens_met ppl_increase reason", defaults=(None, ""))
RuntimeConfigSnapshot = namedtuple("RuntimeConfigSnapshot", "revision step_id slot_table_version config regime_cluster fingerprint")

@dataclass(frozen=True)
class CandidateConfig:
    theta_key: str; deltas: Tuple[float, ...]; caps: Tuple[int, ...]; rank0_scale: float = 0.70; draft_len: int = 7; metadata: Tuple[Tuple[str, Any], ...] = ()
    def __post_init__(self) -> None:
        if not isinstance(self.theta_key, str) or not self.theta_key.strip() or not self.deltas or len(self.deltas) != len(self.caps): raise ValueError("Invalid theta_key, deltas, or caps shape")
        if any(not math.isfinite(float(d)) or float(d) < 0.0 for d in self.deltas): raise ValueError("deltas must be finite and >= 0")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in self.caps): raise ValueError("caps must be positive ints")
        if not (0.0 <= float(self.rank0_scale) <= 1.0) or isinstance(self.draft_len, bool) or not isinstance(self.draft_len, int) or not (1 <= self.draft_len <= 15): raise ValueError("Invalid rank0_scale or draft_len")
    @property
    def n_layers(self) -> int: return len(self.deltas)
    @property
    def is_exact(self) -> bool: return all(float(d) == 0.0 for d in self.deltas)
    def feature_vector(self, base_caps: Optional[Sequence[int]] = None) -> np.ndarray:
        d = np.asarray(self.deltas, dtype=np.float64); n = d.size; q1, q2 = max(1, n // 3), (max(2, (2 * n) // 3) if n >= 3 else n)
        s_m, m_m = float(np.mean(d[:q1])), (float(np.mean(d[q1:q2])) if q2 > q1 else float(np.mean(d[:q1])))
        d_m, d_l2 = (float(np.mean(d[q2:])) if n > q2 else m_m), float(math.sqrt(np.mean(d * d)))
        if base_caps is not None and len(base_caps) == n:
            bc = np.asarray(base_caps, dtype=np.float64); cap_shift = float(np.mean(np.abs(np.asarray(self.caps, dtype=np.float64) - bc) / np.maximum(bc, 1.0)))
        else: cap_shift = 0.0
        return np.array([s_m, m_m, d_m, d_l2, float(np.max(d)), s_m * s_m, d_l2 * d_l2, float(np.mean(d)) * float(self.rank0_scale), cap_shift], dtype=np.float64)

@dataclass(frozen=True)
class SafeOptRSIConfig:
    tau_kl: float = 0.015; beta_0: float = 2.0; confidence_delta: float = 0.05; kl_prior_lambda: float = 1.0; kl_noise_std: float = 0.004; tps_prior_lambda: float = 1.0; tps_noise_std: float = 1.5
    kernel: str = "linear_poly"; rbf_lengthscale: float = 0.35; rbf_signal_std: float = 0.05; p_probe: float = 0.015; sprt_min_tokens: int = 2048; sprt_max_tokens: int = 16384
    sprt_alpha: float = 0.01; sprt_beta: float = 0.01; sprt_indifference_margin: float = 0.003; sprt_token_kl_std: float = 0.05; max_ppl_increase: float = 0.02
    blacklist_base_ttl_steps: int = 512; blacklist_backoff_factor: float = 2.0; blacklist_max_ttl_steps: int = 8192; blacklist_decay_half_life_steps: int = 2048
    def __post_init__(self) -> None:
        for nm in ("tau_kl", "beta_0", "kl_prior_lambda", "kl_noise_std", "tps_prior_lambda", "tps_noise_std", "rbf_lengthscale", "rbf_signal_std", "sprt_token_kl_std"):
            v = float(getattr(self, nm))
            if not math.isfinite(v) or v <= 0.0: raise ValueError(f"{nm} must be finite and > 0, got {v!r}")
        if not (0.0 < self.confidence_delta < 1.0) or not math.isfinite(float(self.max_ppl_increase)) or float(self.max_ppl_increase) < 0.0: raise ValueError("Invalid confidence_delta or max_ppl_increase")
        if self.kernel not in ("linear_poly", "rbf") or not (0.01 <= self.p_probe <= 0.02): raise ValueError("Invalid kernel or p_probe")
        if isinstance(self.sprt_min_tokens, bool) or self.sprt_min_tokens < 2048 or self.sprt_max_tokens < self.sprt_min_tokens: raise ValueError("Require 2048 <= sprt_min_tokens <= sprt_max_tokens")
        if not (0.0 < self.sprt_alpha < 0.5 and 0.0 < self.sprt_beta < 0.5 and 0.0 < self.sprt_indifference_margin < self.tau_kl): raise ValueError("Invalid SPRT bounds")
        if self.blacklist_base_ttl_steps < 1 or self.blacklist_max_ttl_steps < self.blacklist_base_ttl_steps or self.blacklist_backoff_factor < 1.0 or self.blacklist_decay_half_life_steps < 1: raise ValueError("Invalid blacklist params")

class SafeOptKLPosterior:
    def __init__(self, cfg: SafeOptRSIConfig, feature_dim: int = 9, base_caps: Optional[Sequence[int]] = None) -> None:
        self.cfg, self.feature_dim = cfg, int(feature_dim); self.base_caps = tuple(int(c) for c in base_caps) if base_caps is not None else None
        self._kl_var, self._tps_var = float(cfg.kl_noise_std ** 2), float(cfg.tps_noise_std ** 2)
        self._A_kl, self._b_kl = np.eye(self.feature_dim) * (float(cfg.kl_prior_lambda) / float(cfg.rbf_signal_std ** 2)), np.zeros(self.feature_dim)
        self._A_tps, self._b_tps = np.eye(self.feature_dim + 1) * float(cfg.tps_prior_lambda), np.zeros(self.feature_dim + 1)
        self._obs_X: List[np.ndarray] = []; self._obs_kl: List[float] = []; self.n_observations = 0; self._lin_cache = self._rbf_cache = None
    def beta_t(self) -> float: return float(self.cfg.beta_0 * math.sqrt(max(1.0, math.log(1.0 + max(1, self.n_observations) / self.cfg.confidence_delta))))
    def _rbf(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        diff = x1[:, None, :] - x2[None, :, :]
        return float(self.cfg.rbf_signal_std ** 2) * np.exp(-0.5 * np.sum(diff * diff, axis=-1) / float(self.cfg.rbf_lengthscale ** 2))
    def _phi_matrix(self, candidates: Sequence[CandidateConfig]) -> np.ndarray: return np.ascontiguousarray(np.vstack([c.feature_vector(base_caps=self.base_caps) for c in candidates]), dtype=np.float64)
    def update(self, candidate: CandidateConfig, observed_kl: float, observed_tps: float) -> None:
        kl_v, tps_v = float(observed_kl), float(observed_tps)
        if not (math.isfinite(kl_v) and kl_v >= 0.0 and math.isfinite(tps_v)): raise ValueError("Invalid KL/TPS observation")
        phi = candidate.feature_vector(base_caps=self.base_caps); phi_t = np.concatenate(([1.0], phi))
        self._A_kl += np.outer(phi, phi) / self._kl_var; self._b_kl += (kl_v / self._kl_var) * phi
        self._A_tps += np.outer(phi_t, phi_t) / self._tps_var; self._b_tps += (tps_v / self._tps_var) * phi_t
        self._obs_X.append(phi); self._obs_kl.append(kl_v); self.n_observations += 1; self._lin_cache = self._rbf_cache = None
    def _lin_factor(self):
        n = self.n_observations
        if self._lin_cache is not None and self._lin_cache[0] == n: return self._lin_cache[1:]
        A_kl_inv = np.ascontiguousarray(np.linalg.inv(self._A_kl), dtype=np.float64); A_tps_inv = np.ascontiguousarray(np.linalg.inv(self._A_tps), dtype=np.float64)
        self._lin_cache = (n, A_kl_inv, np.ascontiguousarray(A_kl_inv @ self._b_kl, dtype=np.float64), A_tps_inv, np.ascontiguousarray(A_tps_inv @ self._b_tps, dtype=np.float64))
        return self._lin_cache[1:]
    def _rbf_factor(self):
        n = self.n_observations
        if self._rbf_cache is not None and self._rbf_cache[0] == n: return self._rbf_cache[1:]
        X_obs = np.vstack([np.zeros((1, self.feature_dim)), *self._obs_X]) if self._obs_X else np.zeros((1, self.feature_dim))
        noise = np.full(X_obs.shape[0], self._kl_var); noise[0] = 1e-10
        K_inv = np.linalg.inv(self._rbf(X_obs, X_obs) + np.diag(noise)); alpha = K_inv @ np.asarray([0.0] + self._obs_kl, dtype=np.float64)
        self._rbf_cache = (n, X_obs, alpha, K_inv); return self._rbf_cache[1:]
    def _predict_arrays(self, candidates: Sequence[CandidateConfig], *, phi: Optional[np.ndarray] = None, blocked_keys: Optional[set[str]] = None, exploration_bonus: float = 0.25):
        m = len(candidates); beta = self.beta_t(); tau_kl = float(self.cfg.tau_kl); sig2 = float(self.cfg.rbf_signal_std ** 2)
        Phi = self._phi_matrix(candidates) if phi is None else np.ascontiguousarray(phi, dtype=np.float64)
        A_kl_inv, w_kl, A_tps_inv, w_tps = self._lin_factor()
        exact_mask = np.array([1 if (c.is_exact and float(np.linalg.norm(Phi[i])) == 0.0) else 0 for i, c in enumerate(candidates)], dtype=np.uint8)
        lib = _fastcore.LIB
        if self.cfg.kernel != "rbf" and lib is not None and hasattr(lib, "fast_safeopt_predict_select"):
            blk = np.array([1 if (blocked_keys and c.theta_key in blocked_keys) else 0 for c in candidates], dtype=np.uint8)
            mu_kl = np.empty(m, dtype=np.float64); sig_kl = np.empty(m, dtype=np.float64); ucb_kl = np.empty(m, dtype=np.float64)
            mu_tps = np.empty(m, dtype=np.float64); sig_tps = np.empty(m, dtype=np.float64); ucb_tps = np.empty(m, dtype=np.float64); best_idx = ctypes.c_int32(-1)
            lib.fast_safeopt_predict_select(m, Phi.shape[1], Phi.ctypes.data, w_kl.ctypes.data, A_kl_inv.ctypes.data, w_tps.ctypes.data, A_tps_inv.ctypes.data, beta, tau_kl, float(exploration_bonus), blk.ctypes.data, exact_mask.ctypes.data, mu_kl.ctypes.data, sig_kl.ctypes.data, ucb_kl.ctypes.data, mu_tps.ctypes.data, sig_tps.ctypes.data, ucb_tps.ctypes.data, ctypes.byref(best_idx))
            return beta, tau_kl, mu_kl, sig_kl, ucb_kl, mu_tps, sig_tps, ucb_tps, int(best_idx.value)
        Phi_t = np.column_stack([np.ones(m, dtype=np.float64), Phi])
        mu_tps = Phi_t @ w_tps; sig_tps = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Phi_t, A_tps_inv, Phi_t))); ucb_tps = mu_tps + beta * sig_tps
        if self.cfg.kernel == "rbf":
            X_obs, alpha, K_inv = self._rbf_factor(); K_star = self._rbf(Phi, X_obs)
            mu_kl = np.maximum(0.0, K_star @ alpha); sig_kl = np.sqrt(np.maximum(0.0, sig2 - np.einsum("ij,jk,ik->i", K_star, K_inv, K_star)))
        else:
            mu_kl = np.maximum(0.0, Phi @ w_kl); sig_kl = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Phi, A_kl_inv, Phi)))
        if np.any(exact_mask): em = exact_mask.astype(bool); mu_kl[em] = 0.0; sig_kl[em] = 0.0
        ucb_kl = mu_kl + beta * sig_kl
        return beta, tau_kl, mu_kl, sig_kl, ucb_kl, mu_tps, sig_tps, ucb_tps, -1
    def predict_batch(self, candidates: Sequence[CandidateConfig], *, phi: Optional[np.ndarray] = None) -> List[SafeOptPosteriorEstimate]:
        if not candidates: return []
        beta, tau_kl, mu_kl, sig_kl, ucb_kl, mu_tps, sig_tps, ucb_tps, _ = self._predict_arrays(candidates, phi=phi)
        lcb_kl = np.maximum(0.0, mu_kl - beta * sig_kl); safe_mask = ucb_kl <= tau_kl + 1e-12
        return [SafeOptPosteriorEstimate(c.theta_key, float(mu_kl[i]), float(sig_kl[i]), float(ucb_kl[i]), float(lcb_kl[i]), bool(safe_mask[i]), beta, float(mu_tps[i]), float(sig_tps[i]), float(ucb_tps[i])) for i, c in enumerate(candidates)]
    def predict(self, candidate: CandidateConfig) -> SafeOptPosteriorEstimate: return self.predict_batch([candidate])[0]
    def certified_safe_set(self, candidates: Sequence[CandidateConfig]) -> List[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]: return [(c, e) for c, e in zip(candidates, self.predict_batch(candidates)) if e.is_safe]
    def select_safe_candidate(self, candidates: Sequence[CandidateConfig], *, blocked_keys: Optional[set[str]] = None, exploration_bonus: float = 0.25) -> Optional[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]:
        if not candidates: return None
        blocked = blocked_keys or set()
        beta, tau_kl, mu_kl, sig_kl, ucb_kl, mu_tps, sig_tps, ucb_tps, best_idx = self._predict_arrays(candidates, blocked_keys=blocked, exploration_bonus=exploration_bonus)
        if best_idx >= 0:
            c, i = candidates[best_idx], best_idx; lcb = max(0.0, float(mu_kl[i]) - beta * float(sig_kl[i]))
            return c, SafeOptPosteriorEstimate(c.theta_key, float(mu_kl[i]), float(sig_kl[i]), float(ucb_kl[i]), lcb, True, beta, float(mu_tps[i]), float(sig_tps[i]), float(ucb_tps[i]))
        safe = [(c, SafeOptPosteriorEstimate(c.theta_key, float(mu_kl[i]), float(sig_kl[i]), float(ucb_kl[i]), max(0.0, float(mu_kl[i]) - beta * float(sig_kl[i])), True, beta, float(mu_tps[i]), float(sig_tps[i]), float(ucb_tps[i]))) for i, c in enumerate(candidates) if float(ucb_kl[i]) <= tau_kl + 1e-12 and c.theta_key not in blocked]
        return max(safe, key=lambda it: (it[1].ucb_tps + exploration_bonus * (it[1].sigma_kl / self.cfg.tau_kl), -it[1].ucb_kl, it[0].theta_key)) if safe else None

class AsyncShadowProbeEstimator:
    def __init__(self, n_layers: int, p_probe: float = 0.015, seed: int = 2026) -> None:
        if isinstance(n_layers, bool) or n_layers < 1 or not (0.01 <= float(p_probe) <= 0.02): raise ValueError("Invalid n_layers or p_probe")
        self.n_layers, self.p_probe, self._rng = int(n_layers), float(p_probe), np.random.default_rng(seed)
        self.idle_windows_seen = self.total_windows_seen = self.probes_executed = 0; self._ht_sum = np.zeros(self.n_layers); self._ht_sq_sum = np.zeros(self.n_layers)
    @property
    def realized_probe_rate(self) -> float: return (self.probes_executed / float(self.idle_windows_seen)) if self.idle_windows_seen else 0.0
    def mean_gradient_estimate(self) -> np.ndarray: return (self._ht_sum / float(self.idle_windows_seen)) if self.idle_windows_seen else np.zeros(self.n_layers)
    def gradient_standard_error(self) -> np.ndarray:
        n = self.idle_windows_seen
        return np.full(self.n_layers, math.inf) if n < 2 else np.sqrt(np.maximum(0.0, (self._ht_sq_sum / float(n)) - (self._ht_sum / float(n)) ** 2) / float(n - 1))
    def maybe_probe(self, step: int, nvme_idle: bool, counterfactual_grad_fn: Callable[[], Tuple[np.ndarray, float] | np.ndarray]) -> ShadowProbeSample:
        self.total_windows_seen += 1; zeros = np.zeros(self.n_layers)
        if not nvme_idle: return ShadowProbeSample(int(step), False, False, self.p_probe, None, zeros)
        self.idle_windows_seen += 1
        if not bool(self._rng.random() < self.p_probe): return ShadowProbeSample(int(step), True, False, self.p_probe, None, zeros)
        res = counterfactual_grad_fn(); raw_arr, shadow_kl = (res[0], float(res[1])) if isinstance(res, tuple) else (res, None)
        raw = np.asarray(raw_arr, dtype=np.float64).ravel()
        if raw.size != self.n_layers or not np.all(np.isfinite(raw)): raise ValueError("Invalid counterfactual_grad")
        ht = raw / self.p_probe; self.probes_executed += 1; self._ht_sum += ht; self._ht_sq_sum += ht * ht
        return ShadowProbeSample(int(step), True, True, self.p_probe, raw, ht, shadow_kl)

class SPRTReplayGate:
    def __init__(self, cfg: SafeOptRSIConfig) -> None:
        self.cfg = cfg; self.tau_0, self.tau_1 = float(cfg.tau_kl - cfg.sprt_indifference_margin), float(cfg.tau_kl + cfg.sprt_indifference_margin)
        self.upper_bound_reject = float(math.log((1.0 - cfg.sprt_beta) / cfg.sprt_alpha)); self.lower_bound_promote = float(math.log(cfg.sprt_beta / (1.0 - cfg.sprt_alpha))); self.reset()
    def reset(self) -> None: self._n_tokens = self._n_logit_tokens = 0; self._sum_kl = self._sum_kl_sq = self._sum_nll_delta = self._llr = 0.0
    def observe_token_kls(self, token_kls: Sequence[float] | np.ndarray) -> SPRTDecision:
        arr = np.asarray(token_kls, dtype=np.float64).ravel()
        if arr.size == 0: return self.decision()
        if not np.all(np.isfinite(arr)) or np.any(arr < -1e-9): raise ValueError("token_kls must be finite and >= 0")
        arr = np.maximum(arr, 0.0); n_add = int(arr.size); lib = _fastcore.LIB
        if lib is not None and hasattr(lib, "fast_sprt_observe_kls"):
            c_arr = np.ascontiguousarray(arr, dtype=np.float64)
            n_t, s_kl, s_sq, llr = ctypes.c_double(float(self._n_tokens)), ctypes.c_double(float(self._sum_kl)), ctypes.c_double(float(self._sum_kl_sq)), ctypes.c_double(float(self._llr))
            coeff = float((self.tau_1 - self.tau_0) / float(self.cfg.sprt_token_kl_std ** 2)); mid = 0.5 * (self.tau_0 + self.tau_1)
            lib.fast_sprt_observe_kls(n_add, c_arr.ctypes.data, coeff, mid, ctypes.byref(n_t), ctypes.byref(s_kl), ctypes.byref(s_sq), ctypes.byref(llr))
            self._n_tokens, self._sum_kl, self._sum_kl_sq, self._llr = int(n_t.value), float(s_kl.value), float(s_sq.value), float(llr.value)
        else:
            self._n_tokens += n_add; self._sum_kl += float(np.sum(arr)); self._sum_kl_sq += float(np.sum(arr * arr))
            self._llr += float(((self.tau_1 - self.tau_0) / float(self.cfg.sprt_token_kl_std ** 2)) * np.sum(arr - 0.5 * (self.tau_0 + self.tau_1)))
        return self.decision()
    def observe_logit_chunk(self, exact_logits: np.ndarray, candidate_logits: np.ndarray, labels: np.ndarray) -> SPRTDecision:
        ex, ca, y = np.asarray(exact_logits, dtype=np.float64), np.asarray(candidate_logits, dtype=np.float64), np.asarray(labels, dtype=np.int64).ravel()
        if ex.ndim != 2 or ca.shape != ex.shape or y.size != ex.shape[0] or not (np.all(np.isfinite(ex)) and np.all(np.isfinite(ca))) or np.any(y < 0) or np.any(y >= ex.shape[1]): raise ValueError("Invalid logits/labels")
        lsm = lambda m: (m - np.max(m, axis=-1, keepdims=True)) - np.log(np.sum(np.exp(m - np.max(m, axis=-1, keepdims=True)), axis=-1, keepdims=True))
        lp, lq = lsm(ex), lsm(ca); diff = lp - lq; self._n_logit_tokens += int(y.size); self._sum_nll_delta += float(np.sum(diff[np.arange(y.size), y]))
        return self.observe_token_kls(np.maximum(0.0, np.einsum("ij,ij->i", np.exp(lp), diff)))
    def decision(self) -> SPRTDecision:
        n = self._n_tokens; mean_kl = (self._sum_kl / float(n)) if n else 0.0
        std_kl = math.sqrt(max(0.0, (self._sum_kl_sq / float(n) - mean_kl * mean_kl) * (n / float(n - 1)))) if n > 1 else 0.0
        ppl_inc = float(math.expm1(self._sum_nll_delta / float(self._n_logit_tokens))) if self._n_logit_tokens > 0 else None; min_met = n >= int(self.cfg.sprt_min_tokens)
        if not min_met: status, reason = "continue", f"min_tokens_not_met ({n} < {self.cfg.sprt_min_tokens})"
        elif ppl_inc is not None and ppl_inc > self.cfg.max_ppl_increase: status, reason = "reject", "ppl_ceiling_exceeded"
        elif self._llr >= self.upper_bound_reject: status, reason = "reject", "sprt_upper_reject_boundary"
        elif self._llr <= self.lower_bound_promote and mean_kl <= self.cfg.tau_kl: status, reason = "promote", "sprt_lower_promote_boundary"
        elif n >= int(self.cfg.sprt_max_tokens): status, reason = ("promote", "truncated_sprt_safe_ucb") if (mean_kl + 2.326 * (std_kl / math.sqrt(float(n))) <= self.cfg.tau_kl) else ("reject", "truncated_sprt_ucb_exceeds_tau")
        else: status, reason = "continue", "sprt_indeterminate_continue"
        return SPRTDecision(status, n, mean_kl, std_kl, self._llr, self.upper_bound_reject, self.lower_bound_promote, min_met, ppl_inc, reason)

class RegimeTTLBlacklist:
    def __init__(self, base_ttl_steps: int = 512, backoff_factor: float = 2.0, max_ttl_steps: int = 8192, decay_half_life_steps: int = 2048) -> None:
        self.base_ttl_steps, self.backoff_factor, self.max_ttl_steps, self.decay_half_life_steps = int(base_ttl_steps), float(backoff_factor), int(max_ttl_steps), int(decay_half_life_steps)
        self._entries: Dict[Tuple[str, str, str], Tuple[int, float, int]] = {}
    def _decayed(self, strikes: float, last_step: int, step: int) -> float: return strikes * (0.5 ** (max(0, int(step) - last_step) / float(self.decay_half_life_steps)))
    def record_failure(self, fingerprint: str, regime_cluster: str, theta_key: str, step: int) -> int:
        key, step_i = (str(fingerprint), str(regime_cluster), str(theta_key)), int(step); prev = self._entries.get(key)
        strikes = (self._decayed(prev[1], prev[2], step_i) if prev is not None else 0.0) + 1.0
        ttl = max(self.base_ttl_steps, int(min(self.max_ttl_steps, round(self.base_ttl_steps * (self.backoff_factor ** max(0.0, strikes - 1.0))))))
        self._entries[key] = (step_i + ttl, strikes, step_i); return ttl
    def is_blocked(self, fingerprint: str, regime_cluster: str, theta_key: str, step: int) -> bool:
        key, step_i = (str(fingerprint), str(regime_cluster), str(theta_key)), int(step); rec = self._entries.get(key)
        if rec is None: return False
        if step_i >= rec[0]:
            if self._decayed(rec[1], rec[2], step_i) < 0.05: del self._entries[key]
            return False
        return True
    def blocked_keys_for_regime(self, fingerprint: str, regime_cluster: str, step: int) -> set[str]:
        fp, rc, step_i = str(fingerprint), str(regime_cluster), int(step)
        return {tk for (k_fp, k_rc, tk), rec in self._entries.items() if k_fp == fp and k_rc == rc and step_i < rec[0]}

class AtomicDoubleBufferConfig:
    def __init__(self, initial_config: CandidateConfig, *, fingerprint: str, regime_cluster: str = "default") -> None:
        self._lock, self._in_decode_step = threading.Lock(), False; self._revision = self._slot_table_version = self._step_id = 0
        self._fingerprint, self._regime_cluster = str(fingerprint), str(regime_cluster)
        self._front = RuntimeConfigSnapshot(0, 0, 0, initial_config, self._regime_cluster, self._fingerprint); self._back = self._pinned = None
    @property
    def active_snapshot(self) -> RuntimeConfigSnapshot:
        with self._lock: return self._pinned if self._pinned is not None else self._front
    @property
    def has_staged_config(self) -> bool:
        with self._lock: return self._back is not None
    def stage_config(self, config: CandidateConfig, regime_cluster: Optional[str] = None) -> None:
        if not isinstance(config, CandidateConfig): raise TypeError("config must be a CandidateConfig")
        with self._lock: self._back = (config, self._regime_cluster if regime_cluster is None else str(regime_cluster))
    def _swap_locked(self) -> bool:
        if self._back is None: return False
        new_cfg, new_rc = self._back; self._back = None; self._revision += 1; self._slot_table_version += int(new_cfg.caps != self._front.config.caps); self._regime_cluster = new_rc
        self._front = RuntimeConfigSnapshot(self._revision, self._step_id, self._slot_table_version, new_cfg, new_rc, self._fingerprint); return True
    def commit_staged_config(self) -> bool:
        with self._lock:
            if self._in_decode_step: raise RuntimeError("Cannot commit staged config mid-decode-step: wait for step boundary")
            return self._swap_locked()
    def begin_decode_step(self, step_id: int) -> RuntimeConfigSnapshot:
        if isinstance(step_id, bool) or not isinstance(step_id, int) or step_id < 1: raise ValueError("step_id must be a positive int")
        with self._lock:
            if self._in_decode_step or step_id <= self._step_id: raise RuntimeError("Active step not ended or non-monotonic step_id")
            self._step_id = step_id
            if not self._swap_locked(): self._front = self._front._replace(step_id=self._step_id)
            self._in_decode_step, self._pinned = True, self._front; return self._pinned
    def get_layer_config(self, layer_idx: int) -> Tuple[float, int, int, int]:
        s = self.active_snapshot; return float(s.config.deltas[layer_idx]), int(s.config.caps[layer_idx]), s.revision, s.slot_table_version
    def end_decode_step(self, step_id: int) -> None:
        with self._lock:
            if not self._in_decode_step or step_id != self._step_id: raise RuntimeError(f"end_decode_step({step_id}) mismatch with active step {self._step_id}")
            self._in_decode_step, self._pinned = False, None

class SafeOptRSIController:
    def __init__(self, exact_config: CandidateConfig, cfg: SafeOptRSIConfig, *, fingerprint: str = "default-model-host", regime_cluster: str = "default", seed: int = 2026) -> None:
        if not exact_config.is_exact: raise ValueError("exact_config must have all-zero deltas")
        self.cfg, self.exact_config, self.fingerprint, self.regime_cluster = cfg, exact_config, str(fingerprint), str(regime_cluster)
        self.posterior = SafeOptKLPosterior(cfg, base_caps=exact_config.caps); self.shadow_probe = AsyncShadowProbeEstimator(exact_config.n_layers, p_probe=cfg.p_probe, seed=seed)
        self.blacklist = RegimeTTLBlacklist(cfg.blacklist_base_ttl_steps, cfg.blacklist_backoff_factor, cfg.blacklist_max_ttl_steps, cfg.blacklist_decay_half_life_steps)
        self.buffer = AtomicDoubleBufferConfig(exact_config, fingerprint=self.fingerprint, regime_cluster=self.regime_cluster)
        self._active_step = self.promotions = self.rejections = self.rollbacks = self.shadow_posterior_updates = 0; self._pending_gate = None; self._cand_phi_cache = None
        self.last_counterfactual_grad = np.zeros(exact_config.n_layers)
    def set_regime(self, regime_cluster: str) -> None: self.regime_cluster = str(regime_cluster)
    def end_decode_step(self, step_id: int) -> None: self.buffer.end_decode_step(step_id)
    def commit_staged_config(self) -> bool: return self.buffer.commit_staged_config()
    def begin_decode_step(self, step_id: int) -> RuntimeConfigSnapshot: self._active_step = int(step_id); return self.buffer.begin_decode_step(step_id)
    def step_shadow_probe(self, *, nvme_idle: bool, counterfactual_grad_fn: Callable[[], Tuple[np.ndarray, float] | np.ndarray], observed_tps: Optional[float] = None, step: Optional[int] = None) -> ShadowProbeSample:
        sample = self.shadow_probe.maybe_probe(self._active_step if step is None else int(step), nvme_idle, counterfactual_grad_fn); self.last_counterfactual_grad = self.shadow_probe.mean_gradient_estimate()
        if sample.probed and sample.shadow_kl is not None:
            active = self.buffer.active_snapshot.config; self.posterior.update(active, sample.shadow_kl, float(observed_tps) if observed_tps is not None else self.posterior.predict(active).mu_tps); self.shadow_posterior_updates += 1
        return sample
    def _cached_phi(self, candidates: Sequence[CandidateConfig]) -> np.ndarray:
        key = tuple(c.theta_key for c in candidates)
        if self._cand_phi_cache is not None and self._cand_phi_cache[0] == key: return self._cand_phi_cache[1]
        phi = self.posterior._phi_matrix(candidates); self._cand_phi_cache = (key, phi); return phi
    def propose_safe_candidate(self, candidates: Sequence[CandidateConfig], step: Optional[int] = None) -> Optional[Tuple[CandidateConfig, SafeOptPosteriorEstimate]]:
        if not candidates: return None
        blocked = self.blacklist.blocked_keys_for_regime(self.fingerprint, self.regime_cluster, self._active_step if step is None else int(step))
        phi = self._cached_phi(candidates); ests = self.posterior.predict_batch(candidates, phi=phi)
        best = None
        for c, e in zip(candidates, ests):
            if e.is_safe and c.theta_key not in blocked:
                sc = (e.ucb_tps + 0.25 * (e.sigma_kl / self.cfg.tau_kl), -e.ucb_kl, c.theta_key)
                if best is None or sc > best[0]: best = (sc, c, e)
        return (best[1], best[2]) if best is not None else None
    def start_candidate_replay(self, candidate: CandidateConfig) -> SPRTReplayGate:
        est = self.posterior.predict(candidate)
        if not est.is_safe: raise ValueError(f"Candidate {candidate.theta_key!r} violates SafeOpt safety barrier ({est.ucb_kl:.5f} > {self.cfg.tau_kl:.5f})")
        gate = SPRTReplayGate(self.cfg); self._pending_gate = (candidate, gate); return gate
    def feed_replay_tokens(self, token_kls: Sequence[float] | np.ndarray, *, measured_tps: float, step: Optional[int] = None) -> SPRTDecision:
        if self._pending_gate is None: raise RuntimeError("No active candidate replay")
        cand, gate = self._pending_gate; dec = gate.observe_token_kls(token_kls)
        if dec.status in ("promote", "reject"):
            self.posterior.update(cand, dec.mean_kl, measured_tps)
            if dec.status == "promote": self.buffer.stage_config(cand, regime_cluster=self.regime_cluster); self.promotions += 1
            else: self.blacklist.record_failure(self.fingerprint, self.regime_cluster, cand.theta_key, self._active_step if step is None else int(step)); self.rejections += 1
            self._pending_gate = None
        return dec
    def trigger_rollback(self, step: Optional[int] = None) -> int:
        cur = self.buffer.active_snapshot.config
        if cur.is_exact: return 0
        ttl = self.blacklist.record_failure(self.fingerprint, self.regime_cluster, cur.theta_key, self._active_step if step is None else int(step))
        self.buffer.stage_config(self.exact_config, regime_cluster=self.regime_cluster); self.rollbacks += 1; return ttl

def simulate_safeopt_rsi(n_layers: int = 40, n_candidates: int = 24, n_rounds: int = 40, n_idle_windows: int = 4000, tau_kl: float = 0.015, p_probe: float = 0.015, seed: int = 42) -> Dict[str, Any]:
    rng, base_caps = np.random.default_rng(seed), tuple([192] * n_layers)
    exact, depth = CandidateConfig("exact_0", tuple([0.0] * n_layers), base_caps), np.linspace(0.0, 1.0, n_layers)
    taper, sens = np.power(depth, 1.8), np.exp(-4.5 * depth) / float(np.sum(np.exp(-4.5 * depth)))
    scales = [0.0] + list(np.linspace(0.04, 0.85, n_candidates - 1))
    cands = [exact] + [CandidateConfig(f"taper_{i:02d}_s{sc:.2f}", tuple(round(float(sc * t), 5) for t in taper), base_caps) for i, sc in enumerate(scales[1:], 1)]
    true_kl = {c.theta_key: float(0.115 * (s ** 1.95)) for c, s in zip(cands, scales)}; true_tps = {c.theta_key: float(24.0 + 26.0 * (1.0 - math.exp(-3.2 * s))) for c, s in zip(cands, scales)}
    cfg = SafeOptRSIConfig(tau_kl=tau_kl, beta_0=2.2, kl_noise_std=0.002, rbf_signal_std=0.06, p_probe=p_probe, sprt_min_tokens=2048, sprt_indifference_margin=0.0025, sprt_token_kl_std=0.030)
    ctrl = SafeOptRSIController(exact, cfg, fingerprint="sim-dsv41", regime_cluster="coding", seed=seed)
    for sc_cand in cands[:3]: ctrl.posterior.update(sc_cand, max(0.0, true_kl[sc_cand.theta_key] + float(rng.normal(0.0, 0.0003))), true_tps[sc_cand.theta_key] + float(rng.normal(0.0, 0.3)))
    gkl = lambda mv, sz, sh: np.zeros(sz) if mv <= 0.0 else rng.gamma(sh, mv / sh, size=sz)
    safe_viol, best_tps = 0, true_tps["exact_0"]
    for step in range(1, n_rounds + 1):
        ctrl.begin_decode_step(step)
        if (prop := ctrl.propose_safe_candidate(cands, step=step)) is not None:
            cand = prop[0]; t_kl, t_tps = true_kl[cand.theta_key], true_tps[cand.theta_key]; safe_viol += int(t_kl > tau_kl); ctrl.start_candidate_replay(cand)
            dec = ctrl.feed_replay_tokens(gkl(t_kl, 2048, 0.40), measured_tps=t_tps + float(rng.normal(0.0, 0.3)), step=step)
            if dec.status == "continue": dec = ctrl.feed_replay_tokens(gkl(t_kl, 2048, 0.40), measured_tps=t_tps, step=step)
            if dec.status == "promote" and t_kl <= tau_kl: best_tps = max(best_tps, t_tps)
        ctrl.end_decode_step(step)
    lin_post, lin_viol = SafeOptKLPosterior(cfg, base_caps=base_caps), 0; lin_post.update(exact, 0.0, true_tps["exact_0"])
    lin_phi = lin_post._phi_matrix(cands)
    for _ in range(n_rounds):
        ests = lin_post.predict_batch(cands, phi=lin_phi); chosen = max(zip(cands, ests), key=lambda it: it[1].ucb_tps)[0]; lin_viol += int(true_kl[chosen.theta_key] > tau_kl)
        lin_post.update(chosen, max(0.0, true_kl[chosen.theta_key] + float(rng.normal(0.0, 0.001))), true_tps[chosen.theta_key] + float(rng.normal(0.0, 0.3)))
    true_grad = 0.08 * sens * n_layers; probe_draws = rng.random(n_idle_windows) < p_probe; n_probed = int(np.sum(probe_draws))
    ctrl.shadow_probe.total_windows_seen += n_idle_windows; ctrl.shadow_probe.idle_windows_seen += n_idle_windows; ctrl.shadow_probe.probes_executed += n_probed
    if n_probed > 0:
        ht_batch = (true_grad[None, :] + rng.normal(0.0, 0.002, size=(n_probed, n_layers))) / p_probe
        ctrl.shadow_probe._ht_sum += np.sum(ht_batch, axis=0); ctrl.shadow_probe._ht_sq_sum += np.sum(ht_batch * ht_batch, axis=0)
        active = ctrl.buffer.active_snapshot.config; mu_tps_cur = ctrl.posterior.predict(active).mu_tps
        for _ in range(n_probed): ctrl.posterior.update(active, 0.008, mu_tps_cur); ctrl.shadow_posterior_updates += 1
    ctrl.last_counterfactual_grad = ctrl.shadow_probe.mean_gradient_estimate()
    ht_err = float(np.linalg.norm(ctrl.last_counterfactual_grad - true_grad) / max(float(np.linalg.norm(true_grad)), 1e-12))
    fn_256 = int(np.sum(np.mean(rng.gamma(0.12, (tau_kl - 0.0035) / 0.12, size=(200, 256)), axis=1) > tau_kl))
    sprt_draws = rng.gamma(0.12, (tau_kl - 0.0035) / 0.12, size=(200, 6, 1024)); fn_sprt = 0
    for trial in range(200):
        g = SPRTReplayGate(cfg)
        for _blk in range(6):
            if (d := g.observe_token_kls(sprt_draws[trial, _blk])).status != "continue": break
        fn_sprt += int(d.status == "reject")
    oracle_tps = max(true_tps[c.theta_key] for c in cands if true_kl[c.theta_key] <= tau_kl)
    return {"n_rounds": n_rounds, "tau_kl": tau_kl, "safeopt_violation_rate": safe_viol / float(n_rounds), "linucb_violation_rate": lin_viol / float(n_rounds), "safeopt_best_safe_tps": round(best_tps, 3), "oracle_best_safe_tps": round(oracle_tps, 3), "safeopt_tps_efficiency_pct": round(100.0 * best_tps / oracle_tps, 2), "shadow_probe_realized_rate": round(ctrl.shadow_probe.realized_probe_rate, 5), "shadow_probe_ht_rel_l2_error": round(ht_err, 4), "gate_256tok_false_reject_rate": round(fn_256 / 200.0, 4), "gate_sprt_2048tok_false_reject_rate": round(fn_sprt / 200.0, 4), "promotions": ctrl.promotions, "rejections": ctrl.rejections}

__all__ = ["AsyncShadowProbeEstimator", "AtomicDoubleBufferConfig", "CandidateConfig", "RegimeTTLBlacklist", "RuntimeConfigSnapshot", "SPRTDecision", "SPRTReplayGate", "SafeOptKLPosterior", "SafeOptPosteriorEstimate", "SafeOptRSIConfig", "SafeOptRSIController", "ShadowProbeSample", "simulate_safeopt_rsi"]
