"""Pillar 1 of LuckyRoute v2: 0.0-ULP target-lossless draft I/O pruner."""
from __future__ import annotations
import math, os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
from ._burst_controller import MoEHardwareProfile, expected_total_cold_union
from ._burst_sim import MODEL_PROFILES
from ._burst_tree_pruner import DraftTreeNode

ENV_DRAFT_IO_PRUNE = "OMLX_LR_DRAFT_IO_PRUNE"
LOSSLESS_CERTIFICATE = "0.0-ULP-target-invariant"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

def is_draft_io_prune_enabled() -> bool:
    return os.environ.get(ENV_DRAFT_IO_PRUNE, "0").strip().lower() in _TRUTHY

def _chk(v: float, name: str, lo: float, hi: float, lo_open: bool = False, hi_open: bool = False) -> float:
    x = float(v)
    if math.isnan(x) or not ((x > lo if lo_open else x >= lo) and (x < hi if hi_open else x <= hi)):
        raise ValueError(f"{name} invalid: {v!r}")
    return x

def expected_accepted_tokens(alphas: Sequence[float]) -> float:
    total = prod = 1.0
    for a in alphas:
        x = float(a)
        if math.isnan(x): raise ValueError("alpha must not be NaN")
        prod *= min(1.0, max(0.0, x)); total += prod
    return float(total)

def expected_accepted_tokens_constant(n: int, alpha: float) -> float:
    if isinstance(n, bool) or int(n) != n or n < 0: raise ValueError(f"n must be int >= 0, got {n!r}")
    a = _chk(alpha, "alpha", 0.0, 1.0)
    return 1.0 if (n == 0 or a == 0.0) else (1.0 + n if a == 1.0 else float((1.0 - (a ** (n + 1))) / (1.0 - a)))

def confidence_head_to_alphas(confidences: Sequence[float], *, is_logits: bool = False, temperature: float = 1.0) -> Tuple[float, ...]:
    t = _chk(temperature, "temperature", 0.0, math.inf, True, True)
    out = []
    for raw in confidences:
        x = float(raw)
        if math.isnan(x): raise ValueError("confidence must not be NaN")
        s = x / t
        p = (1.0 / (1.0 + math.exp(-s)) if s >= 0.0 else math.exp(s) / (1.0 + math.exp(s))) if is_logits else x
        out.append(min(1.0, max(0.0, float(p))))
    return tuple(out)

class _LosslessMixin:
    target_routing_modified: bool = False
    max_target_ulp_delta: float = 0.0
    lossless_certificate: str = LOSSLESS_CERTIFICATE

@dataclass(frozen=True)
class _EvalCore:
    expected_accepted: float; cold_union: float; gpu_time_s: float; io_time_s: float
    cycle_time_s: float; throughput_tps: float; bottleneck: str

@dataclass(frozen=True)
class PrefixEval(_EvalCore):
    prefix_len: int; verify_nodes: int

@dataclass(frozen=True)
class DraftPrefixDecision(_LosslessMixin, PrefixEval):
    evaluations: Tuple[PrefixEval, ...] = ()
    @property
    def n_star(self) -> int: return self.prefix_len

@dataclass(frozen=True)
class DraftTreeDecision(_LosslessMixin, _EvalCore):
    selected_node_ids: Tuple[int, ...]; token_ids: np.ndarray; parent_indices: np.ndarray
    depths: np.ndarray; path_probs: np.ndarray; tree_attention_mask: np.ndarray

@dataclass(frozen=True)
class DraftIOPrunerConfig:
    n_min: int = 1; n_max: int = 7; gpu_base_ms: float = 59.0; gpu_slope_ms_per_tok: float = 1.85
    draft_ms_per_tok: float = 0.55; mb_per_expert: float = 18.80; ssd_bandwidth_gb_s: float = 5.30
    n_layers: int = 40; n_experts: int = 384; topk: int = 6; resident_fraction: float = 0.50
    batch_correlation: float = 0.38; cold_zipf_pool_frac: float = 0.26; default_miss_rate: float = 0.061
    default_alpha: float = 0.80; ema_beta: float = 0.25; tie_rel_tol: float = 1e-12
    def __post_init__(self) -> None:
        if isinstance(self.n_min, bool) or self.n_min < 1 or self.n_max < self.n_min: raise ValueError("Invalid n_min/n_max")
        if self.n_layers < 1 or self.n_experts < 1 or not (1 <= self.topk <= self.n_experts): raise ValueError("Invalid MoE dimensions")
        for k, lo, hi, lo_o, hi_o in (
            ("gpu_base_ms", 0.0, math.inf, True, True), ("gpu_slope_ms_per_tok", 0.0, math.inf, False, True),
            ("draft_ms_per_tok", 0.0, math.inf, False, True), ("mb_per_expert", 0.0, math.inf, False, True),
            ("ssd_bandwidth_gb_s", 0.0, math.inf, True, False), ("resident_fraction", 0.0, 1.0, False, False),
            ("batch_correlation", 0.0, 1.0, False, True), ("cold_zipf_pool_frac", 0.0, 1.0, True, False),
            ("default_miss_rate", 0.0, 1.0, False, False), ("default_alpha", 0.0, 1.0, False, False),
            ("ema_beta", 0.0, 1.0, False, False), ("tie_rel_tol", 0.0, math.inf, False, True),
        ):
            _chk(getattr(self, k), k, lo, hi, lo_o, hi_o)
    @classmethod
    def from_hardware_profile(cls, hw: MoEHardwareProfile, *, n_min: int = 1, n_max: Optional[int] = None, default_miss_rate: float = 0.061, default_alpha: float = 0.80, ema_beta: float = 0.25, tie_rel_tol: float = 1e-12) -> "DraftIOPrunerConfig":
        return cls(n_min, max(n_min, hw.native_mtp_depth + 3) if n_max is None else n_max, hw.gpu_base_ms, hw.gpu_slope_ms_per_tok, hw.draft_ms_per_tok, hw.mb_per_expert, hw.ssd_bandwidth_gb_s, hw.n_layers, hw.n_experts, hw.topk, hw.resident_fraction, hw.batch_correlation, hw.cold_zipf_pool_frac, default_miss_rate, default_alpha, ema_beta, tie_rel_tol)
    def to_hardware_profile(self) -> MoEHardwareProfile:
        return MoEHardwareProfile("draft_io_pruner_profile", "custom", self.n_layers, self.n_experts, self.topk, self.resident_fraction, self.mb_per_expert, self.ssd_bandwidth_gb_s, self.gpu_base_ms, self.gpu_slope_ms_per_tok, self.draft_ms_per_tok, batch_correlation=self.batch_correlation, cold_zipf_pool_frac=self.cold_zipf_pool_frac)

def _better(tps: float, cold: float, sz: int, btps: float, bcold: float, bsz: int, tol: float) -> bool:
    if btps < 0.0: return True
    rel = (tps - btps) / max(btps, 1e-12)
    return rel > tol or (abs(rel) <= tol and (cold < bcold - 1e-12 or (abs(cold - bcold) <= 1e-12 and sz < bsz)))

class DraftIOPruner:
    def __init__(self, config: Optional[DraftIOPrunerConfig] = None, *, gpu_time_fn: Optional[Callable[[int], float]] = None) -> None:
        self.config, self.gpu_time_fn = config or DraftIOPrunerConfig(), gpu_time_fn
        self.ema_miss_rate, self.ema_alpha = self.config.default_miss_rate, self.config.default_alpha
        self._hw = self.config.to_hardware_profile()
    def observe(self, observed_miss_rate: float, observed_accept_rate: Optional[float] = None) -> None:
        b = self.config.ema_beta
        self.ema_miss_rate = (1.0 - b) * self.ema_miss_rate + b * min(1.0, max(0.0, float(observed_miss_rate)))
        if observed_accept_rate is not None:
            self.ema_alpha = (1.0 - b) * self.ema_alpha + b * min(1.0, max(0.0, float(observed_accept_rate)))
    def expected_cold_union(self, n: int, *, miss_rate: Optional[float] = None, per_pos_cold_experts: Optional[Sequence[Iterable[Tuple[int, int]]]] = None) -> float:
        n_int = max(0, int(n))
        if per_pos_cold_experts is not None:
            return float(len({(int(p[0]), int(p[1])) for i in range(min(len(per_pos_cold_experts), 1 + n_int)) for p in per_pos_cold_experts[i]}))
        mr = self.ema_miss_rate if miss_rate is None else min(1.0, max(0.0, float(miss_rate)))
        return float(expected_total_cold_union(1 + n_int, mr, self._hw))
    def _gpu_s(self, n: int) -> float:
        cfg = self.config
        return _chk(self.gpu_time_fn(n), f"gpu_time_fn({n})", 0.0, math.inf, True, True) if self.gpu_time_fn else (cfg.gpu_base_ms + (cfg.gpu_slope_ms_per_tok + cfg.draft_ms_per_tok) * float(n)) / 1000.0
    def _eval_metrics(self, n_draft: int, acc: float, cold: float) -> _EvalCore:
        cfg, gpu_t = self.config, self._gpu_s(n_draft)
        io_t = 0.0 if (cold <= 0.0 or math.isinf(cfg.ssd_bandwidth_gb_s)) else (float(cold) * cfg.mb_per_expert) / (cfg.ssd_bandwidth_gb_s * 1024.0)
        cyc_t = max(gpu_t, io_t, 1e-12)
        bn = "balanced" if abs(gpu_t - io_t) / cyc_t <= 0.05 else ("gpu" if gpu_t > io_t else "io")
        return _EvalCore(acc, cold, gpu_t, io_t, cyc_t, acc / cyc_t, bn)
    def select_prefix_length(self, alphas: Optional[Sequence[float]] = None, *, constant_alpha: Optional[float] = None, miss_rate: Optional[float] = None, per_pos_cold_experts: Optional[Sequence[Iterable[Tuple[int, int]]]] = None, m_hat_by_n: Optional[Sequence[float]] = None, m_hat_fn: Optional[Callable[[int], float]] = None, n_max_override: Optional[int] = None) -> DraftPrefixDecision:
        cfg = self.config
        eff_max = cfg.n_max if n_max_override is None else int(n_max_override)
        if eff_max < cfg.n_min: raise ValueError("n_max_override < n_min")
        evals, best = [], None
        for n in range(cfg.n_min, eff_max + 1):
            acc = expected_accepted_tokens(list(alphas[:n]) + [self.ema_alpha] * max(0, n - len(alphas))) if alphas is not None else expected_accepted_tokens_constant(n, self.ema_alpha if constant_alpha is None else constant_alpha)
            cold = float(max(0.0, m_hat_fn(n))) if m_hat_fn is not None else (float(max(0.0, m_hat_by_n[n - cfg.n_min])) if (m_hat_by_n is not None and n - cfg.n_min < len(m_hat_by_n)) else self.expected_cold_union(n, miss_rate=miss_rate, per_pos_cold_experts=per_pos_cold_experts))
            ev = PrefixEval(**self._eval_metrics(n, acc, cold).__dict__, prefix_len=n, verify_nodes=1 + n)
            evals.append(ev)
            if best is None or (ev.throughput_tps - best.throughput_tps) / max(best.throughput_tps, 1e-12) > cfg.tie_rel_tol: best = ev
        assert best is not None
        return DraftPrefixDecision(**best.__dict__, evaluations=tuple(evals))
    def _eval_tree(self, ids: List[int], by_id: Dict[int, DraftTreeNode], use_h2: bool, miss_rate: Optional[float]) -> _EvalCore:
        acc = sum(math.exp(min(0.0, float(by_id[i].cum_log_prob))) for i in ids)
        cold = float(len({(int(p[0]), int(p[1])) for i in ids for p in by_id[i].predicted_cold_experts})) if use_h2 else self.expected_cold_union(max(0, len(ids) - 1), miss_rate=miss_rate)
        return self._eval_metrics(max(0, len(ids) - 1), acc, cold)
    def select_tree(self, candidates: Sequence[DraftTreeNode], *, n_max_override: Optional[int] = None, miss_rate: Optional[float] = None, exact: bool = False) -> DraftTreeDecision:
        if not candidates or (exact and len(candidates) > 16): raise ValueError("Invalid candidates or exact > 16")
        cfg, eff_max = self.config, (self.config.n_max if n_max_override is None else int(n_max_override))
        if eff_max < 0: raise ValueError("n_max_override < 0")
        max_sz, by_id = 1 + eff_max, {n.node_id: n for n in candidates}
        if len(by_id) != len(candidates): raise ValueError("Duplicate node_id")
        roots = [n for n in candidates if n.parent_id == -1 or n.depth == 0]
        if len(roots) != 1: raise ValueError("Expected exactly 1 root")
        root, children = roots[0], {n.node_id: [] for n in candidates}
        for n in candidates:
            if n.node_id != root.node_id:
                if n.parent_id not in by_id: raise ValueError(f"Missing parent {n.parent_id}")
                children[n.parent_id].append(n.node_id)
        reach, stack = set(), [root.node_id]
        while stack:
            c = stack.pop()
            if c not in reach: reach.add(c); stack.extend(children[c])
        if len(reach) != len(by_id): raise ValueError("Disconnected nodes or cycles")
        use_h2 = any(bool(n.predicted_cold_experts) for n in candidates)
        best_ids, best_tps, best_cold = [root.node_id], -1.0, float("inf")
        if exact:
            def _dfs(cur: List[int], frontier: Set[int]) -> None:
                nonlocal best_ids, best_tps, best_cold
                if len(cur) >= 2 or len(by_id) == 1 or max_sz == 1:
                    ev = self._eval_tree(cur, by_id, use_h2, miss_rate)
                    if _better(ev.throughput_tps, ev.cold_union, len(cur), best_tps, best_cold, len(best_ids), cfg.tie_rel_tol):
                        best_ids, best_tps, best_cold = list(cur), ev.throughput_tps, ev.cold_union
                if len(cur) < max_sz and frontier:
                    sf = sorted(frontier)
                    for i, nid in enumerate(sf):
                        cur.append(nid); _dfs(cur, set(sf[i + 1 :]) | set(children[nid])); cur.pop()
            _dfs([root.node_id], set(children[root.node_id]))
        else:
            selected, frontier = [root.node_id], set(children[root.node_id])
            while len(selected) < max_sz and frontier:
                bnid, ctps, ccold = None, -1.0, float("inf")
                for nid in sorted(frontier):
                    ev = self._eval_tree(selected + [nid], by_id, use_h2, miss_rate)
                    if _better(ev.throughput_tps, ev.cold_union, nid, ctps, ccold, bnid if bnid is not None else 1 << 30, 1e-15): bnid, ctps, ccold = nid, ev.throughput_tps, ev.cold_union
                if bnid is None: break
                selected.append(bnid); frontier.remove(bnid); frontier.update(children[bnid])
                if len(selected) >= 2 and (best_tps < 0.0 or (ctps - best_tps) / max(best_tps, 1e-12) > cfg.tie_rel_tol): best_ids, best_tps, best_cold = list(selected), ctps, ccold
        nb, idx = len(best_ids), {nid: i for i, nid in enumerate(best_ids)}
        parents = np.array([-1 if i == 0 else idx[by_id[nid].parent_id] for i, nid in enumerate(best_ids)], dtype=np.int32)
        mask = np.eye(nb, dtype=bool)
        for i in range(nb):
            cur = i
            while cur != -1: mask[i, cur] = True; cur = int(parents[cur])
        ev = self._eval_tree(best_ids, by_id, use_h2, miss_rate)
        return DraftTreeDecision(**ev.__dict__, selected_node_ids=tuple(best_ids), token_ids=np.array([by_id[i].token_id for i in best_ids], dtype=np.int32), parent_indices=parents, depths=np.array([by_id[i].depth for i in best_ids], dtype=np.int32), path_probs=np.array([math.exp(min(0.0, float(by_id[i].cum_log_prob))) for i in best_ids], dtype=np.float32), tree_attention_mask=mask)
    @staticmethod
    def verify_zero_ulp_target_invariance(full_target_logits: np.ndarray, pruned_target_logits: np.ndarray) -> float:
        a, b = np.asarray(full_target_logits), np.asarray(pruned_target_logits)
        if a.shape != b.shape or a.dtype != b.dtype: raise ValueError("Shape/dtype mismatch")
        if a.size and not np.array_equal(a, b): raise AssertionError(f"Logits diverged: {float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))}")
        return 0.0

class OmlxDraftIOPrunerAdapter:
    def __init__(self, pruner: Optional[DraftIOPruner] = None, *, enabled: Optional[bool] = None) -> None:
        self.pruner, self._explicit = pruner or DraftIOPruner(), enabled
        self.total_drafted_tokens = self.total_accepted_tokens = self.total_cold_misses = self.total_lookups = 0
    @property
    def enabled(self) -> bool:
        return is_draft_io_prune_enabled() if self._explicit is None else bool(self._explicit)
    def choose_draft_depth(self, requested_depth: int, *, confidence_scores: Optional[Sequence[float]] = None, is_logits: bool = False, temperature: float = 1.0, head2_cold_experts: Optional[Sequence[Iterable[Tuple[int, int]]]] = None, observed_miss_rate: Optional[float] = None, slots: Any = None) -> Tuple[int, Optional[DraftPrefixDecision]]:
        req = max(0, int(requested_depth))
        if not self.enabled or req < self.pruner.config.n_min: return req, None
        mr = observed_miss_rate
        if mr is None and slots is not None:
            m, h = getattr(slots, "misses", None), getattr(slots, "hits", None)
            if isinstance(m, (int, float)) and isinstance(h, (int, float)) and (m + h) > 0: mr = float(m) / float(m + h)
        alphas = confidence_head_to_alphas(confidence_scores, is_logits=is_logits, temperature=temperature) if confidence_scores is not None else None
        dec = self.pruner.select_prefix_length(alphas=alphas, miss_rate=mr, per_pos_cold_experts=head2_cold_experts, n_max_override=min(req, self.pruner.config.n_max))
        return min(req, int(dec.n_star)), dec
    @staticmethod
    def truncate_draft_tokens(draft_tokens: Sequence[Any], decision: Optional[DraftPrefixDecision]) -> List[Any]:
        return list(draft_tokens) if decision is None else list(draft_tokens)[: int(decision.n_star)]
    def record_verify_outcome(self, accepted_draft_tokens: int, drafted_tokens: int, cold_misses: Optional[int] = None, total_lookups: Optional[int] = None) -> None:
        drafted, accepted = max(0, int(drafted_tokens)), max(0, min(max(0, int(drafted_tokens)), int(accepted_draft_tokens)))
        self.total_drafted_tokens += drafted; self.total_accepted_tokens += accepted
        obs_miss = None
        if cold_misses is not None and total_lookups is not None and total_lookups > 0:
            cm, tl = max(0, int(cold_misses)), max(1, int(total_lookups))
            self.total_cold_misses += cm; self.total_lookups += tl; obs_miss = cm / float(tl)
        obs_alpha = (accepted / float(drafted)) if drafted > 0 else None
        if obs_miss is not None or obs_alpha is not None: self.pruner.observe(obs_miss if obs_miss is not None else self.pruner.ema_miss_rate, obs_alpha)

@dataclass(frozen=True)
class RegimeSpec:
    name: str; miss_rate: float; alpha: float; description: str = ""

M2_ULTRA_REGIMES: Dict[str, RegimeSpec] = {
    "warm_coding": RegimeSpec("warm_coding", 0.061, 0.84, "Warm coding"),
    "mid_context": RegimeSpec("mid_context", 0.100, 0.76, "Mid context"),
    "cold_switch": RegimeSpec("cold_switch", 0.167, 0.68, "Cold switch"),
}

@dataclass(frozen=True)
class RegimeBenchmarkResult(_LosslessMixin):
    regime: str; miss_rate: float; alpha: float; baseline_n: int; n_star: int
    baseline_tps: float; throughput_tps: float; speedup_ratio: float; bottleneck: str
    mc_baseline_tps: float; mc_pruned_tps: float; mc_speedup_ratio: float
    evidence_kind: str = "analytical_and_monte_carlo"

def _simulate_mc_tps(n: int, alpha: float, miss_rate: float, cfg: DraftIOPrunerConfig, n_trials: int, rng: np.random.Generator) -> float:
    if n_trials <= 0: return 0.0
    draws = rng.random((n_trials, n)) < alpha
    acc, cont = np.ones(n_trials, dtype=np.float64), np.ones(n_trials, dtype=bool)
    for i in range(n): cont = cont & draws[:, i]; acc += cont.astype(np.float64)
    union = expected_total_cold_union(1 + n, miss_rate, cfg.to_hardware_profile())
    io_t = np.zeros(n_trials, dtype=np.float64) if (union <= 0.0 or math.isinf(cfg.ssd_bandwidth_gb_s)) else (union * np.clip(rng.normal(1.0, 0.05, size=n_trials), 0.5, 1.5) * cfg.mb_per_expert) / (cfg.ssd_bandwidth_gb_s * 1024.0)
    gpu_t = (cfg.gpu_base_ms + (cfg.gpu_slope_ms_per_tok + cfg.draft_ms_per_tok) * float(n)) / 1000.0
    return float(np.sum(acc) / np.sum(np.maximum(np.maximum(gpu_t, io_t), 1e-12)))

def benchmark_m2_ultra_regimes(*, n_max: int = 7, baseline_n: int = 7, n_trials: int = 2000, seed: int = 42, base_config: Optional[DraftIOPrunerConfig] = None) -> Dict[str, RegimeBenchmarkResult]:
    hw = MODEL_PROFILES.get("DeepSeek-V4.1")
    cfg = base_config or (DraftIOPrunerConfig.from_hardware_profile(hw, n_min=1, n_max=n_max) if hw is not None else DraftIOPrunerConfig(n_min=1, n_max=n_max))
    rng, out = np.random.default_rng(seed), {}
    for key, spec in M2_ULTRA_REGIMES.items():
        pruner = DraftIOPruner(cfg)
        dec = pruner.select_prefix_length(constant_alpha=spec.alpha, miss_rate=spec.miss_rate, n_max_override=n_max)
        ev_map = {ev.prefix_len: ev for ev in dec.evaluations}
        base_ev = ev_map.get(baseline_n) or {ev.prefix_len: ev for ev in pruner.select_prefix_length(constant_alpha=spec.alpha, miss_rate=spec.miss_rate, n_max_override=max(n_max, baseline_n)).evaluations}[baseline_n]
        mc_base = _simulate_mc_tps(baseline_n, spec.alpha, spec.miss_rate, cfg, n_trials, rng)
        mc_pruned = _simulate_mc_tps(dec.n_star, spec.alpha, spec.miss_rate, cfg, n_trials, rng)
        out[key] = RegimeBenchmarkResult(spec.name, spec.miss_rate, spec.alpha, baseline_n, dec.n_star, base_ev.throughput_tps, dec.throughput_tps, dec.throughput_tps / max(base_ev.throughput_tps, 1e-12), dec.bottleneck, mc_base, mc_pruned, mc_pruned / max(mc_base, 1e-12))
    return out
