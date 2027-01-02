"""CPU-only tests for LuckyRoute v2 Pillar 1 (draft_io_pruner)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from luckyroute._burst_sim import MODEL_PROFILES
from luckyroute._burst_tree_pruner import DraftTreeNode
from luckyroute.draft_io_pruner import (
    ENV_DRAFT_IO_PRUNE,
    LOSSLESS_CERTIFICATE,
    M2_ULTRA_REGIMES,
    DraftIOPruner,
    DraftIOPrunerConfig,
    OmlxDraftIOPrunerAdapter,
    benchmark_m2_ultra_regimes,
    confidence_head_to_alphas,
    expected_accepted_tokens,
    expected_accepted_tokens_constant,
    is_draft_io_prune_enabled,
)


def test_leviathan_constant_formula_matches_product_sum() -> None:
    for alpha in [0.0, 0.25, 0.5, 0.8, 0.95, 1.0]:
        for n in range(1, 10):
            assert math.isclose(expected_accepted_tokens_constant(n, alpha), expected_accepted_tokens([alpha] * n), rel_tol=1e-12, abs_tol=1e-12)
    assert expected_accepted_tokens([]) == 1.0
    assert expected_accepted_tokens_constant(0, 0.8) == 1.0
    with pytest.raises(ValueError):
        expected_accepted_tokens_constant(-1, 0.5)
    with pytest.raises(ValueError):
        expected_accepted_tokens_constant(2, 1.5)


def test_confidence_head_to_alphas_logits_and_probs() -> None:
    assert confidence_head_to_alphas([0.0, 0.5, 1.0, 1.5], is_logits=False) == (0.0, 0.5, 1.0, 1.0)
    logits = confidence_head_to_alphas([-1000.0, 0.0, 1000.0], is_logits=True)
    assert logits[0] == pytest.approx(0.0, abs=1e-12)
    assert logits[1] == pytest.approx(0.5, abs=1e-12)
    assert logits[2] == pytest.approx(1.0, abs=1e-12)
    scaled = confidence_head_to_alphas([2.0], is_logits=True, temperature=2.0)
    unscaled = confidence_head_to_alphas([1.0], is_logits=True, temperature=1.0)
    assert scaled[0] == pytest.approx(unscaled[0], rel=1e-12)


def test_prefix_optimality_vs_brute_force() -> None:
    rng = np.random.default_rng(123)
    for _ in range(25):
        n_max = int(rng.integers(3, 9))
        cfg = DraftIOPrunerConfig(
            n_min=1, n_max=n_max,
            gpu_base_ms=float(rng.uniform(20.0, 80.0)),
            gpu_slope_ms_per_tok=float(rng.uniform(0.5, 3.0)),
            draft_ms_per_tok=float(rng.uniform(0.1, 1.0)),
            mb_per_expert=float(rng.uniform(1.0, 25.0)),
            ssd_bandwidth_gb_s=float(rng.uniform(2.0, 10.0)),
            tie_rel_tol=1e-12,
        )
        alphas = rng.uniform(0.1, 0.99, size=n_max).tolist()
        m_hat_by_n = np.cumsum(rng.uniform(0.0, 8.0, size=n_max)).tolist()
        dec = DraftIOPruner(cfg).select_prefix_length(alphas=alphas, m_hat_by_n=m_hat_by_n)
        best_n, best_tps = 1, -1.0
        for n in range(1, n_max + 1):
            acc = expected_accepted_tokens(alphas[:n])
            gpu_s = (cfg.gpu_base_ms + (cfg.gpu_slope_ms_per_tok + cfg.draft_ms_per_tok) * n) / 1000.0
            io_s = (m_hat_by_n[n - 1] * cfg.mb_per_expert) / (cfg.ssd_bandwidth_gb_s * 1024.0)
            tps = acc / max(gpu_s, io_s)
            if (tps - best_tps) / max(best_tps, 1e-12) > 1e-12:
                best_tps, best_n = tps, n
        assert dec.n_star == best_n
        assert dec.throughput_tps == pytest.approx(best_tps, rel=1e-12)


def test_prefix_edge_cases_and_validation() -> None:
    pruner = DraftIOPruner(DraftIOPrunerConfig(n_min=1, n_max=6, mb_per_expert=0.0))
    assert pruner.select_prefix_length(constant_alpha=0.0).n_star == 1
    assert pruner.select_prefix_length(constant_alpha=0.8, m_hat_by_n=[0.0] * 6).io_time_s == 0.0

    dec_n1 = DraftIOPruner(DraftIOPrunerConfig(n_min=1, n_max=1)).select_prefix_length(constant_alpha=0.9)
    assert dec_n1.n_star == 1 and dec_n1.verify_nodes == 2

    cfg_gpu = DraftIOPrunerConfig(n_min=1, n_max=5, gpu_base_ms=100.0, gpu_slope_ms_per_tok=0.0, draft_ms_per_tok=0.0, ssd_bandwidth_gb_s=math.inf)
    dec_one = DraftIOPruner(cfg_gpu).select_prefix_length(constant_alpha=1.0)
    assert dec_one.n_star == 5 and dec_one.io_time_s == 0.0

    for bad_kwargs in [
        {"ssd_bandwidth_gb_s": 0.0},
        {"n_min": 4, "n_max": 2},
        {"ema_beta": 1.5},
        {"resident_fraction": -0.1},
        {"batch_correlation": 1.0},
        {"topk": 999, "n_experts": 384},
        {"default_miss_rate": 1.2},
    ]:
        with pytest.raises(ValueError):
            DraftIOPrunerConfig(**bad_kwargs)


def test_head2_union_deduplication_and_ema_observe() -> None:
    pruner = DraftIOPruner(DraftIOPrunerConfig(n_min=1, n_max=3, ema_beta=0.5))
    per_pos = [[(0, 1), (0, 2)], [(0, 2), (1, 3)], [(1, 3), (2, 4)]]
    assert pruner.expected_cold_union(0, per_pos_cold_experts=per_pos) == 2.0
    assert pruner.expected_cold_union(1, per_pos_cold_experts=per_pos) == 3.0
    assert pruner.expected_cold_union(2, per_pos_cold_experts=per_pos) == 4.0
    initial_miss = pruner.ema_miss_rate
    pruner.observe(0.30, observed_accept_rate=0.50)
    assert pruner.ema_miss_rate != initial_miss
    assert pruner.ema_alpha == pytest.approx(0.5 * pruner.config.default_alpha + 0.5 * 0.5, rel=1e-12)


def test_tree_pruning_exact_greedy_linear_and_branching() -> None:
    cfg = DraftIOPrunerConfig(
        n_min=1, n_max=3, gpu_base_ms=50.0, gpu_slope_ms_per_tok=1.0,
        draft_ms_per_tok=0.2, mb_per_expert=18.8, ssd_bandwidth_gb_s=5.3,
    )
    pruner = DraftIOPruner(cfg)

    chain = [
        DraftTreeNode(0, -1, 0, 10, 0.0, 0.0, ((0, 1),)),
        DraftTreeNode(1, 0, 1, 11, -1e9, -1e9, ((0, 1),)),
        DraftTreeNode(2, 1, 2, 12, -1e9, -1e9, ((0, 1),)),
    ]
    assert pruner.select_tree(chain, exact=True).selected_node_ids == pruner.select_tree(chain, exact=False).selected_node_ids

    nodes = [
        DraftTreeNode(0, -1, 0, 10, 0.0, 0.0, ((0, 1),)),
        DraftTreeNode(1, 0, 1, 11, -0.2, -0.2, ((1, 2), (2, 3), (3, 4))),
        DraftTreeNode(2, 0, 1, 12, -0.25, -0.25, ((0, 1),)),
        DraftTreeNode(3, 1, 2, 13, -0.4, -0.6, ((4, 5),)),
        DraftTreeNode(4, 2, 2, 14, -0.35, -0.6, ((0, 1),)),
        DraftTreeNode(5, 2, 2, 15, -0.5, -0.75, ((5, 6),)),
    ]
    exact_dec = pruner.select_tree(nodes, exact=True)
    by_id = {n.node_id: n for n in nodes}
    children = {n.node_id: [] for n in nodes}
    for n in nodes:
        if n.parent_id != -1:
            children[n.parent_id].append(n.node_id)
    bf_best_tps, bf_best_cold, bf_best_ids = -1.0, float("inf"), ()

    def _enum(cur: list[int], frontier: set[int]) -> None:
        nonlocal bf_best_tps, bf_best_cold, bf_best_ids
        if 2 <= len(cur) <= 4:
            acc = sum(math.exp(min(0.0, by_id[i].cum_log_prob)) for i in cur)
            cold = len({p for i in cur for p in by_id[i].predicted_cold_experts})
            gpu_s = (cfg.gpu_base_ms + (cfg.gpu_slope_ms_per_tok + cfg.draft_ms_per_tok) * (len(cur) - 1)) / 1000.0
            io_s = (cold * cfg.mb_per_expert) / (cfg.ssd_bandwidth_gb_s * 1024.0)
            tps = acc / max(gpu_s, io_s)
            if tps > bf_best_tps + 1e-12 or (abs(tps - bf_best_tps) <= 1e-12 and cold < bf_best_cold - 1e-12):
                bf_best_tps, bf_best_cold, bf_best_ids = tps, cold, tuple(cur)
        if len(cur) >= 4 or not frontier:
            return
        sf = sorted(frontier)
        for i, nid in enumerate(sf):
            _enum(cur + [nid], set(sf[i + 1 :]) | set(children[nid]))

    _enum([0], set(children[0]))
    assert exact_dec.throughput_tps == pytest.approx(bf_best_tps, rel=1e-9)
    assert exact_dec.selected_node_ids == bf_best_ids
    assert exact_dec.tree_attention_mask[0, 0] is np.bool_(True)
    assert exact_dec.lossless_certificate == LOSSLESS_CERTIFICATE

    with pytest.raises(ValueError):
        pruner.select_tree([])
    with pytest.raises(ValueError):
        pruner.select_tree([DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ()), DraftTreeNode(0, 0, 1, 2, -0.1, -0.1, ())])
    with pytest.raises(ValueError):
        pruner.select_tree([DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ()), DraftTreeNode(2, 99, 1, 2, -0.1, -0.1, ())])
    with pytest.raises(ValueError):
        pruner.select_tree([DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ()), DraftTreeNode(1, -1, 0, 2, 0.0, 0.0, ())])
    with pytest.raises(ValueError):
        pruner.select_tree([DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ()), DraftTreeNode(1, 2, 1, 2, -0.1, -0.1, ()), DraftTreeNode(2, 1, 1, 3, -0.1, -0.1, ())])
    too_many = [DraftTreeNode(0, -1, 0, 1, 0.0, 0.0, ())] + [DraftTreeNode(i, 0, 1, i, -0.5, -0.5, ()) for i in range(1, 17)]
    with pytest.raises(ValueError):
        pruner.select_tree(too_many, exact=True)


def test_zero_ulp_target_invariance_and_distribution_parity() -> None:
    logits_full = np.array([[1.25, -0.5, 3.75], [0.1, 2.2, -1.1]], dtype=np.float32)
    logits_pruned = logits_full.copy()
    assert DraftIOPruner.verify_zero_ulp_target_invariance(logits_full, logits_pruned) == 0.0
    dec = DraftIOPruner().select_prefix_length(constant_alpha=0.75)
    assert dec.target_routing_modified is False and dec.max_target_ulp_delta == 0.0 and dec.lossless_certificate == LOSSLESS_CERTIFICATE

    rng = np.random.default_rng(7)
    vocab = 16
    target_probs = rng.dirichlet(np.ones(vocab), size=1)[0]
    draft_probs = rng.dirichlet(np.ones(vocab) * 2.0, size=1)[0]

    def _sample_speculative_round(n_draft: int, n_trials: int) -> np.ndarray:
        draws = []
        for _ in range(n_trials):
            accepted_all = True
            for _step in range(n_draft):
                tok = int(rng.choice(vocab, p=draft_probs))
                if rng.random() < min(1.0, float(target_probs[tok] / max(draft_probs[tok], 1e-12))):
                    draws.append(tok)
                else:
                    resid = np.maximum(0.0, target_probs - np.minimum(target_probs, draft_probs))
                    s = float(np.sum(resid))
                    draws.append(int(rng.choice(vocab, p=resid / s)) if s > 0 else int(rng.choice(vocab, p=target_probs)))
                    accepted_all = False
                    break
            if accepted_all:
                draws.append(int(rng.choice(vocab, p=target_probs)))
        return np.bincount(draws, minlength=vocab) / float(len(draws))

    emp_full = _sample_speculative_round(6, 5000)
    emp_pruned = _sample_speculative_round(2, 5000)
    assert np.max(np.abs(emp_full - target_probs)) < 0.03
    assert np.max(np.abs(emp_pruned - target_probs)) < 0.03
    assert np.max(np.abs(emp_full - emp_pruned)) < 0.04


def test_omlx_adapter_opt_in_slots_and_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_DRAFT_IO_PRUNE, raising=False)
    assert is_draft_io_prune_enabled() is False
    depth, dec = OmlxDraftIOPrunerAdapter().choose_draft_depth(6)
    assert depth == 6 and dec is None

    monkeypatch.setenv(ENV_DRAFT_IO_PRUNE, "1")
    assert is_draft_io_prune_enabled() is True
    env_adapter = OmlxDraftIOPrunerAdapter()
    assert env_adapter.enabled is True
    slots = SimpleNamespace(misses=15, hits=85)
    eff, dec_on = env_adapter.choose_draft_depth(6, confidence_scores=[0.8, 0.7, 0.6, 0.5], slots=slots)
    assert dec_on is not None and 1 <= eff <= 6
    assert slots.misses == 15 and slots.hits == 85

    orig = [101, 102, 103, 104, 105, 106]
    trunc = env_adapter.truncate_draft_tokens(orig, dec_on)
    assert orig == [101, 102, 103, 104, 105, 106] and len(trunc) == dec_on.n_star

    env_adapter.record_verify_outcome(accepted_draft_tokens=2, drafted_tokens=4, cold_misses=5, total_lookups=50)
    assert (env_adapter.total_drafted_tokens, env_adapter.total_accepted_tokens, env_adapter.total_cold_misses, env_adapter.total_lookups) == (4, 2, 5, 50)


def test_benchmark_m2_ultra_regimes() -> None:
    assert "DeepSeek-V4.1" in MODEL_PROFILES
    results = benchmark_m2_ultra_regimes(n_max=7, baseline_n=7, n_trials=400, seed=42)
    assert set(results.keys()) == set(M2_ULTRA_REGIMES.keys())
    assert results["cold_switch"].n_star <= results["mid_context"].n_star <= results["warm_coding"].n_star
    for res in results.values():
        assert res.throughput_tps >= res.baseline_tps - 1e-12
        assert res.evidence_kind == "analytical_and_monte_carlo"
        assert res.max_target_ulp_delta == 0.0
    assert results["cold_switch"].speedup_ratio >= 1.0
    assert abs(results["cold_switch"].mc_speedup_ratio - results["cold_switch"].speedup_ratio) < 0.35
