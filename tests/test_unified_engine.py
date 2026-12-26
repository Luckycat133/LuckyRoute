"""Pure-CPU unit and integration tests for `luckyroute.unified_engine`.

Covers:
  - Strict 0.0-ULP identity mode when disabled (`enabled=False`) across score & softmax routers.
  - All three declarative modes: `calibrated`, `zero_shot_online`, and `burst_co_design`.
  - Full step lifecycle: `ingest_context` -> `propose_draft_tree` -> `route_verify_batch`
    -> `commit_accepted_spine` -> `rebalance_capacities` -> `telemetry_snapshot`.
  - Exact slot conservation (`sum(capacities) == total_slots`) & box-bound invariants.
  - Empty-slot exact warmup guard during cold start.
  - Stage-2 Batch-Union Free-Ride Monotonicity (`U_2 \\ R_L subseteq U_1 \\ R_L`).
  - Tree attention mask causality, SAM burst trigger, and cold-start draft contraction.
  - Drop-in `attach_to_omlx_runtime` adapter lifecycle and clean `detach()`.
"""

from __future__ import annotations

import numpy as np
import pytest

from luckyroute.burst_spec import DraftTreeNode
from luckyroute.unified_engine import (
    UnifiedEngineConfig,
    UnifiedLuckyRouteEngine,
    attach_to_omlx_runtime,
    route_exact_identity_scores_numpy,
    route_exact_identity_softmax_numpy,
    route_unified_tree_entropy_batch_union_numpy,
)


def _make_random_scores(
    rng: np.random.Generator,
    n_layers: int,
    nb: int,
    n_experts: int,
    router_space: str = "score",
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    scores_list = []
    biases_list = []
    for _ in range(n_layers):
        if router_space == "softmax":
            arr = rng.normal(0.0, 2.0, size=(nb, n_experts)).astype(np.float32)
            b = np.zeros(n_experts, dtype=np.float32)
        else:
            arr = np.abs(rng.normal(0.5, 0.35, size=(nb, n_experts))).astype(np.float32) + 0.05
            b = rng.normal(0.0, 0.08, size=(n_experts,)).astype(np.float32)
        scores_list.append(arr)
        biases_list.append(b)
    return scores_list, biases_list


@pytest.mark.parametrize("router_space", ["score", "softmax"])
@pytest.mark.parametrize("nb", [1, 5, 16])
def test_strict_zero_ulp_identity_when_disabled(router_space: str, nb: int) -> None:
    """When enabled=False, routing must be bit-for-bit identical (0.0 ULP) to exact top-k."""
    rng = np.random.default_rng(101 + nb)
    n_layers, n_experts, topk = 6, 64, 4
    cfg = UnifiedEngineConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        total_slots=n_layers * 32,
        cap_lo=16,
        cap_hi=48,
        mode="burst_co_design",
        enabled=False,
        router_space=router_space,
        route_scale=2.5 if router_space == "score" else 1.0,
    )
    engine = UnifiedLuckyRouteEngine(cfg)
    scores_list, biases_list = _make_random_scores(rng, n_layers, nb, n_experts, router_space)
    slot_tables = [
        np.where(np.arange(n_experts) < 32, np.arange(n_experts, dtype=np.int32), np.int32(-1))
        for _ in range(n_layers)
    ]

    prop = engine.propose_draft_tree(context_tail=[10, 20, 30])
    assert prop.proposal_mode == "exact_identity"

    res = engine.route_verify_batch(
        layer_scores_or_logits=scores_list,
        proposal=prop,
        layer_biases=biases_list,
        slot_tables=slot_tables,
    )
    assert res.exact_identity is True
    for l in range(n_layers):  # noqa: E741
        if router_space == "softmax":
            ref_idx, ref_w = route_exact_identity_softmax_numpy(scores_list[l], topk=topk, norm_topk_prob=True)
        else:
            ref_idx, ref_w = route_exact_identity_scores_numpy(
                scores_list[l], biases_list[l], topk=topk, route_scale=2.5
            )
        assert np.array_equal(res.layer_indices[l], ref_idx)
        assert float(np.max(np.abs(res.layer_weights[l] - ref_w))) == 0.0


def test_empty_slot_exact_warmup_guard() -> None:
    """Under cold boot with unoccupied slots, penalties stay strictly 0.0 (exact routing)."""
    rng = np.random.default_rng(202)
    n_layers, n_experts, topk = 4, 64, 4
    cfg = UnifiedEngineConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        total_slots=n_layers * 32,
        cap_lo=16,
        cap_hi=48,
        mode="calibrated",
        enabled=True,
        calibrated_deltas=(0.5, 0.5, 0.5, 0.5),
        empty_slot_exact_warmup=True,
    )
    engine = UnifiedLuckyRouteEngine(cfg)
    scores_list, biases_list = _make_random_scores(rng, n_layers, 4, n_experts, "score")

    # Cache starts completely empty (0 resident < 32 capacity) -> must route identically to exact
    res = engine.route_verify_batch(scores_list, layer_biases=biases_list, update_cache=False)
    assert res.warmup_exact_layers == n_layers
    for l in range(n_layers):  # noqa: E741
        ref_idx, ref_w = route_exact_identity_scores_numpy(scores_list[l], biases_list[l], topk=topk)
        assert np.array_equal(res.layer_indices[l], ref_idx)
        assert float(np.max(np.abs(res.layer_weights[l] - ref_w))) == 0.0

    # Once slots are warmed to full capacity, calibrated penalty activates and cuts cold misses
    counts = [np.linspace(100.0, 1.0, n_experts) for _ in range(n_layers)]
    engine.warm_cache_from_counts(counts)
    res_warm = engine.route_verify_batch(scores_list, layer_biases=biases_list, update_cache=False)
    assert res_warm.warmup_exact_layers == 0
    assert res_warm.total_cold_union < res.total_cold_union


@pytest.mark.parametrize("router_space", ["score", "softmax"])
def test_stage2_batch_union_free_ride_monotonicity(router_space: str) -> None:
    """Stage-2 free-riding must NEVER fetch any cold expert not already committed in Stage 1."""
    rng = np.random.default_rng(303 if router_space == "score" else 304)
    ne, topk, nb = 96, 6, 12
    for trial in range(15):
        if router_space == "softmax":
            arr = rng.normal(0.0, 1.8, size=(nb, ne)).astype(np.float32)
            bias = None
        else:
            arr = np.abs(rng.normal(0.45, 0.25, size=(nb, ne))).astype(np.float32) + 0.05
            bias = rng.normal(0.0, 0.05, size=(ne,)).astype(np.float32)

        in_ram = np.zeros(ne, dtype=bool)
        in_ram[rng.choice(ne, size=ne // 2, replace=False)] = True
        slot_table = np.where(in_ram, np.arange(ne, dtype=np.int32), np.int32(-1))
        cold_pen = np.full(ne, np.float32(0.35 if router_space == "score" else 0.90), dtype=np.float32)
        depths = np.array([0, 1, 2, 3, 4, 1, 2, 3, 2, 3, 4, 5], dtype=np.uint32)
        bw = np.linspace(1.0, 1.35, nb, dtype=np.float32)
        rs = np.array([0.6] + [1.0] * (topk - 1), dtype=np.float32)

        idx_s1, _ = route_unified_tree_entropy_batch_union_numpy(
            arr, cold_pen, slot_table, topk,
            router_space=router_space, bias=bias, node_depth=depths,
            branch_weight=bw, rank_scale=rs, use_entropy_gating=True, batch_union=False,
        )
        idx_s2, w_s2 = route_unified_tree_entropy_batch_union_numpy(
            arr, cold_pen, slot_table, topk,
            router_space=router_space, bias=bias, node_depth=depths,
            branch_weight=bw, rank_scale=rs, use_entropy_gating=True, batch_union=True,
        )
        cold_s1 = {int(e) for e in idx_s1.reshape(-1) if not in_ram[int(e)]}
        cold_s2 = {int(e) for e in idx_s2.reshape(-1) if not in_ram[int(e)]}
        assert cold_s2.issubset(cold_s1), f"Trial {trial}: Stage 2 added cold experts {cold_s2 - cold_s1}"
        assert np.all(np.isfinite(w_s2))


@pytest.mark.parametrize("mode", ["calibrated", "zero_shot_online", "burst_co_design"])
def test_all_three_modes_end_to_end_lifecycle(mode: str) -> None:
    """Verify full step lifecycle and exact slot conservation across all 3 declarative modes."""
    rng = np.random.default_rng(404)
    n_layers, n_experts, topk = 8, 64, 4
    total_slots = n_layers * 32
    cfg = UnifiedEngineConfig(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        total_slots=total_slots,
        cap_lo=16,
        cap_hi=48,
        mode=mode,
        enabled=True,
        calibrated_deltas=tuple(np.linspace(0.05, 0.40, n_layers).tolist()) if mode == "calibrated" else None,
        rebalance_interval=2,
    )
    engine = UnifiedLuckyRouteEngine(cfg)
    # Warm initial cache slots so online & calibrated routing both exercise non-trivial routing
    init_counts = [np.exp(-0.08 * np.arange(n_experts)) * 100.0 for _ in range(n_layers)]
    engine.warm_cache_from_counts(init_counts)

    # Ingest repeating code tokens so SAM can fire in burst_co_design mode
    code_prefix = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    engine.ingest_context(code_prefix + [200, 201] + code_prefix[:4])

    context_tail = list(code_prefix[:4])
    for step in range(8):
        prop = engine.propose_draft_tree(
            context_tail=context_tail,
            mtp_step_alphas=[0.85, 0.80, 0.75, 0.70],
        )
        assert 1 <= prop.verify_nodes <= 16
        assert prop.tree_attention_mask.shape == (prop.verify_nodes, prop.verify_nodes)
        assert bool(prop.tree_attention_mask[0, 0]) is True

        scores_list, biases_list = _make_random_scores(rng, n_layers, prop.verify_nodes, n_experts, "score")
        route_res = engine.route_verify_batch(
            layer_scores_or_logits=scores_list,
            proposal=prop,
            layer_biases=biases_list,
        )
        assert len(route_res.layer_indices) == n_layers
        assert 0.0 <= route_res.hit_rate <= 1.0

        accepted = [int(prop.token_ids[i]) for i in range(min(3, prop.verify_nodes))]
        commit_res = engine.commit_accepted_spine(
            accepted_tokens=accepted,
            proposed_draft_len=prop.draft_len,
        )
        assert commit_res.accepted_count == len(accepted)
        context_tail.extend(accepted)

        caps = engine.capacities
        assert int(np.sum(caps)) == total_slots
        assert int(np.min(caps)) >= cfg.cap_lo
        assert int(np.max(caps)) <= cfg.cap_hi

    caps_after, _, _ = engine.rebalance_capacities(force=True)
    assert int(np.sum(caps_after)) == total_slots

    snap = engine.telemetry_snapshot()
    snap_dict = snap.to_dict()
    assert snap.mode == mode
    assert snap.allocated_slots == total_slots
    assert snap.step_count == 8
    assert snap_dict["allocated_slots"] == total_slots
    if mode in ("zero_shot_online", "burst_co_design"):
        assert snap.regret_certificate is not None
        assert snap.regret_certificate["avg_step_regret_bound"] > 0.0
        # Deep layers should converge to higher penalties than shallow layers
        assert float(np.mean(engine.deltas[-2:])) >= float(np.mean(engine.deltas[:2]))


def test_burst_co_design_sam_expansion_and_cold_contraction() -> None:
    """Verify SAM triggers burst expansion when warm and contracts under cold-start pressure."""
    cfg = UnifiedEngineConfig.from_hardware_profile("DeepSeek-V4.1", mode="burst_co_design")
    engine = UnifiedLuckyRouteEngine(cfg)

    # Seed prompt with a long repeatable coding boilerplate sequence
    snippet = list(range(500, 520))
    engine.ingest_context(snippet + [999, 998] + snippet[:5])

    # Warm regime (99.6% hit rate) + matching suffix -> expands to SAM burst!
    prop_warm = engine.propose_draft_tree(
        context_tail=snippet[:5],
        mtp_step_alphas=[0.84, 0.80, 0.76, 0.72],
        hit_rate_override=0.996,
        apply_hysteresis=False,
    )
    assert prop_warm.sam_match is not None
    assert prop_warm.sam_match.match_len >= 4
    assert prop_warm.draft_len >= 8
    assert prop_warm.proposal_mode in ("sam_burst", "burst", "pruned_tree")

    # Cold-start regime (90.5% hit rate, non-matching suffix) -> contracts tightly to d <= 4!
    prop_cold = engine.propose_draft_tree(
        context_tail=[7001, 7002, 7003, 7004],
        mtp_step_alphas=[0.74, 0.68, 0.62, 0.56],
        hit_rate_override=0.905,
        apply_hysteresis=False,
    )
    assert prop_cold.sam_match is None
    assert prop_cold.draft_len <= 4
    assert prop_cold.draft_len < prop_warm.draft_len


def test_cache_guided_tree_pruning_and_causal_mask() -> None:
    """Verify explicit candidate tree pruning respects cold-cost pruning and causal attention mask."""
    cfg = UnifiedEngineConfig(
        n_layers=4,
        n_experts=32,
        topk=2,
        total_slots=4 * 16,
        cap_lo=8,
        cap_hi=24,
        mode="burst_co_design",
        tree_max_nodes=8,
        tree_lambda_io=0.25,
    )
    engine = UnifiedLuckyRouteEngine(cfg)

    # Build a small candidate tree with one cheap free-ride branch and one SSD-expensive branch
    candidates = [
        DraftTreeNode(0, -1, 0, 10, 0.0, 0.0, predicted_cold_experts=((0, 20),)),
        # Cheap branch shares root's cold expert (0, 20) -> 0 marginal SSD misses!
        DraftTreeNode(1, 0, 1, 11, -0.15, -0.15, predicted_cold_experts=((0, 20),)),
        DraftTreeNode(2, 1, 2, 12, -0.15, -0.30, predicted_cold_experts=((0, 20),)),
        # Expensive branch introduces 5 new cold experts despite slightly higher prob
        DraftTreeNode(
            3, 0, 1, 13, -0.10, -0.10,
            predicted_cold_experts=((0, 21), (1, 22), (2, 23), (3, 24), (3, 25)),
        ),
    ]
    prop = engine.propose_draft_tree(
        context_tail=[10],
        candidate_nodes=candidates,
        hit_rate_override=0.99,
        apply_hysteresis=False,
    )
    assert prop.proposal_mode == "pruned_tree"
    assert prop.pruned_tree is not None
    # Node 1 & 2 (zero marginal cost) must be selected cleanly with valid causal mask
    assert 1 in prop.pruned_tree.selected_node_ids
    mask = prop.tree_attention_mask
    nb = prop.verify_nodes
    for i in range(nb):
        assert bool(mask[i, i]) is True
        assert bool(mask[i, 0]) is True  # Every node attends to root anchor 0
        p = int(prop.parent_indices[i])
        if p >= 0:
            assert p < i  # Topological order
            assert bool(mask[i, p]) is True


def test_attach_to_omlx_runtime_adapter() -> None:
    """Verify drop-in oMLX runtime adapter attachment, routing calls, capacity sync, and detach."""

    class _DummySlots:
        def __init__(self, table: np.ndarray) -> None:
            self._slot_table_mx = table

    class _DummyOMLXRuntime:
        def __init__(self) -> None:
            self.caps_set: list[int] = []

        def set_layer_capacities(self, caps: list[int]) -> None:
            self.caps_set = list(caps)

    cfg = UnifiedEngineConfig(
        n_layers=4,
        n_experts=32,
        topk=4,
        total_slots=4 * 16,
        cap_lo=8,
        cap_hi=24,
        mode="zero_shot_online",
        router_space="score",
    )
    engine = UnifiedLuckyRouteEngine(cfg)
    dummy_rt = _DummyOMLXRuntime()
    adapter = attach_to_omlx_runtime(engine, dummy_rt)

    assert adapter.attached is True
    assert getattr(dummy_rt, "luckyroute_unified") is adapter
    assert sum(dummy_rt.caps_set) == cfg.total_slots

    rng = np.random.default_rng(707)
    scores = np.abs(rng.normal(0.5, 0.2, size=(5, 32))).astype(np.float32) + 0.05
    bias = np.zeros(32, dtype=np.float32)
    slot_table = np.where(np.arange(32) < 16, np.arange(32, dtype=np.int32), np.int32(-1))

    idx, w = adapter.route_scores(0, scores, bias, _DummySlots(slot_table), topk=4, route_scale=2.5)
    assert idx.shape == (5, 4)
    assert w.shape == (5, 4)
    assert np.allclose(np.sum(w, axis=-1), 2.5, atol=1e-4)

    prop = adapter.propose_speculative_step(context_tail=[1, 2, 3], mtp_step_alphas=[0.8, 0.75, 0.7])
    assert prop.verify_nodes >= 2
    c_res = adapter.commit_speculative_step(accepted_tokens=[1, 2, 3])
    assert c_res.accepted_count == 3

    adapter.detach()
    assert adapter.attached is False
    assert not hasattr(dummy_rt, "luckyroute_unified")


def test_omlx_adapter_softmax_and_dynamic_toggle_zero_ulp() -> None:
    """Verify softmax adapter path (Qwen4-style) and mid-run set_enabled(False) 0.0-ULP parity."""
    rng = np.random.default_rng(808)
    cfg = UnifiedEngineConfig.from_hardware_profile("Qwen4-35B", mode="zero_shot_online")
    # Build a compact 4-layer softmax engine with identical semantics for fast CPU verification
    small_cfg = UnifiedEngineConfig(
        n_layers=4,
        n_experts=32,
        topk=4,
        total_slots=4 * 16,
        cap_lo=8,
        cap_hi=24,
        mode="zero_shot_online",
        router_space="softmax",
    )
    assert cfg.router_space == "softmax"
    engine = UnifiedLuckyRouteEngine(small_cfg)
    engine.warm_cache_from_counts([np.linspace(50.0, 1.0, 32) for _ in range(4)])
    adapter = attach_to_omlx_runtime(engine)

    logits = rng.normal(0.0, 2.0, size=(6, 32)).astype(np.float32)
    slot_table = engine.clique_cache.get_slot_table(0)
    idx_on, w_on = adapter.route_softmax(0, logits, slot_table, topk=4, norm_topk_prob=True)
    assert idx_on.shape == (6, 4)
    assert np.allclose(np.sum(w_on, axis=-1), 1.0, atol=1e-4)

    # Dynamically disable engine mid-run -> must immediately revert to exact 0.0-ULP parity
    engine.set_enabled(False)
    idx_off, w_off = adapter.route_softmax(0, logits, slot_table, topk=4, norm_topk_prob=True)
    ref_idx, ref_w = route_exact_identity_softmax_numpy(logits, topk=4, norm_topk_prob=True)
    assert np.array_equal(idx_off, ref_idx)
    assert float(np.max(np.abs(w_off - ref_w))) == 0.0


def test_from_calibrated_profile_loads_real_artifact() -> None:
    """Verify UnifiedEngineConfig.from_calibrated_profile reads existing profile JSON cleanly."""
    from pathlib import Path

    prof_path = Path("/Users/Shared/projects/LuckyRoute/artifacts/deepseek_v41_profiles_v2.json")
    if not prof_path.exists():
        pytest.skip("Real profile artifact not present")
    import json

    raw = json.loads(prof_path.read_text())
    first_profile = next(iter(raw["profiles"].keys()))
    cfg = UnifiedEngineConfig.from_calibrated_profile(prof_path, first_profile, mode="calibrated")
    engine = UnifiedLuckyRouteEngine(cfg)
    assert engine.n_layers == cfg.n_layers
    assert int(np.sum(engine.capacities)) == cfg.total_slots

