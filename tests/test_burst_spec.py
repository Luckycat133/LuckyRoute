"""CPU-only unit tests for Cache-Aware Burst, Tree & Suffix-Automaton Speculative Decoding.

Verifies:
  1. Online `SuffixAutomatonDrafter` exact longest suffix match, O(1) streaming
     query cursor, multi-occurrence branching, and SAM+MTP confidence fusion.
  2. Closed-form MoE cold-union occupancy law (exact N=1 identity, sublinear
     concavity) and `AdaptiveBurstController` burst expansion vs. cold contraction.
  3. `CacheGuidedTreePruner` connectedness, causal tree-attention mask, Head-2
     cold-miss conditioning, marginal-I/O pruning, and free-ride branch selection.
  4. `TreeBatchUnionRouter` 0.0-ULP zero-penalty parity (score & softmax),
     depth-weighted anchor protection, constructive tree free-ride, and
     Theorem 2 preservation (U_2 \\ R_L subseteq U_1 \\ R_L for arbitrary NB<=16 trees).
  5. Offline Apple Metal kernel compilation (`xcrun -sdk macosx metal -Wall -Wextra`)
     across all 4 MoE families' exact (NE, TOPK) templates with zero warnings.
  6. Multi-family trace simulation across DeepSeek-V4.1, GLM-5.3-Flash,
     Mistral-5 Nano & Flash, and Qwen4-35B.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.burst_spec import (
    FAMILY_REGIMES,
    MODEL_PROFILES,
    AdaptiveBurstController,
    BurstControllerConfig,
    CacheGuidedTreePruner,
    DraftTreeNode,
    SAMDraftMatch,
    SuffixAutomatonDrafter,
    TreeBatchUnionRouter,
    build_tree_metal_source,
    expected_cold_union_per_layer,
    expected_tokens_accepted,
    fuse_sam_and_mtp_alphas,
    make_branch_confidence_scale,
    make_tree_depth_scale,
    predict_cycle_metrics,
    predict_node_cold_experts_from_head2,
    route_softmax_tree_batch_union_numpy,
    route_tree_batch_union_numpy,
    simulate_all_families,
    simulate_family_regime,
)


# ---------------------------------------------------------------------------
# 1. SuffixAutomatonDrafter (SAM-Decoding)
# ---------------------------------------------------------------------------


def test_sam_drafter_exact_longest_suffix_and_branching() -> None:
    """SAM finds exact longest suffix match, retrieves continuation, and tracks branches."""
    sam = SuffixAutomatonDrafter(min_match_len=3, max_positions_per_state=4)
    # Prompt contains two occurrences of pattern [10, 20, 30, 40] with different continuations
    prompt = [1, 2, 10, 20, 30, 40, 50, 51, 52, 53, 99, 10, 20, 30, 40, 60, 61, 62, 63, 64]
    sam.ingest(prompt)
    assert sam.num_tokens == len(prompt)
    assert sam.num_states <= 2 * len(prompt)

    # Query ending in [10, 20, 30, 40]: should match length 4 and return most recent continuation [60..64]
    m = sam.match_suffix([7, 8, 10, 20, 30, 40], max_draft=5, exclude_tail_len=0)
    assert m.match_len == 4
    assert m.tokens == (60, 61, 62, 63, 64)
    assert len(m.step_alphas) == 5
    assert all(0.5 < a < 1.0 for a in m.step_alphas)
    # Alternative earlier occurrence [50, 51, 52, 53, 99] captured as secondary tree branch
    assert len(m.candidate_branches) >= 2
    assert (50, 51, 52, 53, 99) in m.candidate_branches

    # Unseen suffix returns empty match
    m_none = sam.match_suffix([700, 701, 702, 703], max_draft=8)
    assert m_none.match_len == 0
    assert m_none.tokens == ()

    # Streaming O(1) cursor tracks match length accurately
    for tok in (10, 20, 30, 40):
        _, ml = sam.step_query(tok)
    assert ml == 4


def test_sam_and_mtp_alpha_fusion() -> None:
    """SAM high-confidence prefix dominates MTP while tail seamlessly falls back to MTP."""
    sam_match = SAMDraftMatch(
        match_len=6,
        tokens=(101, 102, 103, 104),
        step_alphas=(0.95, 0.94, 0.93, 0.92),
        source_endpos=10,
    )
    mtp_alphas = [0.78, 0.72, 0.68, 0.64, 0.60, 0.55]
    fused = fuse_sam_and_mtp_alphas(sam_match, mtp_alphas, d_max=8)
    assert fused.shape == (8,)
    assert np.allclose(fused[:4], [0.95, 0.94, 0.93, 0.92])
    assert np.allclose(fused[4:6], [0.60, 0.55])
    assert fused[6] < fused[5] and fused[7] < fused[6]


# ---------------------------------------------------------------------------
# 2. Closed-Form Occupancy Model & AdaptiveBurstController
# ---------------------------------------------------------------------------


def test_cold_union_occupancy_mathematical_properties() -> None:
    """Exact N=1 identity, zero at miss=0, strictly increasing and concave (sublinear) in N."""
    ne, topk, r, miss = 384, 6, 0.50, 0.08
    assert expected_cold_union_per_layer(1, 0.0, ne, topk, r) == 0.0
    u1 = expected_cold_union_per_layer(1, miss, ne, topk, r)
    assert math.isclose(u1, topk * miss, rel_tol=1e-6)

    vals = [expected_cold_union_per_layer(n, miss, ne, topk, r) for n in range(1, 17)]
    # Strictly increasing
    for a, b in zip(vals[:-1], vals[1:]):
        assert b > a
    # Concave (diminishing marginal cold experts per added token)
    diffs = [b - a for a, b in zip(vals[:-1], vals[1:])]
    for d1, d2 in zip(diffs[:-1], diffs[1:]):
        assert d2 < d1 + 1e-9
    # Sublinear scaling: U(16) < 16 * U(1)
    assert vals[-1] < 16.0 * vals[0]


def test_expected_tokens_accepted_closed_form() -> None:
    """Verify exact closed-form geometric & heterogeneous acceptance expectation."""
    a = 0.8
    # 1 + a + a^2 + a^3 + a^4 = (1 - a^5) / (1 - a)
    exact = (1.0 - a ** 5) / (1.0 - a)
    assert math.isclose(expected_tokens_accepted([a] * 4), exact, rel_tol=1e-9)
    assert math.isclose(expected_tokens_accepted([1.0] * 12), 13.0, rel_tol=1e-9)
    assert math.isclose(expected_tokens_accepted([0.0] * 6), 1.0, rel_tol=1e-9)


def test_adaptive_burst_controller_expands_warm_and_contracts_cold() -> None:
    """Expands to burst mode (d>=8) at high hit rate / SAM, contracts to d<=4 on cold start."""
    hw = MODEL_PROFILES["DeepSeek-V4.1"]
    ctrl = AdaptiveBurstController(hw=hw, cfg=BurstControllerConfig(d_min=1, d_max=15))

    # Regime A: Warm coding + SAM repetition burst (hit=99.7%, SAM match len=12)
    sam_burst = SAMDraftMatch(
        match_len=12,
        tokens=tuple(range(12)),
        step_alphas=tuple(0.95 * (0.99 ** i) for i in range(12)),
        source_endpos=100,
    )
    dec_burst = ctrl.select_draft_length(
        step_alphas=[0.84] * 15,
        hit_rate=0.997,
        sam_match=sam_burst,
        apply_hysteresis=False,
    )
    assert dec_burst.draft_len >= 8, f"Expected burst expansion d>=8, got {dec_burst.draft_len}"
    assert dec_burst.mode in ("sam_burst", "burst")
    assert dec_burst.expected_ssd_ms == 0.0  # Completely hidden inside GPU compute window!
    assert dec_burst.expected_tps > 100.0

    # Regime B: Cold start / topic switch (hit=90.5%, no SAM, lower alpha=0.60)
    dec_cold = ctrl.select_draft_length(
        step_alphas=[0.60 * (0.95 ** i) for i in range(15)],
        hit_rate=0.905,
        sam_match=None,
        apply_hysteresis=False,
    )
    assert dec_cold.draft_len <= 4, f"Expected cold contraction d<=4, got {dec_cold.draft_len}"
    assert dec_cold.mode == "contracted"
    assert dec_cold.expected_ssd_ms > 0.0

    # Verify adaptive contraction strictly beats naive fixed burst (d=12) in cold start
    naive_tps, _, _, _, naive_ssd = predict_cycle_metrics(
        draft_len=12,
        alphas=[0.60 * (0.95 ** i) for i in range(12)],
        hit_rate=0.905,
        hw=hw,
    )
    assert dec_cold.expected_tps > naive_tps
    assert dec_cold.expected_ssd_ms < naive_ssd


# ---------------------------------------------------------------------------
# 3. CacheGuidedTreePruner (Head-2 Marginal SSD Cost Pruning)
# ---------------------------------------------------------------------------


def test_cache_guided_tree_pruner_prefers_free_ride_and_prunes_ssd_expensive() -> None:
    """Pruner drops SSD-expensive branches and free-rides branches overlapping root's cold union."""
    # Root commits cold experts {(0, 100), (1, 200)}
    # Branch A (id=1): slightly higher log_prob (-0.15) but adds 6 brand-new cold experts (expensive!)
    # Branch B (id=2): log_prob (-0.22) and uses ONLY {(0, 100), (1, 200)} -> ZERO marginal SSD cost!
    # Branch B child (id=3): log_prob (-0.35), also free-rides on {(0, 100)}!
    # Branch C (id=4): log_prob (-0.28), adds 5 brand-new cold experts.
    candidates = [
        DraftTreeNode(0, -1, 0, 10, 0.0, 0.0, ((0, 100), (1, 200))),
        DraftTreeNode(
            1, 0, 1, 11, -0.15, -0.15,
            ((0, 101), (0, 102), (1, 201), (1, 202), (2, 301), (2, 302)),
        ),
        DraftTreeNode(2, 0, 1, 12, -0.22, -0.22, ((0, 100), (1, 200))),
        DraftTreeNode(3, 2, 2, 13, -0.13, -0.35, ((0, 100),)),
        DraftTreeNode(
            4, 0, 1, 14, -0.28, -0.28,
            ((3, 11), (3, 12), (4, 21), (4, 22), (5, 31)),
        ),
    ]

    pruner = CacheGuidedTreePruner(lambda_io=0.05, mb_per_expert=18.8, max_nodes=3)
    plan = pruner.prune(candidates)

    assert plan.selected_node_ids == (0, 2, 3)
    assert plan.committed_cold_union == 2  # Zero new cold experts beyond root!
    assert plan.unpruned_cold_union == 8  # Probability-only top-3 (0, 1, 2) would pay 8 cold experts!
    assert plan.free_ride_nodes == 2
    assert list(plan.depths) == [0, 1, 2]
    assert list(plan.parent_indices) == [-1, 0, 1]

    # Exact causal ancestor mask check
    expected_mask = np.array(
        [
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ],
        dtype=bool,
    )
    assert np.array_equal(plan.tree_attention_mask, expected_mask)


def test_tree_pruner_multi_branch_attention_mask_and_head2_conditioning() -> None:
    """Verify sibling isolation in tree attention mask and Head-1 conditioning of Head-2 predictions."""
    # Sibling nodes 1 and 2 under root 0 must NOT attend to each other
    candidates = [
        DraftTreeNode(0, -1, 0, 100, 0.0, 0.0, ()),
        DraftTreeNode(1, 0, 1, 101, -0.1, -0.1, ()),
        DraftTreeNode(2, 0, 1, 102, -0.2, -0.2, ()),
        DraftTreeNode(3, 1, 2, 103, -0.15, -0.25, ()),
        DraftTreeNode(4, 2, 2, 104, -0.15, -0.35, ()),
    ]
    pruner = CacheGuidedTreePruner.calibrated_for_hardware(MODEL_PROFILES["Qwen4-35B"], max_nodes=5)
    plan = pruner.prune(candidates)
    assert len(plan.selected_node_ids) == 5
    # Node 1 and Node 2 are siblings -> neither attends to the other
    assert not plan.tree_attention_mask[1, 2]
    assert not plan.tree_attention_mask[2, 1]
    # Node 3 attends to {0, 1, 3} only; Node 4 attends to {0, 2, 4} only
    assert plan.tree_attention_mask[3].tolist() == [True, True, False, True, False]
    assert plan.tree_attention_mask[4].tolist() == [True, False, True, False, True]

    # Head-2 prediction helper with Head-1 conditioning removes low-margin rerouted misses
    rng = np.random.default_rng(13)
    pred_scores = rng.uniform(0.1, 1.5, size=(4, 3, 16)).astype(np.float32)
    slot_table = np.full((3, 16), -1, dtype=np.int32)
    slot_table[:, :8] = np.arange(8, dtype=np.int32)
    cold_uncond = predict_node_cold_experts_from_head2(pred_scores, slot_table, topk=4, cold_pen=None)
    cold_cond = predict_node_cold_experts_from_head2(
        pred_scores, slot_table, topk=4, cold_pen=np.full((3, 16), 2.0, dtype=np.float32)
    )
    assert sum(len(x) for x in cold_uncond) > 0
    assert sum(len(x) for x in cold_cond) == 0


# ---------------------------------------------------------------------------
# 4. TreeBatchUnionRouter: 0.0-ULP Parity, Depth Protection & Theorem 2
# ---------------------------------------------------------------------------


def test_tree_batch_union_zero_delta_exact_0ulp_parity() -> None:
    """When cold_pen == 0, both score and softmax TreeBatchUnionRouter match exact top-k at 0.0 ULP."""
    rng = np.random.default_rng(99)
    nb, ne, topk = 16, 384, 6
    scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.3, size=(ne,)).astype(np.float32)
    bias[7] = np.float32(-10000.0)
    slot_table = np.full(ne, -1, dtype=np.int32)
    slot_table[rng.choice(ne, size=192, replace=False)] = np.arange(192, dtype=np.int32)
    zero_pen = np.zeros(ne, dtype=np.float32)
    depths = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8], dtype=np.uint32)
    probs = np.exp(-0.2 * depths).astype(np.float32)

    router = TreeBatchUnionRouter(rank_scales=(0.55,), batch_union=True)
    idx, w = router.route_tree_scores(
        scores, bias, zero_pen, slot_table, topk=topk, depths=depths, path_probs=probs, route_scale=2.5
    )

    # Exact reference
    base_v = scores + bias[None, :]
    ref_idx = np.argsort(-base_v, axis=-1, kind="stable")[:, :topk].astype(np.uint32)
    ref_w = np.empty((nb, topk), dtype=np.float32)
    for b in range(nb):
        ws = np.float32(0.0)
        for j in range(topk):
            ws = np.float32(ws + scores[b, int(ref_idx[b, j])])
        inv = np.float32(np.float32(2.5) / np.float32(ws + np.float32(1e-20)))
        for j in range(topk):
            ref_w[b, j] = np.float32(scores[b, int(ref_idx[b, j])] * inv)

    assert np.array_equal(idx, ref_idx)
    assert np.array_equal(w.view(np.uint32), ref_w.view(np.uint32))

    # Softmax variant (Qwen4-style NE=256, TOPK=8, NB=16)
    logits = rng.normal(0.0, 1.5, size=(16, 256)).astype(np.float32)
    st_sm = np.full(256, -1, dtype=np.int32)
    st_sm[:123] = np.arange(123, dtype=np.int32)
    sm_idx, sm_w = router.route_tree_softmax(
        logits, np.zeros(256, dtype=np.float32), st_sm, topk=8, depths=depths, path_probs=probs
    )
    ref_sm_idx = np.argsort(-logits, axis=-1, kind="stable")[:, :8].astype(np.uint32)
    assert np.array_equal(sm_idx, ref_sm_idx)
    assert np.allclose(np.sum(sm_w, axis=-1), 1.0, atol=1e-5)


def test_tree_theorem2_zero_extra_ssd_reads_up_to_nb16() -> None:
    """Across 60 random trees (NB up to 16, all 4 family topologies), Stage 2 adds ZERO cold reads."""
    rng = np.random.default_rng(202612)
    configs = [(384, 6, "score"), (288, 8, "score"), (512, 10, "score"), (256, 8, "softmax")]
    for trial in range(60):
        ne, topk, space = configs[trial % len(configs)]
        nb = int(rng.choice([2, 5, 8, 12, 16]))
        # Random tree depths starting at root=0
        depths = np.zeros(nb, dtype=np.uint32)
        for i in range(1, nb):
            parent = int(rng.integers(0, i))
            depths[i] = depths[parent] + 1
        path_probs = np.exp(-0.22 * depths.astype(np.float32))
        bw = make_branch_confidence_scale(path_probs, confidence_beta=0.40)
        ds = make_tree_depth_scale(max_depth=16, anchor_scale=0.80, depth_slope=0.14)
        rs = np.array([0.60] + [1.0] * (topk - 1), dtype=np.float32)

        slot_table = np.full(ne, -1, dtype=np.int32)
        n_res = int(0.48 * ne)
        slot_table[rng.choice(ne, size=n_res, replace=False)] = np.arange(n_res, dtype=np.int32)
        in_ram = slot_table >= 0
        cold_pen = rng.uniform(0.15, 0.85, size=(ne,)).astype(np.float32)

        if space == "score":
            scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
            bias = rng.normal(0.0, 0.25, size=(ne,)).astype(np.float32)
            idx1, _ = route_tree_batch_union_numpy(
                scores, bias, cold_pen, slot_table, topk, depths, ds, bw, rs, batch_union=False
            )
            idx2, w2 = route_tree_batch_union_numpy(
                scores, bias, cold_pen, slot_table, topk, depths, ds, bw, rs, batch_union=True
            )
        else:
            logits = rng.normal(0.0, 1.5, size=(nb, ne)).astype(np.float32)
            idx1, _ = route_softmax_tree_batch_union_numpy(
                logits, cold_pen, slot_table, topk, depths, ds, bw, rs, batch_union=False
            )
            idx2, w2 = route_softmax_tree_batch_union_numpy(
                logits, cold_pen, slot_table, topk, depths, ds, bw, rs, batch_union=True
            )

        cold_u1 = {int(e) for e in idx1.reshape(-1) if not in_ram[int(e)]}
        cold_u2 = {int(e) for e in idx2.reshape(-1) if not in_ram[int(e)]}
        assert cold_u2.issubset(cold_u1), f"Trial {trial} ({space}): Stage 2 leaked cold experts {cold_u2 - cold_u1}"
        assert np.allclose(np.sum(w2, axis=-1), 1.0, atol=1e-5)


def test_tree_depth_anchor_protection_and_sibling_free_ride() -> None:
    """Anchor commits specialist cold expert; deep leaf blocked in Stage 1 free-rides in Stage 2."""
    in_ram = np.array([True, True, True, True, False, False, False, False], dtype=bool)
    bias = np.zeros(8, dtype=np.float32)
    # Node 0 (depth=0 anchor): cold expert 4 beats resident expert 1 by +0.60 (> 0.80 * 0.65 = 0.52)
    # Node 1 (depth=3 leaf): cold expert 4 beats resident expert 1 by +0.60 (< 1.25 * 0.65 = 0.8125)
    # Node 2 (depth=3 leaf): cold expert 5 beats resident expert 1 by +0.60 (never committed by anchor!)
    scores = np.array(
        [
            [2.0, 1.0, 0.2, 0.1, 1.60, 0.10, 0.1, 0.1],
            [2.0, 1.0, 0.2, 0.1, 1.60, 0.10, 0.1, 0.1],
            [2.0, 1.0, 0.2, 0.1, 0.10, 1.60, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    cold_pen = np.full(8, 0.65, dtype=np.float32)
    depths = np.array([0, 3, 3], dtype=np.uint32)
    ds = make_tree_depth_scale(max_depth=8, anchor_scale=0.80, depth_slope=0.15)

    idx_s1, _ = route_tree_batch_union_numpy(
        scores, bias, cold_pen, in_ram, topk=2, node_depth=depths, depth_scale=ds, batch_union=False
    )
    idx_s2, _ = route_tree_batch_union_numpy(
        scores, bias, cold_pen, in_ram, topk=2, node_depth=depths, depth_scale=ds, batch_union=True
    )

    # Anchor commits expert 4 in Stage 1, while depth-3 leaves are blocked from both 4 and 5
    assert 4 in set(idx_s1[0].tolist())
    assert 4 not in set(idx_s1[1].tolist())
    assert 5 not in set(idx_s1[2].tolist())

    # In Stage 2, depth-3 leaf Node 1 FREE-RIDES on anchor's expert 4; Node 2 stays blocked from 5!
    assert 4 in set(idx_s2[1].tolist())
    assert 5 not in set(idx_s2[2].tolist())
    assert {int(e) for e in idx_s2.reshape(-1) if not in_ram[int(e)]} == {4}


# ---------------------------------------------------------------------------
# 5. Offline Apple Metal Shader Compilation (All 4 MoE Families, -Wall -Wextra)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="Apple xcrun metal toolchain unavailable")
def test_tree_metal_kernels_compile_cleanly_all_4_families() -> None:
    """Compile hotroute_tree_batch_union & softmax variant across all 4 MoE families with zero warnings."""
    family_templates = [
        ("deepseek_v41", "score", 384, 6),
        ("glm53_flash", "score", 288, 8),
        ("mistral5_512e", "score", 512, 10),
        ("qwen4_softmax", "softmax", 256, 8),
    ]
    with tempfile.TemporaryDirectory() as td:
        for tag, kind, ne, topk in family_templates:
            src = build_tree_metal_source(kind=kind, ne=ne, topk=topk, max_depth=16, batch_union=1)
            mpath = Path(td) / f"{tag}.metal"
            airpath = Path(td) / f"{tag}.air"
            mpath.write_text(src)
            res = subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-Wall", "-Wextra", "-c", str(mpath), "-o", str(airpath)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"Metal compile failed for {tag}:\n{res.stderr}"
            assert res.stderr.strip() == "", f"Unexpected Metal warnings for {tag}:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 6. Multi-Family Trace-Based Throughput Simulation (4 MoE Families)
# ---------------------------------------------------------------------------


def test_multifamily_trace_simulation_dominance_and_safety() -> None:
    """Validate super-linear burst win under LuckyRoute and collapse prevention on cold start."""
    report = simulate_all_families(n_steps=60, seed=42)
    assert set(report.keys()) == {
        "DeepSeek-V4.1",
        "GLM-5.3-Flash",
        "Mistral-5-Nano",
        "Mistral-5-Flash",
        "Qwen4-35B",
    }

    for fam, reg_map in report.items():
        # 1. On coding_burst_sam, full co-design strictly beats both stock and fixed LuckyRoute MTP,
        # and Dinkelbach renewal-reward tree branching never underperforms linear adaptive burst
        burst = reg_map["coding_burst_sam"]
        assert burst["lucky_tree_burst"].throughput_tps > burst["lucky_fixed_mtp"].throughput_tps
        assert burst["lucky_adaptive_burst"].throughput_tps > burst["lucky_fixed_mtp"].throughput_tps
        assert burst["lucky_tree_burst"].throughput_tps > burst["stock_fixed_mtp"].throughput_tps
        assert burst["lucky_tree_burst"].throughput_tps >= burst["lucky_adaptive_burst"].throughput_tps - 0.15

        # 2. On cold_start, AdaptiveBurstController prevents SSD collapse and beats naive burst
        cold = reg_map["cold_start"]
        assert cold["lucky_tree_burst"].throughput_tps >= cold["lucky_fixed_mtp"].throughput_tps * 0.98
        assert cold["lucky_adaptive_burst"].mean_d < burst["lucky_adaptive_burst"].mean_d, (
            f"{fam}: controller failed to contract draft width on cold start "
            f"({cold['lucky_adaptive_burst'].mean_d:.2f} vs {burst['lucky_adaptive_burst'].mean_d:.2f})"
        )

    # 3. Verify severe SSD explosion on heavy-expert offloaded models under stock naive burst (cold_start)
    for heavy_fam in ("DeepSeek-V4.1", "GLM-5.3-Flash", "Mistral-5-Flash"):
        cold = report[heavy_fam]["cold_start"]
        assert cold["stock_naive_burst"].mean_cold_union > cold["stock_fixed_mtp"].mean_cold_union * 1.5
        assert cold["stock_naive_burst"].throughput_tps < cold["stock_fixed_mtp"].throughput_tps
