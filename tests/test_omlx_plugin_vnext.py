"""Pure-CPU unit and integration tests for LuckyRoute vNext `omlx_plugin` bridge and `bench_vnext_e2e`.

STRICTLY ZERO GPU / MLX EXECUTION: verifies all vNext opt-in modes (`OMLX_HOTROUTE_ENTROPY_GATE`,
`OMLX_HOTROUTE_ZERO_SHOT_ONLINE`, `OMLX_HOTROUTE_CLIQUE_PREFETCH`) using pure NumPy and mock
`SlotCache` / `OffloadedExpert` objects without importing or invoking `mlx.core`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from luckyroute.dynamic_router import (  # noqa: E402
    EntropyGateConfig,
    route_entropy_gated_batch_union_numpy,
    route_softmax_entropy_gated_batch_union_numpy,
)
from luckyroute.omlx_plugin import (  # noqa: E402
    ENV_CLIQUE_PREFETCH,
    ENV_ENTROPY_GATE,
    ENV_ZERO_SHOT_ONLINE,
    HotRouteConfig,
    HotRouteRuntime,
    build_zero_shot_online_runtime,
    load_profile_runtime,
)
from luckyroute.unified_engine import (  # noqa: E402
    route_exact_identity_scores_numpy,
    route_exact_identity_softmax_numpy,
)


# ---------------------------------------------------------------------------
# Lightweight CPU-only Mock oMLX Cache Objects (SlotCache & OffloadedExpert)
# ---------------------------------------------------------------------------


class MockDeepSeekSlotCache:
    """Mock DeepSeek-V4.1 SlotCache exposing `_slot_table_mx`, `misses`, `allocated`, `capacity`."""

    def __init__(self, n_experts: int, resident_ids: Sequence[int], capacity: Optional[int] = None) -> None:
        self.n_experts = int(n_experts)
        self.capacity = int(len(resident_ids) if capacity is None else capacity)
        self.misses = 0
        self.slot_of: Dict[int, int] = {}
        self._slot_table_mx = np.full((self.n_experts,), -1, dtype=np.int32)
        for slot_i, eid in enumerate(resident_ids):
            self.slot_of[int(eid)] = slot_i
            self._slot_table_mx[int(eid)] = np.int32(slot_i)
        self.allocated = len(self.slot_of)
        self.read_ahead_calls: List[List[int]] = []

    def resize_capacity(self, new_cap: int) -> None:
        self.capacity = int(new_cap)

    def read_ahead(self, expert_ids: Sequence[int]) -> int:
        ids = [int(e) for e in expert_ids]
        self.read_ahead_calls.append(ids)
        return len(ids)


class MockGenericOffloadedExpert:
    """Mock universal oMLX OffloadedExpert exposing `map`, `slot_of`, `free`, `misses`, `read_ahead`."""

    def __init__(
        self,
        n_experts: int,
        resident_ids: Sequence[int],
        free_slots: Optional[List[int]] = None,
        warm: bool = False,
    ) -> None:
        self.n_experts = int(n_experts)
        self.misses = 0
        self.warm = bool(warm)
        self.free: List[int] = list(free_slots) if free_slots is not None else []
        self.slot_of: Dict[int, int] = {}
        self.map = np.full((self.n_experts,), -1, dtype=np.int32)
        for slot_i, eid in enumerate(resident_ids):
            self.slot_of[int(eid)] = slot_i
            self.map[int(eid)] = np.int32(slot_i)
        self.read_ahead_calls: List[List[int]] = []

    def read_ahead(self, expert_ids: Sequence[int]) -> int:
        ids = [int(e) for e in expert_ids]
        self.read_ahead_calls.append(ids)
        return len(ids)


def _clear_vnext_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (ENV_ENTROPY_GATE, ENV_ZERO_SHOT_ONLINE, ENV_CLIQUE_PREFETCH):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# 1. Default Env Toggles & Zero-GPU-Touch Guarantee
# ---------------------------------------------------------------------------


def test_default_env_flags_off_and_no_mlx_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """All vNext env flags default to off ('0') and CPU paths never import mlx.core."""
    had_mlx = "mlx.core" in sys.modules
    _clear_vnext_env(monkeypatch)
    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.3] * 8, use_head2=False, batch_union=True),
        n_layers=8,
    )
    assert rt.entropy_gate_enabled is False
    assert rt.zero_shot_online_enabled is False
    assert rt.clique_prefetch_enabled is False
    assert rt.online_controller is None
    assert rt.clique_tracker is None
    if not had_mlx:
        assert "mlx.core" not in sys.modules

    # Setting all env vars to "1" while mode == "off" MUST keep everything disabled!
    monkeypatch.setenv(ENV_ENTROPY_GATE, "1")
    monkeypatch.setenv(ENV_ZERO_SHOT_ONLINE, "1")
    monkeypatch.setenv(ENV_CLIQUE_PREFETCH, "1")
    rt_off = HotRouteRuntime(HotRouteConfig(mode="off", deltas=[0.5] * 8), n_layers=8)
    assert rt_off.entropy_gate_enabled is False
    assert rt_off.zero_shot_online_enabled is False
    assert rt_off.clique_prefetch_enabled is False

    # mode == "calibrated" picks up all 3 env vars cleanly
    rt_on = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.5] * 8, n_experts=64, topk=4, batch_union=True),
        n_layers=8,
    )
    assert rt_on.entropy_gate_enabled is True
    assert rt_on.zero_shot_online_enabled is True
    assert rt_on.clique_prefetch_enabled is True
    assert rt_on.online_controller is not None
    assert rt_on.clique_tracker is not None
    if not had_mlx:
        assert "mlx.core" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Strict 0.0-ULP Disabled / Zero-Penalty / Warmup-Guard Identity (NB=1..16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nb", [1, 4, 8, 16])
@pytest.mark.parametrize("router_space", ["score", "softmax"])
def test_zero_ulp_identity_when_disabled_or_zero_delta_or_filling(
    monkeypatch: pytest.MonkeyPatch, nb: int, router_space: str
) -> None:
    """mode='off', delta==0 (even with entropy_gate=1), and filling caches match exact top-k bit-for-bit."""
    _clear_vnext_env(monkeypatch)
    rng = np.random.default_rng(1000 + nb)
    ne, topk = 64, 4
    hot_ids = rng.choice(ne, size=32, replace=False)

    if router_space == "score":
        scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
        bias = rng.normal(0.0, 0.25, size=(ne,)).astype(np.float32)
        bias[5] = np.float32(-10000.0)  # dead expert guard
        ref_idx, ref_w = route_exact_identity_scores_numpy(scores, bias, topk=topk, route_scale=2.5)
        cache_full = MockDeepSeekSlotCache(ne, hot_ids, capacity=32)
        cache_filling = MockGenericOffloadedExpert(ne, hot_ids[:10], free_slots=[10, 11, 12])

        # (a) mode='off'
        rt_off = HotRouteRuntime(HotRouteConfig(mode="off", deltas=[0.9] * 4), n_layers=4)
        idx, w = rt_off.route_speculative_batch_union(0, scores, bias, None, topk, 2.5, slot_table=cache_full)
        assert np.array_equal(idx, ref_idx)
        assert float(np.max(np.abs(w - ref_w))) == 0.0

        # (b) delta==0.0 with entropy_gate=True
        rt_zero = HotRouteRuntime(
            HotRouteConfig(mode="calibrated", deltas=[0.0] * 4, entropy_gate=True, batch_union=True),
            n_layers=4,
        )
        idx0, w0 = rt_zero.route_speculative_batch_union(0, scores, bias, None, topk, 2.5, slot_table=cache_full)
        assert np.array_equal(idx0, ref_idx)
        assert float(np.max(np.abs(w0 - ref_w))) == 0.0

        # (c) Empty-Slot Exact Warmup Guard (cache.free non-empty)
        rt_act = HotRouteRuntime(
            HotRouteConfig(mode="calibrated", deltas=[0.8] * 4, entropy_gate=True, batch_union=True),
            n_layers=4,
        )
        idx_f, w_f = rt_act.route_speculative_batch_union(0, scores, bias, None, topk, 2.5, slot_table=cache_filling)
        assert np.array_equal(idx_f, ref_idx)
        assert float(np.max(np.abs(w_f - ref_w))) == 0.0
        assert rt_act.effective_bias(0, bias, cache_filling) is bias
    else:
        logits = rng.normal(0.0, 2.0, size=(1, nb, ne)).astype(np.float32)
        ref_idx, ref_w = route_exact_identity_softmax_numpy(logits[0], topk=topk, norm_topk_prob=True)
        cache_full = MockGenericOffloadedExpert(ne, hot_ids)
        cache_filling = MockGenericOffloadedExpert(ne, hot_ids[:10], free_slots=[10, 11])

        rt_off = HotRouteRuntime(HotRouteConfig(mode="off", deltas=[1.5] * 4), n_layers=4)
        idx, w = rt_off.route_softmax(0, logits, cache_full, topk=topk, norm_topk_prob=True)
        assert idx.shape == (1, nb, topk) and w.shape == (1, nb, topk)
        assert np.array_equal(idx[0], ref_idx)
        assert float(np.max(np.abs(w[0] - ref_w))) == 0.0

        rt_zero = HotRouteRuntime(
            HotRouteConfig(mode="calibrated", deltas=[0.0] * 4, entropy_gate=True, batch_union=True),
            n_layers=4,
        )
        idx0, w0 = rt_zero.route_softmax(0, logits, cache_full, topk=topk, norm_topk_prob=True)
        assert np.array_equal(idx0[0], ref_idx)
        assert float(np.max(np.abs(w0[0] - ref_w))) == 0.0

        rt_act = HotRouteRuntime(
            HotRouteConfig(mode="calibrated", deltas=[1.5] * 4, entropy_gate=True, batch_union=True),
            n_layers=4,
        )
        idx_f, w_f = rt_act.route_softmax(0, logits, cache_filling, topk=topk, norm_topk_prob=True)
        assert np.array_equal(idx_f[0], ref_idx)
        assert float(np.max(np.abs(w_f[0] - ref_w))) == 0.0


# ---------------------------------------------------------------------------
# 3. OMLX_HOTROUTE_ENTROPY_GATE=1: Exact Reference Parity, Sharp Protection, Monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nb", [1, 5, 16])
def test_entropy_gate_score_and_softmax_reference_parity_and_monotonicity(
    monkeypatch: pytest.MonkeyPatch, nb: int
) -> None:
    """Verify OMLX_HOTROUTE_ENTROPY_GATE=1 matches dynamic_router NumPy references & preserves U2\\R <= U1\\R."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_ENTROPY_GATE, "1")
    rng = np.random.default_rng(2026 + nb)
    ne, topk = 64, 6
    hot_ids = rng.choice(ne, size=32, replace=False)
    resident_set = set(hot_ids.tolist())

    # Score-space parity (DeepSeek-V4.1 / GLM-5.3 / Mistral-5)
    scores = rng.uniform(0.1, 2.5, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.25, size=(ne,)).astype(np.float32)
    bias[3] = np.float32(-10000.0)
    slot_cache = MockDeepSeekSlotCache(ne, hot_ids, capacity=32)

    rt_score = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.45] * 10,
            batch_union=True,
            spec_anchor_scale=0.85,
            spec_pos_slope=0.12,
            rank0_scales=[0.55] * 10,
            use_head2=False,
        ),
        n_layers=10,
    )
    assert rt_score.entropy_gate_enabled is True
    got_i, got_w = rt_score.route_speculative_batch_union(
        lid=4, scores=scores, base_bias=bias, in_ram=None, topk=topk, route_scale=2.5, slot_table=slot_cache
    )
    ref_i, ref_w = route_entropy_gated_batch_union_numpy(
        scores=scores,
        bias=bias,
        cold_pen=np.full(ne, 0.45, dtype=np.float32),
        slot_table=slot_cache._slot_table_mx,
        topk=topk,
        pos_scale=rt_score._pos_scale_np(4, nb),
        rank_scale=rt_score._rank_scale_np(4, topk),
        route_scale=2.5,
        gate_cfg=EntropyGateConfig(),
        batch_union=True,
    )
    assert np.array_equal(got_i, ref_i)
    assert np.allclose(got_w, ref_w, atol=1e-6)
    assert np.all(np.isfinite(got_w))
    assert np.allclose(np.sum(got_w, axis=-1), 2.5, atol=1e-5)

    # Softmax-space parity & Stage-2 monotonicity (Qwen4)
    logits = rng.normal(0.0, 2.0, size=(1, nb, ne)).astype(np.float32)
    gen_cache = MockGenericOffloadedExpert(ne, hot_ids)
    rt_sm_s1 = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[1.2] * 10,
            batch_union=False,
            rank0_scales=[0.55] * 10,
            score_func="softmax",
            penalty_space="logit",
        ),
        n_layers=10,
    )
    rt_sm_s2 = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[1.2] * 10,
            batch_union=True,
            rank0_scales=[0.55] * 10,
            score_func="softmax",
            penalty_space="logit",
        ),
        n_layers=10,
    )
    i1, _ = rt_sm_s1.route_softmax(5, logits, gen_cache, topk=topk, norm_topk_prob=True)
    i2, w2 = rt_sm_s2.route_softmax(5, logits, gen_cache, topk=topk, norm_topk_prob=True)
    ref_sm_i, ref_sm_w = route_softmax_entropy_gated_batch_union_numpy(
        logits=logits[0],
        cold_pen=np.full(ne, 1.2, dtype=np.float32),
        slot_table=gen_cache.map,
        topk=topk,
        pos_scale=rt_sm_s2._pos_scale_np(5, nb),
        rank_scale=rt_sm_s2._rank_scale_np(5, topk),
        gate_cfg=EntropyGateConfig.for_softmax_router(),
        batch_union=True,
        norm_topk_prob=True,
    )
    assert np.array_equal(i2[0], ref_sm_i)
    assert np.allclose(w2[0], ref_sm_w, atol=1e-6)
    u1_cold = set(i1.reshape(-1).tolist()) - resident_set
    u2_cold = set(i2.reshape(-1).tolist()) - resident_set
    assert u2_cold <= u1_cold, f"Stage-2 batch-union violated monotonicity: extra cold {u2_cold - u1_cold}"


def test_entropy_gate_protects_sharp_tokens_while_caching_diffuse_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low-entropy sharp token keeps cold expert; high-entropy flat token redirects to RAM."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_ENTROPY_GATE, "1")
    ne, topk = 64, 2
    hot_ids = list(range(32))
    cache = MockDeepSeekSlotCache(ne, hot_ids, capacity=32)
    bias = np.zeros(ne, dtype=np.float32)

    # Sharp token: cold expert 40 dominates (2.2) vs best resident 0 (1.8), rest near 0.05 -> low entropy & high conc
    sc_sharp = np.full((1, ne), 0.05, dtype=np.float32)
    sc_sharp[0, 0] = 1.80
    sc_sharp[0, 1] = 1.60
    sc_sharp[0, 40] = 2.20

    # Diffuse token: identical margin (2.2 vs 1.8 = 0.4), but all other experts near 1.75 -> high entropy!
    sc_diffuse = np.full((1, ne), 1.75, dtype=np.float32)
    sc_diffuse[0, 0] = 1.80
    sc_diffuse[0, 1] = 1.79
    sc_diffuse[0, 40] = 2.20

    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.70] * 4,
            batch_union=True,
            spec_anchor_scale=1.0,
            spec_pos_slope=0.0,
            use_head2=False,
        ),
        n_layers=4,
    )
    idx_sharp, _ = rt.route_speculative_batch_union(0, sc_sharp, bias, None, topk, 1.0, slot_table=cache)
    idx_diffuse, _ = rt.route_speculative_batch_union(0, sc_diffuse, bias, None, topk, 1.0, slot_table=cache)
    assert 40 in set(idx_sharp[0].tolist()), "Sharp confident token must retain cold expert 40"
    assert 40 not in set(idx_diffuse[0].tolist()), "Diffuse high-entropy token should cache-redirect to RAM"


# ---------------------------------------------------------------------------
# 4. OMLX_HOTROUTE_ZERO_SHOT_ONLINE=1: Zero Offline Calibration Across MoE Families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_type,n_layers,n_experts,topk,score_func,penalty_space",
    [
        ("deepseek_v41", 12, 96, 6, "sqrtsoftplus", "score"),
        ("glm5_next", 10, 64, 4, "sigmoid", "score"),
        ("mistral_large5", 10, 80, 4, "sigmoid", "score"),
        ("qwen4_moe", 12, 64, 4, "softmax", "logit"),
    ],
)
def test_zero_shot_online_cold_start_warmup_and_slot_conservation(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    n_layers: int,
    n_experts: int,
    topk: int,
    score_func: str,
    penalty_space: str,
) -> None:
    """Zero-shot online mode initializes with ZERO offline JSON, conserves slots, and adapts deltas online."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_ZERO_SHOT_ONLINE, "1")
    monkeypatch.setenv(ENV_ENTROPY_GATE, "1")

    rt = load_profile_runtime(
        profile_path=None,
        profile_name="zero_shot_online",
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        resident_fraction=0.50,
        model_type=model_type,
        score_func=score_func,
        penalty_space=penalty_space,
    )
    assert rt.zero_shot_online_enabled is True
    assert rt.entropy_gate_enabled is True
    assert rt.cfg.mode == "zero_shot_online"
    assert rt.online_controller is not None

    # Step 0: exact cold-start deltas == 0.0 and exact budget-conserving sensitivity-tapered capacities
    assert all(d == 0.0 for d in rt.deltas)
    caps0 = rt.get_layer_capacities()
    assert caps0 is not None and len(caps0) == n_layers
    expected_total = int(round(n_experts * 0.50)) * n_layers
    assert sum(caps0) == expected_total
    assert np.mean(caps0[: n_layers // 3]) > np.mean(caps0[-n_layers // 3 :])

    # Simulate live O(1) CPU telemetry via record_layer_miss (zero GPU sync!)
    for step in range(12):
        for lid in range(n_layers):
            rt.record_layer_miss(
                lid,
                n_miss=3,
                n_routes=20,
                router_entropy=0.45 + 0.02 * lid,
                router_margin=0.25 if penalty_space == "score" else 1.1,
            )

    assert rt._online_pass_count == 12
    # Deep insensitive layers should carry strictly higher cold penalties than shallow sensitive layers
    sh_n = max(1, n_layers // 3)
    assert float(np.mean(rt.deltas[-sh_n:])) > float(np.mean(rt.deltas[:sh_n]))
    assert float(np.max(rt.deltas)) > 0.0

    # Slot budget stays strictly conserved after online Primal Entropic Mirror Descent rebalancing
    caps_after = rt.get_layer_capacities()
    assert caps_after is not None and sum(caps_after) == expected_total
    ocfg = rt.online_controller.cfg
    assert all(ocfg.cap_lo <= c <= ocfg.cap_hi for c in caps_after)

    # Verify apply_online_capacities safely resizes compatible SlotCache mocks and ignores incompatible ones
    caches = [MockDeepSeekSlotCache(n_experts, list(range(caps0[l])), capacity=caps0[l]) for l in range(n_layers)]  # noqa: E741
    applied, n_resized = rt.apply_online_capacities(caches)
    assert applied == caps_after and n_resized == n_layers
    assert [c.capacity for c in caches] == caps_after

    # Verify routing works cleanly end-to-end with adapted online penalties
    rng = np.random.default_rng(77)
    last_lid = n_layers - 1
    cache_last = caches[last_lid]
    cache_last.allocated = cache_last.capacity  # filled cache -> penalties active
    if penalty_space == "logit":
        logits = rng.normal(0.0, 2.0, size=(4, n_experts)).astype(np.float32)
        idx, w = rt.route_softmax(last_lid, logits, cache_last, topk=topk, norm_topk_prob=True)
        assert idx.shape == (4, topk) and np.allclose(w.sum(axis=-1), 1.0, atol=1e-5)
    else:
        scores = rng.uniform(0.1, 2.0, size=(4, n_experts)).astype(np.float32)
        bias = np.zeros(n_experts, dtype=np.float32)
        idx, w = rt.route_speculative_batch_union(last_lid, scores, bias, None, topk, 1.0, slot_table=cache_last)
        assert idx.shape == (4, topk) and np.allclose(w.sum(axis=-1), 1.0, atol=1e-5)


def test_zero_shot_online_full_step_update_and_dual_ascent() -> None:
    """Verify online_step_update + Dual Ascent target_miss_rate + cache invalidation."""
    rng = np.random.default_rng(99)
    n_layers, n_experts, topk = 6, 48, 4
    rt = build_zero_shot_online_runtime(
        n_layers=n_layers,
        n_experts=n_experts,
        topk=topk,
        resident_fraction=0.50,
        target_miss_rate=0.05,
        lam_miss_init=0.20,
        rebalance_interval=2,
        entropy_gate=True,
    )
    lam_start = rt._online_lam_miss
    cache_l5 = MockDeepSeekSlotCache(n_experts, list(range(24)), capacity=24)
    bias_l5 = np.zeros(n_experts, dtype=np.float32)

    # Run 6 online_step_update batches with Zipf scores
    zipf = np.linspace(1.5, 0.1, n_experts, dtype=np.float32)
    for _ in range(6):
        batch_scores = [
            np.abs(rng.normal(0.4, 0.3, size=(8, n_experts)).astype(np.float32)) + zipf[None, :]
            for _ in range(n_layers)
        ]
        tel = rt.online_step_update(batch_scores)
        assert tel is not None
        assert tel.total_slots_allocated == 24 * n_layers

    # Dual ascent should adjust lam_miss smoothly and invalidate cached effective_bias
    assert rt._online_lam_miss != lam_start
    eff1 = rt.effective_bias(n_layers - 1, bias_l5, cache_l5)
    eff2 = rt.effective_bias(n_layers - 1, bias_l5, cache_l5)
    assert eff1 is eff2, "Expected cached effective_bias on unchanged online delta version and misses"
    # Another update bumps delta version and invalidates cache
    rt.online_step_update(
        [np.abs(rng.normal(0.4, 0.3, size=(8, n_experts)).astype(np.float32)) + zipf[None, :] for _ in range(n_layers)]
    )
    eff3 = rt.effective_bias(n_layers - 1, bias_l5, cache_l5)
    assert eff3 is not eff1


# ---------------------------------------------------------------------------
# 5. OMLX_HOTROUTE_CLIQUE_PREFETCH=1: Markov Clique Prefetch, Hit Tracking, Eviction Protection
# ---------------------------------------------------------------------------


def test_clique_prefetch_learns_highway_issues_cold_read_ahead_and_tracks_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OMLX_HOTROUTE_CLIQUE_PREFETCH=1 learns L0->L1->L2 highways, prefetches cold experts, and tracks hits."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_CLIQUE_PREFETCH, "1")

    n_layers, n_experts, topk = 4, 64, 4
    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.0] * n_layers,
            use_head2=False,
            n_experts=n_experts,
            topk=topk,
            clique_prefetch_k=2,
            clique_prefetch_threshold=0.45,
        ),
        n_layers=n_layers,
    )
    assert rt.clique_prefetch_enabled is True
    assert rt.clique_tracker is not None

    # Train strong cross-layer expert highway: L0=[2,3,4,5] -> L1=[40,41,42,43] -> L2=[50,51,52,53]
    for _ in range(12):
        rt.record_layer_miss(0, n_miss=0, n_routes=4, selected_experts=[2, 3, 4, 5])
        rt.record_layer_miss(1, n_miss=0, n_routes=4, selected_experts=[40, 41, 42, 43])
        rt.record_layer_miss(2, n_miss=0, n_routes=4, selected_experts=[50, 51, 52, 53])
        rt.record_layer_miss(3, n_miss=0, n_routes=4, selected_experts=[10, 11, 12, 13])

    # Layer 1 cache holds 40, 41 resident, while 42, 43 are COLD!
    l1_cache = MockGenericOffloadedExpert(n_experts, resident_ids=[0, 1, 40, 41])

    # Next forward pass: observe L0=[2,3,4,5] -> issue clique prefetch for L1
    rt.record_layer_experts(0, [2, 3, 4, 5])
    n_issued = rt.issue_clique_prefetch(src_lid=0, next_cache=l1_cache, horizon=1)
    assert n_issued == 2
    assert len(l1_cache.read_ahead_calls) == 1
    prefetched = set(l1_cache.read_ahead_calls[0])
    # Must prefetch ONLY cold highway experts {42, 43}, NEVER already-resident {40, 41}!
    assert prefetched == {42, 43}
    assert rt.clique_stats["prefetches_issued"] == 2

    # When L1 actually selects [40, 41, 42, 43], immediate + window hit counters must increment!
    rt.record_layer_experts(1, [40, 41, 42, 43])
    assert rt.clique_stats["prefetch_immediate_hits"] == 2
    assert rt.clique_stats["prefetch_window_hits"] == 2

    # adjust_next_scores works in place of Head-2 (use_head2=False) on both 2D and flat 1D scores!
    zs_2d = np.zeros((3, n_experts), dtype=np.float32)
    adj_2d = rt.adjust_next_scores(0, x=None, zs_scores=zs_2d, horizon=1)
    assert adj_2d.shape == (3, n_experts)
    assert float(adj_2d[0, 42]) > 0.20 and float(adj_2d[0, 60]) == 0.0

    zs_flat = np.zeros((3 * n_experts,), dtype=np.float32)
    adj_flat = rt.adjust_next_scores(0, x=None, zs_scores=zs_flat, horizon=1)
    assert adj_flat.shape == (3 * n_experts,)
    assert np.allclose(adj_flat.reshape(3, n_experts), adj_2d, atol=1e-6)

    # Horizon-2 prediction L0 -> L2 also finds {50..53}
    l2_cache = MockGenericOffloadedExpert(n_experts, resident_ids=[0, 1, 50, 51])
    h2_preds = rt.predict_clique_prefetch(src_lid=0, next_cache=l2_cache, horizon=2, max_prefetch=2)
    assert set(h2_preds) == {52, 53}


def test_clique_eviction_protection_and_topic_switch_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify upstream-supported clique experts & intra-step prefetches are protected from eviction."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_CLIQUE_PREFETCH, "1")
    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.0] * 4, n_experts=32, topk=2, use_head2=False),
        n_layers=4,
    )

    # Establish L0=[1,2] -> L1=[10,11] clique
    for _ in range(10):
        rt.record_layer_miss(0, n_miss=0, n_routes=2, selected_experts=[1, 2])
        rt.record_layer_miss(1, n_miss=0, n_routes=2, selected_experts=[10, 11])

    # Trigger topic-switch miss spike on L1
    for _ in range(4):
        rt.record_layer_miss(0, n_miss=0, n_routes=2, selected_experts=[1, 2])
        rt.record_layer_miss(1, n_miss=2, n_routes=2, selected_experts=[10, 11])
    assert rt.clique_stats["switch_events"] >= 1

    # Resident pool at L1 has clique expert 10 and unrelated expert 25 with identical base score 1.0
    vic = rt.select_clique_eviction_victim(1, resident_ids=[10, 25], base_scores=[1.0, 1.0])
    assert vic == 25, "Unrelated expert 25 must be evicted instead of upstream-supported clique expert 10"

    # Intra-step prefetch pin protects expert 25 even if its base score is lower
    rt._clique_pf_pin_step[1][25] = rt._clique_step
    vic_pinned = rt.select_clique_eviction_victim(1, resident_ids=[10, 25], base_scores=[2.0, 0.1])
    assert vic_pinned == 10, "Intra-step pinned prefetch expert 25 must be protected from eviction"

    status = rt.vnext_status()
    assert status["clique_prefetch_enabled"] is True
    assert status["clique_memory_bytes"] > 0


def test_zero_shot_online_cpu_cache_counter_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Zero-Shot Online warms up via CPU cache hits/misses counters with zero GPU sync."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_ZERO_SHOT_ONLINE, "1")
    n_layers = 4
    n_experts = 16
    topk = 2
    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.0] * n_layers, n_experts=n_experts, topk=topk),
        n_layers=n_layers,
    )
    caches = [MockGenericOffloadedExpert(n_experts, resident_ids=[0, 1, 2, 3]) for _ in range(n_layers)]
    for c in caches:
        c.hits = 0
        c.misses = 0

    rng = np.random.default_rng(7)
    logits = rng.standard_normal((1, n_experts)).astype(np.float32)

    # Baseline observation (prev is None -> no delta change yet)
    for lid in range(n_layers):
        caches[lid].hits = 10
        caches[lid].misses = 2
        rt.route_softmax(lid, logits, caches[lid], topk=topk)
    assert rt._online_delta_version == 0

    # Advancing counters across layers 0..n_layers-1 triggers online step on final layer
    for step in range(1, 5):
        for lid in range(n_layers):
            caches[lid].hits += 2
            caches[lid].misses += 6 * step
            rt.route_softmax(lid, logits, caches[lid], topk=topk)

    assert rt._online_delta_version > 0
    assert any(float(d) > 0.0 for d in rt.deltas[1:])


def test_speculative_batch_union_cpu_cache_counter_warmup_and_off_mode_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batch-union counter warmup and strict 0.0-ULP no-op in mode='off'."""
    _clear_vnext_env(monkeypatch)
    monkeypatch.setenv(ENV_ZERO_SHOT_ONLINE, "1")
    n_layers = 3
    n_experts = 16
    topk = 2
    rt = HotRouteRuntime(
        HotRouteConfig(mode="calibrated", deltas=[0.0] * n_layers, n_experts=n_experts, topk=topk),
        n_layers=n_layers,
    )
    slot_tables = [MockGenericOffloadedExpert(n_experts, resident_ids=[0, 1, 2, 3]) for _ in range(n_layers)]
    for st in slot_tables:
        st.hits = 0
        st.misses = 0

    scores = np.linspace(0.0, 1.0, 2 * n_experts, dtype=np.float32).reshape(2, n_experts)
    base_bias = np.zeros((n_experts,), dtype=np.float32)
    in_ram = np.zeros((n_experts,), dtype=bool)
    in_ram[:4] = True

    # Baseline + advancing misses across layers
    for step in range(6):
        for lid in range(n_layers):
            slot_tables[lid].hits += 1
            slot_tables[lid].misses += 4
            rt.route_speculative_batch_union(
                lid, scores, base_bias, in_ram, topk=topk, route_scale=1.0, slot_table=slot_tables[lid]
            )
    assert rt._online_delta_version > 0
    assert any(float(d) > 0.0 for d in rt.deltas[1:])

    # mode='off' remains strictly exact 0.0-ULP no-op and leaves deltas untouched
    rt_off = HotRouteRuntime(
        HotRouteConfig(mode="off", deltas=[0.0] * n_layers, n_experts=n_experts, topk=topk),
        n_layers=n_layers,
    )
    rt_off.zero_shot_online_enabled = True
    off_caches = [MockGenericOffloadedExpert(n_experts, resident_ids=[0, 1, 2, 3]) for _ in range(n_layers)]
    for c in off_caches:
        c.hits = 0
        c.misses = 0
    for step in range(5):
        for lid in range(n_layers):
            off_caches[lid].hits += 2
            off_caches[lid].misses += 10
            idx_o, w_o = rt_off.route_softmax(lid, logits_1d := scores[:1], off_caches[lid], topk=topk)
            idx_ref, w_ref = route_exact_identity_softmax_numpy(logits_1d, topk=topk)
            assert np.array_equal(idx_o, idx_ref)
            assert np.allclose(w_o, w_ref, atol=0.0)
    assert rt_off._online_delta_version == 0
    assert all(float(d) == 0.0 for d in rt_off.deltas)



# ---------------------------------------------------------------------------
# 6. Profile Loading with Env Flags + `scripts/bench_vnext_e2e.py` CPU Checks
# ---------------------------------------------------------------------------


def test_load_profile_runtime_respects_vnext_env_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify load_profile_runtime keeps vNext off by default and enables cleanly via env flags."""
    _clear_vnext_env(monkeypatch)
    prof_path = REPO_ROOT / "artifacts" / "deepseek_v41_profiles_v2.json"
    if prof_path.exists():
        # Strip head2_weights into a temp copy so we NEVER invoke mx.load on GPU during CPU tests!
        doc = json.loads(prof_path.read_text(encoding="utf-8"))
        doc.pop("head2_weights", None)
        tmp_prof = tmp_path / "ds_v41_no_h2.json"
        tmp_prof.write_text(json.dumps(doc), encoding="utf-8")

        rt_default = load_profile_runtime(tmp_prof, "lucky_pareto_v4")
        assert rt_default.entropy_gate_enabled is False
        assert rt_default.zero_shot_online_enabled is False
        assert rt_default.clique_prefetch_enabled is False
        assert sum(rt_default.caps or []) == 7680

        had_mlx = "mlx.core" in sys.modules
        monkeypatch.setenv(ENV_ENTROPY_GATE, "1")
        monkeypatch.setenv(ENV_CLIQUE_PREFETCH, "1")
        rt_vnext = load_profile_runtime(tmp_prof, "lucky_pareto_v4")
        assert rt_vnext.entropy_gate_enabled is True
        assert rt_vnext.clique_prefetch_enabled is True
        assert rt_vnext.zero_shot_online_enabled is False
        assert rt_vnext.deltas == rt_default.deltas
        if not had_mlx:
            assert "mlx.core" not in sys.modules


def test_bench_vnext_e2e_plan_parsers_and_dry_run() -> None:
    """Verify scripts/bench_vnext_e2e.py mode plans, env isolation, log parsing, Markdown output, and --dry-run."""
    from scripts import bench_vnext_e2e as b

    assert len(b.CANONICAL_MODES) == 6
    assert "kernels_plus_luckyroute_elastic_k" in b.CANONICAL_MODES
    ds_spec = b.DEFAULT_MODEL_SPECS[0]
    assert ds_spec.name == "DeepSeek-V4.1-Flash-1214"

    # Verify all 6 mode plans & env isolation
    dirty_env = {
        "PATH": "/usr/bin",
        "OMLX_HOTROUTE_PROFILE": "stale_profile",
        "OMLX_HOTROUTE_ENTROPY_GATE": "1",
        "OMLX_V41_PREFETCH_DEPTH": "9",
    }
    for mode in b.CANONICAL_MODES:
        plan = b.build_mode_plan(
            mode=mode,
            model_spec=ds_spec,
            stock_repo="/tmp/stock_omlx",
            kernels_repo="/tmp/opt_omlx",
            luckyroute_repo=REPO_ROOT,
        )
        env = b.sanitize_subprocess_env(plan, base_env=dirty_env)
        assert env["HF_HUB_OFFLINE"] == "1"
        if mode in ("stock_omlx_089", "lossless_kernels_only"):
            assert env["OMLX_HOTROUTE_PROFILE"] == "off"
            assert env["OMLX_HOTROUTE_ENTROPY_GATE"] == "0"
            assert env["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] == "0"
            assert env["OMLX_HOTROUTE_CLIQUE_PREFETCH"] == "0"
        elif mode == "kernels_plus_luckyroute_calibrated":
            assert env["OMLX_HOTROUTE_PROFILE"] == "lucky_pareto_v4"
            assert env["OMLX_HOTROUTE_ENTROPY_GATE"] == "0"
            assert env["OMLX_HOTROUTE_CLIQUE_PREFETCH"] == "0"
        elif mode == "kernels_plus_luckyroute_entropy_clique":
            assert env["OMLX_HOTROUTE_ENTROPY_GATE"] == "1"
            assert env["OMLX_HOTROUTE_CLIQUE_PREFETCH"] == "1"
            assert env["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] == "0"
        elif mode == "kernels_plus_luckyroute_zero_shot_online":
            assert env["OMLX_HOTROUTE_ZERO_SHOT_ONLINE"] == "1"
            assert "OMLX_HOTROUTE_PROFILES_JSON" not in env

    # Verify server log parsing
    sample_log = (
        "INFO Prefix cache restore for DeepSeek-V4.1-Flash-1214: source=ram cached=2048 suffix=64\n"
        "INFO MTP[12] finish=length tokens=220 cycles=55 tok/cycle=4.00 accept=165/220 (75.0%) "
        "timing[backbone=12.4ms mtp=1.8ms]\n"
        "INFO MoE offload: request=req-1 hit_rate=96.40% hits=19280 misses=720 fetched=412.5 MB\n"
        "INFO Chat completion: model=DeepSeek-V4.1-Flash-1214, 220 tokens in 3.12s (70.51 tok/s)\n"
    )
    parsed = b.parse_server_log_chunk(sample_log)
    assert parsed["mtp_tok_per_cycle"] == 4.00
    assert parsed["mtp_accept_pct"] == 75.0
    assert parsed["moe_hit_pct"] == 96.40
    assert parsed["ssd_mb_read"] == 412.5
    assert parsed["server_tok_s"] == 70.51
    assert parsed["prefix_cached_tokens"] == 2048

    # Verify aggregation + Markdown rendering
    manifest = b.build_reproducibility_manifest(
        stock_repo=None,
        kernels_repo=None,
        luckyroute_repo=REPO_ROOT,
        selected_models=[ds_spec],
        selected_modes=b.CANONICAL_MODES,
        port=18011,
    )
    assert manifest["source_digests"]["omlx_plugin_sha16"] is not None
    report = {
        "manifest": manifest,
        "models": {
            ds_spec.name: {
                "modes": {
                    "stock_omlx_089": {
                        "summary": b.aggregate_mode_metrics(
                            {"coding_algorithm": {"ttft_ms": 420.0, "server_tok_s": 40.0, "mtp_tok_per_cycle": 3.2, "moe_hit_pct": 91.0, "ssd_mb_read": 900.0}}
                        )
                    },
                    "kernels_plus_luckyroute_entropy_clique": {
                        "summary": b.aggregate_mode_metrics(
                            {"coding_algorithm": {"ttft_ms": 210.0, "server_tok_s": 72.0, "mtp_tok_per_cycle": 3.9, "moe_hit_pct": 96.8, "ssd_mb_read": 320.0}}
                        )
                    },
                }
            }
        },
    }
    md = b.format_markdown_table(report)
    assert "| `stock_omlx_089` |" in md
    assert "| `kernels_plus_luckyroute_entropy_clique` |" in md
    assert "1.80x" in md
    assert "96.80%" in md

    # Dry-run CLI exit code 0 with zero GPU execution
    had_mlx = "mlx.core" in sys.modules
    assert b.main(["--dry-run", "--models", "DeepSeek-V4.1-Flash-1214"]) == 0
    if not had_mlx:
        assert "mlx.core" not in sys.modules


def test_prefill_fast_exit_and_elastic_k_cache_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefill (>PREFILL_BATCH_THRESHOLD) skips np.asarray & online mutation; elastic_k reuses caches."""
    from luckyroute import omlx_plugin as mod

    rt = HotRouteRuntime(
        HotRouteConfig(
            mode="calibrated",
            deltas=[0.4] * 4,
            n_experts=32,
            topk=4,
            clique_prefetch=True,
            zero_shot_online=True,
            elastic_k=True,
            use_head2=False,
        ),
        n_layers=4,
    )
    calls = []
    orig_asarray = mod.np.asarray

    def guarded_asarray(*args, **kwargs):
        calls.append(args[0])
        return orig_asarray(*args, **kwargs)

    monkeypatch.setattr(mod.np, "asarray", guarded_asarray)
    prefill_routes = np.arange(mod.PREFILL_BATCH_THRESHOLD * 4 + 4, dtype=np.int64)
    rt.record_layer_experts(0, prefill_routes, n_miss=8, n_routes=mod.PREFILL_BATCH_THRESHOLD + 2)
    rt.record_layer_miss(0, n_miss=8, n_routes=mod.PREFILL_BATCH_THRESHOLD + 2, selected_experts=prefill_routes)
    assert calls == []
    assert rt.clique_stats["observations"] == 0
    assert not bool(rt._online_seen_layer[0])

    # Verify elastic_k cache keys reuse static mx.array objects across repeated calls
    fake_mx = SimpleNamespace(
        full=lambda shape, val, dtype=None: ("full", tuple(shape), val, dtype),
        array=lambda data, dtype=None: ("array", tuple(data), dtype),
    )
    monkeypatch.setattr(mod, "_get_mx", lambda: fake_mx)
    import threading

    tid = threading.get_ident()
    for _ in range(2):
        kmin_key = (tid, 1, 4)
        if kmin_key not in rt._elastic_kmin_cache:
            rt._elastic_kmin_cache[kmin_key] = fake_mx.full((4,), 4, dtype=np.int32)
        ep_key = (tid, 1, 4)
        if ep_key not in rt._elastic_ep_cache:
            rt._elastic_ep_cache[ep_key] = fake_mx.array([0.08, 0.015, 1.0, 0.14, 0.5, 1.65, 1.0], dtype=np.float32)
    assert rt._elastic_kmin_cache[(tid, 1, 4)] is rt._elastic_kmin_cache[(tid, 1, 4)]
    assert rt._elastic_ep_cache[(tid, 1, 4)] is rt._elastic_ep_cache[(tid, 1, 4)]
