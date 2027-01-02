from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path
import numpy as np
import pytest

from luckyroute import _fastcore
from luckyroute import (
    draft_io_pruner,
    elastic_memory,
    elastic_topk,
    joint_allocator,
    online_luckyroute,
    prefill_coalescer,
    safeopt_rsi,
)
from luckyroute._dynamic_gates import _batch_topk_numpy
from luckyroute._online_clique import CoActivationCliqueCache, CoActivationCliqueConfig
from luckyroute.draft_io_pruner import DraftIOPruner, DraftIOPrunerConfig, DraftTreeNode
from luckyroute.elastic_topk import ElasticTopKConfig, route_three_action_batch_union_numpy
from luckyroute.prefill_coalescer import ExpertSliceSpec, merge_expert_io_runs
from luckyroute.safeopt_rsi import CandidateConfig, SafeOptKLPosterior, SafeOptRSIConfig, SPRTReplayGate


def test_fastcore_library_loaded_and_no_binaries_in_package() -> None:
    assert _fastcore.LIB is not None
    pkg_dir = Path(importlib.import_module("luckyroute").__file__).resolve().parent
    binaries = list(pkg_dir.rglob("*.so")) + list(pkg_dir.rglob("*.dylib"))
    assert binaries == []


def _run_all_workloads() -> dict[str, object]:
    out: dict[str, object] = {}
    out["elastic_memory"] = elastic_memory.simulate_all_elastic_profiles()

    rng = np.random.default_rng(7)
    scores = rng.standard_normal((4, 128)).astype(np.float32)
    bias = rng.standard_normal(128).astype(np.float32) * 0.1
    resident = (rng.random((4, 128)) > 0.5).astype(np.uint8)
    out["elastic_topk"] = route_three_action_batch_union_numpy(
        0, scores, bias, resident, 0.75, ElasticTopKConfig()
    )

    base = rng.standard_normal((4, 128)).astype(np.float32)
    penalty = np.abs(rng.standard_normal((4, 128)).astype(np.float32)) * 0.2
    rank_scale = np.ones(4, dtype=np.float32)
    out["dynamic_gates"] = _batch_topk_numpy(base, penalty, resident, rank_scale, 4, True, True)

    cache = CoActivationCliqueCache(
        CoActivationCliqueConfig(n_layers=8, n_experts=128, topk=4), capacities=[40] * 8
    )
    clique_steps = []
    for t in range(12):
        layer_experts = [((t * 7 + l * 13) % 128,) for l in range(8)]
        clique_steps.append(cache.step_token(layer_experts))
    out["online_clique"] = clique_steps

    cfg = SafeOptRSIConfig()
    post = SafeOptKLPosterior(cfg, feature_dim=9)
    candidates = [
        CandidateConfig(
            theta_key=f"cand_{i}",
            deltas=tuple(float(x) for x in np.abs(rng.standard_normal(8)) * 0.1),
            caps=tuple([40] * 8),
        )
        for i in range(16)
    ]
    gate = SPRTReplayGate(cfg)
    gate_res = gate.observe_token_kls([0.01, 0.02, 0.015, 0.005])
    out["safeopt_rsi"] = {
        "pred": post.predict_batch(candidates),
        "gate": gate_res,
        "sim": safeopt_rsi.simulate_safeopt_rsi(),
    }

    layer_tables = [
        [(128, 0.0, 0.2, 0.01), (192, 0.1, 0.1, 0.02), (256, 0.2, 0.05, 0.04)]
        for _ in range(4)
    ]
    out["joint_allocator"] = joint_allocator.solve_generic_joint_allocation(
        layer_tables=layer_tables,
        total_slots=768,
        lam_miss=0.25,
        layer_priorities=[1.0, 0.8, 0.6, 0.4],
        cap_bounds=(128, 256),
    )

    slices = [
        ExpertSliceSpec(file_id="f0", offset=i * 4096, length=4096, expert_id=i % 128, tensor_name="w1")
        for i in range(16)
    ]
    out["prefill_coalescer"] = merge_expert_io_runs(slices)

    pruner = DraftIOPruner(DraftIOPrunerConfig())
    nodes = [
        DraftTreeNode(
            node_id=i,
            parent_id=-1 if i == 0 else (i - 1) // 2,
            depth=0 if i == 0 else i.bit_length(),
            token_id=100 + i,
            step_log_prob=-0.2,
            cum_log_prob=-0.2 * (i + 1),
            predicted_cold_experts=((i % 8, (i + 3) % 8),),
        )
        for i in range(15)
    ]
    out["draft_io_pruner"] = pruner.select_tree(nodes)

    out["online_luckyroute"] = online_luckyroute.run_synthetic_markov_clique_ablation(
        n_layers=8, n_experts=128, topk=4, cap=40, tokens_per_regime=60, n_switches=3, seed=42
    )
    return out


def _assert_close(a: object, b: object) -> None:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_close(x, y)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in a:
            _assert_close(a[k], b[k])
    elif isinstance(a, float) or isinstance(b, float):
        assert np.isclose(a, b, rtol=2e-3, atol=1e-4)
    elif dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        assert type(a) is type(b)
        for f in dataclasses.fields(a):
            _assert_close(getattr(a, f.name), getattr(b, f.name))
    else:
        assert a == b


def test_fastcore_parity_all_eight_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    c99_out = _run_all_workloads()
    monkeypatch.setattr(_fastcore, "LIB", None)
    py_out = _run_all_workloads()
    for key in c99_out:
        _assert_close(c99_out[key], py_out[key])
