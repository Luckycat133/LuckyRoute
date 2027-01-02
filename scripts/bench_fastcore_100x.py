from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _run_once(name: str) -> None:
    from luckyroute import (
        draft_io_pruner,
        elastic_memory,
        joint_allocator,
        online_luckyroute,
        safeopt_rsi,
    )
    from luckyroute._dynamic_gates import _batch_topk_numpy
    from luckyroute._online_clique import CoActivationCliqueCache, CoActivationCliqueConfig
    from luckyroute.draft_io_pruner import DraftIOPruner, DraftIOPrunerConfig, DraftTreeNode
    from luckyroute.elastic_topk import ElasticTopKConfig, route_three_action_batch_union_numpy
    from luckyroute.prefill_coalescer import ExpertSliceSpec, merge_expert_io_runs
    from luckyroute.safeopt_rsi import CandidateConfig, SafeOptKLPosterior, SafeOptRSIConfig, SPRTReplayGate

    rng = np.random.default_rng(7)
    if name == "elastic_memory":
        elastic_memory.simulate_all_elastic_profiles()
    elif name == "elastic_topk":
        scores = rng.standard_normal((4, 128)).astype(np.float32)
        bias = rng.standard_normal(128).astype(np.float32) * 0.1
        resident = (rng.random(128) > 0.5).astype(np.uint8)
        route_three_action_batch_union_numpy(0, scores, bias, resident, 0.75, ElasticTopKConfig())
    elif name == "dynamic_gates":
        base = rng.standard_normal((4, 128)).astype(np.float32)
        penalty = np.abs(rng.standard_normal((4, 128)).astype(np.float32)) * 0.2
        resident_1d = (rng.random(128) > 0.5).astype(np.uint8)
        rank_scale = np.ones(4, dtype=np.float32)
        _batch_topk_numpy(base, penalty, resident_1d, rank_scale, 4, True, True)
    elif name == "online_clique":
        cache = CoActivationCliqueCache(
            CoActivationCliqueConfig(n_layers=8, n_experts=128, topk=4), capacities=[40] * 8
        )
        for t in range(12):
            cache.step_token([((t * 7 + l * 13) % 128,) for l in range(8)])
    elif name == "safeopt_rsi":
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
        post.predict_batch(candidates)
        SPRTReplayGate(cfg).observe_token_kls([0.01, 0.02, 0.015, 0.005])
        safeopt_rsi.simulate_safeopt_rsi()
    elif name == "joint_allocator":
        layer_tables = [
            [(128, 0.0, 0.2, 0.01), (192, 0.1, 0.1, 0.02), (256, 0.2, 0.05, 0.04)]
            for _ in range(4)
        ]
        joint_allocator.solve_generic_joint_allocation(
            layer_tables=layer_tables,
            total_slots=768,
            lam_miss=0.25,
            layer_priorities=[1.0, 0.8, 0.6, 0.4],
            cap_bounds=(128, 256),
        )
    elif name == "prefill_coalescer":
        slices = [
            ExpertSliceSpec(file_id="f0", offset=i * 4096, length=4096, expert_id=i % 128, tensor_name="w1")
            for i in range(16)
        ]
        merge_expert_io_runs(slices)
    elif name == "draft_io_pruner":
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
        pruner.select_tree(nodes)
    elif name == "online_luckyroute":
        online_luckyroute.run_synthetic_markov_clique_ablation(
            n_layers=8, n_experts=128, topk=4, cap=40, tokens_per_regime=60, n_switches=3, seed=42
        )


WORKLOADS = [
    "elastic_memory",
    "elastic_topk",
    "dynamic_gates",
    "online_clique",
    "safeopt_rsi",
    "joint_allocator",
    "prefill_coalescer",
    "draft_io_pruner",
    "online_luckyroute",
]


def _bench_in_process(iters: int = 10) -> dict[str, float]:
    timings: dict[str, float] = {}
    for name in WORKLOADS:
        _run_once(name)
        t0 = time.perf_counter()
        for _ in range(iters):
            _run_once(name)
        timings[name] = ((time.perf_counter() - t0) / iters) * 1e3
    return timings


def _bench_fallback_subprocess(iters: int = 10) -> dict[str, float]:
    env = dict(os.environ)
    env["LUCKYROUTE_DISABLE_FASTCORE"] = "1"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    code = (
        "import json, time, scripts.bench_fastcore_100x as b; "
        f"print(json.dumps(b._bench_in_process({iters})))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    c99_ms = _bench_in_process(args.iters)
    py_ms = _bench_fallback_subprocess(args.iters)

    rows = []
    print("| Workload | Python/NumPy (ms) | C99 FastCore (ms) | Speedup |")
    print("|---|---:|---:|---:|")
    for name in WORKLOADS:
        p = py_ms[name]
        c = c99_ms[name]
        speedup = p / c if c > 0 else float("inf")
        print(f"| {name} | {p:.3f} | {c:.3f} | {speedup:.2f}x |")
        rows.append({"workload": name, "python_ms": p, "fastcore_ms": c, "speedup": speedup})

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
