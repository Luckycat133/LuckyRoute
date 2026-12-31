#!/usr/bin/env python3
"""Inspect shipped tapers, then run an independent synthetic controller check on CPU."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute.policy_controller import Limits, Policy, PolicyController, Rates, project_deltas


def inspect_profiles() -> dict:
    """Target calibration supplies a per-layer ceiling for a configuration-only exercise."""
    bundles = ROOT / "artifacts" / "bundles"
    source, target = [
        json.loads((bundles / f"NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp_r{r}" / "profiles.json")
                   .read_text(encoding="utf-8"))
        for r in (72, 48)
    ]
    for key in ("model_name", "n_layers", "n_experts", "score_func", "penalty_space"):
        if source[key] != target[key]:
            raise ValueError(f"incompatible bundles at {key}")
    prior = source["profiles"]["lucky_pareto"]
    ceiling = target["profiles"]["lucky_pareto"]["deltas"]
    projected = project_deltas(tuple(prior["deltas"]), tuple(ceiling))
    return {
        "model": "NemoChonk-Nano-95B",
        "source_slots": sum(prior["caps"]),
        "target_slots": sum(target["profiles"]["head0_only"]["caps"]),
        "source_nonzero_layers": sum(x > 0 for x in prior["deltas"]),
        "projected_nonzero_layers": sum(x > 0 for x in projected),
        "projected_deltas": projected,
        "quality_or_speed_evaluated": False,
        "promoted": False,
    }


def synthetic_check() -> dict:
    """Artificial binary vocabulary, local fixture, no model execution or live timing."""
    labels = np.arange(2048, dtype="<i8") % 2
    exact = Policy("toy-target", "toy", "demo", (4, 2), (0, 0), (1, 1), 1, 2, 0)
    source = replace(exact, host="toy-source", caps=(6, 6), deltas=(0.3, 0.2))
    limits = Limits(8, (16, 32), 128, (0.1, 0.4), 2, hashlib.sha256(labels.tobytes()).hexdigest(),
                    max_kl=0.01, max_ppl_increase=0.02, windows=2)
    controller = PolicyController(exact, limits)
    logits = np.zeros((len(labels), 2))
    reports = []
    for bias in (2.0, 0.1):
        report = controller.stage(
            controller.nominate(source), measured_on=exact.host,
            chunks=[(logits, logits + [bias, 0], labels)],
            incumbent=Rates(10, 0.8), candidate=Rates(12, 0.8),
        )
        reports.append(report.failures)
    active = controller.begin_step(1)
    controller.observe(active, 1, Rates(9, 0.8))
    controller.observe(active, 2, Rates(12, 0.5))
    restored = controller.begin_step(2)
    if (reports != [("kl", "ppl"), ()] or active.revision != 1
            or restored.revision != 2 or restored.policy != exact):
        raise AssertionError("unexpected synthetic gate or rollback outcome")
    return {"rejection_reasons": reports[0], "approved_deltas": active.policy.deltas,
            "verified_rollback_to_exact": True}


if __name__ == "__main__":
    print(json.dumps({"configuration_only": inspect_profiles(),
                      "synthetic_cpu_only": synthetic_check()}, indent=2))
