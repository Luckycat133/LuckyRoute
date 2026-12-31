#!/usr/bin/env python3
"""Validate the paired suffix intervention and recompute all archived statistics."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import suffix_quality as trial
from luckyroute._safety import atomic_write_text
from scripts import summarize_transfer_quality as transfer

FROZEN = "d76b7b1ef02e442808e5a704086f03773c90b50fb1284af30730bef7649be7c5"
SEED, DRAWS = 73521, 10000


def check_pair(pair, kept):
    counts = dict(first_route=trial.L, first_proposal=trial.L,
                  prior_id_changes=trial.L*trial.PREFIX,
                  proposal_changes=trial.L*kept, route_changes=trial.L*kept,
                  logit_changes=kept, top_changes=kept)
    real = ("prior_logits_max", "max_abs", "kl_sum", "kl_max", "original_nll", "donor_nll")
    if (set(pair) != set(counts) | set(real)
            or any(type(pair[k]) is not int or not 0 <= pair[k] <= upper for k, upper in counts.items())
            or any(type(pair[k]) not in (int, float) or not math.isfinite(pair[k]) for k in real)):
        raise ValueError("invalid counter, metric or layer number")
    if (any(pair[k] < 0 for k in real if not k.startswith("kl"))
            or pair["kl_sum"] < -kept*1e-4 or pair["kl_max"] < -1e-4
            or pair["kl_sum"] > kept*pair["kl_max"]+1e-5
            or pair["kl_sum"] < pair["kl_max"]-kept*1e-4
            or pair["top_changes"] > pair["logit_changes"]
            or bool(pair["logit_changes"]) != bool(pair["max_abs"])):
        raise ValueError("inconsistent logits or KL")
    for name in ("route", "proposal"):
        first, count = pair["first_"+name], pair[name+"_changes"]
        if bool(count) != (first != trial.L) or count > (trial.L-first)*kept:
            raise ValueError("inconsistent earliest changed layer")
    if not pair["logit_changes"] and (pair["original_nll"] != pair["donor_nll"]
                                      or pair["kl_max"] or pair["kl_sum"]):
        raise ValueError("identical logits must give identical log probabilities")


def validate(report, *, partial=False):
    inputs = json.loads(trial.PLAN.read_text())
    primary = json.loads(trial.PRIMARY.read_text())
    transfer._fingerprints(report, primary, list(trial.sources()))
    if (trial.q.digest(trial.PLAN.read_bytes()) != FROZEN or report["plan"] != inputs["plan"]
            or inputs["plan"] != trial.plan() or inputs["main_inputs"] != primary["target_sha256_le_i64"]
            or report["mask_sha256_u8"] != primary["mask_sha256_u8"]
            or report["model"] != primary["model"] or report["text_sha256"] != inputs["text_sha256"]
            or report["physical_offload_fraction"] != primary["physical_offload_fraction"]):
        raise ValueError("changed source, plan or checkpoint")
    rows = report["spans"]
    if (not 0 < len(rows) <= trial.SPANS or report["complete"] is not (len(rows) == trial.SPANS)
            or not partial and not report["complete"]):
        raise ValueError("incomplete suffix study")
    for i, row in enumerate(rows):
        if (row["inputs"] != inputs["inputs"][i] or row["native_checks"] != trial.L*(1+len(trial.KEPT))
                or set(row) != {"inputs", "native_checks", *trial.MODES}):
            raise ValueError("wrong passage or missing native checks")
        for mode in trial.MODES:
            if set(row[mode]) != set(map(str, trial.KEPT)):
                raise ValueError("missing suffix length")
            for kept in trial.KEPT:
                check_pair(row[mode][str(kept)], kept)
    return rows


def pool(pairs, kept, samples):
    for row in pairs:
        check_pair(row, kept)
    numerical = {k: np.array([x[k] for x in pairs]) for k in pairs[0]}
    n = len(pairs)*kept
    affected = numerical["route_changes"] > 0
    first_at_recovery = numerical["first_route"] < numerical["first_proposal"]
    delta = numerical["donor_nll"]-numerical["original_nll"]
    return dict(positions=n, layer_positions=n*trial.L,
                pre_block_route_changes=int(numerical["prior_id_changes"].sum()),
                pre_block_max=float(numerical["prior_logits_max"].max()),
                passages_with_route_change=int(affected.sum()),
                first_change_in_recovery=int(first_at_recovery.sum()),
                changed_layer_positions=int(numerical["route_changes"].sum()),
                changed_proposals=int(numerical["proposal_changes"].sum()),
                changed_logits=int(numerical["logit_changes"].sum()),
                changed_top1=int(numerical["top_changes"].sum()),
                max_logit_difference=float(numerical["max_abs"].max()),
                max_kl=float(numerical["kl_max"].max()),
                mean_kl=float(numerical["kl_sum"].sum()/n),
                boundary_nll_difference=float(delta.mean()),
                boundary_nll_ci95=np.percentile(delta[samples].mean(1), [2.5, 97.5]).tolist())


def summarize(report):
    rows = validate(report)
    draws = np.random.default_rng(SEED).integers(len(rows), size=(DRAWS, len(rows)))
    table = {}
    for kept in map(str, trial.KEPT):
        table[kept] = {m: pool([r[m][kept] for r in rows], int(kept), draws) for m in trial.MODES}
    return dict(model=report["model"], hardware=report["hardware"], schedule=report["plan"],
                native_checks=sum(r["native_checks"] for r in rows),
                forwards=len(rows)*len(trial.MODES)*(1+len(trial.KEPT)),
                scope="GPU teacher forcing on equal-length pairs with identical retained tokens. "
                      "A different suffix is not necessarily a rejected draft. No acceptance or timing.",
                boundary="Score the same original next token at the final retained input in both runs. "
                         "NLL difference is donor minus original. KL runs from original to donor.",
                bootstrap=dict(unit="passage", seed=SEED, draws=DRAWS),
                effects=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=trial.REPORT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    record = json.loads(args.report.read_text())
    if args.partial:
        print(len(validate(record, partial=True)), "complete paired passages")
    else:
        data = json.dumps(summarize(record), indent=2, allow_nan=False)+"\n"
        if args.out:
            atomic_write_text(args.out, data)
        else:
            print(data, end="")
