#!/usr/bin/env python3
"""Certify offline optima on fixed verifier demands without an LP solver.

Use a greedy schedule and the interval packing bound when they agree.
Otherwise require a concrete saving and a matching integer upper proof on
this exact trace. Rebuild the one-unit frontier independently in every case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute import unit_displacement as unit
from luckyroute._safety import atomic_write_text
from luckyroute.eviction_intervals import maximum_saves
from luckyroute.return_schedule import ReturnSchedule
from luckyroute.savings_bound import Cut, CutModel
from scripts import (audit_eviction_intervals as bounds, bench_forecast_serving as new,
                     bench_pin_serving as first, summarize_pin_serving as audit)
from scripts.cpu_reports import _unique

STUDIES = dict(protection=first, forecast=new)
CERTIFICATE = ROOT/"artifacts/savings_certificate.json"


def fingerprint(schedule):
    return hashlib.sha256(json.dumps(schedule.victims, separators=(",", ":")).encode()).hexdigest()


def witness(problem, model, limit, proof):
    """Replay the lower bound, checking the upper independently on every variable."""
    if (not isinstance(proof, dict) or set(proof) != {"selected", "scale", "terms"}
            or not isinstance(proof["terms"], list)):
        raise ValueError("expected one witness and one upper certificate")
    ids = proof["selected"]
    if (not isinstance(ids, list)
            or any(type(i) is not int or not 0 <= i < len(model.profit) for i in ids)
            or ids != sorted(set(ids))):
        raise ValueError("invalid or duplicate selected index")
    terms = []
    for record in proof["terms"]:
        if (not isinstance(record, list) or len(record) != 4 or not isinstance(record[3], list)
                or type(record[0]) is not int or record[0] <= 0):
            raise ValueError("invalid weighted inequality")
        weight, r, u, anchors = record
        terms.append((Cut(r, u, tuple(anchors)), weight))
    upper = model.dual_bound(limit, proof["scale"], terms)
    n = len(model.jobs)
    jobs = [model.jobs[i] for i in ids if i < n]
    losses = [model.hits[i-n] for i in ids if i >= n]
    schedule = problem.realize(jobs, limit, losses=losses)
    if schedule.saved != upper or upper != len(jobs)-len(losses):
        raise ValueError("witness and certified upper bound differ")
    return schedule, len(losses)


def solve(calls, config, minimum, blocks, table, proofs, producer=None):
    visits = [(layer, set(e.ids), e.victims) for _, _, events in calls
              for layer, e in enumerate(events)]
    initial = [e.initial for e in calls[0][2]]
    caps = config["caps"]
    problem = ReturnSchedule(initial, caps, visits)
    result = unit.optimal(initial, caps, visits)
    unit.verify(initial, caps, visits, result)
    comparison = bounds.decisions(calls, config, blocks, table, limits=(1,))
    policies = comparison["by_limit"]["1"]
    if (result.reference != comparison["reference"] or result.reference != problem.reference
            or any(policies[m]["saved"] > result.saved for m in bounds.METHODS)):
        raise ValueError("inconsistent optimum or reference")
    curves, needed = {}, set()
    model = None
    previous = 0
    for limit in bounds.LIMITS:
        key = str(limit)
        packing = maximum_saves(((r.start, r.end) for r in problem.returns), limit)
        ceiling = min(packing, result.reference-minimum)
        _, forward = problem.greedy(limit)
        best = forward
        if forward.saved < packing:
            _, other = problem.greedy(limit, backwards=True)
            if other.saved > best.saved:
                best = other
        greedy = best.saved
        losses = 0
        if greedy < packing:
            needed.add(key)
            if model is None:
                model = CutModel(problem)
            if producer:
                proofs[key] = producer(model, limit)
            if key not in proofs:
                raise ValueError("missing optimality certificate")
            best, losses = witness(problem, model, limit, proofs[key])
        if (not 0 <= forward.saved <= greedy <= best.saved <= ceiling
                or previous > best.saved or (limit == 1 and (
                    best.saved != result.saved or policies["packing"] != packing))):
            raise ValueError("inconsistent schedule or upper bound")
        previous = best.saved
        curves[key] = dict(packing=packing, ceiling=ceiling, forward=forward.saved, greedy=greedy,
                           saved=best.saved, losses=losses, gap=ceiling-best.saved,
                           certified=int(key in needed), schedule_sha256=fingerprint(best))
    if set(proofs) != needed:
        raise ValueError("unexpected certificate limits")
    return dict(reference=result.reference, minimum=minimum, schedules=curves, optimal_saves=result.saved,
                schedule_sha256=fingerprint(result), **{mode: policies[mode]["saved"] for mode in bounds.METHODS})


def summarize(path, experiment, certificates, producer=None):
    design = experiment.read_plan()
    blocks = first.numeric.serving_pilot()[0]
    table = np.asarray(new.read_plan()["table"])
    data, traces = first.read(path)
    checked = audit.validate(data, traces, design, experiment=experiment, budgets=(0,))["plain"]
    config = audit._manifest(data["manifest"], design, False, experiment)
    if producer:
        certificates.update(plan=experiment.FROZEN, cases={})
    if (not isinstance(certificates, dict) or set(certificates) != {"plan", "cases"}
            or certificates["plan"] != experiment.FROZEN or not isinstance(certificates["cases"], dict)):
        raise ValueError("wrong certificate population")
    supplied = certificates["cases"]
    cases = {}
    for run in data["runs"]:
        if run["mode"] != "plain":
            continue
        for key, row in run["prompts"].items():
            report = checked[key]
            raw = traces[first.member(run["block"], "plain", key)]
            (_, calls), = first.trace.requests(raw, [row["mtp_cycles"]], caps=config["caps"],
                                                k=config["k"], experts=config["hot"].shape[1])
            if producer:
                supplied[key] = dict(trace=row["trace_sha256"], levels={})
            spec = supplied.get(key)
            if (not isinstance(spec, dict) or set(spec) != {"trace", "levels"}
                    or spec["trace"] != row["trace_sha256"] or not isinstance(spec["levels"], dict)):
                raise ValueError("missing or mismatched trace certificate")
            minimum = sum(report["minimum"]["0"])
            case = solve(calls, config, minimum, blocks, table, spec["levels"], producer)
            if key in cases or report["stats"]["misses"] != case["reference"]:
                raise ValueError("duplicate question or inconsistent reference")
            cases[key] = case
    if set(supplied) != set(cases) or len(cases) != sum(len(g["items"]) for g in design["blocks"]):
        raise ValueError("unexpected number of traces")
    totals = {k: sum(r[k] for r in cases.values()) for k in next(iter(cases.values()))
              if k not in ("schedule_sha256", "schedules")}
    limits = {}
    for limit in bounds.LIMITS:
        levels = [v["schedules"][str(limit)] for v in cases.values()]
        limits[str(limit)] = dict(**{k: sum(r[k] for r in levels)
                                    for k in levels[0] if k != "schedule_sha256"},
                                  loose=sum(r["gap"] > 0 for r in levels),
                                  worst_gap=max(r["gap"] for r in levels))
    return dict(plan=experiment.FROZEN, questions=len(cases), totals=totals,
                by_limit=limits, per_request=cases)


def main(producer=None):
    p = argparse.ArgumentParser(description=__doc__ if not producer else "Write checked optimality certificates.")
    p.add_argument("--protection", type=Path, default=first.OUTPUT)
    p.add_argument("--forecast", type=Path, default=new.OUTPUT)
    p.add_argument("--sample", choices=tuple(STUDIES))
    p.add_argument("--certificate", type=Path, required=bool(producer),
                   default=CERTIFICATE, help="output" if producer else "input")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    studies = {args.sample: STUDIES[args.sample]} if args.sample else STUDIES
    if args.out and args.out.resolve() == args.certificate.resolve():
        p.error("report and certificate must be different files")
    if producer:
        certificates = {k: {} for k in studies}
    else:
        certificates = json.loads(args.certificate.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(certificates, dict) or set(certificates) != set(studies):
            p.error("expected certificates for exactly the specified studies")
    report = {k: summarize(getattr(args, k), study, certificates[k], producer)
              for k, study in studies.items()}
    report["scope"] = ("CPU hindsight on ordinary verifier demands. Independent starting caches. "
                       "One shared limit across layers per question. Every optimum has a replayed "
                       "schedule and a matching upper bound. No prefill, generation or latency claim.")
    if producer:
        atomic_write_text(args.certificate, json.dumps(certificates, separators=(",", ":"), sort_keys=True,
                                                       allow_nan=False)+"\n")
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if args.out:
        atomic_write_text(args.out, text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
