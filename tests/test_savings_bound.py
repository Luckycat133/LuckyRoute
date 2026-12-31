"""Tests for luckyroute.savings_bound.CutModel and Cut."""
from __future__ import annotations

from itertools import product
import random

import numpy as np
import pytest

from luckyroute.return_schedule import ReturnSchedule
from luckyroute.savings_bound import Cut, CutModel
from test_return_schedule import _cases, enumerate_caches

FEASIBLE_TRACE = (
    [[0, 1], [0, 1]],
    [2, 2],
    [(0, {2}, {0}), (0, {0}, {2}), (1, {2}, {0}), (1, {0}, {2})],
)


def _sim_cases(seed, count):
    """Deterministic valid traces including simultaneous/multi-layer demands."""
    yield FEASIBLE_TRACE
    for initial, caps, visits in _cases(seed, count):
        yield initial, caps, visits[:5]


def test_cut_model_api_and_cut_immutability():
    initial, caps, visits = FEASIBLE_TRACE
    sched = ReturnSchedule(initial, caps, visits)
    model = CutModel(sched)
    assert model.jobs == sched.returns
    assert model.hits == sched.hits
    n_vars = len(model.jobs) + len(model.hits)
    assert n_vars == 2
    v = np.ones(n_vars)
    cuts = model.separate(v, limit=1)
    assert cuts
    cut = cuts[0]
    assert isinstance(cut, Cut) and tuple(cut) == (cut.r, cut.u, cut.anchors)
    with pytest.raises((AttributeError, TypeError)):
        cut.r = cut.r + 1  # type: ignore[misc]
    row, rhs = model.row(cut, limit=1)
    assert row.shape == (n_vars,) and isinstance(rhs, int)
    assert float(np.dot(row, np.ones(n_vars, dtype=np.float64))) > rhs + 1e-9
    assert model.dual_bound(1, 1, [(cut, 1)]) == 1


def test_binary_separation_matches_certificate():
    for initial, caps, visits in _sim_cases(101, 24):
        sched = ReturnSchedule(initial, caps, visits)
        model = CutModel(sched)
        n_jobs, n_hits = len(model.jobs), len(model.hits)
        if n_jobs + n_hits > 9:
            continue
        for limit in (0, 1, 2):
            for bits in product((0, 1), repeat=n_jobs + n_hits):
                jobs = tuple(j for j, b in zip(model.jobs, bits[:n_jobs]) if b)
                losses = tuple(h for h, b in zip(model.hits, bits[n_jobs:]) if b)
                cert = sched.certificate(jobs, losses=losses)
                feasible = cert is not None and cert <= limit
                v = np.asarray(bits, dtype=np.float64)
                cuts = model.separate(v, limit=limit)
                for cut in cuts:
                    row, rhs = model.row(cut, limit)
                    assert row @ v > rhs
                assert bool(cuts) is (not feasible)


def test_dual_bound_valid_on_random_fractional_cuts():
    rng = random.Random(20261231)
    for initial, caps, visits in _sim_cases(20261231, 35):
        sched = ReturnSchedule(initial, caps, visits)
        model = CutModel(sched)
        n_vars = len(model.jobs) + len(model.hits)
        if n_vars == 0 or n_vars > 9:
            continue
        limit = rng.randint(0, 2)
        best_obj = enumerate_caches(initial, caps, visits, jobs=None, limit=limit)
        if best_obj is None:
            continue
        for _ in range(3):
            v = np.asarray([rng.random() for _ in range(n_vars)], dtype=np.float64)
            cuts = model.separate(v, limit=limit)
            for cut in cuts:
                row, rhs = model.row(cut, limit=limit)
                assert float(np.dot(row, v)) > rhs + 1e-9
            if not cuts:
                continue
            terms = [(cut, rng.randint(1, 3)) for cut in cuts[:3]]
            bound = model.dual_bound(limit, rng.choice([1, 2, 4, 8]), terms)
            assert isinstance(bound, int) and bound >= best_obj


def test_malformed_certificates_cannot_tighten_bound():
    model = CutModel(ReturnSchedule(*FEASIBLE_TRACE))
    cut, = model.separate(np.ones(2), 1)[:1]
    for scale, terms in ((0, []), (2, [(cut, -1)]), (2**63, []), (2, [(cut, True)])):
        with pytest.raises(ValueError):
            model.dual_bound(1, scale, terms)
    for term in (Cut(3, 5, (0, 2)), Cut(4, 5, (0, 2)), Cut(2, 1, (3, 0)),
                 Cut(2, 1, (2, 1)), Cut(4, 4, (0, -1)), Cut(3, 0, (-2, 1))):
        with pytest.raises(ValueError):
            model.dual_bound(1, 1, [(term, 1)])


def test_max_violation_matches_full_grid_on_tiny_fractional_inputs():
    rng = np.random.default_rng(5178)
    for initial, caps, visits in _sim_cases(741, 40):
        model = CutModel(ReturnSchedule(initial, caps, visits))
        limit = int(rng.integers(0, 3))
        point = rng.random(len(model.profit))
        cap_tests = []
        for t, (layer, _, _) in enumerate(visits):
            anchors = tuple(t if j == layer else -1 for j in range(len(caps)))
            cap_tests.append(Cut(len(visits), len(visits)+1, anchors))
        all_cuts = list(cap_tests)
        for r in range(len(visits)):
            choices = [[-1]+[t for t, (layer, _, _) in enumerate(visits[:r+1]) if layer == j]
                       for j in range(len(caps))]
            all_cuts.extend(Cut(r, u, anchors) for anchors in product(*choices) for u in range(r+2))

        def worst(cuts):
            return max([0.] + [float(a @ point)-b for a, b in
                               (model.row(cut, limit) for cut in cuts)])
        assert worst(model.separate(point, limit)) == pytest.approx(worst(all_cuts))


def test_manual_dual_witness_for_feasible_trace():
    from scripts.audit_savings import witness

    initial, caps, visits = FEASIBLE_TRACE
    sched = ReturnSchedule(initial, caps, visits)
    model = CutModel(sched)
    cut = model.separate([1.0, 1.0], 1)[0]
    proof = {
        "selected": [0],
        "scale": 1,
        "terms": [[1, cut.r, cut.u, list(cut.anchors)]],
    }
    schedule, losses = witness(sched, model, 1, proof)
    assert losses == 0
    assert schedule.saved == 1
    assert schedule.saved == enumerate_caches(initial, caps, visits, limit=1)


def test_witness_rejects_malformed_and_invalid_proofs():
    from scripts.audit_savings import witness

    initial, caps, visits = FEASIBLE_TRACE
    sched = ReturnSchedule(initial, caps, visits)
    model = CutModel(sched)
    cut = model.separate([1.0, 1.0], 1)[0]
    good_terms = [[1, cut.r, cut.u, list(cut.anchors)]]

    bad_proofs = [
        {"selected": [0], "scale": 1},
        {"selected": [0], "scale": 1, "terms": []},
        {"selected": [0], "scale": 1, "terms": [[0, cut.r, cut.u, list(cut.anchors)]]},
        {"selected": [0], "scale": 1, "terms": [[-1, cut.r, cut.u, list(cut.anchors)]]},
        {"selected": [0], "scale": 1, "terms": [[1, 99, 99, [0, 0]]]},
        {"selected": [99], "scale": 1, "terms": good_terms},
        {"selected": [-1], "scale": 1, "terms": good_terms},
        {"selected": [0, 0], "scale": 1, "terms": good_terms},
        {"selected": [True], "scale": 1, "terms": good_terms},
        {"selected": [], "scale": 1, "terms": good_terms},
        {"selected": [0, 1], "scale": 1, "terms": good_terms},
    ]
    for proof in bad_proofs:
        with pytest.raises(ValueError):
            witness(sched, model, 1, proof)


def test_solve_savings_propose_roundtrip_with_scipy():
    pytest.importorskip("scipy", minversion="1.10")
    import json
    from scripts.audit_savings import witness
    from scripts.solve_savings import propose

    alt_visits = [(0, (x,), (2 - x,)) for x in (2, 0, 2, 0, 2, 0)] + [(0, (1,), ())]
    alt_case = ([(0, 1)], [2], alt_visits)
    multi_case = (
        [[0, 1], [0, 1], [0]],
        [2, 2, 2],
        [(0, {2}, {0}), (1, {2}, {0}), (2, {1, 2}, {0}), (0, {0}, {2}), (1, {0}, {2})],
    )
    empty_case = ([[]], [1], [])

    for initial, caps, visits in (FEASIBLE_TRACE, empty_case, alt_case, multi_case):
        sched = ReturnSchedule(initial, caps, visits)
        model = CutModel(sched)
        limit = 1
        proof = propose(model, limit)
        payload = json.loads(json.dumps(proof))
        schedule, losses = witness(sched, model, limit, payload)
        expected = enumerate_caches(initial, caps, visits, limit=limit)
        assert schedule.saved == expected
        assert losses == int(visits == alt_visits)


def test_dual_bound_near_integer_limit_and_large_sum():
    model = CutModel(ReturnSchedule(*FEASIBLE_TRACE))
    cut = model.separate([1., 1.], 1)[0]
    max_int = int(np.iinfo(np.int64).max)
    # The sum of positive residuals here exceeds the signed word size.
    assert model.dual_bound(1, max_int, []) == 2
    assert model.dual_bound(1, max_int-1, [(cut, 1)]) == 1
    with pytest.raises(ValueError, match="overflow"):
        model.dual_bound(1, max_int, [(cut, 1)])


def _triangles(n):
    """Three mutually conflicting returns, no point common to all three."""
    visits, terms = [], []
    for j in range(n):
        x, y, z = 3*j, 3*j+1, 3*j+2
        if j:
            visits.extend((l, {x, y}, {x-3, y-3}) for l in range(2))
        t = len(visits)
        visits.extend([(0, {z}, {x}), (1, {z}, {x}), (1, {x}, {y}),
                       (0, {x}, {z}), (1, {y}, {z})])
        terms.extend([(Cut(t+1, t+2, (t, t+1)), 1), (Cut(t+2, t+3, (t, t+2)), 1),
                      (Cut(7*n-2, 7*n-1, (-1, t+1)), 1)])
    p = ReturnSchedule([[0, 1]]*2, [2]*2, visits)
    return p, CutModel(p), terms


def test_fractional_gap_grows_but_component_rounding_certifies_exact_value():
    from luckyroute.unit_displacement import optimal

    for n in (1, 2, 7):
        p, model, terms = _triangles(n)
        assert not model.hits and len(model.jobs) == 3*n
        point = np.full(3*n, .5)
        assert not model.separate(point, 1)
        prices = np.zeros(3*n, dtype=int)
        cost = 0
        for cut, weight in terms:
            a, b = model.row(cut, 1)
            prices += weight*a
            cost += weight*b
        assert np.all(prices == 2)
        assert cost/2 == point.sum() == 1.5*n
        # Rounding one weighted sum down loses floor(n/2).
        assert model.dual_bound(1, 2, terms) == n
        assert optimal(p.initial, p.caps, p.stream).saved == n


def test_solver_handles_disconnected_fractional_relaxation():
    pytest.importorskip("scipy", minversion="1.10")
    from scripts.audit_savings import witness
    from scripts.solve_savings import propose

    p, model, _ = _triangles(3)
    assert witness(p, model, 1, propose(model, 1))[0].saved == 3


def test_separate_sparse_omission_and_tolerance_matches_exhaustive_max():
    initial, caps = [[0, 1], [0, 1], [0]], [2, 2, 2]
    visits = [(2, {1}, set()), (0, {2}, {0}), (1, {2}, {0}), (0, {0}, {2}), (1, {0}, {2})]
    model = CutModel(ReturnSchedule(initial, caps, visits))
    assert len(model.profit) == 2
    T, tol = len(visits), 1e-8
    all_cuts = [
        Cut(T, T + 1, tuple(t if j == l else -1 for j in range(3)))
        for l in range(3) for t, (vl, _, _) in enumerate(visits) if vl == l
    ] + [
        Cut(r, u, anchors)
        for r in range(T)
        for anchors in product(*([[-1] + [t for t, (vl, _, _) in enumerate(visits[: r + 1]) if vl == j] for j in range(3)]))
        for u in range(r + 2)
    ]
    cases = [(np.zeros(2), 0, False), (np.ones(2), 1, True), (np.array([-0.5 * tol, 1.5 * tol]), 0, False)]
    saw_positive = False
    for v, limit, need_third_omitted in cases:
        viols = {c: float(model.row(c, limit)[0] @ v - model.row(c, limit)[1]) for c in all_cuts}
        max_viol = max(viols.values())
        cuts = model.separate(v, limit=limit, tol=tol, batch=16)
        if max_viol <= tol:
            assert not cuts
        else:
            assert cuts and viols[cuts[0]] == pytest.approx(max_viol, abs=1e-7)
            if need_third_omitted and cuts[0].r < T:
                assert cuts[0].anchors[2] == -1
                saw_positive = True
    assert saw_positive
