from fractions import Fraction
from itertools import combinations
import math
from pathlib import Path
import random

import pytest

from scripts.audit_score_sensitivity import pair, signed_envelope, summarize

D1, D2 = "a" * 64, "b" * 64


def _code_row(total_s, correct, *, truncated=False, sha=None):
    return {"total_s": total_s, "score": {"correct": correct, "truncated": truncated, "program_sha256": sha}}


def _num_row(total_s, *, correct=False, truncated=False):
    return {"total_s": total_s, "score": {"correct": correct, "truncated": truncated}}


def test_signed_envelope_matches_exhaustive_subset_oracle():
    rng = random.Random(2026)
    pool = [-3, -1.25, -0.5, 0, 0.0, Fraction(1, 3), 0.75, 2.5]
    for _ in range(60):
        init = rng.choice([-2.5, -0.5, 0, 0.0, Fraction(3, 4), 2.0])
        coeffs = [rng.choice(pool) for _ in range(rng.randint(0, 6))]
        init_f = init if isinstance(init, Fraction) else Fraction(str(init))
        vals = [c if isinstance(c, Fraction) else Fraction(str(c)) for c in coeffs]
        env = signed_envelope(init, coeffs)
        lows, highs = [], []
        for m in range(len(vals) + 1):
            sums = [init_f + sum((vals[i] for i in idx), Fraction(0))
                    for k in range(m + 1) for idx in combinations(range(len(vals)), k)]
            lows.append(min(sums))
            highs.append(max(sums))
        assert (env["observed"], env["minimum"], env["maximum"]) == (float(init_f), float(lows[-1]), float(highs[-1]))
        assert env["bounds_by_edits"] == [[float(lo), float(hi)] for lo, hi in zip(lows, highs)]
        if init_f > 0:
            expected = (next((m for m, v in enumerate(lows) if v <= 0), None),
                        next((m for m, v in enumerate(lows) if v < 0), None))
        elif init_f < 0:
            expected = (next((m for m, v in enumerate(highs) if v >= 0), None),
                        next((m for m, v in enumerate(highs) if v > 0), None))
        else:
            expected = (0, None)
        assert (env["minimum_edits_to_tie_or_reverse"], env["minimum_edits_to_reverse"]) == expected


def test_signed_envelope_boundaries_and_exact_rationals():
    zero = signed_envelope(0, [-2.0, 3.0])
    assert (zero["minimum_edits_to_tie_or_reverse"], zero["minimum_edits_to_reverse"]) == (0, None)
    assert zero["bounds_by_edits"] == [[0.0, 0.0], [-2.0, 3.0], [-2.0, 3.0]]
    exact_tie = signed_envelope(1.0, [-0.1] * 10)
    assert (exact_tie["minimum"], exact_tie["minimum_edits_to_tie_or_reverse"], exact_tie["minimum_edits_to_reverse"]) == (0.0, 10, None)
    neg = signed_envelope(-2, [2, 1, 0])
    assert (neg["minimum_edits_to_tie_or_reverse"], neg["minimum_edits_to_reverse"]) == (1, 2)
    unreached = signed_envelope(5, [-1, 0, -2])
    assert (unreached["minimum_edits_to_tie_or_reverse"], unreached["minimum_edits_to_reverse"]) == (None, None)


def test_programming_coupled_digest_and_distinct_task_independence():
    ctrl = {"q1": _code_row(15.0, True, sha=D1), "q2": _code_row(15.0, False, truncated=True)}
    cand = {"q1": _code_row(30.0, True, sha=D1), "q2": _code_row(30.0, True, sha=D2)}
    res = pair(ctrl, cand, kind="programming")
    assert (res["total_pairs"], res["both_pass"], res["shared_passing_programs"]) == (2, 1, 1)
    assert res["counts"] == {"control": {"correct": 1, "cuts": 1}, "candidate": {"correct": 2, "cuts": 0}}
    assert (res["rate"]["observed"], res["rate"]["bounds_by_edits"]) == (0.0, [[0.0, 0.0], [-1.0, 1.0], [-1.0, 1.0]])
    assert (res["rate"]["minimum_edits_to_tie_or_reverse"], res["rate"]["minimum_edits_to_reverse"]) == (0, None)
    assert (res["count"]["observed"], res["count"]["bounds_by_edits"]) == (1.0, [[1.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    assert (res["count"]["minimum_edits_to_tie_or_reverse"], res["count"]["minimum_edits_to_reverse"]) == (1, None)

    sep = pair({"q1": _code_row(30.0, True, sha=D1), "q2": _code_row(30.0, False, sha=D2)},
               {"q1": _code_row(30.0, False), "q2": _code_row(30.0, True, sha=D1)}, kind="programming")
    assert (sep["both_pass"], sep["shared_passing_programs"]) == (0, 0)
    assert sep["rate"]["bounds_by_edits"] == [[0.0, 0.0], [-1.0, 1.0], [-1.0, 1.0]]
    assert sep["count"]["bounds_by_edits"] == [[0.0, 0.0], [-1.0, 1.0], [-1.0, 1.0]]


def test_arithmetic_and_prior_perturb_only_truncated_records():
    ctrl = {"q1": _num_row(15.0, correct=True), "q2": _num_row(15.0, truncated=True)}
    cand = {"q1": _num_row(20.0, truncated=True), "q2": _num_row(20.0, truncated=True)}
    res = pair(ctrl, cand, kind="arithmetic")
    assert (res["total_pairs"], res["both_pass"], res["shared_passing_programs"]) == (2, 0, 0)
    assert (res["rate"]["observed"], res["rate"]["minimum"], res["rate"]["maximum"]) == (-2.0, -4.0, 1.0)
    assert (res["rate"]["minimum_edits_to_tie_or_reverse"], res["rate"]["minimum_edits_to_reverse"]) == (2, 2)
    assert (res["count"]["observed"], res["count"]["minimum"], res["count"]["maximum"]) == (-1.0, -2.0, 1.0)
    assert (res["count"]["minimum_edits_to_tie_or_reverse"], res["count"]["minimum_edits_to_reverse"]) == (1, 2)
    assert pair({"q1": _num_row(10.0)}, {"q1": _num_row(20.0)}, kind="prior")["rate"]["bounds_by_edits"] == [[0.0, 0.0]]


def test_validation_rejects_invalid_inputs_and_digest_conflicts():
    good = {"q1": _num_row(10.0, correct=True)}
    for bad_total in (0, -1.0):
        with pytest.raises(ValueError):
            pair({"q1": _num_row(bad_total)}, good, kind="arithmetic")
    for bad_coeff in (math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            signed_envelope(0.0, [bad_coeff])
        with pytest.raises(ValueError):
            signed_envelope(bad_coeff, [1.0])
    for bad_total in (math.nan, math.inf, True):
        with pytest.raises(ValueError):
            pair({"q1": _num_row(bad_total)}, good, kind="arithmetic")
    for fn in (
        lambda: signed_envelope(True, [1.0]),
        lambda: pair({}, {}, kind="arithmetic"),
        lambda: pair({"": _num_row(5.0)}, {"": _num_row(5.0)}, kind="arithmetic"),
        lambda: pair({"q1": _num_row(5.0)}, {"q2": _num_row(5.0)}, kind="arithmetic"),
        lambda: pair(good, good, kind="unknown"),
        lambda: pair({"q1": _num_row(5.0, correct=True, truncated=True)}, good, kind="arithmetic"),
        lambda: pair({"q1": {"total_s": 5.0, "score": {"correct": 1, "truncated": False}}}, good, kind="arithmetic"),
        lambda: pair({"q1": _code_row(5.0, False)}, {"q1": _code_row(5.0, False)}, kind="arithmetic"),
        lambda: pair({"q1": _code_row(5.0, True, sha=None)}, {"q1": _code_row(5.0, False)}, kind="programming"),
        lambda: pair({"q1": _code_row(5.0, False, sha="BAD")}, {"q1": _code_row(5.0, False)}, kind="programming"),
        lambda: pair({"q1": _code_row(5.0, True, sha=D1)}, {"q1": _code_row(5.0, False, sha=D1)}, kind="programming"),
    ):
        with pytest.raises(ValueError):
            fn()


def test_archived_summarize_primary_thresholds_and_single_code_revocation():
    archive_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    contrasts = summarize(archive_dir)["contrasts"]
    entries = (
        contrasts["arithmetic"]["uniform_recover_vs_uniform"],
        contrasts["programming"]["uniform_recover_vs_uniform"],
        contrasts["prior"]["carry_vs_prior"],
    )
    assert [e["rate"]["minimum_edits_to_reverse"] for e in entries] == [6, 2, 5]
    assert [e["count"]["minimum_edits_to_reverse"] for e in entries] == [6, 2, 2]
    prog = contrasts["programming"]["uniform_recover_vs_uniform"]
    assert prog["shared_passing_programs"] == 71
    assert prog["both_pass"] == 147
    for e in entries:
        assert e["rate"]["edit_budgets"][1] == 1
        assert e["count"]["edit_budgets"][1] == 1
    assert entries[1]["rate"]["bounds_by_edits"][1][0] > 0
    assert entries[1]["count"]["bounds_by_edits"][1][0] == 0

