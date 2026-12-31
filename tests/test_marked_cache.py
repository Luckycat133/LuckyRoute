"""Compare marginal predictions with explicit laws over sampled spare slots."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from luckyroute.marked_cache import MarkedState


def _support(row):
    return frozenset(np.flatnonzero(row))


def _advance(stack, rows):
    for row in rows:
        stack = list(row)+[x for x in stack if x not in row]
    return stack


def _enumerate(law, marks, core, next_core, full, demand, s):
    incoming = demand-core
    released = (demand | core)-next_core
    left = marks-demand
    if len(released) >= s:
        chosen = frozenset([i for i in full if i not in next_core][:s])
        assert chosen <= released
        return {chosen: Fraction(1)}, chosen
    survivors = s-len(released)
    new_marks = released if len(left) > survivors else released | left
    updated = defaultdict(Fraction)
    for spare, prob in law.items():
        candidates = list(combinations(spare-demand, survivors))
        score = lambda subset: len(left.intersection(subset))
        best = max(map(score, candidates))
        ties = [frozenset(x) for x in candidates if score(x) == best]
        for x in ties:
            updated[x | released] += prob/len(ties)
    return dict(updated), new_marks


@pytest.mark.parametrize("s", [1, 2, 3, 4])
def test_exact_marking_law_after_every_call(s):
    n, h = 10, 2
    core = frozenset(range(h))
    marks = frozenset(range(h, h+s))
    law = {marks: Fraction(1)}
    stack = list(range(n))
    rng = np.random.default_rng(417)
    sampled = np.random.default_rng(743)
    cache = MarkedState.start(np.arange(n)[None], [h+s], s)
    fractional = 0
    for _ in range(130):
        width = rng.integers(1, min(h+s, 4)+1).item()
        accepted = rng.integers(1, width+1).item()
        rows = rng.integers(0, n, (width, 1))
        full = _advance(stack, rows)
        stack = _advance(stack, rows[:accepted])
        next_core = frozenset(stack[:h])
        demand = frozenset(rows.ravel())
        expected = sum(prob*len(demand-(core | spare)) for spare, prob in law.items())
        plan = cache.preview(rows[:, None, :], sampled)
        actual = Fraction(int(plan.expected_numerator[0]), int(plan.expected_denominator[0]))
        assert actual == expected
        fractional += int(actual.denominator > 1)
        cache, repairs = plan.finish(accepted)
        assert repairs[0] == max(0, len(demand-next_core)-s)
        law, marks = _enumerate(law, marks, core, next_core, full, demand, s)
        core = next_core
        assert _support(cache.marks[0]) == marks
        possible = list(combinations(_support(cache.pool[0]), s-len(marks)))
        assert {marks | frozenset(x): Fraction(1, len(possible)) for x in possible} == law
        assert frozenset(cache.order[0, h:h+s]) in law
        assert cache.order[0, :h].tolist() == stack[:h]
    if s > 1:
        assert fractional > 0


def test_expectation_independent_of_sample_and_target_can_be_delayed():
    from scripts.replay_marked_cache import measure
    from types import SimpleNamespace

    rng = np.random.default_rng(26)
    calls = [SimpleNamespace(carry=rng.integers(0, 9, (3, 2, 1)), kept=i % 3+1) for i in range(54)]
    args = (calls, np.tile(np.arange(9), (2, 1)), np.array([5, 6]), 3, True)
    first = measure(*args, seed=5)
    other = measure(*args, seed=13)
    assert first[0] == other[0]
    np.testing.assert_array_equal(first[1], other[1])
    initial = MarkedState.start(args[1], args[2], 3)
    plan = initial.preview(calls[0].carry, rng)
    before = plan.placement.during.copy()
    for m in (2, 1, 3, 1):
        state, _ = plan.finish(m)
        assert not any(x.flags.writeable for x in (state.marks, state.pool, state.order, state.capacity))
        np.testing.assert_array_equal(before, plan.placement.during)


@pytest.mark.parametrize("cap,s", [([4], 0), ([4], True), ([5], 3), ([3], 3), ([2.5], 1)])
def test_invalid_start(cap, s):
    with pytest.raises(ValueError):
        MarkedState.start(np.arange(4)[None], cap, s)



def test_note_agrees_with_all_three_replays():
    from pathlib import Path
    import json

    root = Path(__file__).resolve().parents[1]
    base, ordered, marked = (
        json.loads((root/f"benchmarks/results/{file}.json").read_text())["traces"]
        for file in ("cache_restore", "strict_cache", "marked_cache"))
    note = (root/"docs/paper/strict_restoration.tex").read_text()
    table = note.split(r"\midrule")[1].split(r"\bottomrule")[0]
    entries = []
    for key in ("call", "call_short", "epoch", "epoch_short"):
        a, b, c = base[key], ordered[key], marked[key]
        assert set(a["prompts"]) == set(b["prompts"]) == set(c["prompts"])
        assert a["summary"]["calls"] == b["calls"] == c["calls"]
        for slack in ("1", "4", "6", "42"):
            ref = f"reserved_{slack}"
            assert a["summary"]["counts"][ref]["repairs"] == b["counts"][slack]["repairs"]
            for name, item in a["prompts"].items():
                u = b["prompts"][name][slack]
                m = c["prompts"][name][slack]
                t = u["repairs"]
                assert t == m["repairs"] == item["counts"][ref]["repairs"]
                opt = u["offline"]
                assert item["offline"] <= opt <= min(item["counts"][ref]["demand"]+t, u["total"])
                assert u["total"]-t <= (int(slack)+1)*(opt-t)
                factor = 1+3*sum(Fraction(1, i) for i in range(1, int(slack)+1))
                assert opt-t <= Fraction(m["total"])-t <= factor*(opt-t)
            result = b["counts"][slack]
            expected = sum(Fraction(x[slack]["total"]) for x in c["prompts"].values())
            assert expected == Fraction(c["counts"][slack]["total"])
            entries.append(["Reset" if key.startswith("call") else "Carry",
                            "Short" if key.endswith("short") else "Usual", slack,
                            f"{result['repairs']:,}", f"{a['summary']['counts'][ref]['total']:,}",
                            f"{result['total']:,}", f"{float(expected):,.2f}", f"{result['offline']:,}"])
    assert [[s.strip() for s in row[:-2].split("&")] for row in table.splitlines() if "&" in row] == entries

