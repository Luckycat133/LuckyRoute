"""Keep the separate routing-cost note consistent with the rational solvers."""
from fractions import Fraction as Q
from pathlib import Path

from luckyroute import capped_rounding, mass_rounding, paired_price

NOTE = Path(__file__).resolve().parents[1] / "docs/paper/online_pricing.tex"


def test_all_rows_and_examples_in_the_note():
    note = NOTE.read_text()
    table = note.split(r"\midrule")[1].split(r"\bottomrule")[0]
    expected = []
    for w in (2, 4, 8, 16, 64):
        factors = [mass_rounding.deterministic_ratio(w)]
        factors.extend(capped_rounding.solve(w, b).factor for b in (2, 3, 4, 8))
        factors.append(mass_rounding.ratio(w))
        expected.append([str(w), *(f"{float(v):.4f}" for v in factors)])
    assert [[s.strip() for s in row.split("&")] for row in table.split(r"\\") if row.strip()] == expected
    game = capped_rounding.solve(8, 4)
    assert game.witness == (2, 6, 0)
    assert game.step(game.start(), Q(1, 8)).buy_if_unpaid == 0
    for c in (Q(1, 4), Q(1, 2)):
        d = game.step(game.start(), c)
        hi = "1" if d.upper == 1 else f"{float(d.upper):.3f}"
        assert f"[{float(d.lower):.3f},{hi}]" in note


def test_joint_price_conditions_and_enumeration_size():
    note = NOTE.read_text()
    total = 0
    for k in range(3, 17):
        candidate = paired_price.schedule(k)
        r = candidate.ratio
        d = r-k
        x, z = candidate.first, candidate.cumulative
        assert Q(3, 4) <= d <= 1 and z-x >= Q(k, 4)+Q(3, 8)
        assert x-k+(k-1)*d >= 0 and 2*(z-x)+(z-d) >= k
        assert (r-k)*(k+r-1) >= k+k*k/(k+r)
        total += candidate.verify()
    assert f"{total:,} endpoint inequalities" in note
    assert str(paired_price.schedule(6).ratio) in note
