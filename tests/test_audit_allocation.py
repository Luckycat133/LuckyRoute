"""Independent checks for the allocation comparison."""
import json

import numpy as np
import pytest

from scripts.audit_allocation import compare, main


def test_tied_price_changes_capacity_but_inherits_wrong_penalty():
    # Both layers jump from 112 to 120 together. The optimal delta switches.
    layer = [(112, 0., 0., 1.), (112, .5, 0., 2.),
             (120, 0., 0., .9), (120, .5, 0., .25)]
    row = compare([layer, layer], 232, .75, [1., 2.], (112, 120))
    assert row["priced_size"] == 240
    assert row["changed_layers"] == 1
    assert row["exact_objective"] == row["repaired_obj_reopt_delta"] == 1.25
    assert row["repaired_obj_fixed_delta"] == 2.25
    assert row["objective_gap"] == 1.
    assert row["relative_gap"] == pytest.approx(.8)


def test_nonconvex_middle_capacity_skipped_and_repair_off_grid(tmp_path):
    # At every common price both layers jump together. Only layer 1 has
    # the middle capacity, but priority repair changes layer 0.
    rows = np.array([[0, 112, 0., 0., 1.], [0, 128, 0., 0., 0.],
                     [1, 112, 0., 0., 1.], [1, 120, 0., 0., .9],
                     [1, 128, 0., 0., 0.]])
    grid = tmp_path / "grid.npz"
    np.savez(grid, rows=rows, priorities=[1., 2.], lam=.75)
    out = tmp_path / "audit.json"
    assert main(["--grid", str(grid), "--out", str(out), "--budgets", "248"]) == 0
    row, = json.loads(out.read_text())["budgets"]
    assert row["priced_size"] == 256
    assert row["exact_objective"] == .9
    assert row["repaired_obj_fixed_delta"] is row["repaired_obj_reopt_delta"] is None
    assert row["objective_gap"] is row["relative_gap"] is None
