"""CPU evidence tests for held-out physical eviction."""
from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from luckyroute import eviction_forecast as model
from luckyroute.pin_runtime import Event
from scripts import bench_forecast_serving as study, summarize_forecast_serving as report


def test_frozen_design_and_calibration(tmp_path):
    plan = study.read_plan()
    seq = [b["order"] for b in plan["blocks"]]
    assert Counter(map(tuple, seq)) == Counter(list(permutations(study.ARMS))*2)
    assert study.read_plan(pilot=True)["blocks"] == [plan["pilot"]]
    rows = [x for b in plan["blocks"]+[plan["pilot"]] for x in b["items"]]
    assert len({x["index"] for x in rows}) == len({x["prompt_sha256"] for x in rows}) == len(rows) == 74
    assert not study.excluded().intersection(x["index"] for x in rows)
    assert plan["training"]["table_sha256"] == "e9213d77e85c968302f3ad0f3396397552a928fdc142b01b6f7b72bfd698927b"
    changed = tmp_path/"copy.json"
    changed.write_bytes(study.PLAN.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="protocol"):
        study.read_plan(changed)
    zero = [o.index("forecast")-o.index("plain") for o in seq]
    assert report.audit.randomization(seq, zero, arms=study.ARMS)["p_two_sided"] == 1
    assert report.audit.randomization(seq, [-4]*12, arms=study.ARMS)["p_two_sided"] == 2/216


def test_vector_replay_preserves_ties_and_dropped_work():
    # At t=0 the rejected ID 3 still needs a slot. Two unrequested roster
    # members tie on both score and age. Remove the smaller ID first.
    hot = np.array([[True, True, True, False, False]])
    blocks = hot.astype(int)
    table = np.zeros(560, dtype=int)
    cells = model.History(blocks, hot).buckets()
    table[cells[0, 1]] = 42
    raw = [(2, 1, [Event((0, 3), (2, 1), (0, 1, 2), (1,))]),
           (1, 1, [Event((4,), (1, 1), (), (3,))])]
    args = (dict(hot=hot, caps=[3]), blocks, table)
    assert report.simulate(raw, *args, "roster", check=True) == 2
    with pytest.raises(ValueError, match="ranking"):
        report.simulate(raw, *args, "forecast", check=True)
    bad = [(2, 1, [raw[0][2][0]._replace(counters=(2, 0))])]
    with pytest.raises(ValueError, match="misses"):
        report.simulate(bad, *args, "roster", check=True)
    with pytest.raises(ValueError, match="starting occupancy"):
        report.simulate(raw, *args, "roster", initial=np.ones_like(hot))
    with pytest.raises(ValueError, match="ranked"):
        report.simulate(raw, *args, "plain")


def test_vector_replay_matches_separate_standalone_policy():
    rng = np.random.default_rng(11)
    shape = (6, 21)
    hot = rng.random(shape) < .55
    blocks = rng.integers(100, size=shape)
    table = rng.integers(0, 1025, size=560)
    caps = np.arange(8, 14)
    start = np.zeros(shape, dtype=bool)
    start[:, :5] = True
    hist = model.History(blocks, hot)
    calls, demands, risks = [], [], []
    for _ in range(39):
        rows = rng.integers(shape[1], size=(shape[0], 7))
        need = np.zeros(shape, dtype=bool)
        need[np.arange(shape[0])[:, None], rows] = True
        calls.append((7, 4, [Event(tuple(ids), (), (), ()) for ids in rows]))
        demands.append(need)
        risks.append(table[hist.buckets()])
        hist.observe(need)
    result = model.independent(np.array(demands), start, caps, np.array(risks))
    assert report.simulate(calls, dict(hot=hot, caps=caps), blocks, table, "forecast",
                           initial=start) == result["standalone"].sum()
    assert np.all(start.sum(1) == 5)

