from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from luckyroute.pin_runtime import Event
from luckyroute.rent_guard import RentGuard
from scripts import replay_rent, summarize_victim_order as svo


def _tiny_fixture(ranks_first=(4, 1, 3, 2)):
    config = dict(caps=[5], hot=np.array([[True, False, False, False, False, False]]))
    blocks = np.array([[6, 5, 4, 3, 2, 1]])
    prices = np.zeros(560, dtype=int)
    prices[280:] = 32
    calls = [
        (1, 1, [Event((5,), (1, 1), tuple(range(5)), (0,))]),
        (1, 1, [Event((0,), (1, 1), (), (1,))]),
    ]
    ranks = [
        [(0, tuple(ranks_first))],
        [(0, (2, 3, 4, 5))],
    ]
    return calls, ranks, config, blocks, prices


def test_full_mode_uses_observed_rank_order_not_sorted(monkeypatch):
    calls, ranks, config, blocks, prices = _tiny_fixture(ranks_first=(4, 1, 3, 2))
    seen_survivors = []
    orig_visit = RentGuard.visit

    def spy_visit(self, layer, demand, reference_victims, *, prior_values, reference_survivors):
        seen_survivors.append((self.mode, layer, tuple(reference_survivors)))
        return orig_visit(
            self,
            layer,
            demand,
            reference_victims,
            prior_values=prior_values,
            reference_survivors=reference_survivors,
        )

    monkeypatch.setattr(RentGuard, "visit", spy_visit)
    monkeypatch.setattr(replay_rent, "_load_wide_quotas", lambda: [1] * 40)

    res = svo.replay(
        calls,
        ranks,
        config,
        blocks,
        prices,
        limit=1,
        policy_factory=replay_rent.policy_factory,
    )

    full_calls = [item for item in seen_survivors if item[0] == "full"]
    assert full_calls, "expected RentGuard.visit calls in full mode"
    assert full_calls[0][2] == (4, 1, 3, 2)
    assert full_calls[0][2] != tuple(sorted(full_calls[0][2]))
    assert "full" in res["policies"]


def test_changed_rank_permutation_affects_multi_step_nonzero_occupancy(monkeypatch):
    monkeypatch.setattr(replay_rent, "_load_wide_quotas", lambda: [1] * 40)

    def _run(mode: str, second_ids: tuple[int, ...]) -> set[int]:
        adapter = replay_rent._RentAdapter([{0, 1, 2, 3, 4}], [5], 2, mode)
        v1 = adapter.decide(
            0,
            {5},
            {0},
            [400, 100, 300, 300, 300],
            (1, 2, 3, 4),
            None,
        )
        assert v1.victims == {1}
        v2 = adapter.decide(
            0,
            {6},
            {2},
            [500, 100, 170, 300, 300, 100],
            second_ids,
            None,
        )
        return set(v2.victims)

    assert _run("full", (1, 3, 4, 5)) == {2}
    assert _run("full", (5, 1, 3, 4)) == {5}
    assert _run("fixed", (1, 3, 4, 5)) == {5}
    assert _run("fixed", (5, 1, 3, 4)) == {5}


def test_fixed_and_discount_match_original_summary_replay(monkeypatch):
    monkeypatch.setattr(replay_rent, "_load_wide_quotas", lambda: [1] * 40)
    calls, ranks, config, blocks, prices = _tiny_fixture(ranks_first=(1, 2, 3, 4))

    orig = svo.replay(calls, ranks, config, blocks, prices, limit=1)
    replayed = svo.replay(
        calls, ranks, config, blocks, prices, limit=1, policy_factory=replay_rent.policy_factory
    )

    assert replayed["policies"]["fixed"] == orig["policies"]["fixed"]
    assert replayed["policies"]["discount"] == orig["policies"]["discount"]


def test_bad_layer_quota_digest_fails(monkeypatch, tmp_path):
    bad_file = tmp_path / "layer_quota.json"
    bad_raw = json.dumps({"quotas": {"wide": [1] * 40}}).encode("utf-8")
    bad_file.write_bytes(bad_raw)
    assert hashlib.sha256(bad_raw).hexdigest() != replay_rent.QUOTA_SHA256
    monkeypatch.setattr(replay_rent, "QUOTA_PATH", bad_file)

    calls, ranks, config, blocks, prices = _tiny_fixture(ranks_first=(1, 2, 3, 4))
    with pytest.raises(ValueError, match="digest mismatch"):
        svo.replay(
            calls, ranks, config, blocks, prices, limit=1, policy_factory=replay_rent.policy_factory
        )


def test_prefix_isolation_and_appended_step_no_state_leak(monkeypatch):
    monkeypatch.setattr(replay_rent, "_load_wide_quotas", lambda: [1] * 40)
    calls, ranks, config, blocks, prices = _tiny_fixture(ranks_first=(4, 1, 3, 2))
    orig_visit = RentGuard.visit

    def _run_log(ext_calls, ext_ranks):
        logs = []

        def spy_visit(self, layer, demand, reference_victims, *, prior_values, reference_survivors):
            res = orig_visit(
                self,
                layer,
                demand,
                reference_victims,
                prior_values=prior_values,
                reference_survivors=reference_survivors,
            )
            if self.mode == "full":
                logs.append((tuple(reference_survivors), tuple(prior_values), set(res.visit.victims)))
            return res

        monkeypatch.setattr(RentGuard, "visit", spy_visit)
        svo.replay(
            ext_calls, ext_ranks, config, blocks, prices, limit=1, policy_factory=replay_rent.policy_factory
        )
        return logs

    base_logs = _run_log(calls, ranks)

    calls_ext_a = list(calls) + [(1, 1, [Event((0,), (1, 0), (), ())])]
    ranks_ext_a = list(ranks) + [[(0, (2, 3, 4, 5))]]
    logs_a = _run_log(calls_ext_a, ranks_ext_a)

    calls_ext_b = list(calls) + [(1, 1, [Event((2,), (1, 0), (), ())])]
    ranks_ext_b = list(ranks) + [[(0, (0, 3, 4, 5))]]
    logs_b = _run_log(calls_ext_b, ranks_ext_b)

    assert len(logs_a) == 3
    assert len(logs_b) == 3
    assert logs_a[:2] == base_logs[:2]
    assert logs_b[:2] == base_logs[:2]
