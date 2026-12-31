from __future__ import annotations

import json
import numpy as np
import pytest

from luckyroute import uniform_reuse


def _reference_block_select(
    keys: np.ndarray,
    resident: np.ndarray,
    k: int,
    delta: float,
    width: int,
) -> np.ndarray:
    T, E = keys.shape
    out = np.zeros((T, k), dtype=np.int64)
    penalty = np.where(resident, 0.0, float(delta)).astype(np.float32)
    for start in range(0, T, width):
        end = start + width
        previous_requests = set()
        for t in range(start, end):
            row_keys = keys[t]
            orig_top = set(
                idx
                for idx, _ in sorted(
                    ((int(i), float(row_keys[i])) for i in range(E)),
                    key=lambda item: (-item[1], item[0]),
                )[:k]
            )
            adjusted = [
                (int(i), float(row_keys[i] - penalty[i])) for i in range(E)
            ]
            candidates = set(
                idx
                for idx, _ in sorted(adjusted, key=lambda item: (-item[1], item[0]))[:k]
            )
            union_pool = candidates | (previous_requests & orig_top)
            final_ids = [
                idx
                for idx, _ in sorted(
                    ((i, float(row_keys[i])) for i in union_pool),
                    key=lambda item: (-item[1], item[0]),
                )[:k]
            ]
            out[t] = final_ids
            previous_requests |= candidates
    return out


def test_random_small_cases_match_reference():
    rng = np.random.default_rng(42)
    for width, n_blocks, E, k, delta in [
        (2, 3, 6, 2, 0.5),
        (3, 2, 7, 3, 0.0),
        (4, 2, 8, 2, 1.25),
    ]:
        T = width * n_blocks
        keys = rng.normal(size=(T, E)).astype(np.float32)
        resident = rng.random(E) < 0.5
        got = uniform_reuse.select_uniform(keys, resident, k, delta, width, xp=np)
        expected = _reference_block_select(keys, resident, k, delta, width)
        assert got.shape == (T, k)
        np.testing.assert_array_equal(got, expected)


def test_no_new_cold_union_at_any_prefix():
    rng = np.random.default_rng(7)
    width, E, k, delta = 4, 8, 2, 2.0
    T = 12
    keys = rng.uniform(-2.0, 2.0, size=(T, E)).astype(np.float32)
    resident = np.array([True, True, False, False, False, False, False, False])
    cold_set = {i for i, r in enumerate(resident) if not r}
    selected = uniform_reuse.select_uniform(keys, resident, k, delta, width, xp=np)
    for start in range(0, T, width):
        seen_cold, proposed = set(), set()
        for t in range(start, start + width):
            row_cold = set(int(i) for i in selected[t] if int(i) in cold_set)
            seen_cold |= row_cold
            first = np.argsort(-(keys[t] - delta * ~resident), kind="stable")[:k]
            proposed.update(e for e in first if not resident[e])
            assert seen_cold == proposed


def test_causal_no_future_influence():
    rng = np.random.default_rng(11)
    width, E, k, delta = 3, 6, 2, 0.75
    T = 9
    keys_a = rng.normal(size=(T, E)).astype(np.float32)
    keys_b = keys_a.copy()
    keys_b[5:, :] = rng.normal(size=(T-5, E)).astype(np.float32)
    resident = np.array([True, False, True, False, False, True])
    out_a = uniform_reuse.select_uniform(keys_a, resident, k, delta, width, xp=np)
    out_b = uniform_reuse.select_uniform(keys_b, resident, k, delta, width, xp=np)
    np.testing.assert_array_equal(out_a[:5], out_b[:5])


def test_singletons_and_block_boundary():
    keys = np.array([[4., 1.], [1.5, 1.], [1.5, 1.], [1.5, 1.]], np.float32)
    hot = np.array([False, True])
    assert uniform_reuse.select_uniform(keys, hot, 1, 1., 1).tolist() == [[0], [1], [1], [1]]
    assert uniform_reuse.select_uniform(keys, hot, 1, 1., 2).tolist() == [[0], [0], [1], [1]]


def test_earlier_cold_non_original_does_not_displace_resident():
    keys = np.array([[9., 1., 2.], [3., 4., 2.]], np.float32)
    resident = np.array([False, False, True])
    # Expert 0 is paid, but on the second row only 1 is original.
    assert uniform_reuse.select_uniform(keys, resident, 1, 3., 2).tolist() == [[0], [2]]


@pytest.mark.parametrize(
    "keys,resident,k,delta,width",
    [
        (np.zeros((3, 4), dtype=np.float32), np.zeros(4, dtype=bool), 2, 0.5, 2),
        (np.zeros((4, 4), dtype=np.float32), np.zeros(3, dtype=bool), 2, 0.5, 2),
        (np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=bool), 0, 0.5, 2),
        (np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=bool), 5, 0.5, 2),
        (np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=bool), 2, -0.1, 2),
        (np.full((4, 4), np.inf, dtype=np.float32), np.zeros(4, dtype=bool), 2, 0.5, 2),
        (np.zeros((4, 4), dtype=np.float32), np.zeros(4, dtype=bool), 2, 0.5, 0),
    ],
)
def test_validation_errors(keys, resident, k, delta, width):
    with pytest.raises(ValueError):
        uniform_reuse.select_uniform(keys, resident, k, delta, width, xp=np)


def test_loader_and_exclusive_profile_fields(tmp_path):
    from luckyroute.omlx_plugin import load_profile_runtime
    path = tmp_path / "test.json"
    profile = dict(mode="calibrated", batch_union=True, causal_batch_union=True,
                   use_head2=False, reuse_uniform_delta=1.)
    def load(**extra):
        path.write_text(json.dumps({"profiles":{"trial":dict(profile, **extra)}}))
        return load_profile_runtime(path, "trial", n_layers=1, n_experts=2, topk=1)
    runtime = load()
    ids, _ = runtime.route_speculative_batch_union(
        0, np.array([[4., 1.], [1.5, 1.]], np.float32), np.zeros(2, np.float32),
        np.array([False, True]), 1, 1.)
    assert ids.tolist() == [[0], [0]]
    for opts in (dict(max_gate_tv=.5), dict(credit_paid=True), dict(reuse_uniform_delta=-.1)):
        with pytest.raises(ValueError):
            load(**opts)
