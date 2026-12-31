"""Small exact oracles for the fixed-route CPU placement problem."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from luckyroute.block_placement import block_counts, optimal_placement
from scripts.replay_block_placement import replay


def test_deduplicate_per_block_include_remainder_and_preserve_input():
    rng = np.random.default_rng(12)
    ids = np.array([rng.choice(11, 4, replace=False) for _ in range(21)], dtype=np.uint16)
    old = ids.copy()
    for width in (1, 2, 4, 8, 16, 21, 22):
        ref = np.zeros(11, dtype=np.int64)
        for start in range(0, 21, width):
            for e in set(ids[start : start + width].ravel()):
                ref[e] += 1
        np.testing.assert_array_equal(block_counts(ids, 11, width), ref)
    np.testing.assert_array_equal(ids, old)


def test_block_counts_can_change_optimal_placement():
    # Expert zero has four assignments but only one distinct block.
    ids = np.array([0, 0, 0, 0, 1, 2, 2, 2, 1, 3, 3, 3])[:, None]
    token = block_counts(ids, 4, 1)[None, :]
    block = block_counts(ids, 4, 4)[None, :]
    per_token = optimal_placement(token, 1)
    per_block = optimal_placement(block, 1)
    assert np.flatnonzero(per_token).tolist() == [0]
    assert np.flatnonzero(per_block).tolist() == [1]
    assert block[~per_token].sum() == 4 and block[~per_block].sum() == 3


@pytest.mark.parametrize("q,lo,hi", [
    (1, [0, 1, 0], [4, 4, 3]),
    (2, [0, 1, 0], [4, 4, 3]),
    (3, [1, 0, 0], [4, 4, 4]),
])
def test_optimal_placement_matches_exhaustive_fixed_route_cost(q, lo, hi):
    # Enumerate every mask. Evaluate actual set differences directly without
    # reusing the optimizer's additive score formula.
    rng = np.random.default_rng(91)
    routes = np.array([[rng.choice(4, size=2, replace=False) for _ in range(9)] for _ in range(3)])
    width = 3
    blocks = [[set(layer[t:t+width].ravel()) for t in range(0, 9, width)] for layer in routes]
    counts = np.stack([block_counts(layer, 4, width) for layer in routes])

    def cost(mask):
        return sum(len(requested - set(np.flatnonzero(mask[l])))
                   for l, groups in enumerate(blocks) for requested in groups)

    optimum = {}
    for bits in itertools.product((False, True), repeat=12):
        candidate = np.array(bits).reshape(3, 4)
        caps = candidate.sum(axis=1)
        if (caps < lo).any() or (caps > hi).any() or (caps % q).any():
            continue
        slots = int(caps.sum())
        optimum[slots] = min(optimum.get(slots, np.inf), cost(candidate))
    assert optimum
    for slots, best in optimum.items():
        chosen = optimal_placement(counts, slots, minimum=lo, maximum=hi, quantum=q)
        caps = chosen.sum(axis=1)
        assert chosen.dtype == np.bool_ and caps.sum() == slots
        assert (caps >= lo).all() and (caps <= hi).all() and not (caps % q).any()
        assert cost(chosen) == best


def test_ties_prefer_early_layers_and_expert_ids_without_uint_wrap():
    freq = np.zeros((3, 5), dtype=np.uint16)
    freq[1, 4] = 65535
    chosen = optimal_placement(freq, 6, minimum=1, maximum=3)
    assert [np.flatnonzero(row).tolist() for row in chosen] == [[0, 1, 2], [0, 4], [0]]
    assert not optimal_placement(freq, 0).any()
    assert optimal_placement(freq, 15).all()
    np.testing.assert_array_equal(chosen, optimal_placement(freq, 6, minimum=1, maximum=3))


@pytest.mark.parametrize("ids", [
    [[1, 1]], [[-1, 1]], [[0, 3]], [[1.5]], [[True]], [1, 0], np.empty((0, 1), int),
])
def test_invalid_routes(ids):
    with pytest.raises(ValueError):
        block_counts(ids, 3, 1)


@pytest.mark.parametrize("budget,args", [
    (1, dict(minimum=1)), (9, {}), (2, dict(minimum=[0, 2], maximum=[2, 1])),
    (3, dict(quantum=2)), (4, dict(minimum=3, quantum=2)), (4, dict(maximum=1.5)),
    (4, dict(maximum=[4, 5])), (True, {}), (-1, {}),
])
def test_invalid_budget_or_bounds(budget, args):
    with pytest.raises(ValueError):
        optimal_placement(np.ones((2, 4), dtype=int), budget, **args)


def _tiny_trace(directory):
    meta = dict(n_layers=2, n_experts=4, topk=1, n_train=20, n_val_prefill=8)
    (directory / "meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(57)
    for split, n in (("train", 20), ("val_prefill", 8)):
        (directory / split).mkdir()
        for l in range(2):
            ids = rng.integers(4, size=(n, 1), dtype=np.uint16)
            np.save(directory / split / f"top8_L{l:02d}.npy", ids)


def test_replay_freezes_plans_without_evaluation_data_and_supports_external_keys(tmp_path):
    _tiny_trace(tmp_path)
    widths = (1, 2, 4)
    first = replay(tmp_path, widths)
    # Ties in all-zero external selection keys should use the lower ID.
    external = tmp_path / "held_out.npy"
    np.save(external, np.zeros((2, 9, 4), dtype=np.float32))
    for layer in range(2):
        np.save(tmp_path / "val_prefill" / f"top8_L{layer:02d}.npy", np.zeros((8, 1), dtype=np.uint16))
    second = replay(tmp_path, widths, fresh_keys=external)
    assert str(tmp_path) not in json.dumps(second)
    assert first["traces"]["train"] == second["traces"]["train"]
    assert first["traces"]["val_prefill"] != second["traces"]["val_prefill"]
    for w, row in second["by_width"].items():
        before = first["by_width"][w]
        assert row["selection"] == before["selection"]
        for name, plan in row["policies"].items():
            old = before["policies"][name]
            assert plan["resident_mask_sha256_u8"] == old["resident_mask_sha256_u8"]
            assert plan["train"] == old["train"]
            assert sum(plan["capacities"]) == 4
            assert plan["external"]["cold_union"] * row["blocks"]["val_prefill"] == (
                plan["val_prefill"]["cold_union"] * row["blocks"]["external"]
            )
    at_one = second["by_width"]["1"]["policies"]
    assert at_one["global_token"] == at_one["global_block"] == at_one["cross_validated"]
    assert at_one["uniform_token"] == at_one["uniform_block"]
    assert second["by_width"]["4"]["blocks"]["external"] == 3


def test_replay_rejects_misaligned_folds_and_invalid_external_data(tmp_path):
    _tiny_trace(tmp_path)
    with pytest.raises(ValueError, match="align"):
        replay(tmp_path, (8,))
    assert replay(tmp_path, (8,), folds=1)["by_width"]["8"]["selection"] is None
    for keys in (np.empty((2, 3, 5)), np.full((2, 3, 4), np.nan)):
        external = tmp_path / "invalid.npy"
        np.save(external, keys)
        with pytest.raises(ValueError, match="external keys"):
            replay(tmp_path, (1, 4), fresh_keys=external)


def test_counts_export_roundtrip_and_rejects_overwrite_and_malformed(tmp_path):
    _tiny_trace(tmp_path)
    archive = tmp_path / "counts.npz"
    keys = tmp_path / "keys.npy"
    np.save(keys, np.random.default_rng(844).normal(size=(2, 11, 4)))
    baseline = replay(tmp_path, (1, 2, 4), folds=5, export_counts=archive, fresh_keys=keys)
    assert archive.exists()
    with np.load(archive, allow_pickle=False) as loaded:
        assert "train_counts" in loaded.files and "val_counts" in loaded.files
    with pytest.raises(FileExistsError):
        replay(tmp_path, (1, 2, 4), folds=5, export_counts=archive)
    replayed = replay(None, (1, 2, 4), folds=5, counts_path=archive)
    assert replayed == baseline
    # Alternative budget evaluation without raw traces.
    alt = replay(None, (1, 2, 4), folds=5, counts_path=archive, slots_per_layer=1, minimum=0, maximum=2)
    assert alt["budget"]["slots"] == 2
    # Malformed archive: negative count.
    bad = tmp_path / "bad.npz"
    with np.load(archive, allow_pickle=False) as loaded:
        arrays = {k: loaded[k] for k in loaded.files}
    arrays["val_counts"] = -np.ones_like(arrays["val_counts"])
    np.savez_compressed(bad, **arrays)
    with pytest.raises(ValueError, match="nonnegative"):
        replay(None, (1, 2, 4), folds=5, counts_path=bad)
    arrays["val_counts"] = np.zeros_like(arrays["val_counts"])
    np.savez_compressed(bad, **arrays)
    with pytest.raises(ValueError, match="per layer"):
        replay(None, (1, 2, 4), folds=5, counts_path=bad)
