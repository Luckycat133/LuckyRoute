import numpy as np
import pytest

from luckyroute.epoch_metal import WIDTH, EpochState


def _make_rows(layers, width, k, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(
        rng.integers(0, 64, size=(width, k), dtype=np.uint32)
        for _ in range(layers)
    )


def test_siblings_do_not_mutate_shared_snapshot():
    layers, k = 2, 2
    base = EpochState.empty(layers, k).advance(_make_rows(layers, 4, k, seed=10), 4)
    base_hist_copy = tuple(h.copy() for h in base.history)

    branch_a = base.advance(_make_rows(layers, 3, k, seed=11), 2)
    branch_b = base.advance(_make_rows(layers, 4, k, seed=12), 4)

    assert base.position == 4
    for h, orig in zip(base.history, base_hist_copy):
        assert np.array_equal(h, orig)

    assert branch_a.position == 6
    assert all(h.shape == (6, k) for h in branch_a.history)
    assert branch_b.position == 8
    assert branch_b.history == (None, None)


def test_cancellations_zero_kept_and_failed_advance_keep_snapshot():
    layers, k = 2, 3
    s0 = EpochState.empty(layers, k)
    s1 = s0.advance(_make_rows(layers, 6, k, seed=20), 6)
    assert s1.advance(_make_rows(layers, 2, k, seed=21), 0) is s1

    s1_snap = tuple(h.copy() for h in s1.history)
    with pytest.raises(ValueError):
        s1.advance(_make_rows(layers, 2, k, seed=22), 3)

    assert s1.position == 6
    for h, orig in zip(s1.history, s1_snap):
        assert np.array_equal(h, orig)



def test_all_partitions_against_a_flat_accepted_stream():
    rng = np.random.default_rng(91)
    for k in (1, 6, 16):
        for n in range(WIDTH):
            base = EpochState.empty(2, k)
            prior = _make_rows(2, n, k)
            state = base.advance(prior, n)
            for width in range(1, WIDTH + 1):
                rows = _make_rows(2, width, k, seed=int(rng.integers(1_000_000)))
                for kept in range(1, width+1):
                    new = state.advance(rows, kept)
                    assert new.position == n + kept
                    for old, x, actual in zip(prior, rows, new.history):
                        stream = np.concatenate([old, x[:kept]])
                        expected = stream[len(stream)//WIDTH*WIDTH:]
                        if len(expected):
                            np.testing.assert_array_equal(actual, expected)
                            assert not np.shares_memory(actual, x)
                            assert not actual.flags.writeable
                        else:
                            assert actual is None


@pytest.mark.parametrize("layers,k", [(0, 4), (-1, 4), (True, 4), (2, 0), (2, 17), (2, True)])
def test_empty_invalid_args(layers, k):
    with pytest.raises(ValueError):
        EpochState.empty(layers, k)


def test_advance_invalid_kept_and_shapes_and_types():
    layers, k = 2, 3
    state = EpochState.empty(layers, k)
    valid_rows = _make_rows(layers, 4, k, seed=99)

    for bad_kept in (-1, WIDTH + 1, True, 1.5, "1"):
        with pytest.raises(ValueError):
            state.advance(valid_rows, bad_kept)

    with pytest.raises(ValueError):
        state.advance((), 1)
    with pytest.raises(ValueError):
        state.advance(valid_rows[:1], 1)

    # kept > width
    with pytest.raises(ValueError):
        state.advance(valid_rows, 5)

    # 1D array
    with pytest.raises(ValueError):
        state.advance((np.zeros((4 * k,), dtype=np.uint32), valid_rows[1]), 2)

    # mismatched shape
    with pytest.raises(ValueError):
        state.advance((np.zeros((4, k + 1), dtype=np.uint32), valid_rows[1]), 2)

    # wrong dtype
    with pytest.raises(ValueError):
        state.advance((np.zeros((4, k), dtype=np.int32), valid_rows[1]), 2)
    with pytest.raises(ValueError):
        state.advance((np.zeros((4, k), dtype=np.float32), valid_rows[1]), 2)

def test_device_evidence_matches_checked_epoch_and_rolling_sources():
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    common = ["luckyroute/mass_metal.py", "scripts/check_epoch_metal.py"]
    for name, paths, shape, bitcheck, contrasts in (
        ("epoch", ["luckyroute/epoch_metal.py"], (1408, 6336, 616),
         "weights_bitwise_equal_to_whole_epochs",
         ("changed_vs_call_before_boundary", "changed_vs_call_after_boundary")),
        ("rolling", ["luckyroute/rolling_reuse.py", "luckyroute/metal_kernels.py",
                     "scripts/check_rolling_metal.py"], (2640, 11880, 1320),
         "weights_bitwise_match_serving_kernel", ("changed_vs_call_on_full_width", "changed_vs_unbounded")),
    ):
        doc = json.loads((root/f"benchmarks/results/{name}_metal.json").read_text())
        assert doc["sha256"] == {Path(p).name: hashlib.sha256((root/p).read_bytes()).hexdigest()
                                 for p in common+paths}
        assert doc["seed"] == 4603 and doc["device"] == "Apple M2 Ultra"
        if name == "rolling":
            assert doc["horizons"] == [7, 16, 34]
        else:
            assert doc["epoch_width"] == WIDTH
        assert [r["uniform"] for r in doc["checks"]] == [True, False]
        for row in doc["checks"]:
            assert row["ordered_ids_match_numpy"] is row[bitcheck] is True
            assert (row["cases"], row["positions"], row["strided"]) == shape
            assert 0 < row["peak_mlx_bytes"] < 50_000_000
            assert all(0 < row[field] <= row["positions"] for field in contrasts)

