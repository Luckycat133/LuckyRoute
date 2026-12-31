import numpy as np
import pytest

from luckyroute.unified_engine import route_unified_tree_entropy_batch_union_numpy
from luckyroute._burst_router_numpy import (
    route_softmax_tree_batch_union_numpy as soft,
    route_tree_batch_union_numpy as score,
)


def test_sibling_leakage_and_root_to_node_recovery():
    scores = np.array([
        [0.90, 0.10],
        [0.50, 0.70],
        [0.10, 0.95],
    ], dtype=np.float32)
    resident = np.array([True, False], dtype=bool)
    cold_pen = np.array([0.0, 0.40], dtype=np.float32)
    depth_scale = np.ones(3, dtype=np.float32)
    branch_weight = np.ones(3, dtype=np.float32)

    # Global mode (parent_indices=None) leaks sibling 2's cold demand on expert 1 into node 1
    global_idx, _ = route_unified_tree_entropy_batch_union_numpy(
        scores,
        cold_pen,
        resident,
        1,
        router_space="score",
        depth_scale=depth_scale,
        branch_weight=branch_weight,
        use_entropy_gating=False,
        batch_union=True,
    )
    assert int(global_idx[1, 0]) == 1

    for space in ("score", "softmax"):
        idx_tree, _ = route_unified_tree_entropy_batch_union_numpy(
            scores,
            cold_pen,
            resident,
            1,
            router_space=space,
            depth_scale=depth_scale,
            branch_weight=branch_weight,
            use_entropy_gating=False,
            batch_union=True,
            parent_indices=[-1, 0, 0],
        )
        assert int(idx_tree[1, 0]) == 0

    # [-1, 0, 1] allows ancestor sharing when middle and last rows are swapped
    scores_swap = scores[[0, 2, 1]]
    idx_swap, _ = route_unified_tree_entropy_batch_union_numpy(
        scores_swap,
        cold_pen,
        resident,
        1,
        router_space="score",
        depth_scale=depth_scale,
        branch_weight=branch_weight,
        use_entropy_gating=False,
        batch_union=True,
        parent_indices=[-1, 0, 1],
    )
    assert int(idx_swap[2, 0]) == 1


@pytest.mark.parametrize(
    "bad_parents",
    [
        [],
        [0, -1],
        [-1, -1],
        [-1, 1, 0],
        [-1, 0, 3],
        [-2, 0],
    ],
)
def test_malformed_parents_rejected_zero_penalty(bad_parents):
    n = len(bad_parents)
    scores = np.zeros((n, 2), dtype=np.float32)
    cold_pen = np.zeros(2, dtype=np.float32)
    resident = np.array([True, False], dtype=bool)

    with pytest.raises(ValueError):
        route_unified_tree_entropy_batch_union_numpy(
            scores,
            cold_pen,
            resident,
            1,
            use_entropy_gating=False,
            batch_union=False,
            parent_indices=bad_parents,
        )


def test_depth_mismatch_rejected_zero_penalty():
    scores = np.zeros((3, 2), dtype=np.float32)
    cold_pen = np.zeros(2, dtype=np.float32)
    resident = np.array([True, False], dtype=bool)
    bad_depth = np.array([0, 2, 1], dtype=np.int32)

    with pytest.raises(ValueError):
        route_unified_tree_entropy_batch_union_numpy(
            scores,
            cold_pen,
            resident,
            1,
            node_depth=bad_depth,
            use_entropy_gating=False,
            batch_union=False,
            parent_indices=[-1, 0, 1],
        )


def test_stable_ties_and_singleton():
    # Singleton tree
    scores_1 = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    cold_pen = np.zeros(3, dtype=np.float32)
    resident = np.array([False, False, False], dtype=bool)
    idx_1, _ = route_unified_tree_entropy_batch_union_numpy(
        scores_1,
        cold_pen,
        resident,
        2,
        use_entropy_gating=False,
        batch_union=True,
        parent_indices=[-1],
    )
    assert idx_1.tolist() == [[0, 1]]


@pytest.mark.parametrize("space", ["score", "softmax"])
@pytest.mark.parametrize("gating", [False, True])
def test_tree_oracle(space, gating):
    rng = np.random.default_rng(0)
    scores = rng.random((16, 32), dtype=np.float32) + 0.1
    penalty = rng.random(32, dtype=np.float32) * 0.2
    resident = rng.random(32) > 0.3
    parents = [-1] + [int(rng.integers(i)) for i in range(1, 16)]
    kwargs = dict(router_space=space, use_entropy_gating=gating)
    idx, w = route_unified_tree_entropy_batch_union_numpy(scores, penalty, resident, 4, parent_indices=parents, **kwargs)
    first, _ = route_unified_tree_entropy_batch_union_numpy(
        scores, penalty, resident, 4, parent_indices=parents, batch_union=False, **kwargs
    )
    allowed = np.flatnonzero(resident).tolist()
    for i in range(16):
        path = []
        cur = i
        while cur != -1:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        r_idx, r_w = route_unified_tree_entropy_batch_union_numpy(
            scores[path],
            penalty,
            resident,
            4,
            parent_indices=list(range(-1, len(path) - 1)),
            **kwargs,
        )
        np.testing.assert_array_equal(idx[i], r_idx[-1])
        np.testing.assert_array_equal(w[i], r_w[-1])
        union = set(allowed) | set(first[path].ravel().tolist())
        expected = sorted(union, key=lambda e: (-float(scores[i, e]), int(e)))[:4]
        assert idx[i].tolist() == expected


@pytest.mark.parametrize("mode", ["score", "softmax", "unified_score", "unified_softmax"])
def test_decreasing_ranks(mode):
    scores = np.array([[10.0, 9.0, 7.0]] * 2, np.float32)
    bias = np.zeros(3, np.float32)
    cp = np.array([10.0, 10.0, 0.0], np.float32)
    st = np.full(3, -1, np.int32)
    cases = [
        (2, None, False, [2, 0]),
        (2, None, True, [0, 2]),
        (2, [-1, 0], True, [0, 2]),
        (1, [-1], True, [0, 2]),
    ]
    for n, parents, union, expected in cases:
        opts = dict(
            depth_scale=np.ones(16),
            branch_weight=np.ones(n),
            rank_scale=np.array([1.0, 0.0]),
            batch_union=union,
            parent_indices=parents,
        )
        if mode == "score":
            idx, _ = score(scores[:n], bias, cp, st, 2, **opts)
        elif mode == "softmax":
            idx, _ = soft(scores[:n], cp, st, 2, **opts)
        else:
            idx, _ = route_unified_tree_entropy_batch_union_numpy(
                scores[:n],
                cp,
                st,
                2,
                router_space=mode.split("_")[1],
                use_entropy_gating=False,
                **opts,
            )
        assert idx.tolist() == [expected] * n
