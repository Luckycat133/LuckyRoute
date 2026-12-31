import numpy as np
import pytest

from luckyroute._burst_router_metal import (
    route_softmax_tree_batch_union_metal as soft_gpu,
    route_tree_batch_union_metal as score_gpu,
)
from luckyroute._burst_router_numpy import (
    route_softmax_tree_batch_union_numpy as soft_cpu,
    route_tree_batch_union_numpy as score_cpu,
)

pytestmark = pytest.mark.gpu


def compare(space, x, cp, slots, rank, parents, union=True):
    mx = pytest.importorskip("mlx.core")
    nb, ne = x.shape
    k = len(rank)
    bias = np.zeros(ne, np.float32)
    ds = np.ones(16, np.float32)
    bw = np.ones(nb, np.float32)
    nd = None if parents is not None else np.zeros(nb, np.uint32)
    common = (
        mx.array(cp),
        mx.array(slots),
        None if nd is None else mx.array(nd),
        mx.array(ds),
        mx.array(bw),
        mx.array(rank),
    )
    opts = dict(batch_union=union, parent_indices=parents)
    if space == "score":
        cpu_ids, cpu_weights = score_cpu(x, bias, cp, slots, k, nd, ds, bw, rank, **opts)
        gpu = score_gpu(mx.array(x.ravel()), mx.array(bias), *common, mx.ones((1,), dtype=mx.float32), nb, ne, k, **opts)
    else:
        cpu_ids, cpu_weights = soft_cpu(x, cp, slots, k, nd, ds, bw, rank, **opts)
        gpu = soft_gpu(mx.array(x.ravel()), *common, nb, ne, k, **opts)
    mx.eval(*gpu)
    gpu_ids = np.asarray(gpu[0])
    gpu_weights = np.asarray(gpu[1])
    assert np.array_equal(gpu_ids, cpu_ids)
    np.testing.assert_allclose(gpu_weights, cpu_weights, rtol=2e-6, atol=1e-7)
    return gpu_ids, gpu_weights


@pytest.mark.parametrize("space", ["score", "softmax"])
@pytest.mark.parametrize("ne,k", [(384, 6), (512, 10)])
def test_causal_prefix_and_union_equivalence(space, ne, k):
    nb = 16
    rng = np.random.default_rng(42)
    x = rng.integers(1, 129, (nb, ne)).astype(np.float32) / 128.0
    x[::3] = x[0]
    cp = rng.integers(0, 17, ne).astype(np.float32) / 64.0
    slots = np.where(np.arange(ne) % 4 == 0, 0, -1).astype(np.int32)
    rank = np.ones(k, np.float32)
    rank[0] = 0.5
    parents = [-1] + [(i - 1) // 2 for i in range(1, nb)]

    gpu_ids, gpu_weights = compare(space, x, cp, slots, rank, parents, union=True)
    compare(space, x, cp, slots, rank, None, union=True)
    compare(space, x, cp, slots, rank, parents, union=False)

    for leaf in [7, 12, 15]:
        path = []
        cur = leaf
        while cur != -1:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        chain_parents = [-1] + list(range(len(path) - 1))
        chain_ids, chain_weights = compare(
            space, x[path], cp, slots, rank, chain_parents, union=True
        )
        assert gpu_ids[leaf].tobytes() == chain_ids[-1].tobytes()
        assert gpu_weights[leaf].tobytes() == chain_weights[-1].tobytes()


@pytest.mark.parametrize("space", ["score", "softmax"])
def test_decreasing_ranks_and_singleton_parents(space):
    x = np.array([[10.0, 9.0, 7.0]] * 2, np.float32)
    cp = np.array([10.0, 10.0, 0.0], np.float32)
    slots = np.full(3, -1, np.int32)
    rank = np.array([1.0, 0.0], np.float32)

    for parents in [None, [-1, 0]]:
        gpu_ids, _ = compare(space, x, cp, slots, rank, parents, union=True)
        assert gpu_ids.tolist() == [[0, 2], [0, 2]]

    singleton_ids, _ = compare(space, x[:1], cp, slots, rank, [-1], union=True)
    assert singleton_ids.tolist() == [[0, 2]]
