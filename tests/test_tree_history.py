import numpy as np
import pytest
from luckyroute.committed_routing import CommittedSequence
from luckyroute.prefix_history import Schedule


def _topo_tree(rng: np.random.Generator, n: int = 16) -> list[int]:
    parents = [-1]
    for i in range(1, n):
        parents.append(int(rng.integers(0, i)))
    return parents


def _root_to_node_path(parents: list[int], node: int) -> list[int]:
    path = []
    cur = node
    while cur != -1:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_epoch_tree_oracle(width: int, dtype: type) -> None:
    layers, experts, n_nodes = 2, 13, 16
    cfg = [Schedule(capacity=6, k=3, tau=0.4, width=width, window=2, gain=4)] * layers
    seq = CommittedSequence(np.ones((layers, experts), np.int64), cfg)
    gold = CommittedSequence(np.ones((layers, experts), np.int64), cfg)
    rng = np.random.default_rng(20261231 + width)
    picks = [0, 1, 2, 3, 5, 7, 11]
    for rnd in range(7):
        parents = _topo_tree(rng, n_nodes)
        parents_copy = list(parents)
        z = np.round(rng.normal(0.0, 0.7, size=(layers, n_nodes, experts))).astype(dtype)
        g = np.abs(np.round(rng.normal(0.5, 0.5, size=(layers, n_nodes, experts)))).astype(dtype)
        with seq.begin_tree(parents_copy) as trial:
            parents_copy[:] = [-1] * n_nodes
            ids_by_layer, masks_by_layer = [], []
            for l in range(layers):
                ids, mask = trial.route(l, z[l], g[l])
                assert ids.shape == (n_nodes, 3) and mask.shape == (n_nodes, experts)
                ids_by_layer.append(ids)
                masks_by_layer.append(mask)
            for node in range(n_nodes):
                path = _root_to_node_path(parents, node)
                with gold.begin(len(path)) as check:
                    for layer in range(layers):
                        ids, masks = check.route(layer, z[layer, path], g[layer, path])
                        np.testing.assert_array_equal(ids_by_layer[layer][node], ids[-1])
                        np.testing.assert_array_equal(masks_by_layer[layer][node], masks[-1])
            assert seq.position == gold.position
            target = picks[rnd]
            for layer in range(layers):
                ids_by_layer[layer].fill(0)
                masks_by_layer[layer].fill(False)
            trial.commit_to(target)
            assert trial.staged_bytes == 0
        target_path = _root_to_node_path(parents, target)
        with gold.begin(len(target_path)) as step:
            for layer in range(layers):
                step.route(layer, z[layer, target_path], g[layer, target_path])
            step.commit(len(target_path))
        assert seq.position == gold.position


def _make_seq() -> CommittedSequence:
    sched = [Schedule(capacity=3, k=2, tau=0.35, width=2)] * 2
    return CommittedSequence(np.ones((2, 5), np.int64), sched)


def test_begin_tree_validation_and_routing_order():
    seq = _make_seq()

    for bad in (
        [-1, True],
        [-1, 0.1],
        [-1, 2, 0],
        [-1, -1],
        [-1] * 17,
        np.array(-1),
    ):
        with pytest.raises(ValueError):
            seq.begin_tree(bad)

    with seq.begin_tree([-1, 0, 0, 1]) as trial:
        layer = 0
        z = np.ones((4, 5), dtype=np.float32)
        g = np.ones((4, 5), dtype=np.float32)
        trial.route(layer, z, g)

        with pytest.raises(RuntimeError):
            trial.commit_to(2)

    with seq.begin_tree([-1, 0, 0, 1]) as trial:
        for layer in (0, 1):
            trial.route(
                layer,
                np.ones((4, 5), dtype=np.float32),
                np.ones((4, 5), dtype=np.float32),
            )
        with pytest.raises(RuntimeError):
            trial.commit(1)

        for bad_node in (True, -1, 4, 2.5):
            with pytest.raises(ValueError):
                trial.commit_to(bad_node)


def test_abort_stale_commit_and_linear_begin_after_tree():
    seq = _make_seq()

    with seq.begin_tree([-1, 0, 0, 1]) as trial:
        trial.route(
            0,
            np.ones((4, 5), dtype=np.float32),
            np.ones((4, 5), dtype=np.float32),
        )
        trial.abort()
        assert trial.staged_bytes == 0
        with pytest.raises(RuntimeError):
            trial.commit_to(1)

    assert seq.position == 0

    with seq.begin(1) as step:
        step.route(
            0,
            np.ones((1, 5), dtype=np.float32),
            np.ones((1, 5), dtype=np.float32),
        )
        with pytest.raises(RuntimeError):
            step.commit_to(1)


def test_commit_to_rollback_on_second_layer_failure(monkeypatch):
    seq = _make_seq()
    orig_layers = seq._layers
    orig_pos = seq.position
    from luckyroute.committed_routing import _commit
    calls = {"count": 0}

    def _failing_commit(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] >= 2:
            raise RuntimeError("boom on second layer")
        return _commit(*args, **kwargs)

    monkeypatch.setattr("luckyroute.committed_routing._commit", _failing_commit)

    with pytest.raises(RuntimeError, match="boom on second layer"):
        with seq.begin_tree([-1, 0, 0, 1]) as trial:
            for layer in (0, 1):
                trial.route(
                    layer,
                    np.ones((4, 5), dtype=np.float32),
                    np.ones((4, 5), dtype=np.float32),
                )
            trial.commit_to(3)

    assert seq._layers is orig_layers
    assert seq.position == orig_pos

    with seq.begin_tree([-1, 0, 0, 1]) as trial2:
        assert trial2 is not None
