"""Independent CPU pytest suite for _CutGraph."""

from __future__ import annotations

import itertools
import random

from luckyroute._cut_graph import _CutGraph


def _brute_min_cut_source_side(
    n: int, arcs: list[tuple[int, int, int]], src: int = 0, snk: int = 1
) -> tuple[int, set[int]]:
    best_cap: int | None = None
    best_side: set[int] = set()
    other_nodes = [v for v in range(n) if v not in (src, snk)]
    for r in range(len(other_nodes) + 1):
        for comb in itertools.combinations(other_nodes, r):
            side = {src, *comb}
            cap = sum(c for u, v, c in arcs if u in side and v not in side)
            if best_cap is None or cap < best_cap:
                best_cap = cap
                best_side = side
    assert best_cap is not None
    return best_cap, best_side


def test_cut_graph_random_directed_and_large_caps():
    rng = random.Random(4242)
    for _ in range(200):
        n = rng.randint(2, 7)
        g = _CutGraph()
        nodes = [0, 1]
        for _ in range(n - 2):
            nodes.append(g.node())
        assert nodes[2:] == list(range(2, n))

        arcs: list[tuple[int, int, int]] = []
        num_arcs = rng.randint(0, n * (n - 1))
        for _ in range(num_arcs):
            u = rng.choice(nodes)
            v = rng.choice(nodes)
            if u == v:
                continue
            cap = rng.randint(0, (1 << 66) + 10**12)
            g.arc(u, v, cap)
            arcs.append((u, v, cap))

        side = g.source_side()
        assert isinstance(side, set)
        assert 0 in side and 1 not in side
        cut_cap = sum(c for u, v, c in arcs if u in side and v not in side)
        brute_cap, _ = _brute_min_cut_source_side(n, arcs, 0, 1)
        assert cut_cap == brute_cap


def test_cut_graph_long_chain_nonrecursive():
    g = _CutGraph()
    prev = 0
    for _ in range(1600):
        nxt = g.node()
        g.arc(prev, nxt, 10**20)
        prev = nxt
    g.arc(prev, 1, 10**19)
    side = g.source_side()
    assert 0 in side and 1 not in side
    assert len(side) == 1601
