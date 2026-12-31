"""Iterative Dinic flow with exact integer capacities. Source and sink are nodes 0 and 1."""
from __future__ import annotations

from collections import deque


class _CutGraph:
    def __init__(self) -> None:
        self.adj: list[list[int]] = [[], []]
        self.to: list[int] = []
        self.residual: list[int] = []
        self._n: int = 2

    def node(self) -> int:
        node_id = self._n
        self._n += 1
        self.adj.append([])
        return node_id

    def arc(self, u: int, v: int, capacity: int) -> None:
        cap = int(capacity)
        e_fwd = len(self.to)
        self.to.append(v)
        self.residual.append(cap)
        self.adj[u].append(e_fwd)
        self.to.append(u)
        self.residual.append(0)
        self.adj[v].append(e_fwd ^ 1)

    def _bfs(self, level: list[int]) -> bool:
        for i in range(self._n):
            level[i] = -1
        level[0] = 0
        q = deque([0])
        while q:
            u = q.popleft()
            lu = level[u] + 1
            for e in self.adj[u]:
                if self.residual[e] > 0:
                    v = self.to[e]
                    if level[v] < 0:
                        level[v] = lu
                        q.append(v)
        return level[1] >= 0

    def source_side(self) -> set[int]:
        """Return the residual vertices reachable from the source after maximum flow."""
        level = [-1] * self._n
        while self._bfs(level):
            ptr = [0] * self._n
            path: list[int] = []
            u = 0
            while True:
                if u == 1:
                    flow = min(self.residual[e] for e in path)
                    for e in path:
                        self.residual[e] -= flow
                        self.residual[e ^ 1] += flow
                    path.clear()
                    u = 0
                    continue
                while ptr[u] < len(self.adj[u]):
                    e = self.adj[u][ptr[u]]
                    v = self.to[e]
                    if self.residual[e] > 0 and level[v] == level[u] + 1:
                        path.append(e)
                        u = v
                        break
                    ptr[u] += 1
                else:
                    if not path:
                        break
                    u = self.to[path.pop() ^ 1]
                    ptr[u] += 1
        return {i for i, h in enumerate(level) if h >= 0}
