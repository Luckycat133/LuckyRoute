"""Integer rewards for mutually exclusive intervals sharing a start."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass
class _Arc:
    dest: int
    reverse: int
    remaining: int
    cost: int


def max_rewards(groups, limit):
    """Return the exact reward curve and chosen (group, option) pairs at limit.

    Each group gives a start and (end, reward) alternatives. At most one
    may be chosen. A timeline path is one unit of capacity. All intervals
    are half open. Integer arithmetic avoids lossy ties in dual checks.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("invalid depth")
    if not groups:
        return [0]*(limit+1), ()
    times = set()
    for start, options in groups:
        if type(start) is not int or not options:
            raise ValueError("empty or invalid group")
        times.add(start)
        for t, reward in options:
            if type(t) is not int or t <= start or type(reward) is not int or reward < 0:
                raise ValueError("expected nonempty intervals with nonnegative integer rewards")
            times.add(t)
    times = sorted(times)
    idx = {t: i for i, t in enumerate(times)}
    source, sink = 0, len(times)-1
    graph = [[] for _ in times]
    choices = []

    def add(u, v, cap, cost):
        graph[u].append(_Arc(v, len(graph[v]), cap, cost))
        graph[v].append(_Arc(u, len(graph[u])-1, 0, -cost))
        return graph[u][-1]

    for u in range(sink):
        add(u, u+1, limit+1, 0)
    after = [[] for _ in times]
    for i, (start, options) in enumerate(groups):
        u = idx[start]
        entry = u
        if len(options) > 1:
            # A single entry prevents taking two options of the same group.
            entry = len(graph)
            graph.append([])
            after[u].append(entry)
            add(u, entry, 1, 0)
        for j, (t, reward) in enumerate(options):
            choices.append((i, j, add(entry, idx[t], 1, -reward)))
    # Exact initial shortest distances by topological relaxation.
    potential = [0]*len(graph)
    for u, subnodes in enumerate(after):
        for node in [u, *subnodes]:
            for arc in graph[node]:
                if arc.remaining:
                    potential[arc.dest] = min(potential[arc.dest], potential[node]+arc.cost)

    out = [0]
    for _ in range(limit):
        distance = [None]*len(graph)
        back = [None]*len(graph)
        distance[source] = 0
        queue = [(0, source)]
        while queue:
            d, u = heappop(queue)
            if distance[u] != d:
                continue
            for arc in graph[u]:
                if not arc.remaining:
                    continue
                v = arc.dest
                reduced = arc.cost+potential[u]-potential[v]
                if reduced < 0:
                    raise AssertionError("invalid reduced cost")
                alt = d+reduced
                if distance[v] is None or alt < distance[v]:
                    distance[v] = alt
                    back[v] = (u, arc)
                    heappush(queue, (alt, v))
        # Timeline arcs have spare capacity. Even used episode nodes are
        # reachable via the reverse of their selected exit.
        for i, d in enumerate(distance):
            potential[i] += d
        gain = potential[source]-potential[sink]
        if gain == 0:
            break
        if gain < 0 or (len(out) > 1 and gain > out[-1]-out[-2]):
            raise AssertionError("inconsistent marginal reward")
        out.append(out[-1]+gain)
        v = sink
        while v != source:
            u, arc = back[v]
            arc.remaining -= 1
            graph[v][arc.reverse].remaining += 1
            v = u
    selected = tuple((i, j) for i, j, arc in choices if not arc.remaining)
    if sum(groups[i][1][j][1] for i, j in selected) != out[-1]:
        raise AssertionError("interval witness and objective disagree")
    return out+[out[-1]]*(limit+1-len(out)), selected
