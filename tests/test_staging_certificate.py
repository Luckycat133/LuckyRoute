from __future__ import annotations

import numpy as np
import pytest

import luckyroute.staging_utility as su


def _run_graph_audit(monkeypatch, spans: int, layers: int, options: int, seed: int, monotone_ret: bool):
    rng = np.random.default_rng(seed)
    ret = rng.integers(1, 20, size=(spans, layers, options), dtype=np.int64)
    cal = rng.integers(0, 5, size=(spans, layers, options), dtype=np.int64)
    err = np.sort(rng.integers(0, 15, size=(spans, layers, options), dtype=np.int64), axis=2)[:, :, ::-1].copy()
    if monotone_ret:
        ret = np.sort(ret, axis=2)[:, :, ::-1].copy()
    ret[:, :, 0] = 0
    cal[:, :, 0] = 0
    err[:, :, 0] = 0
    wst = rng.integers(1, 10, size=(spans,), dtype=np.int64)
    tables = (ret, err, cal, wst)
    benefit, cost = 50, 3
    arcs: list[tuple[int, int, int]] = []
    captured: dict[str, object] = {}
    orig_cls = su._CutGraph

    class _AuditGraph(orig_cls):
        def arc(self, u: int, v: int, capacity: int) -> None:
            assert isinstance(capacity, (int, np.integer)) and int(capacity) == capacity
            arcs.append((u, v, int(capacity)))
            super().arc(u, v, int(capacity))

        def source_side(self) -> set[int]:
            reached = super().source_side()
            captured["graph"] = self
            captured["reached"] = reached
            return reached

    monkeypatch.setattr(su, "_CutGraph", _AuditGraph)
    choices = su.choose_nested(*tables, benefit=benefit, cost=cost)
    graph: _AuditGraph = captured["graph"]  # type: ignore[assignment]
    reached: set[int] = captured["reached"]  # type: ignore[assignment]
    n_nodes = graph._n
    flow_in = [0] * n_nodes
    flow_out = [0] * n_nodes
    cut_cap = 0
    src_out_cap = 0
    for idx, (u, v, cap) in enumerate(arcs):
        fwd = graph.residual[2 * idx]
        rev = graph.residual[2 * idx + 1]
        assert 0 <= rev <= cap and cap - fwd == rev
        f = cap - fwd
        flow_out[u] += f
        flow_in[v] += f
        if u == 0:
            src_out_cap += cap
        if u in reached and v not in reached:
            cut_cap += cap
    for node in range(n_nodes):
        if node not in (0, 1):
            assert flow_in[node] == flow_out[node]
    max_flow = flow_out[0]
    assert max_flow > 0 and max_flow == flow_in[1] == cut_cap
    cert_val = su.certified_value(*tables, choices, benefit=benefit, cost=cost)
    q_sum = sum(int(cal[:, l, k].sum()) for l, k in enumerate(choices))
    d_pow = options ** layers
    m_factor = (1 + sum(max(int(cal[:, l, k].sum()) for k in range(options)) for l in range(layers))) * d_pow
    base_a = sum(k * (options ** (layers - 1 - l)) for l, k in enumerate(choices))
    assert src_out_cap - max_flow == m_factor * cert_val - d_pow * q_sum - base_a


@pytest.mark.parametrize("spans,seed,monotone", [(16, 7, True), (64, 19, False)])
def test_fit_certificate_cut_optimality(monkeypatch, spans, seed, monotone):
    _run_graph_audit(monkeypatch, spans=spans, layers=8, options=11, seed=seed, monotone_ret=monotone)
