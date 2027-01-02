from __future__ import annotations
from functools import wraps
from . import ranked_runtime

_FORECAST_REQUESTS = 3

class StartupAdapter(ranked_runtime.RankedAdapter):
    def __init__(self, runtime, generator, mx, slot_type, *, limits, rule, table, blocks, observe, on_rule):
        if rule not in ("plain", "forecast", "startup") or not callable(on_rule): raise ValueError("invalid startup replacement rule or callback")
        super().__init__(runtime, generator, mx, slot_type, limits=limits, rule="forecast" if rule == "startup" else rule, table=table, blocks=blocks, observe=observe)
        self._mode, self._on_rule, self._requests, self._request_rule = rule, on_rule, 0, None
    def _expected_rule(self): return ("forecast" if self._requests < _FORECAST_REQUESTS else "plain") if self._mode == "startup" else self._mode
    def _gate(self, method):
        native = super()._gate(method)
        @wraps(native)
        def route(*args, **kwargs):
            if self._inside and self._snapshot is None:
                rule = self._expected_rule(); self._rule = self._request_rule = rule
                if rule == "plain": self._ranks = None
            return native(*args, **kwargs)
        return route
    def _publish(self, step, width, kept):
        if self._request_rule is None or self._rule != self._request_rule: raise RuntimeError("unexpected active rule change within request")
        if (self._ranks is not None) != (self._rule != "plain"): raise RuntimeError("rank state does not match active rule")
        super()._publish(step, width, kept)
        if step == 0: self._on_rule(self._rule); self._requests += 1
    def close(self): super().close(); self._ranks = self._request_rule = None; self._requests = 0
