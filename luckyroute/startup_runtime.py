"""Startup-window verifier replacement in a private, single-stream worker."""
from __future__ import annotations

from functools import wraps

from . import ranked_runtime

_FORECAST_REQUESTS = 3


class StartupAdapter(ranked_runtime.RankedAdapter):
    """Opt-in startup replacement: forecast on initial requests, then plain."""

    def __init__(self, runtime, generator, mx, slot_type, *, limits, rule, table,
                 blocks, observe, on_rule):
        if rule not in ("plain", "forecast", "startup") or not callable(on_rule):
            raise ValueError("invalid startup replacement rule or callback")
        parent_rule = "forecast" if rule == "startup" else rule
        super().__init__(runtime, generator, mx, slot_type, limits=limits,
                         rule=parent_rule, table=table, blocks=blocks, observe=observe)
        self._mode = rule
        self._on_rule = on_rule
        self._requests = 0
        self._request_rule = None

    def _expected_rule(self):
        if self._mode == "startup":
            return "forecast" if self._requests < _FORECAST_REQUESTS else "plain"
        return self._mode

    def _gate(self, method):
        native = super()._gate(method)

        @wraps(native)
        def route(*args, **kwargs):
            if self._inside and self._snapshot is None:
                rule = self._expected_rule()
                self._rule = rule
                self._request_rule = rule
                if rule == "plain":
                    self._ranks = None
            return native(*args, **kwargs)
        return route

    def _publish(self, step, width, kept):
        expected = self._request_rule
        if expected is None or self._rule != expected:
            raise RuntimeError("unexpected active rule change within request")
        has_ranks = self._ranks is not None
        if has_ranks != (self._rule != "plain"):
            raise RuntimeError("rank state does not match active rule")
        super()._publish(step, width, kept)
        if step == 0:
            self._on_rule(self._rule)
            self._requests += 1

    def close(self):
        super().close()
        self._ranks = None
        self._request_rule = None
        self._requests = 0
