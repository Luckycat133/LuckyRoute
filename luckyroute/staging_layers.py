"""Static projection layer policy core for spare-slot prefetch simulation.

Eligibility needs fixed offers, static threshold, exogenous cache demand,
retained forecast histories unchanged. This is a simulation only.

Coupling proof:
Before an active event let d = full_waste - keep_waste >= 0. Full <=
kept dispatch <= full + d. At most d extra failures possible within the
common ranked list. Therefore kept waste cannot overtake full waste. On
skipped events kept waste stays constant. Full-dispatch hits on active
layers remain covered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

MAX_OFFERS = 3


@dataclass(frozen=True)
class Event:
    """Single step observation: layer 0 has no forecast; layers 1..L are static."""

    demand: int
    layer: int
    success: Tuple[bool, ...]


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not bool/other")
    return value


def _validate_event(event: Event, layers: int) -> Tuple[int, int, Tuple[bool, ...]]:
    if not isinstance(event, Event):
        raise TypeError("event must be Event")
    demand = _strict_int(event.demand, "demand")
    layer = _strict_int(event.layer, "layer")
    if demand < 0:
        raise ValueError("demand must be >= 0")
    if layer < 0 or layer > layers:
        raise ValueError("layer out of range")
    if not isinstance(event.success, tuple) or not all(
        isinstance(x, bool) for x in event.success
    ):
        raise TypeError("success must be tuple[bool, ...]")
    if len(event.success) > MAX_OFFERS:
        raise ValueError("success length exceeds 3")
    if layer == 0 and event.success:
        raise ValueError("layer 0 must have empty success")
    if sum(1 for x in event.success if x) > demand:
        raise ValueError("hits exceed demand")
    return demand, layer, event.success


def compare(events: Iterable[Event], layers: int, active: Iterable[int]) -> dict:
    """Compare full dispatch vs restricted active-layer dispatch per call."""
    num_layers = _strict_int(layers, "layers")
    if num_layers < 0:
        raise ValueError("layers must be >= 0")
    active_set = set()
    for label in active:
        val = _strict_int(label, "active label")
        if val <= 0 or val > num_layers:
            raise ValueError("active label out of range")
        active_set.add(val)

    total_demand = 0
    full_hits = 0
    full_waste = 0
    keep_hits = 0
    keep_waste = 0
    retained_floor = 0
    by_layer = [0] * num_layers
    full_projections = 0
    projections = 0

    for raw in events:
        demand, layer, success = _validate_event(raw, num_layers)
        cap = total_demand // 20
        if not (0 <= keep_waste <= full_waste <= cap):
            raise AssertionError("invariant violation: 0 <= keep_waste <= full_waste <= cap")

        is_active = layer in active_set
        if layer > 0:
            full_projections += 1
            if is_active:
                projections += 1

        k_full = min(len(success), max(0, cap - full_waste))
        if layer == 0:
            k_keep = 0
        elif is_active:
            k_keep = min(len(success), max(0, cap - keep_waste))
        else:
            k_keep = 0

        if is_active and layer > 0:
            if not (k_keep >= k_full):
                raise AssertionError("k_keep < k_full on active event")

        prefix_full = success[:k_full]
        prefix_keep = success[:k_keep]
        h_full = sum(prefix_full)
        h_keep = sum(prefix_keep)

        full_hits += h_full
        keep_hits += h_keep
        if layer > 0:
            by_layer[layer - 1] += h_full
            if is_active:
                retained_floor += h_full

        full_waste += k_full - h_full
        keep_waste += k_keep - h_keep
        if not (0 <= keep_waste <= full_waste):
            raise AssertionError("restricted waste exceeds full waste")

        total_demand += demand

    return {
        "demand": total_demand,
        "full_hits": full_hits,
        "full_waste": full_waste,
        "hits": keep_hits,
        "waste": keep_waste,
        "retained_floor": retained_floor,
        "by_layer": by_layer,
        "full_projections": full_projections,
        "projections": projections,
    }


def choose(counts: Sequence[int], percent: int = 95) -> Tuple[int, ...]:
    """Smallest 1-based layer set retaining >= percent% full hits on calibration."""
    pct = _strict_int(percent, "percent")
    if pct < 0 or pct > 100:
        raise ValueError("percent must be in 0..100")
    ranked = []
    total = 0
    for idx, raw in enumerate(counts, start=1):
        val = _strict_int(raw, "count")
        if val < 0:
            raise ValueError("count must be >= 0")
        total += val
        ranked.append((-val, idx))
    if pct == 0 or total == 0:
        return ()
    ranked.sort()
    chosen = []
    acc = 0
    for neg_val, layer_id in ranked:
        acc += -neg_val
        chosen.append(layer_id)
        if acc * 100 >= pct * total:
            break
    return tuple(sorted(chosen))
