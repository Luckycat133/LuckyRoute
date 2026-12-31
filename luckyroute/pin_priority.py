"""Choose logical credits by recent demand, independently of the pin budget."""
from __future__ import annotations

from collections import Counter, deque
from fractions import Fraction

from .pin_curve import _park, _rows


def priority_curve(rows, window, paid_weight, unpaid_weight):
    """Exact omission counts across capacities for a sliding-window score.

    Each paid native occurrence contributes paid_weight, and each unpaid
    native occurrence contributes unpaid_weight, even on a miss. Ties use
    last native appearance then earlier native order within that row.
    Purchases are mandatory for this row but retention is discretionary.
    """
    if (type(window) is not int or window <= 0 or
            any(type(x) is not int or x < 0 for x in (paid_weight, unpaid_weight))):
        raise ValueError("expected positive window and nonnegative integer weights")
    history = deque()
    score = Counter()
    last = {}
    rank = {}
    histogram = Counter()
    misses = 0
    for t, (native, paid) in enumerate(_rows(rows)):
        if len(history) == window:
            score.subtract(history.popleft())
        updates = {}
        for j, i in enumerate(native):
            if i not in paid:
                misses += 1
                if i in rank:
                    histogram[rank[i]] += 1
            updates[i] = paid_weight if i in paid else unpaid_weight
            last[i] = (t, -j)
        score.update(updates)
        history.append(updates)
        order = sorted(rank.keys() | paid, key=lambda i: (score[i], last[i]), reverse=True)
        rank = _park(rank, order, paid)
    loss = [misses]
    for c in range(1, len(rank)+1):
        loss.append(loss[-1]-histogram[c])
    return tuple(loss)


def random_curve(rows):
    """Expected losses with one independent random priority per expert.

    Keeping the first p distinct purchases in this random order does not
    require reviving expired credits. An evicted ID can never improve its
    priority rank as further distinct IDs enter. This calculation assumes
    the trace is fixed independently of the priorities.
    """
    seen = set()
    counts = Counter()
    misses = 0
    for native, paid in _rows(rows):
        misses += len(native)-len(paid)
        counts[len(seen)] += sum(i in seen and i not in paid for i in native)
        seen.update(paid)
    # Marginal savings from one additional slot across all events with
    # at least that many distinct prior purchases.
    gain = sum((Fraction(n, d) for d, n in counts.items() if d), Fraction(0))
    loss = [Fraction(misses)]
    for p in range(1, len(seen)+1):
        loss.append(loss[-1]-gain)
        gain -= Fraction(counts[p], p)
    return tuple(loss)

