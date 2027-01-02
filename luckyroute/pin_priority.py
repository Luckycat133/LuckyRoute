from __future__ import annotations
from collections import Counter, deque
from fractions import Fraction
from .pin_curve import _park, _rows

def priority_curve(rows, window, paid_weight, unpaid_weight):
    if type(window) is not int or window <= 0 or any(type(x) is not int or x < 0 for x in (paid_weight, unpaid_weight)): raise ValueError("expected positive window and nonnegative integer weights")
    history, score, last, rank, histogram, misses = deque(), Counter(), {}, {}, Counter(), 0
    for t, (native, paid) in enumerate(_rows(rows)):
        if len(history) == window: score.subtract(history.popleft())
        updates = {}
        for j, i in enumerate(native):
            if i not in paid:
                misses += 1
                if i in rank: histogram[rank[i]] += 1
            updates[i] = paid_weight if i in paid else unpaid_weight; last[i] = (t, -j)
        score.update(updates); history.append(updates); rank = _park(rank, sorted(rank.keys() | paid, key=lambda i: (score[i], last[i]), reverse=True), paid)
    loss = [misses]
    for c in range(1, len(rank) + 1): loss.append(loss[-1] - histogram[c])
    return tuple(loss)

def random_curve(rows):
    seen, counts, misses = set(), Counter(), 0
    for native, paid in _rows(rows):
        misses += len(native) - len(paid); counts[len(seen)] += sum(i in seen and i not in paid for i in native); seen.update(paid)
    gain = sum((Fraction(n, d) for d, n in counts.items() if d), Fraction(0)); loss = [Fraction(misses)]
    for p in range(1, len(seen) + 1): loss.append(loss[-1] - gain); gain -= Fraction(counts[p], p)
    return tuple(loss)
