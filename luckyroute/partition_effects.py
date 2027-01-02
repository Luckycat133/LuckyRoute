from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .rejection_audit import _ids
@dataclass(frozen=True, eq=False)
class BoundaryTable:
    native_count: np.ndarray
    requests: np.ndarray
    k: int
    def costs(self, offsets):
        (n, width, _) = self.native_count.shape
        age = np.asarray(offsets)
        if age.shape != (n,) or age.dtype.kind not in 'iu' or np.any(age < 0) or np.any(age >= width) or (age[0] != 0) or np.any((age[1:] != 0) & (age[1:] != age[:-1] + 1)): raise ValueError('invalid reference partition')
        ref = self.native_count[np.arange(n), age]
        diff = np.abs(self.native_count - ref[:, None, :])
        return np.stack(((diff > 0).sum(2), diff.sum(2), (self.k - self.native_count).sum(2), self.requests), axis=-1)
def boundary_table(native, first, resident, width):
    _ids(native)
    _ids(first)
    (n, layers, k) = native.shape
    if type(width) is not int or width < 1 or first.shape != native.shape or (not isinstance(resident, np.ndarray)) or (resident.ndim != 2) or (resident.dtype != np.bool_) or (resident.shape[0] != layers) or (max(first.max(), native.max()) >= resident.shape[1]):
        raise ValueError('invalid width, lists or resident mask')
    row = np.arange(layers)[:, None]
    same = native[..., None] == first[..., None, :]
    if np.any(resident[row, native] & ~same.any(-1)) or np.any(~resident[row, first] & ~same.any(-2)): raise ValueError('lists violate the uniform penalty conditions')
    ages = np.arange(width)[:, None, None]
    previous = np.full(resident.shape, -width, dtype=np.int64)
    counts = np.empty((n, width, layers), np.int64)
    loads = np.empty((n, width), np.int64)
    for (t, p) in enumerate(first):
        past = t - previous[row, p]
        loads[t] = ((past > ages) & ~resident[row, p]).sum((1, 2))
        previous[row, p] = t
        lag = t - previous[row, native[t]]
        counts[t] = (lag <= ages).sum(2)
    counts.setflags(write=False)
    loads.setflags(write=False)
    return BoundaryTable(counts, loads, k)
def partition_totals(costs, groups):
    x = np.asarray(costs)
    if x.ndim != 3 or not x.size or x.dtype.kind not in 'iu' or np.any(x < 0): raise ValueError('expected nonnegative integer partition costs')
    (n, width, metrics) = x.shape
    if type(groups) is not int or not 1 <= groups <= n <= width * groups: raise ValueError('infeasible number of groups')
    edges = [[] for _ in range(n)]
    for a in range(n):
        total = [0] * metrics
        for t in range(a, min(a + width, n)):
            total = [p + int(q) for (p, q) in zip(total, x[t, t - a])]
            edges[a].append(total)
    zero = [0] * metrics
    paths = {0: (1, 1, zero, zero, zero)}
    for g in range(groups):
        left = groups - g - 1
        new = {}
        for (a, (count, matches, low, high, sums)) in paths.items():
            for (d, fee) in enumerate(edges[a], 1):
                b = a + d
                if n - b > left * width or n - b < left: continue
                hit = matches if fee[0] == 0 else 0
                if b not in new: new[b] = [count, hit, [u + v for (u, v) in zip(low, fee)], [u + v for (u, v) in zip(high, fee)], [u + count * v for (u, v) in zip(sums, fee)]]
                else:
                    item = new[b]
                    item[0] += count
                    item[1] += hit
                    for (j, v) in enumerate(fee):
                        item[2][j] = min(item[2][j], low[j] + v)
                        item[3][j] = max(item[3][j], high[j] + v)
                        item[4][j] += sums[j] + count * v
        paths = new
    (count, identical, low, high, sums) = paths[n]
    return dict(paths=count, identical=identical, minimum=low, maximum=high, total=sums)
def pair_extrema(table, left, right):
    (n, available, layers) = table.native_count.shape
    specs = (left, right)
    if any((not isinstance(arg, tuple) or len(arg) != 2 or any((type(i) is not int for i in arg)) for arg in specs)): raise ValueError('expected two (group count, width) pairs')
    if any((not 1 <= w <= available or not 1 <= g <= n <= g * w for (g, w) in specs)): raise ValueError('infeasible group count or width')
    ((g, a), (h, b)) = specs
    limit = n * layers
    if limit >= np.iinfo(np.int64).max // 3 or a * b * g * h > 8000000: raise ValueError('joint state space exceeds the reference solver limit')
    dtype = np.int32 if limit < np.iinfo(np.int32).max // 3 else np.int64
    bad = limit + 1
    bounds = []
    for maximum in (False, True):
        prev = np.full((a, b, g, h), bad, dtype=dtype)
        prev[0, 0, 0, 0] = layers if maximum else 0
        for row in table.native_count[1:]:
            mismatch = (row[:a, None] != row[None, :b]).sum(axis=2, dtype=dtype)
            fee = layers - mismatch if maximum else mismatch
            cur = np.full_like(prev, bad)
            cur[1:, 1:] = prev[:-1, :-1]
            cut = prev.min(axis=0)
            cur[0, 1:, 1:] = cut[:-1, :-1]
            cur[1:, 0, :, 1:] = prev[:-1].min(axis=1)[:, :, :-1]
            cur[0, 0, 1:, 1:] = cut.min(axis=0)[:-1, :-1]
            cur += fee[:, :, None, None]
            prev = cur
        best = int(prev[:, :, -1, -1].min())
        if not 0 <= best <= limit: raise AssertionError('no feasible joint partition')
        bounds.append(limit - best if maximum else best)
    return tuple(bounds)
