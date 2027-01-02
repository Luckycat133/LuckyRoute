"""Shared validation, safe top-k selection, and atomic I/O helpers for LuckyRoute."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import numpy as np


def is_strict_int(value: object) -> bool:
    """Return True only for integer values, rejecting booleans."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if "numpy" in sys.modules:
        np_mod = sys.modules["numpy"]
        return isinstance(value, np_mod.integer) and not isinstance(value, np_mod.bool_)
    return False


def require_positive_int(value: object, name: str) -> int:
    """Validate that value is a strict positive integer (> 0)."""
    if not is_strict_int(value):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0, got {ival}")
    return ival


def ensure_finite(arr: Any, name: str) -> Any:
    """Raise ValueError if an array contains NaN or Inf values."""
    import numpy as np

    out = np.asarray(arr)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _ordered_top(keys: Any, k: int) -> Any:
    """Stable top-k for validated floating rows, including masked -inf ties."""
    import numpy as np

    experts = keys.shape[-1]
    if not 1 <= k <= 12 or experts < 64 or keys.size < 8 * experts:
        return np.argsort(-keys, kind="stable", axis=-1)[..., :k]
    # Small k, wide gates. Repeated argmax picks the lowest tied index.
    # Chunk the scratch copy to avoid a full-width array of sort indices.
    flat = keys.reshape(-1, experts)
    result = np.empty((len(flat), k), dtype=np.intp)
    for start in range(0, len(flat), 512):
        sl = slice(start, start+512)
        values = flat[sl].copy()
        row = np.arange(len(values))
        for j in range(k):
            index = values.argmax(axis=1)
            result[sl, j] = index
            if j+1 < k:
                values[row, index] = -np.inf
        # Once all eligible entries are exhausted, argmax returns zero.
        # Restore the full stable order only for these underfilled rows.
        short = values[row, index] == -np.inf
        if short.any():
            result[sl][short] = np.argsort(-flat[sl][short], kind="stable", axis=1)[:, :k]
    return result.reshape(*keys.shape[:-1], k)


def safe_topk_indices(values: Any, topk: int, axis: int = -1) -> Any:
    """Return deterministic top-k indices along ``axis`` with lowest-index tie-breaking.

    Handles ``topk == size`` (where ``np.argpartition(..., topk)`` crashes),
    sanitizes ``NaN`` to ``-inf`` so corrupted scores are never selected ahead
    of finite values, and rejects invalid ``topk`` or empty inputs.
    """
    import numpy as np

    if not is_strict_int(topk):
        raise TypeError(f"topk must be an int (not bool), got {type(topk).__name__}")
    k = int(topk)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("values must have at least 1 dimension")
    size = int(arr.shape[axis])
    if size == 0:
        raise ValueError("Cannot select top-k from an empty expert dimension")
    if k <= 0 or k > size:
        raise ValueError(f"topk={k} out of valid range [1, {size}]")
    clean = np.where(np.isnan(arr), -np.inf, arr)
    if axis == -1 or axis == clean.ndim-1:
        return _ordered_top(clean, k).astype(np.uint32, copy=False)
    moved = np.moveaxis(clean, axis, -1)
    return np.moveaxis(_ordered_top(moved, k), -1, axis).astype(np.uint32, copy=False)


def greedy_rank_weighted_topk_row(
    base_row: Any,
    pen_row: Any,
    rank_scale: Any,
    topk: int,
) -> Any:
    """Canonical sequential rank-weighted top-k selector with lowest-index tie-breaking.

    Sanitizes NaN entries to -inf so corrupted logits cannot hijack selection.
    """
    import numpy as np

    if not is_strict_int(topk):
        raise TypeError(f"topk must be an int (not bool), got {type(topk).__name__}")
    k = int(topk)
    base_v = np.asarray(base_row, dtype=np.float32)
    pen_v = np.asarray(pen_row, dtype=np.float32)
    if base_v.ndim != 1 or pen_v.ndim != 1 or base_v.shape != pen_v.shape:
        raise ValueError("base_row and pen_row must be 1D arrays of equal length")
    ne = int(base_v.shape[0])
    if ne == 0:
        raise ValueError("Cannot select top-k from empty expert set")
    if k <= 0 or k > ne:
        raise ValueError(f"topk={k} out of valid range [1, {ne}]")
    if len(rank_scale) < k:
        raise ValueError(f"rank_scale length {len(rank_scale)} < topk={k}")

    taken = np.zeros(ne, dtype=bool)
    chosen = np.empty(k, dtype=np.uint32)
    for r in range(k):
        rs = np.float32(rank_scale[r])
        scores = base_v - rs * pen_v
        scores = np.where(np.isnan(scores), np.float32(-np.inf), scores)
        val = np.where(taken, np.float32(-np.inf), scores)
        bi = int(np.argmax(val))
        chosen[r] = np.uint32(bi)
        taken[bi] = True
    return chosen


def reject_symlink(path: Path) -> Path:
    """Raise ValueError if ``path`` itself is a symlink."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing to follow symlink: {p}")
    return p


def safe_resolve_under(path: Path, base_dir: Path) -> Path:
    """Resolve ``path`` and verify it stays strictly within ``base_dir``."""
    base = Path(base_dir).resolve()
    target = reject_symlink(path).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path traversal rejected: {target} is outside {base}") from exc
    return target


def read_text_bounded(path: Path, max_bytes: int = 32 * 1024 * 1024) -> str:
    """Read UTF-8 text from a non-symlink file enforcing an upper size limit."""
    p = reject_symlink(path)
    st = p.stat()
    if st.st_size > max_bytes:
        raise ValueError(f"File {p} ({st.st_size} bytes) exceeds max_bytes={max_bytes}")
    return p.read_text(encoding="utf-8")


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int = 0o644,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write text via temp file + fsync + os.replace with explicit permissions."""
    dest = reject_symlink(Path(path))
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


def env_path(var_name: str, default: Optional[Path] = None) -> Optional[Path]:
    """Return Path from environment variable ``var_name`` when set, else ``default``."""
    raw = os.environ.get(var_name)
    return Path(raw) if raw else default
