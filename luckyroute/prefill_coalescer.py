"""Pillar 2 of LuckyRoute v2: prefill dual-phase bypass & Splash I/O coalescing."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math, os, tempfile, time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

DEFAULT_MAX_DECODE_BATCH = 16
ENV_MAX_DECODE_BATCH = "OMLX_HOTROUTE_PREFILL_BYPASS_NB"
DEFAULT_MAX_GAP_BYTES = 65536
DEFAULT_MAX_RUN_BYTES = 16 * 1024 * 1024
FileId = Union[int, str]
SliceInput = Union["ExpertSliceSpec", Tuple[FileId, int, int, int, str]]
FdResolver = Union[Mapping[Any, int], Callable[[Any], int]]

def resolve_max_decode_batch(override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    raw = os.environ.get(ENV_MAX_DECODE_BATCH, "").strip()
    if not raw:
        return DEFAULT_MAX_DECODE_BATCH
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_MAX_DECODE_BATCH} must be an integer, got {raw!r}") from exc
@dataclass(frozen=True)
class PrefillBypassConfig:
    max_decode_batch: int = DEFAULT_MAX_DECODE_BATCH
    enable_io_coalescing: bool = True
    max_gap_bytes: int = DEFAULT_MAX_GAP_BYTES
    max_run_bytes: int = DEFAULT_MAX_RUN_BYTES
    def __post_init__(self) -> None:
        if self.max_gap_bytes < 0:
            raise ValueError(f"max_gap_bytes must be >= 0, got {self.max_gap_bytes}")
        if self.max_run_bytes <= 0:
            raise ValueError(f"max_run_bytes must be > 0, got {self.max_run_bytes}")
@dataclass(frozen=True)
class PrefillBypassDecision:
    nb: int
    max_decode_batch: int
    bypass_hotroute: bool
    phase: str
    use_coalesced_io: bool
    reason: str
class PrefillBypassPolicy:
    def __init__(self, config: Optional[PrefillBypassConfig] = None) -> None:
        self.config = config or PrefillBypassConfig()
        self.prefill_bypass_calls = self.decode_hotroute_calls = self.prefill_tokens_bypassed = self.decode_tokens_routed = 0
    def should_bypass_hotroute(self, nb: int) -> bool:
        if nb < 0:
            raise ValueError(f"nb must be >= 0, got {nb}")
        return nb > 0 and self.config.max_decode_batch > 0 and nb > self.config.max_decode_batch
    def classify_phase(self, nb: int) -> PrefillBypassDecision:
        thr = self.config.max_decode_batch
        if nb == 0:
            return PrefillBypassDecision(0, thr, False, "empty", False, "empty_batch")
        if self.should_bypass_hotroute(nb):
            return PrefillBypassDecision(nb, thr, True, "prefill_native_bypass", bool(self.config.enable_io_coalescing), f"nb={nb}>{thr}")
        return PrefillBypassDecision(nb, thr, False, "decode_hotroute", False, "bypass_disabled" if thr <= 0 else f"nb={nb}<={thr}")
    def dispatch(self, nb: int, native_fn: Callable[..., Any], hotroute_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self.classify_phase(nb).bypass_hotroute:
            self.prefill_bypass_calls += 1
            self.prefill_tokens_bypassed += nb
            return native_fn(*args, **kwargs)
        self.decode_hotroute_calls += 1
        self.decode_tokens_routed += nb
        return hotroute_fn(*args, **kwargs)
@dataclass(frozen=True)
class ExpertSliceSpec:
    file_id: FileId
    offset: int
    length: int
    expert_id: int
    tensor_name: str
    def __post_init__(self) -> None:
        if self.offset < 0 or self.length < 0:
            raise ValueError(f"offset/length must be >= 0, got ({self.offset}, {self.length})")
@dataclass(frozen=True)
class SlicePlacement:
    slice_spec: ExpertSliceSpec
    rel_offset: int
    length: int
    original_index: int
@dataclass(frozen=True)
class CoalescedIORun:
    file_id: FileId
    offset: int
    length: int
    placements: Tuple[SlicePlacement, ...]
    useful_bytes: int
    gap_bytes: int
@dataclass(frozen=True)
class CoalesceStats:
    num_input_slices: int
    num_runs: int
    run_reduction_ratio: float
    total_slice_bytes: int
    total_useful_bytes: int
    total_io_bytes: int
    total_gap_bytes: int
    read_amplification: float

def _file_id_sort_key(fid: FileId) -> Tuple[int, Union[int, str]]:
    return (0, fid) if isinstance(fid, int) and not isinstance(fid, bool) else (1, str(fid))

def _compute_useful_bytes(intervals: Sequence[Tuple[int, int]]) -> int:
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return 0
    total, (cur_s, cur_e) = 0, ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)

def merge_expert_io_runs(slices: Iterable[SliceInput], *, max_gap_bytes: int = DEFAULT_MAX_GAP_BYTES, max_run_bytes: int = DEFAULT_MAX_RUN_BYTES) -> Tuple[CoalescedIORun, ...]:
    if max_gap_bytes < 0 or max_run_bytes <= 0:
        raise ValueError(f"Invalid coalescing bounds: gap={max_gap_bytes}, run={max_run_bytes}")
    indexed: List[Tuple[int, ExpertSliceSpec]] = []
    for i, item in enumerate(slices):
        if isinstance(item, ExpertSliceSpec):
            indexed.append((i, item))
        elif isinstance(item, tuple) and len(item) == 5:
            fid, off, ln, eid, tname = item
            indexed.append((i, ExpertSliceSpec(fid, int(off), int(ln), int(eid), str(tname))))
        else:
            raise TypeError(f"Expected ExpertSliceSpec or 5-tuple at {i}")
    if not indexed:
        return ()
    ordered = sorted(indexed, key=lambda p: (_file_id_sort_key(p[1].file_id), p[1].offset, p[1].length, p[1].expert_id, p[1].tensor_name, p[0]))
    def _build(fid: FileId, start: int, end: int, items: List[Tuple[int, ExpertSliceSpec]]) -> CoalescedIORun:
        length = max(0, end - start)
        placements = tuple(SlicePlacement(spec, spec.offset - start, spec.length, idx) for idx, spec in items)
        useful = _compute_useful_bytes([(p.rel_offset, p.rel_offset + p.length) for p in placements])
        return CoalescedIORun(fid, start, length, placements, useful, max(0, length - useful))
    runs: List[CoalescedIORun] = []
    cur_file, cur_start = ordered[0][1].file_id, ordered[0][1].offset
    cur_end, cur_items = cur_start + ordered[0][1].length, [ordered[0]]
    for orig_idx, spec in ordered[1:]:
        gap = max(0, spec.offset - cur_end)
        new_end = max(cur_end, spec.offset + spec.length)
        if _file_id_sort_key(spec.file_id) == _file_id_sort_key(cur_file) and gap <= max_gap_bytes and (new_end - cur_start <= max_run_bytes or new_end <= cur_end):
            cur_end = new_end
            cur_items.append((orig_idx, spec))
        else:
            runs.append(_build(cur_file, cur_start, cur_end, cur_items))
            cur_file, cur_start = spec.file_id, spec.offset
            cur_end, cur_items = cur_start + spec.length, [(orig_idx, spec)]
    runs.append(_build(cur_file, cur_start, cur_end, cur_items))
    return tuple(runs)

def summarize_coalesced_runs(runs: Sequence[CoalescedIORun]) -> CoalesceStats:
    n_slices, n_runs = sum(len(r.placements) for r in runs), len(runs)
    slice_bytes = sum(p.length for r in runs for p in r.placements)
    useful, io_bytes = sum(r.useful_bytes for r in runs), sum(r.length for r in runs)
    return CoalesceStats(n_slices, n_runs, n_slices / n_runs if n_runs else 1.0, slice_bytes, useful, io_bytes, sum(r.gap_bytes for r in runs), io_bytes / useful if useful else 1.0)

def read_run_bytes(fd: int, offset: int, length: int, *, use_preadv: bool = True) -> bytes:
    if offset < 0 or length < 0:
        raise ValueError(f"offset/length must be >= 0, got ({offset}, {length})")
    if length == 0:
        return b""
    buf = bytearray(length)
    view = memoryview(buf)
    rem, cur_off, can_pv = length, offset, bool(use_preadv) and hasattr(os, "preadv")
    while rem > 0:
        if can_pv:
            n = os.preadv(fd, [view[length - rem :]], cur_off)
        else:
            chunk = os.pread(fd, rem, cur_off)
            n = len(chunk)
            if n > 0:
                buf[length - rem : length - rem + n] = chunk
        if n <= 0:
            raise OSError(f"Premature EOF on fd={fd} at offset={cur_off}: {length - rem}/{length}")
        rem -= n
        cur_off += n
    return bytes(buf)

def unpack_run_slices_by_index(run: CoalescedIORun, run_buffer: Union[bytes, bytearray, memoryview]) -> List[Tuple[int, ExpertSliceSpec, bytes]]:
    mv = memoryview(run_buffer)
    if len(mv) != run.length:
        raise ValueError(f"Buffer length mismatch: expected {run.length}, got {len(mv)}")
    out: List[Tuple[int, ExpertSliceSpec, bytes]] = []
    for p in run.placements:
        if p.rel_offset < 0 or p.rel_offset + p.length > len(mv):
            raise ValueError(f"Placement [{p.rel_offset}, {p.rel_offset + p.length}) out of bounds for buffer length {len(mv)}")
        out.append((p.original_index, p.slice_spec, bytes(mv[p.rel_offset : p.rel_offset + p.length])))
    return out

def unpack_run_slices(run: CoalescedIORun, run_buffer: Union[bytes, bytearray, memoryview]) -> Dict[Tuple[int, str], bytes]:
    out: Dict[Tuple[int, str], bytes] = {}
    for _, spec, data in unpack_run_slices_by_index(run, run_buffer):
        key = (spec.expert_id, spec.tensor_name)
        if key in out and out[key] != data:
            raise ValueError(f"Conflicting duplicate slice data for key={key!r}")
        out[key] = data
    return out

def execute_coalesced_runs(runs: Sequence[CoalescedIORun], fd_resolver: FdResolver, *, use_preadv: bool = True, parallel_workers: int = 1) -> Dict[Tuple[int, str], bytes]:
    if parallel_workers < 1:
        raise ValueError(f"parallel_workers must be >= 1, got {parallel_workers}")
    if not runs:
        return {}
    resolve = fd_resolver.get if isinstance(fd_resolver, Mapping) else fd_resolver
    def _one(run: CoalescedIORun) -> List[Tuple[Tuple[int, str], bytes]]:
        fd = resolve(run.file_id)  # type: ignore[misc]
        if fd is None:
            raise KeyError(f"No fd for file_id={run.file_id!r}")
        buf = read_run_bytes(fd, run.offset, run.length, use_preadv=use_preadv)
        return [((s.expert_id, s.tensor_name), d) for _, s, d in unpack_run_slices_by_index(run, buf)]
    if parallel_workers == 1 or len(runs) == 1:
        per_run = [_one(r) for r in runs]
    else:
        with ThreadPoolExecutor(max_workers=parallel_workers) as pool:
            per_run = list(pool.map(_one, runs))
    merged: Dict[Tuple[int, str], bytes] = {}
    for entries in per_run:
        for key, data in entries:
            if key in merged and merged[key] != data:
                raise ValueError(f"Conflicting duplicate slice data across runs for key={key!r}")
            merged[key] = data
    return merged

def coalesce_and_read_slices(slices: Iterable[SliceInput], fd_resolver: FdResolver, *, max_gap_bytes: int = DEFAULT_MAX_GAP_BYTES, max_run_bytes: int = DEFAULT_MAX_RUN_BYTES, use_preadv: bool = True, parallel_workers: int = 1) -> Dict[Tuple[int, str], bytes]:
    runs = merge_expert_io_runs(slices, max_gap_bytes=max_gap_bytes, max_run_bytes=max_run_bytes)
    return execute_coalesced_runs(runs, fd_resolver, use_preadv=use_preadv, parallel_workers=parallel_workers)

@dataclass(frozen=True)
class PrefillCoalesceBenchResult:
    num_input_slices: int
    num_runs: int
    run_reduction_ratio: float
    total_useful_bytes: int
    total_io_bytes: int
    read_amplification: float
    analytical_uncoalesced_ms: float
    analytical_coalesced_ms: float
    analytical_speedup: float
    measured_uncoalesced_ms: float
    measured_coalesced_ms: float
    measured_speedup: float
    uncoalesced_mb_s: float
    coalesced_mb_s: float
    byte_exact_verified: bool
    evidence_kind: str

def benchmark_prefill_coalescing(*, num_slices: int = 64, slice_bytes: int = 4096, gap_bytes: int = 2048, max_gap_bytes: int = DEFAULT_MAX_GAP_BYTES, max_run_bytes: int = DEFAULT_MAX_RUN_BYTES, syscall_latency_us: float = 15.0, bandwidth_gb_s: float = 5.0, use_preadv: bool = True, repeats: int = 3) -> PrefillCoalesceBenchResult:
    if num_slices <= 0 or slice_bytes < 0 or gap_bytes < 0 or repeats <= 0:
        raise ValueError("Invalid benchmark counts/sizes")
    if not (math.isfinite(syscall_latency_us) and syscall_latency_us >= 0.0):
        raise ValueError(f"syscall_latency_us must be finite and >= 0, got {syscall_latency_us}")
    if not (math.isfinite(bandwidth_gb_s) and bandwidth_gb_s > 0.0):
        raise ValueError(f"bandwidth_gb_s must be finite and > 0, got {bandwidth_gb_s}")
    stride, total_bytes = slice_bytes + gap_bytes, num_slices * (slice_bytes + gap_bytes) + slice_bytes
    pat = bytes((i * 131 + 17) % 251 for i in range(min(total_bytes, 65536))) if total_bytes > 0 else b""
    file_buf = (pat * (total_bytes // len(pat) + 1))[:total_bytes] if total_bytes > 0 else b""
    slices = [ExpertSliceSpec("shard_0", i * stride, slice_bytes, i, f"w_{i}") for i in range(num_slices)]
    runs = merge_expert_io_runs(slices, max_gap_bytes=max_gap_bytes, max_run_bytes=max_run_bytes)
    stats = summarize_coalesced_runs(runs)
    bw_ms, sys_ms = bandwidth_gb_s * 1e6, syscall_latency_us / 1e3
    a_un, a_co = num_slices * sys_ms + stats.total_slice_bytes / bw_ms, stats.num_runs * sys_ms + stats.total_io_bytes / bw_ms
    t_un, t_co, naive_map, coal_map = [], [], {}, {}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "synthetic_shard.bin")
        with open(path, "wb") as f:
            f.write(file_buf)
        fd = os.open(path, os.O_RDONLY)
        try:
            for _ in range(repeats):
                t0 = time.perf_counter()
                naive_map = {(s.expert_id, s.tensor_name): read_run_bytes(fd, s.offset, s.length, use_preadv=False) for s in slices}
                t_un.append((time.perf_counter() - t0) * 1e3)
                t0 = time.perf_counter()
                coal_map = execute_coalesced_runs(runs, {"shard_0": fd}, use_preadv=use_preadv, parallel_workers=1)
                t_co.append((time.perf_counter() - t0) * 1e3)
        finally:
            os.close(fd)
    m_un, m_co = min(t_un), min(t_co)
    return PrefillCoalesceBenchResult(
        num_slices, stats.num_runs, stats.run_reduction_ratio, stats.total_useful_bytes, stats.total_io_bytes,
        stats.read_amplification, a_un, a_co, a_un / a_co if a_co else 1.0, m_un, m_co, m_un / m_co if m_co else 1.0,
        (stats.total_slice_bytes / (1024 * 1024)) / (m_un / 1e3) if m_un else 0.0,
        (stats.total_io_bytes / (1024 * 1024)) / (m_co / 1e3) if m_co else 0.0,
        naive_map == coal_map, "analytical_and_synthetic_pread",
    )
