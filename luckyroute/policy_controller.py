"""CPU reference controller for transferring numeric routing policies.

One controller owns one model, workload and fixed slot layout. A local runner
collects the paired evidence. Nothing here executes a model or changes oMLX.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np


def _integer(x: int, low: int, high: int | None = None) -> None:
    if type(x) is not int or x < low or (high is not None and x > high):
        raise ValueError(f"expected integer in [{low}, {high}], got {x!r}")


def _check(x: float, high: float = math.inf) -> None:
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= high:
        raise ValueError(f"expected finite number in [0, {high}], got {x!r}")


@dataclass(frozen=True)
class Policy:
    """Immutable numeric projection of a routing profile and its runtime knobs."""

    host: str
    model: str
    workload: str
    caps: tuple[int, ...]
    deltas: tuple[float, ...]
    rank0_scales: tuple[float, ...]
    spec_anchor_scale: float
    draft_len: int
    prefetch_cap: int
    logical_residents: tuple[tuple[int, ...], ...] | None = None
    max_gate_tv: float | None = None
    credit_paid: bool = False

    def __post_init__(self) -> None:
        for name in (self.host, self.model, self.workload):
            if type(name) is not str or not name.strip():
                raise ValueError("host, model and workload must be nonempty strings")
        for vector in (self.caps, self.deltas, self.rank0_scales):
            if type(vector) is not tuple or not vector or len(vector) != len(self.caps):
                raise ValueError("expected one immutable value per layer")
        for cap, delta, scale in zip(self.caps, self.deltas, self.rank0_scales):
            _integer(cap, 1)
            _check(delta)
            _check(scale, 1)
        _check(self.spec_anchor_scale, 1)
        _integer(self.draft_len, 1, 15)
        _integer(self.prefetch_cap, 0)
        if type(self.credit_paid) is not bool or (self.credit_paid and self.max_gate_tv is None):
            raise ValueError("credit_paid requires a TV ceiling")
        if self.max_gate_tv is not None:
            _check(self.max_gate_tv, 1.)
            if (self.max_gate_tv == 1 or any(self.deltas) or self.spec_anchor_scale != 1
                    or any(x != 1 for x in self.rank0_scales)):
                raise ValueError("TV must be below one and cannot compose with penalties or rank scaling")
        if self.logical_residents is not None:
            ids = self.logical_residents
            if type(ids) is not tuple or len(ids) != len(self.caps):
                raise ValueError("expected a fixed logical roster for every layer")
            for cap, row in zip(self.caps, ids):
                if (type(row) is not tuple or len(row) != cap
                        or any(type(i) is not int or i < 0 for i in row)
                        or any(a >= b for a, b in zip(row, row[1:]))):
                    raise ValueError("expected one strictly increasing integer ID per slot")


@dataclass(frozen=True)
class Limits:
    """Trusted local bounds. Relative PPL and performance changes are fractions."""

    n_experts: int
    slot_bytes: tuple[int, ...]
    resident_bytes: int
    delta_ceiling: tuple[float, ...]
    vocab_size: int
    holdout_sha256: str
    max_kl: float
    max_ppl_increase: float
    max_rank0: float = 0.85
    max_anchor: float = 0.85
    max_draft: int = 15
    max_prefetch: int = 4
    min_gain: float = 0.01
    max_drop: float = 0.05
    windows: int = 3
    max_age_steps: int = 256
    cooldown_steps: int = 512
    max_silent_steps: int = 256
    tv_ceiling: float | None = None
    allow_credit_paid: bool = False

    def __post_init__(self) -> None:
        _integer(self.n_experts, 1)
        _integer(self.vocab_size, 2)
        _integer(self.max_draft, 1, 15)
        _integer(self.max_prefetch, 0, self.n_experts)
        if type(self.allow_credit_paid) is not bool or (self.allow_credit_paid and self.tv_ceiling is None):
            raise ValueError("paid-prefix admission needs a local TV ceiling")
        if self.tv_ceiling is not None:
            _check(self.tv_ceiling, 1.)
            if self.tv_ceiling == 1.:
                raise ValueError("TV limit must be below one")
        for n in (self.resident_bytes, self.windows, self.max_age_steps,
                  self.cooldown_steps, self.max_silent_steps):
            _integer(n, 1)
        if type(self.slot_bytes) is not tuple or type(self.delta_ceiling) is not tuple:
            raise ValueError("slot_bytes and delta_ceiling must be immutable tuples")
        if not self.slot_bytes or len(self.slot_bytes) != len(self.delta_ceiling):
            raise ValueError("slot sizes and penalty ceilings must cover all layers")
        for size, ceiling in zip(self.slot_bytes, self.delta_ceiling):
            _integer(size, 1)
            _check(ceiling)
        for x in (self.max_rank0, self.max_anchor, self.max_drop):
            _check(x, 1)
        for x in (self.max_kl, self.max_ppl_increase, self.min_gain):
            _check(x)
        if self.max_drop == 1 or self.min_gain == 0:
            raise ValueError("require a positive gain and a drop tolerance below one")
        digest = self.holdout_sha256
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected lowercase SHA-256 of the scored target token IDs")


@dataclass(frozen=True)
class Rates:
    tps: float
    acceptance: float

    def __post_init__(self) -> None:
        _check(self.tps)
        _check(self.acceptance, 1)


@dataclass(frozen=True)
class Snapshot:
    revision: int
    policy: Policy
    reference: Rates | None


@dataclass(frozen=True)
class Trial:
    incumbent: Snapshot
    candidate: Policy
    issued_step: int
    n_experts: int

    def mass_profile(self) -> dict:
        """Return a fresh DeepSeek score profile for isolated evaluation only.

        The caller selects the local checkpoint, draft length and prefetch cap
        separately. This conversion never touches a live runtime or slot table.
        """
        n_experts = self.n_experts
        _integer(n_experts, 1, 1024)
        policy = self.candidate
        if policy.max_gate_tv is None or max(policy.caps) > n_experts:
            raise ValueError("need a TV candidate and compatible expert count")
        profile = dict(
            mode="calibrated", deltas=list(policy.deltas), rank0_scales=None,
            redundancy_alpha=0., batch_union=True, causal_batch_union=True,
            spec_anchor_scale=1., spec_pos_slope=0., layer_aware_spec_slope=False,
            adaptive_shift_boost=False, use_head2=True, head2_max_src_layer=None,
            caps_050=list(policy.caps), caps_resident_fraction=sum(policy.caps)/(n_experts*len(policy.caps)),
            max_gate_tv=policy.max_gate_tv,
        )
        if policy.credit_paid:
            profile["credit_paid"] = True
        if policy.logical_residents is not None:
            if any(row[-1] >= n_experts for row in policy.logical_residents):
                raise ValueError("logical expert ID exceeds local model geometry")
            profile["logical_residents"] = [list(row) for row in policy.logical_residents]
        return profile


@dataclass(frozen=True)
class Assessment:
    tokens: int
    kl: float
    ppl_increase: float
    failures: tuple[str, ...]


# Paired teacher-forced exact and candidate logits [tokens, vocabulary], labels [tokens].
LogitChunk = tuple[np.ndarray, np.ndarray, np.ndarray]


def project_deltas(prior: tuple[float, ...], ceiling: tuple[float, ...]) -> tuple[float, ...]:
    """Greatest nondecreasing taper bounded by both input vectors, in O(layers)."""
    if not prior or len(prior) != len(ceiling):
        raise ValueError("expected a prior and a target ceiling for each layer")
    result = list(prior)
    suffix = math.inf
    for i in reversed(range(len(result))):
        _check(prior[i])
        _check(ceiling[i])
        suffix = result[i] = min(suffix, prior[i], ceiling[i])
    return tuple(result)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64, copy=True)
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def _chunk_sums(exact: np.ndarray, candidate: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    # Only the two private log-softmax buffers are modified. Release them before
    # the iterator requests another potentially large full-vocabulary chunk.
    log_p, diff = _log_softmax(exact), _log_softmax(candidate)
    np.subtract(log_p, diff, out=diff)
    p = np.exp(log_p, out=log_p)
    return float(np.einsum("ij,ij->", p, diff)), float(diff[np.arange(y.size), y].sum())


def _paired_quality(chunks: Iterable[LogitChunk], limits: Limits) -> tuple[int, float, float]:
    """Stream KL(exact || candidate) in nats and relative change in perplexity."""
    n, kl, nll_delta = 0, 0.0, 0.0
    digest = hashlib.sha256()
    for exact, candidate, y in chunks:
        if (
            not isinstance(y, np.ndarray) or y.ndim != 1 or not y.size
            or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= limits.vocab_size)
        ):
            raise ValueError("invalid target token IDs")
        for logits in (exact, candidate):
            if (
                not isinstance(logits, np.ndarray) or logits.shape != (y.size, limits.vocab_size)
                or logits.dtype.kind != "f" or not np.isfinite(logits).all()
            ):
                raise ValueError("expected finite, paired full-vocabulary logits")
        digest.update(y.astype("<i8", copy=False).tobytes())
        with np.errstate(over="raise", invalid="raise"):
            chunk_kl, chunk_nll = _chunk_sums(exact, candidate, y)
        kl += chunk_kl
        nll_delta += chunk_nll
        n += y.size
    if n < 2048:
        raise ValueError("require at least 2048 scored held-out tokens")
    if digest.hexdigest() != limits.holdout_sha256:
        raise ValueError("held-out token identity or order mismatch")
    if not math.isfinite(kl) or not math.isfinite(nll_delta):
        raise ValueError("non-finite replay metrics")
    try:
        increase = math.expm1(nll_delta / n)
    except OverflowError as exc:
        raise ValueError("non-finite PPL increase") from exc
    return n, max(0.0, kl / n), increase


class PolicyController:
    """A single scheduler calls begin_step once before each forward pass."""

    def __init__(self, exact: Policy, limits: Limits):
        if type(exact) is not Policy or type(limits) is not Limits:
            raise TypeError("require a validated Policy and Limits")
        if (
            len(exact.caps) != len(limits.slot_bytes) or max(exact.caps) > limits.n_experts
            or any(exact.deltas) or exact.max_gate_tv is not None or exact.prefetch_cap > limits.max_prefetch
            or exact.draft_len > limits.max_draft
        ):
            raise ValueError("expected a compatible zero-penalty baseline")
        if exact.logical_residents and any(row[-1] >= limits.n_experts for row in exact.logical_residents):
            raise ValueError("logical expert ID exceeds local model geometry")
        if sum(c * s for c, s in zip(exact.caps, limits.slot_bytes)) > limits.resident_bytes:
            raise ValueError("resident expert byte budget exceeded")
        self._limits = limits
        self._exact = self._active = self._fallback = Snapshot(0, exact, None)
        self._trial: Trial | None = None
        self._pending: tuple[Policy, Rates] | None = None
        self._banned_until: dict[Policy, int] = {}
        self._lock = threading.Lock()
        self._step = self._window = self._bad = self._healthy = self._last_feedback = 0

    def nominate_screened(self, prior: Policy, source, chunks, *, source_blocks: int, local_blocks: int):
        """Fit a local roster on probe counts, then subject it to the normal trial gates.

        A failed coverage screen selects the local ranking. It never grants
        permission to install, and source slot IDs are never copied verbatim.
        """
        from .tie_transfer import screened_transfer

        caps = self._exact.policy.caps
        if np.shape(source) != (len(caps), self._limits.n_experts):
            raise ValueError("expected the local layer and expert geometry")
        mask, report = screened_transfer(source, chunks, caps, source_blocks=source_blocks,
                                     local_blocks=local_blocks)
        ids = tuple(tuple(np.flatnonzero(row).tolist()) for row in mask)
        return self.nominate(prior, logical_residents=ids), report

    def nominate(self, prior: Policy, *, logical_residents=None) -> Trial:
        """Use bounded source knobs and target-owned resident IDs. Supersede an unscored trial."""
        if type(prior) is not Policy:
            raise TypeError("expected Policy")
        local, lim = self._exact.policy, self._limits
        if (
            prior.model != local.model or prior.workload != local.workload
            or len(prior.caps) != len(local.caps) or max(prior.caps) > lim.n_experts
        ):
            raise ValueError("incompatible prior")
        tv = prior.max_gate_tv
        if tv is not None:
            if lim.tv_ceiling is None or (prior.credit_paid and not lim.allow_credit_paid):
                raise ValueError("TV proposal disabled by local limits")
            tv = min(tv, lim.tv_ceiling)
        policy = replace(
            local, deltas=project_deltas(prior.deltas, lim.delta_ceiling),
            logical_residents=local.logical_residents if logical_residents is None else logical_residents,
            rank0_scales=(prior.rank0_scales if tv is not None else
                          tuple(min(s, lim.max_rank0) for s in prior.rank0_scales)),
            spec_anchor_scale=1. if tv is not None else min(prior.spec_anchor_scale, lim.max_anchor),
            max_gate_tv=tv, credit_paid=prior.credit_paid,
            draft_len=min(prior.draft_len, lim.max_draft),
            prefetch_cap=min(prior.prefetch_cap, lim.max_prefetch),
        )
        if policy.logical_residents and any(row[-1] >= lim.n_experts for row in policy.logical_residents):
            raise ValueError("logical expert ID exceeds local model geometry")
        with self._lock:
            if self._pending or (self._active.reference and self._healthy < lim.windows):
                raise RuntimeError("pending change or incumbent under observation")
            if policy == self._active.policy or self._step < self._banned_until.get(policy, 0):
                raise ValueError("unchanged or quarantined candidate")
            self._trial = Trial(self._active, policy, self._step, lim.n_experts)
            return self._trial

    def _require_current(self, trial: Trial) -> None:
        if (
            trial is None or trial is not self._trial or trial.incumbent is not self._active
            or self._step - trial.issued_step >= self._limits.max_age_steps
        ):
            raise RuntimeError("expired, invalidated or foreign trial")

    def stage(
        self, trial: Trial, *, measured_on: str, chunks: Iterable[LogitChunk],
        incumbent: Rates, candidate: Rates,
    ) -> Assessment:
        """Score outside the lock. Queue a passing change for the next boundary."""
        with self._lock:
            self._require_current(trial)
        if type(incumbent) is not Rates or type(candidate) is not Rates:
            raise TypeError("expected validated incumbent and candidate rates")
        if measured_on != trial.candidate.host or incumbent.tps == 0:
            raise ValueError("require local replay and positive incumbent throughput")
        lim = self._limits
        tokens, kl, increase = _paired_quality(chunks, lim)
        ref = trial.incumbent.reference
        acceptance = max(incumbent.acceptance, ref.acceptance if ref else 0.0)
        failed = []
        if kl > lim.max_kl:
            failed.append("kl")
        if increase > lim.max_ppl_increase:
            failed.append("ppl")
        if candidate.tps <= incumbent.tps or candidate.tps < incumbent.tps * (1 + lim.min_gain):
            failed.append("throughput")
        if ref and incumbent.tps < ref.tps * (1 - lim.max_drop):
            failed.append("incumbent")
        if candidate.acceptance < acceptance * (1 - lim.max_drop):
            failed.append("acceptance")
        with self._lock:
            self._require_current(trial)
            self._trial = None
            if not failed:
                # Small local wins on a drifting baseline must not ratchet
                # either watchdog floor down with each change.
                high = max(candidate.tps, ref.tps if ref else 0.0)
                self._pending = trial.candidate, Rates(high, max(candidate.acceptance, acceptance))
        return Assessment(tokens, kl, increase, tuple(failed))

    def begin_step(self, step: int) -> Snapshot:
        """Capture once per step. Every layer reads this same immutable object."""
        _integer(step, 1)
        with self._lock:
            if step != self._step + 1:
                raise ValueError("expected next consecutive step")
            self._step = step
            silent = (self._active.reference is not None
                      and step - self._last_feedback >= self._limits.max_silent_steps)
            if silent or self._bad >= self._limits.windows:
                self._banned_until = {p: t for p, t in self._banned_until.items() if t > step}
                self._banned_until[self._active.policy] = step + self._limits.cooldown_steps
                self._active = replace(self._fallback, revision=self._active.revision + 1)
                self._fallback = self._exact
            elif self._pending:
                self._fallback = self._active
                self._active = Snapshot(self._active.revision + 1, *self._pending)
            else:
                return self._active
            self._pending = self._trial = None
            self._window = self._bad = self._healthy = 0
            self._last_feedback = step
            return self._active

    def observe(self, snapshot: Snapshot, window: int, rates: Rates | None) -> bool:
        """Return whether rollback is latched. Missing telemetry counts as bad."""
        _integer(window, 1)
        if rates is not None and type(rates) is not Rates:
            raise TypeError("expected validated rates or None")
        with self._lock:
            if snapshot is not self._active or snapshot.reference is None:
                raise RuntimeError("inactive or unmonitored snapshot")
            if window != self._window + 1:
                raise ValueError("expected next consecutive window within this revision")
            self._window = window
            self._last_feedback = self._step
            if self._bad >= self._limits.windows:
                return True
            floor = 1 - self._limits.max_drop
            ref = snapshot.reference
            if rates is None or rates.tps < ref.tps * floor or rates.acceptance < ref.acceptance * floor:
                self._bad += 1
                self._healthy = 0
                self._pending = self._trial = None
            else:
                self._bad = 0
                self._healthy += 1
            return self._bad >= self._limits.windows
