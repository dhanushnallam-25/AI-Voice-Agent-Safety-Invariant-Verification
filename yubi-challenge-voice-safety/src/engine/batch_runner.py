"""Deterministic multi-process batch runner.

Calls are independent (one ledger per call), so a batch shards by ``call_id``: every
event of a call runs, in order, inside one worker, and results are merged back in input
order. Everything the batch reports except timings is a pure function of the input and
the policy, so ``workers=1`` and ``workers=N`` give byte-identical summaries, histograms,
digests and exported ledgers.

Workers are started with ``spawn`` (or ``forkserver`` where available), never ``fork``,
and each one loads the policy and seals the full STRICT plan once, in its initializer.
A probe task confirms every pool computed the same policy hash as the parent.

Failures fail closed, per call, without taking the batch down:

* an exception while running a call gives ``FAILED_CLOSED``;
* a call that exceeds its wall-clock budget is stopped between events (``TIMED_OUT``);
* a worker that dies or hangs is detected (broken pool, or a watchdog deadline), its pool
  is torn down, and the unfinished calls are retried in isolation, one per task, so only
  the call responsible ends ``WORKER_LOST`` (crash) or ``TIMED_OUT`` (hang).

Every outcome other than ``COMPLETED`` carries ``TERMINATE_CALL``. Budget overruns depend
on the machine and are the one way two runs can differ; they are counted in the summary.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from src.core.canonical import canonical_json_bytes, sha256_hex
from src.core.contracts import Event
from src.core.models import RemediationAction
from src.core.policy import PolicyBundle, load_policy
from src.core.session import CallSession
from src.core.verdict import remediation_rank
from src.invariants.catalog import build_default_registry
from src.invariants.registry import CompletenessMode, SealedPlan

BATCH_DOMAIN = "yubi.batch.summary.v1"
#: Chunks per worker: enough to even out uneven calls, few enough to keep IPC cheap.
CHUNKS_PER_WORKER = 4
#: Slack added to every watchdog deadline (process scheduling, IPC, result pickling).
WATCHDOG_GRACE_S = 5.0
_POLL_S = 0.25


class BatchRunnerError(RuntimeError):
    """The batch as a whole cannot run (for example, workers disagree on the policy)."""


class CallOutcome(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED_CLOSED = "FAILED_CLOSED"
    """Running the call raised."""
    TIMED_OUT = "TIMED_OUT"
    """The call exceeded its wall-clock budget."""
    WORKER_LOST = "WORKER_LOST"
    """The worker process running the call died."""


@dataclass(frozen=True, slots=True)
class CallWorkload:
    """All events of one call, in stream order: models, or wire-format JSON bytes."""

    call_id: str
    events: tuple[Event | bytes, ...]


@dataclass(frozen=True, slots=True)
class CallResult:
    call_id: str
    outcome: CallOutcome
    events: int
    """Events submitted for the call."""
    processed: int = 0
    action: RemediationAction | None = None
    """Strongest remediation over the whole call."""
    final_state: str | None = None
    violations: tuple[str, ...] = ()
    """Invariant ids, in the order they were raised."""
    findings: tuple[tuple[str, str, str], ...] = ()
    """``(invariant_id, severity, remediation)`` per violation, after escalation."""
    faults: int = 0
    """Engine faults (evaluator errors or timeouts) recorded in the ledger."""
    head_hash: str | None = None
    merkle_root: str | None = None
    ledger_verified: bool = False
    ledger: bytes | None = None
    """The call's audit ledger as JSONL, when ledgers are exported."""
    reason: str = ""
    """Why a call did not complete: an exception type name, never a message or a value."""

    def digest_fields(self) -> dict[str, Any]:
        """Everything that must be identical across runs (ledger bytes are hashed in)."""
        return {
            "call_id": self.call_id,
            "outcome": self.outcome.value,
            "events": self.events,
            "processed": self.processed,
            "action": None if self.action is None else self.action.value,
            "final_state": self.final_state,
            "violations": list(self.violations),
            "findings": [list(f) for f in self.findings],
            "faults": self.faults,
            "head_hash": self.head_hash,
            "merkle_root": self.merkle_root,
            "ledger_verified": self.ledger_verified,
            "reason": self.reason,
            "ledger_sha256": None if self.ledger is None else sha256_hex(self.ledger),
        }


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Deterministic aggregates.

    ``digest`` is SHA-256 over the domain tag and the canonical JSON of every per-call
    result (including a hash of its exported ledger), one per line, in input order.
    """

    calls: int
    events: int
    outcomes: dict[str, int]
    actions: dict[str, int]
    final_states: dict[str, int]
    violations: dict[str, int]
    """Violation histogram: invariant id -> occurrences."""
    calls_with_violations: int
    engine_faults: int
    ledgers_verified: int
    digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "events": self.events,
            "outcomes": self.outcomes,
            "actions": self.actions,
            "final_states": self.final_states,
            "violations": self.violations,
            "calls_with_violations": self.calls_with_violations,
            "engine_faults": self.engine_faults,
            "ledgers_verified": self.ledgers_verified,
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class BatchRun:
    results: tuple[CallResult, ...]
    """One per input call, in input order."""
    summary: BatchSummary
    workers: int
    elapsed_s: float = field(compare=False)
    isolated_calls: int = field(default=0, compare=False)
    """Calls re-run one per task after a worker crash or hang."""

    def ledgers_jsonl(self) -> bytes:
        """Every exported ledger, concatenated in input order."""
        return b"".join(r.ledger or b"" for r in self.results)


# --------------------------------------------------------------------------- partitioning


def group_events(events: Iterable[Event]) -> list[CallWorkload]:
    """Group a mixed stream by ``call_id``, in order of each call's first event."""
    calls: dict[str, list[Event | bytes]] = {}
    for event in events:
        calls.setdefault(event.call_id, []).append(event)
    return [CallWorkload(call_id, tuple(items)) for call_id, items in calls.items()]


def group_jsonl(lines: Iterable[bytes]) -> tuple[list[CallWorkload], int]:
    """Group wire-format events by ``call_id``; returns the calls and unroutable lines.

    A line is only parsed far enough to route it. Full validation happens in the call's
    session, where an invalid event is a recorded breach of that call.
    """
    calls: dict[str, list[Event | bytes]] = {}
    unroutable = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            call_id = json.loads(line)["call_id"]
        except (ValueError, TypeError, KeyError):
            call_id = None
        if type(call_id) is not str or not call_id:
            unroutable += 1
            continue
        calls.setdefault(call_id, []).append(line)
    return [CallWorkload(call_id, tuple(items)) for call_id, items in calls.items()], unroutable


def partition(sizes: Sequence[int], chunks: int) -> list[list[int]]:
    """Split positions into at most ``chunks`` groups of similar total size.

    Longest-processing-time first: the largest call goes to the lightest group, ties
    broken by position, so the partition is a pure function of ``sizes``. Each group
    keeps its positions in input order. Partitioning never affects results, only balance.
    """
    if not sizes:
        return []
    count = max(1, min(chunks, len(sizes)))
    loads = [0] * count
    groups: list[list[int]] = [[] for _ in range(count)]
    for position in sorted(range(len(sizes)), key=lambda p: (-sizes[p], p)):
        lightest = min(range(count), key=lambda g: (loads[g], g))
        groups[lightest].append(position)
        loads[lightest] += max(1, sizes[position])
    order = sorted(range(count), key=lambda g: (-loads[g], g))
    return [sorted(groups[g]) for g in order if groups[g]]


# --------------------------------------------------------------------------- worker side


@dataclass(frozen=True, slots=True)
class _Settings:
    policy_path: str
    expected_hash: str
    mode: CompletenessMode
    call_budget_s: float
    export_ledgers: bool
    verify: bool


@dataclass(slots=True)
class _WorkerState:
    policy: PolicyBundle
    plan: SealedPlan
    settings: _Settings


CallRunner = Callable[[_WorkerState, CallWorkload], CallResult]
_STATE: _WorkerState | None = None


def _load(settings: _Settings) -> _WorkerState:
    policy = load_policy(Path(settings.policy_path))
    if policy.version_hash != settings.expected_hash:
        raise BatchRunnerError("worker loaded a different policy than the parent")
    plan = build_default_registry(policy).seal(settings.mode)
    return _WorkerState(policy=policy, plan=plan, settings=settings)


def _init_worker(settings: _Settings) -> None:
    """Pool initializer: load the policy and seal the plan once per process."""
    global _STATE
    _STATE = _load(settings)


def _probe() -> str:
    if _STATE is None:
        raise BatchRunnerError("worker was not initialised")
    return _STATE.policy.version_hash


def run_call(state: _WorkerState, workload: CallWorkload) -> CallResult:
    """Run one call through a fresh session, stopping if it overruns its budget."""
    settings = state.settings
    deadline = time.perf_counter() + settings.call_budget_s
    session = CallSession(workload.call_id, state.policy, state.plan)
    action: RemediationAction | None = None
    violations: list[str] = []
    findings: list[tuple[str, str, str]] = []
    faults = 0
    processed = 0
    for event in workload.events:
        if processed and time.perf_counter() > deadline:
            return _failed(workload, CallOutcome.TIMED_OUT, "call budget exceeded", processed)
        verdict = session.ingest_json(event) if type(event) is bytes else session.ingest(event)
        processed += 1
        faults += len(verdict.faults)
        violations.extend(v.invariant_id for v in verdict.violations)
        findings.extend(
            (v.invariant_id, v.severity.value, v.remediation_action.value)
            for v in verdict.violations
        )
        if verdict.action is not None and (
            action is None or remediation_rank(verdict.action) > remediation_rank(action)
        ):
            action = verdict.action
    ledger = session.ledger
    checkpoint = ledger.checkpoint()
    verified = settings.verify and ledger.verify(checkpoint).ok
    intact = verified or not settings.verify
    return CallResult(
        call_id=workload.call_id,
        outcome=CallOutcome.COMPLETED if intact else CallOutcome.FAILED_CLOSED,
        events=len(workload.events),
        processed=processed,
        action=action if intact else RemediationAction.TERMINATE_CALL,
        final_state=session.snapshot.state.value,
        violations=tuple(violations),
        findings=tuple(findings),
        faults=faults,
        head_hash=checkpoint.head_hash,
        merkle_root=checkpoint.merkle_root,
        ledger_verified=verified,
        ledger=ledger.to_jsonl() if settings.export_ledgers else None,
        reason="" if intact else "ledger verification failed",
    )


def _failed(
    workload: CallWorkload, outcome: CallOutcome, reason: str, processed: int = 0
) -> CallResult:
    return CallResult(
        call_id=workload.call_id,
        outcome=outcome,
        events=len(workload.events),
        processed=processed,
        action=RemediationAction.TERMINATE_CALL,
        reason=reason,
    )


def _run_chunk(
    runner: CallRunner, chunk: Sequence[tuple[int, CallWorkload]]
) -> list[tuple[int, CallResult]]:
    if _STATE is None:
        raise BatchRunnerError("worker was not initialised")
    return _run_all(_STATE, runner, chunk)


def _run_all(
    state: _WorkerState, runner: CallRunner, chunk: Sequence[tuple[int, CallWorkload]]
) -> list[tuple[int, CallResult]]:
    results: list[tuple[int, CallResult]] = []
    for position, workload in chunk:
        try:
            result = runner(state, workload)
        except Exception as exc:  # fail closed, for this call only
            result = _failed(workload, CallOutcome.FAILED_CLOSED, type(exc).__name__)
        results.append((position, result))
    return results


# --------------------------------------------------------------------------- parent side


def default_workers() -> int:
    return os.cpu_count() or 1


def _context() -> multiprocessing.context.BaseContext:
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")


class BatchRunner:
    """Runs batches of calls against one policy, in-process or sharded across processes.

    ``workers=1`` runs in this process (no crash or hang containment); more workers run
    in a process pool. Results do not depend on the worker count.
    """

    def __init__(
        self,
        policy_path: Path,
        *,
        workers: int | None = None,
        mode: CompletenessMode = CompletenessMode.STRICT,
        call_budget_s: float = 30.0,
        export_ledgers: bool = False,
        verify: bool = True,
        call_runner: CallRunner = run_call,
    ) -> None:
        if call_budget_s <= 0:
            raise ValueError("call_budget_s must be positive")
        policy = load_policy(policy_path)
        self.workers = max(1, workers if workers is not None else default_workers())
        self.policy_hash = policy.version_hash
        self._settings = _Settings(
            policy_path=str(policy_path),
            expected_hash=policy.version_hash,
            mode=mode,
            call_budget_s=call_budget_s,
            export_ledgers=export_ledgers,
            verify=verify,
        )
        # Module-level and picklable, so a spawned worker can import it.
        self._runner = call_runner
        self._local: _WorkerState | None = None
        self._executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> BatchRunner:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Shut the worker pool down; the next ``run`` starts a new one."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def run(self, workloads: Sequence[CallWorkload]) -> BatchRun:
        call_ids = [w.call_id for w in workloads]
        if len(set(call_ids)) != len(call_ids):
            raise BatchRunnerError("each call must appear once; group its events first")
        started = time.perf_counter()
        isolated = 0
        if self.workers == 1 or len(workloads) <= 1:
            if self._local is None:
                self._local = _load(self._settings)
            pairs = _run_all(self._local, self._runner, list(enumerate(workloads)))
            results: dict[int, CallResult] = dict(pairs)
        else:
            results, isolated = self._run_sharded(workloads)
        ordered = tuple(results[p] for p in range(len(workloads)))
        return BatchRun(
            results=ordered,
            summary=summarize(ordered),
            workers=self.workers,
            elapsed_s=time.perf_counter() - started,
            isolated_calls=isolated,
        )

    # ---------------------------------------------------------------- sharded execution

    def _pool(self, workers: int) -> ProcessPoolExecutor:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=_context(),
            initializer=_init_worker,
            initargs=(self._settings,),
        )
        try:
            hashes = {pool.submit(_probe).result(timeout=120 + WATCHDOG_GRACE_S)}
        except Exception as exc:
            _kill(pool)
            raise BatchRunnerError(f"worker pool failed to start ({type(exc).__name__})") from exc
        if hashes != {self.policy_hash}:
            _kill(pool)
            raise BatchRunnerError("worker pool computed a different policy hash")
        return pool

    def _run_sharded(self, workloads: Sequence[CallWorkload]) -> tuple[dict[int, CallResult], int]:
        sizes = [len(w.events) for w in workloads]
        groups = partition(sizes, self.workers * CHUNKS_PER_WORKER)
        results: dict[int, CallResult] = {}
        budget = self._settings.call_budget_s
        if self._executor is None:
            self._executor = self._pool(self.workers)
        pool = self._executor
        pending: dict[Future[list[tuple[int, CallResult]]], list[int]] = {}
        started: dict[Future[list[tuple[int, CallResult]]], float] = {}
        unsent: list[int] = []
        failed = False
        try:
            for index, group in enumerate(groups):
                chunk = [(p, workloads[p]) for p in group]
                try:
                    pending[pool.submit(_run_chunk, self._runner, chunk)] = group
                except BrokenProcessPool:  # a worker already died: isolate the rest
                    unsent = [p for g in groups[index:] for p in g]
                    failed = True
                    break
            while pending and not failed:
                done, _ = wait(pending, timeout=_POLL_S, return_when=FIRST_COMPLETED)
                for future in done:
                    group = pending.pop(future)
                    try:
                        results.update(future.result())
                    except Exception:  # the pool broke, or a result failed to unpickle
                        pending[future] = group
                        failed = True
                now = time.monotonic()
                for future, group in pending.items():
                    if future.running():
                        start = started.setdefault(future, now)
                        if now - start > budget * len(group) + WATCHDOG_GRACE_S:
                            failed = True
        finally:
            if failed:
                self._executor = None
                _kill(pool)
        unfinished = [p for group in pending.values() for p in group]
        leftover = sorted(p for p in (*unfinished, *unsent) if p not in results)
        if leftover:
            results.update(self._isolate(workloads, leftover))
        return results, len(leftover)

    def _isolate(
        self, workloads: Sequence[CallWorkload], positions: list[int]
    ) -> dict[int, CallResult]:
        """Re-run calls one per task, with at most one task per worker in flight.

        When a worker dies, every call then in flight is a suspect and is re-run alone in
        a fresh pool; one that kills its worker even then is the culprit. A task that
        outlives its deadline is the hung call itself.
        """
        results: dict[int, CallResult] = {}
        queue = deque(positions)
        while queue:
            suspects = self._round(workloads, queue, self.workers, results)
            for position in suspects:
                if self._round(workloads, deque([position]), 1, results):
                    results[position] = _failed(
                        workloads[position], CallOutcome.WORKER_LOST, "worker process died"
                    )
        return results

    def _round(
        self,
        workloads: Sequence[CallWorkload],
        queue: deque[int],
        width: int,
        results: dict[int, CallResult],
    ) -> list[int]:
        """Drain ``queue`` in a fresh pool until done or a worker dies; return the suspects."""
        budget = self._settings.call_budget_s
        pool = self._pool(width)
        in_flight: dict[Future[list[tuple[int, CallResult]]], tuple[int, float]] = {}
        suspects: list[int] = []
        broken = False
        try:
            while (queue or in_flight) and not broken:
                while queue and len(in_flight) < width:
                    position = queue.popleft()
                    task = [(position, workloads[position])]
                    future = pool.submit(_run_chunk, self._runner, task)
                    in_flight[future] = (position, time.monotonic())
                done, _ = wait(in_flight, timeout=_POLL_S, return_when=FIRST_COMPLETED)
                for future in done:
                    position, _ = in_flight.pop(future)
                    try:
                        results.update(future.result())
                    except Exception:  # the worker died
                        broken = True
                        suspects.append(position)
                now = time.monotonic()
                for future, (position, since) in list(in_flight.items()):
                    if now - since > budget + WATCHDOG_GRACE_S:
                        del in_flight[future]
                        broken = True
                        results[position] = _failed(
                            workloads[position], CallOutcome.TIMED_OUT, "worker unresponsive"
                        )
        finally:
            if broken:
                _kill(pool)
            else:
                pool.shutdown(wait=True)
        unfinished = [position for position, _ in in_flight.values()]
        if suspects:
            suspects.extend(unfinished)  # any of them may have taken the worker down
        else:
            queue.extendleft(reversed(unfinished))  # torn down for a hang: simply re-queue
        return sorted(suspects)


def _kill(pool: ProcessPoolExecutor) -> None:
    """Tear a pool down without waiting for running tasks (which may never finish)."""
    processes: dict[int, Any] = dict(getattr(pool, "_processes", None) or {})
    for process in processes.values():
        if process.is_alive():
            process.terminate()
    pool.shutdown(wait=True, cancel_futures=True)


# --------------------------------------------------------------------------- summary


def _histogram(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def summarize(results: Sequence[CallResult]) -> BatchSummary:
    digest = hashlib.sha256(BATCH_DOMAIN.encode("ascii") + b"\x00")
    for result in results:
        digest.update(canonical_json_bytes(result.digest_fields()) + b"\n")
    return BatchSummary(
        calls=len(results),
        events=sum(r.events for r in results),
        outcomes=_histogram(r.outcome.value for r in results),
        actions=_histogram(r.action.value for r in results if r.action is not None),
        final_states=_histogram(r.final_state for r in results if r.final_state is not None),
        violations=_histogram(v for r in results for v in r.violations),
        calls_with_violations=sum(1 for r in results if r.violations),
        engine_faults=sum(r.faults for r in results),
        ledgers_verified=sum(1 for r in results if r.ledger_verified),
        digest=digest.hexdigest(),
    )


def iter_jsonl(path: Path) -> Iterator[bytes]:
    with path.open("rb") as handle:
        yield from handle
