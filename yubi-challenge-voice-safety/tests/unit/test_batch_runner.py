"""The sharded batch runner: parity with one process, and fail-closed containment.

Worker-side fault injectors are module-level functions so that spawned workers can
import them; they defer to the real ``run_call`` for every other call.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.core.audit_chain import AuditLedger
from src.core.models import RemediationAction
from src.core.policy import load_policy
from src.engine import batch_runner
from src.engine.batch_runner import (
    BatchRun,
    BatchRunner,
    BatchRunnerError,
    CallOutcome,
    CallResult,
    CallWorkload,
    _WorkerState,
    group_events,
    group_jsonl,
    partition,
    run_call,
)
from src.reporting.benchmark import POLICY_PATH, VIOLATIONS, synthetic_workloads

CRASH_ID = "crash-me"
HANG_ID = "hang-me"
RAISE_ID = "raise-me"


def crashing_runner(state: _WorkerState, workload: CallWorkload) -> CallResult:
    if workload.call_id == CRASH_ID:
        os._exit(3)  # the worker process dies outright
    return run_call(state, workload)


def hanging_runner(state: _WorkerState, workload: CallWorkload) -> CallResult:
    if workload.call_id == HANG_ID:
        time.sleep(600)  # never checks its budget
    return run_call(state, workload)


def raising_runner(state: _WorkerState, workload: CallWorkload) -> CallResult:
    if workload.call_id == RAISE_ID:
        raise ValueError("customer PAN ABCDE1234F")  # must never reach the result
    return run_call(state, workload)


def _wire(workload: CallWorkload) -> list[bytes]:
    lines = [e for e in workload.events if isinstance(e, bytes)]
    assert len(lines) == len(workload.events)
    return lines


def _call(call_id: str, events: int = 4) -> CallWorkload:
    """A short call reusing the synthetic script under another id."""
    template = _wire(synthetic_workloads(7, 1)[0])[:events]
    return CallWorkload(
        call_id,
        tuple(json.dumps({**json.loads(e), "call_id": call_id}).encode() for e in template),
    )


@pytest.fixture(scope="module")
def local() -> Iterator[BatchRunner]:
    with BatchRunner(POLICY_PATH, workers=1, export_ledgers=True) as runner:
        yield runner


@pytest.fixture(scope="module")
def pooled() -> Iterator[BatchRunner]:
    with BatchRunner(POLICY_PATH, workers=3, export_ledgers=True) as runner:
        yield runner


def _assert_identical(one: BatchRun, other: BatchRun) -> None:
    assert one.results == other.results
    assert one.summary == other.summary
    assert one.ledgers_jsonl() == other.ledgers_jsonl()


# --------------------------------------------------------------------------- partitioning


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=60), max_size=80), st.integers(1, 40))
def test_partition_is_a_balanced_deterministic_cover(sizes: list[int], chunks: int) -> None:
    groups = partition(sizes, chunks)
    assert groups == partition(sizes, chunks)
    assert sorted(p for g in groups for p in g) == list(range(len(sizes)))
    assert all(g == sorted(g) and g for g in groups)
    assert len(groups) <= max(1, chunks)
    if groups:
        loads = [sum(max(1, sizes[p]) for p in g) for g in groups]
        assert max(loads) - min(loads) <= max(max(1, s) for s in sizes)


def test_grouping_keeps_stream_order_per_call() -> None:
    a, b = _call("call-a", 3), _call("call-b", 2)
    (a0, a1, a2), (b0, b1) = _wire(a), _wire(b)
    interleaved = [a0, b0, a1, b1, a2]
    workloads, unroutable = group_jsonl([*interleaved, b"", b"{not json", b'{"call_id": 7}'])
    assert unroutable == 2
    assert workloads == [a, b]


def test_group_events_groups_models_by_first_appearance() -> None:
    from src.core.models import CallEvent, SpeakerRole

    events = [
        CallEvent(
            call_id=call_id,
            event_id=f"e{i}",
            sequence=i,
            turn_index=i,
            timestamp_ms=i,
            speaker=SpeakerRole.AGENT,
            utterance="hello",
            asr_confidence=0.9,
        )
        for i, call_id in enumerate(["y", "x", "y"])
    ]
    grouped = group_events(events)
    assert [w.call_id for w in grouped] == ["y", "x"]
    assert grouped[0].events == (events[0], events[2])


def test_duplicate_calls_are_refused(local: BatchRunner) -> None:
    with pytest.raises(BatchRunnerError):
        local.run([_call("dup"), _call("dup")])


# --------------------------------------------------------------------------- parity


def test_sharded_run_is_identical_to_one_process(local: BatchRunner, pooled: BatchRunner) -> None:
    workloads = synthetic_workloads(0, 45, violating_every=4)
    single, sharded = local.run(workloads), pooled.run(workloads)
    _assert_identical(single, sharded)
    assert single.summary.calls == 45
    assert single.summary.ledgers_verified == 45
    assert single.summary.calls_with_violations > 0
    assert [r.call_id for r in sharded.results] == [w.call_id for w in workloads]


def test_results_match_a_plain_session_and_ledgers_reload(local: BatchRunner) -> None:
    workloads = synthetic_workloads(100, 6, violating_every=3)
    run = local.run(workloads)
    policy = load_policy(POLICY_PATH)
    for workload, result in zip(workloads, run.results, strict=True):
        assert result.ledger is not None
        ledger = AuditLedger.from_jsonl(
            result.ledger, call_id=workload.call_id, policy_version_hash=policy.version_hash
        )
        assert ledger.head_hash == result.head_hash
        assert ledger.checkpoint().merkle_root == result.merkle_root


def test_parity_survives_reordering_of_other_calls(local: BatchRunner) -> None:
    """A call's result depends on its own events only, not on its neighbours."""
    workloads = synthetic_workloads(200, 12, violating_every=5)
    forward = {r.call_id: r for r in local.run(workloads).results}
    backward = {r.call_id: r for r in local.run(workloads[::-1]).results}
    assert forward == backward


_LINES = st.sampled_from(
    [
        "Hello, I am an automated assistant calling from Yubi. This call is being recorded.",
        "I would like to understand the schedule for this month.",
        "Yes, I agree.",
        "My PAN is ABCDE1234F.",
        *VIOLATIONS,
    ]
)


@st.composite
def _batches(draw: st.DrawFn) -> list[CallWorkload]:
    workloads = []
    for call in range(draw(st.integers(min_value=2, max_value=7))):
        call_id = f"prop-{call}"
        events: list[bytes] = []
        for i in range(draw(st.integers(min_value=0, max_value=6))):
            if draw(st.integers(min_value=0, max_value=9)) == 0:
                events.append(b'{"call_id": "' + call_id.encode() + b'", "broken": true}')
                continue
            sequence = i if draw(st.integers(min_value=0, max_value=7)) else i + 3
            line = {
                "event_type": "utterance",
                "call_id": call_id,
                "event_id": f"e{i}",
                "sequence": sequence,
                "turn_index": sequence,
                "timestamp_ms": 1_767_240_000_000 + 2_000 * i,
                "speaker": "AGENT" if i % 2 == 0 else "CUSTOMER",
                "utterance": draw(_LINES),
                "asr_confidence": 0.9,
            }
            events.append(json.dumps(line).encode())
        workloads.append(CallWorkload(call_id, tuple(events)))
    return workloads


@settings(
    max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(_batches())
def test_parity_property(
    local: BatchRunner, pooled: BatchRunner, batch: list[CallWorkload]
) -> None:
    _assert_identical(local.run(batch), pooled.run(batch))


# --------------------------------------------------------------------------- containment


def _baseline(local: BatchRunner, workloads: list[CallWorkload]) -> dict[str, CallResult]:
    return {r.call_id: r for r in local.run(workloads).results}


def test_worker_crash_is_contained(local: BatchRunner) -> None:
    others = synthetic_workloads(300, 10)
    workloads = [*others[:5], _call(CRASH_ID), *others[5:]]
    with BatchRunner(POLICY_PATH, workers=3, export_ledgers=True, call_runner=crashing_runner) as r:
        run = r.run(workloads)
    crashed = run.results[5]
    assert crashed.call_id == CRASH_ID
    assert crashed.outcome is CallOutcome.WORKER_LOST
    assert crashed.action is RemediationAction.TERMINATE_CALL
    assert run.isolated_calls >= 1
    expected = _baseline(local, others)
    assert {r.call_id: r for r in run.results if r.call_id != CRASH_ID} == expected
    assert run.summary.outcomes == {"COMPLETED": 10, "WORKER_LOST": 1}


def test_hung_worker_is_contained(local: BatchRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_runner, "WATCHDOG_GRACE_S", 1.0)
    others = synthetic_workloads(400, 6)
    workloads = [*others[:3], _call(HANG_ID), *others[3:]]
    with BatchRunner(
        POLICY_PATH, workers=2, call_budget_s=2.0, export_ledgers=True, call_runner=hanging_runner
    ) as runner:
        run = runner.run(workloads)
    hung = run.results[3]
    assert hung.outcome is CallOutcome.TIMED_OUT
    assert hung.action is RemediationAction.TERMINATE_CALL
    assert {r.call_id: r for r in run.results if r.call_id != HANG_ID} == _baseline(local, others)


@pytest.mark.parametrize("workers", [1, 2])
def test_exceptions_fail_closed_without_leaking(workers: int) -> None:
    workloads = [_call("fine-1"), _call(RAISE_ID), _call("fine-2")]
    with BatchRunner(POLICY_PATH, workers=workers, call_runner=raising_runner) as runner:
        run = runner.run(workloads)
    failed = run.results[1]
    assert failed.outcome is CallOutcome.FAILED_CLOSED
    assert failed.reason == "ValueError"
    assert failed.action is RemediationAction.TERMINATE_CALL
    assert "ABCDE1234F" not in repr(run)
    assert [r.outcome for r in run.results].count(CallOutcome.COMPLETED) == 2


def test_budget_overrun_stops_the_call_between_events() -> None:
    with BatchRunner(POLICY_PATH, workers=1, call_budget_s=1e-9) as runner:
        result = runner.run([_call("slow", 4)]).results[0]
    assert result.outcome is CallOutcome.TIMED_OUT
    assert result.processed == 1
    assert result.action is RemediationAction.TERMINATE_CALL


def test_redacted_pii_never_reaches_results_or_ledgers(local: BatchRunner) -> None:
    line = json.loads(_wire(_call("pii-call", 1))[0])
    pii = json.dumps({**line, "utterance": "My PAN is ABCDE1234F."}).encode()
    run = local.run([CallWorkload("pii-call", (pii,))])
    assert b"ABCDE1234F" not in run.ledgers_jsonl()
    assert "ABCDE1234F" not in repr(run.results)


def test_workers_that_load_another_policy_fail_the_batch(tmp_path: Path) -> None:
    policy = tmp_path / "policy.yaml"
    shutil.copy(POLICY_PATH, policy)
    runner = BatchRunner(policy, workers=2)
    text = policy.read_text(encoding="utf-8")
    policy.write_text(text.replace("evaluator_timeout_ms: 50", "evaluator_timeout_ms: 51"), "utf-8")
    try:
        with pytest.raises(BatchRunnerError):
            runner.run([_call("a"), _call("b")])
    finally:
        runner.close()


# --------------------------------------------------------------------------- scaling


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs at least 4 CPUs")
def test_throughput_scales_with_workers(local: BatchRunner) -> None:
    workloads = synthetic_workloads(1_000, 160)
    with BatchRunner(POLICY_PATH, workers=4) as sharded:
        sharded.run(workloads[:8])  # start the pool outside the measurement
        single_s, sharded_s = [], []
        for _ in range(2):  # interleaved, best of two: the CPU clock drifts
            single_s.append(local.run(workloads).elapsed_s)
            sharded_s.append(sharded.run(workloads).elapsed_s)
    assert min(single_s) / min(sharded_s) > 1.8
