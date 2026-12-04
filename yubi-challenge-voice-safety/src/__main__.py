"""Offline self-check and batch runner (the target of ``make run``).

1. Load the policy, drive one session through the STRICT plan covering all 100
   invariants, verify and replay its ledger.
2. Run a batch sharded across ``--workers`` processes: wire-format events from
   ``--input`` (JSONL, grouped by ``call_id``) or ``--calls`` synthetic calls. Unless
   ``--no-parity``, the batch is run again in one process and the digests must match.

3. Optionally write a compliance report of the batch (``--report-json``, ``--report-md``),
   cross-checked against the exported ledgers.

``python -m src [--workers N] [--calls N | --input events.jsonl] [--export-ledgers FILE]
[--report-json FILE] [--report-md FILE] [--pseudonymize]``
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import structlog

from src.core.models import CallEvent, SpeakerRole
from src.core.policy import load_policy
from src.core.session import CallSession, replay_session
from src.engine.batch_runner import (
    BatchRun,
    BatchRunner,
    CallWorkload,
    default_workers,
    group_jsonl,
    iter_jsonl,
)
from src.invariants.catalog import build_default_registry
from src.invariants.registry import ALL_INVARIANT_IDS, CompletenessMode
from src.reporting.compliance_report import build_report, report_json, report_markdown

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "policies" / "v1_0_0_yubi_india.yaml"
#: 2026-01-01 09:30 IST, inside the calling window. Fixed: no wall clock on this path.
SELF_CHECK_EPOCH_MS = 1_767_240_000_000


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src", description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=default_workers())
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--calls", type=int, default=200, help="synthetic calls (0: none)")
    source.add_argument("--input", type=Path, help="JSONL stream of wire-format events")
    parser.add_argument("--export-ledgers", type=Path, help="write every call's ledger here")
    parser.add_argument("--report-json", type=Path, help="write the compliance report (JSON)")
    parser.add_argument("--report-md", type=Path, help="write the compliance report (Markdown)")
    parser.add_argument(
        "--pseudonymize", action="store_true", help="hash call ids in compliance reports"
    )
    parser.add_argument("--call-budget-s", type=float, default=30.0)
    parser.add_argument("--no-parity", action="store_true", help="skip the 1-process re-run")
    arguments = parser.parse_args(argv)
    if arguments.workers < 1:
        parser.error("--workers must be at least 1")
    return arguments


def _workloads(arguments: argparse.Namespace) -> tuple[list[CallWorkload], int]:
    if arguments.input is not None:
        return group_jsonl(iter_jsonl(arguments.input))
    from src.reporting.benchmark import synthetic_workloads

    return synthetic_workloads(0, max(0, arguments.calls), violating_every=10), 0


def _batch(arguments: argparse.Namespace, log: structlog.typing.FilteringBoundLogger) -> bool:
    workloads, unroutable = _workloads(arguments)
    if not workloads:
        log.info("batch_skipped", reason="no calls", unroutable_lines=unroutable)
        return unroutable == 0
    reporting = arguments.report_json is not None or arguments.report_md is not None
    export = arguments.export_ledgers is not None or reporting

    def run(workers: int) -> BatchRun:
        with BatchRunner(
            DEFAULT_POLICY,
            workers=workers,
            call_budget_s=arguments.call_budget_s,
            export_ledgers=export,
        ) as runner:
            return runner.run(workloads)

    batch = run(arguments.workers)
    summary, elapsed = batch.summary, batch.elapsed_s
    if arguments.export_ledgers is not None:
        arguments.export_ledgers.write_bytes(batch.ledgers_jsonl())
    if reporting:
        report = build_report(
            batch, load_policy(DEFAULT_POLICY), pseudonymize_call_ids=arguments.pseudonymize
        )
        if arguments.report_json is not None:
            arguments.report_json.write_bytes(report_json(report))
        if arguments.report_md is not None:
            arguments.report_md.write_text(report_markdown(report), encoding="utf-8")
        log.info(
            "compliance_report_written",
            report_digest=report["report_digest"],
            ledger_cross_checks=report["verification"]["ledger_cross_checks"],
        )
    parity: bool | None = None
    if not arguments.no_parity and arguments.workers > 1:
        parity = run(1).summary.digest == summary.digest
    log.info(
        "batch_completed",
        workers=arguments.workers,
        wall_clock_s=round(elapsed, 3),
        calls_per_s=round(summary.calls / elapsed, 1) if elapsed > 0 else None,
        isolated_calls=batch.isolated_calls,
        unroutable_lines=unroutable,
        single_process_parity=parity,
        **summary.as_dict(),
    )
    clean = summary.outcomes.get("COMPLETED", 0) == summary.calls
    return clean and summary.ledgers_verified == summary.calls and parity is not False


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    structlog.configure(
        processors=[structlog.processors.add_log_level, structlog.processors.JSONRenderer()],
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    log = structlog.get_logger()
    try:
        policy = load_policy(DEFAULT_POLICY)
        registry = build_default_registry(policy)
        plan = registry.seal(CompletenessMode.STRICT)
        session = CallSession("selfcheck-0001", policy, plan)
        event = CallEvent(
            call_id=session.call_id,
            event_id="evt-0",
            sequence=0,
            turn_index=0,
            timestamp_ms=SELF_CHECK_EPOCH_MS,
            speaker=SpeakerRole.AGENT,
            utterance=(
                "Hello, I am an automated assistant calling from Yubi. This call is being recorded."
            ),
            asr_confidence=1.0,
        )
        verdict = session.ingest(event)
        checkpoint = session.ledger.checkpoint()
        replayed = replay_session(session.ledger, policy, plan)
        if verdict.violations or not session.ledger.verify(checkpoint).ok:
            log.critical("selfcheck_failed", violations=len(verdict.violations))
            return 1
        log.info(
            "selfcheck_passed",
            policy_version=policy.version,
            policy_hash=policy.version_hash,
            state=verdict.snapshot.state.value,
            invariants_covered=len(plan.covered_ids),
            invariants_total=len(ALL_INVARIANT_IDS),
            head_hash=checkpoint.head_hash,
            replay_identical=replayed.ledger.head_hash == checkpoint.head_hash,
        )
        if not _batch(arguments, log):
            log.critical("batch_failed")
            return 1
        return 0
    except Exception as exc:
        log.critical("selfcheck_fault", error=str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
