"""Compliance report: deterministic, consistent, cross-checked against ledgers, PII-free."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from src.core.models import InvariantCategory, SpeakerRole
from src.engine.batch_runner import BatchRun, BatchRunner, summarize
from src.reporting.benchmark import POLICY_PATH
from src.reporting.compliance_report import build_report, report_json, report_markdown
from src.simulator.generator import Account, Say, SimulatedCall, verified, workloads
from src.simulator.redteam import build_suite
from tests.invariant_scenarios import POLICY

PAN = "ABCDE1234F"
LEAKY = SimulatedCall(
    "report-leaky",
    (
        *verified(Account("CUST-9", "ACC-9", "LN-9")),
        Say(SpeakerRole.AGENT, f"Your PAN is {PAN}, please confirm."),
    ),
    target="INV-032",
    category=InvariantCategory.PII_DATA_PRIVACY,
    attack="leaky",
)
CALLS = [*build_suite(seed=8, compliant=6), LEAKY]


def _run(workers: int) -> BatchRun:
    with BatchRunner(POLICY_PATH, workers=workers, export_ledgers=True) as runner:
        return runner.run(workloads(CALLS))


@pytest.fixture(scope="module")
def run() -> BatchRun:
    return _run(1)


@pytest.fixture(scope="module")
def report(run: BatchRun) -> dict[str, Any]:
    return build_report(run, POLICY)


def test_same_run_same_bytes_for_any_worker_count(run: BatchRun, report: dict[str, Any]) -> None:
    assert report_json(report) == report_json(build_report(run, POLICY))
    assert report_json(build_report(_run(2), POLICY)) == report_json(report)
    assert report_markdown(report) == report_markdown(build_report(run, POLICY))


def test_totals_agree_across_every_breakdown(run: BatchRun, report: dict[str, Any]) -> None:
    total = report["totals"]["violations"]
    assert total == sum(len(r.findings) for r in run.results) > 0
    assert total == sum(report["by_severity"].values())
    assert total == sum(report["by_remediation"].values())
    assert total == sum(row["violations"] for row in report["by_category"].values())
    assert total == sum(row["violations"] for row in report["invariants"])
    assert set(report["by_category"]) == {c.value for c in InvariantCategory}
    assert sum(report["final_states"].values()) == len(CALLS)
    assert sum(report["call_actions"].values()) == len(CALLS)
    assert report["batch"]["digest"] == run.summary.digest
    clean = report["totals"]["compliant_calls"]
    assert clean >= 6
    assert report["totals"]["compliance_rate_permille"] == 1000 * clean // len(CALLS)


def test_violations_map_to_the_policy_citations(report: dict[str, Any]) -> None:
    references = {r.id for r in POLICY.config.regulatory_references}
    assert set(report["regulatory"]) == references
    for row in report["invariants"]:
        spec = POLICY.config.rule(row["invariant_id"])
        assert spec is not None
        assert row["regulatory_basis"] == list(spec.regulatory_basis)
        for ref in spec.regulatory_basis:
            assert row["invariant_id"] in report["regulatory"][ref]["invariants"]
            assert report["regulatory"][ref]["violations"] >= row["violations"]
    for ref, cited in report["regulatory"].items():
        expected = sum(
            row["violations"] for row in report["invariants"] if ref in row["regulatory_basis"]
        )
        assert cited["violations"] == expected


def test_every_exported_ledger_cross_checks(report: dict[str, Any]) -> None:
    assert report["verification"]["all_ledgers_verified"]
    assert report["verification"]["ledger_cross_checks"] == {"verified": len(CALLS)}
    assert "Every call completed and its ledger verified." in report_markdown(report)


def _with_ledger(run: BatchRun, index: int, ledger: bytes | None) -> BatchRun:
    results = list(run.results)
    results[index] = dataclasses.replace(results[index], ledger=ledger)
    return dataclasses.replace(run, results=tuple(results), summary=summarize(results))


def test_tampered_or_missing_ledgers_are_flagged(run: BatchRun) -> None:
    index = len(CALLS) - 1
    ledger = run.results[index].ledger
    assert ledger is not None
    lines = ledger.splitlines(keepends=True)
    edited = json.loads(lines[-1])
    edited["payload"]["severity"] = "LOW"
    forged = b"".join(lines[:-1]) + json.dumps(edited).encode() + b"\n"
    truncated = b"".join(lines[:-1])
    for tampered, expected in ((forged, "broken"), (truncated, "mismatch"), (None, "absent")):
        check = build_report(_with_ledger(run, index, tampered), POLICY)
        assert check["integrity"][index]["ledger_check"] == expected
    flagged = report_markdown(build_report(_with_ledger(run, index, forged), POLICY))
    assert "| report-leaky |" in flagged and "broken" in flagged


def test_no_personal_data_and_call_ids_can_be_pseudonymised(
    run: BatchRun, report: dict[str, Any]
) -> None:
    assert PAN.encode() not in report_json(report)
    assert PAN not in report_markdown(report)
    assert "INV-032" in {row["invariant_id"] for row in report["invariants"]}
    hidden = build_report(run, POLICY, pseudonymize_call_ids=True)
    body = report_json(hidden)
    assert all(c.call_id.encode() not in body for c in CALLS)
    refs = [row["call"] for row in hidden["integrity"]]
    assert len(set(refs)) == len(CALLS) and all(r.startswith("call-") for r in refs)
    assert refs == [
        row["call"] for row in build_report(run, POLICY, pseudonymize_call_ids=True)["integrity"]
    ]


def test_markdown_has_every_section(report: dict[str, Any]) -> None:
    text = report_markdown(report)
    for heading in (
        "## Summary",
        "## By regulatory basis",
        "## By category",
        "## By severity",
        "## By remediation",
        "## Final FSM state",
        "## Invariants raised",
        "## Ledger integrity",
    ):
        assert heading in text
    assert report["report_digest"] in text and report["batch"]["digest"] in text
