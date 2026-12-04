"""Deterministic compliance report over a batch run.

Rolls per-call results up by invariant, category, severity, remediation, final FSM state
and regulatory citation (``regulatory_basis`` of each rule in the policy), and states
the cryptographic standing of the batch: every call's ``head_hash`` and ``merkle_root``,
how many ledgers verified, and the ``BatchSummary.digest``.

When the run exported its ledgers, they are reloaded and re-verified here, and every
VIOLATION record is matched against the call's findings, so the report is checked
against the audit trail rather than only trusting the runner.

The report holds no utterance text, tool arguments or descriptions; only identifiers,
counts, enumerations and hashes. Call ids are opaque by contract (CLAUDE.md), and can
additionally be pseudonymised. The same run and policy always give the same bytes:
nothing here reads a clock or depends on the worker count.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

from src.core.audit_chain import AuditChainError, AuditLedger
from src.core.canonical import canonical_json_bytes, sha256_hex
from src.core.models import AuditRecordType, InvariantCategory, RemediationAction, Severity
from src.core.policy import PolicyBundle
from src.engine.batch_runner import BatchRun, CallOutcome, CallResult

REPORT_VERSION = "1.0"
_PSEUDONYM_DOMAIN = b"yubi.report.call.v1\x00"


def _ordered(counter: Counter[str], order: Sequence[str]) -> dict[str, int]:
    """Counts in a fixed enumeration order, zeros included."""
    return {key: counter.get(key, 0) for key in order}


def _call_ref(call_id: str, pseudonymize: bool) -> str:
    if not pseudonymize:
        return call_id
    return "call-" + hashlib.sha256(_PSEUDONYM_DOMAIN + call_id.encode("utf-8")).hexdigest()[:16]


def _ledger_check(result: CallResult, policy: PolicyBundle) -> str:
    """``verified`` / ``mismatch`` / ``broken`` against the exported ledger, or ``absent``."""
    if result.ledger is None:
        return "absent"
    try:
        ledger = AuditLedger.from_jsonl(
            result.ledger, call_id=result.call_id, policy_version_hash=policy.version_hash
        )
    except (AuditChainError, ValueError):
        return "broken"
    recorded = tuple(
        (
            str(r.payload["invariant_id"]),
            str(r.payload["severity"]),
            str(r.payload["remediation_action"]),
        )
        for r in ledger.records
        if r.record_type is AuditRecordType.VIOLATION
    )
    checkpoint = ledger.checkpoint()
    agrees = (
        recorded == result.findings
        and checkpoint.head_hash == result.head_hash
        and checkpoint.merkle_root == result.merkle_root
    )
    return "verified" if agrees else "mismatch"


def build_report(
    run: BatchRun, policy: PolicyBundle, *, pseudonymize_call_ids: bool = False
) -> dict[str, Any]:
    config = policy.config
    titles = {r.id: r.title for r in config.regulatory_references}
    specs = {r.invariant_id: r for r in config.rules}

    by_invariant: Counter[str] = Counter()
    calls_by_invariant: Counter[str] = Counter()
    severities: Counter[str] = Counter()
    remediations: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    calls_by_category: Counter[str] = Counter()
    by_reference: Counter[str] = Counter()
    calls_by_reference: Counter[str] = Counter()
    states: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    ledger_checks: Counter[str] = Counter()
    integrity: list[dict[str, Any]] = []
    unknown: set[str] = set()

    for result in run.results:
        invariants, categories, references = set(), set(), set()
        for invariant_id, severity, remediation in result.findings:
            spec = specs.get(invariant_id)
            if spec is None:  # cannot happen for a run on this policy; never guess
                unknown.add(invariant_id)
                continue
            by_invariant[invariant_id] += 1
            severities[severity] += 1
            remediations[remediation] += 1
            by_category[spec.category.value] += 1
            for reference in spec.regulatory_basis:
                by_reference[reference] += 1
                references.add(reference)
            invariants.add(invariant_id)
            categories.add(spec.category.value)
        calls_by_invariant.update(invariants)
        calls_by_category.update(categories)
        calls_by_reference.update(references)
        states[result.final_state or "NONE"] += 1
        actions[result.action.value if result.action else "NONE"] += 1
        check = _ledger_check(result, policy)
        ledger_checks[check] += 1
        integrity.append(
            {
                "call": _call_ref(result.call_id, pseudonymize_call_ids),
                "outcome": result.outcome.value,
                "head_hash": result.head_hash,
                "merkle_root": result.merkle_root,
                "ledger_verified": result.ledger_verified,
                "ledger_check": check,
            }
        )
    if unknown:
        raise ValueError(f"run contains invariants the policy does not declare: {sorted(unknown)}")

    calls = len(run.results)
    clean = sum(1 for r in run.results if not r.findings and r.outcome is CallOutcome.COMPLETED)
    summary = run.summary
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "policy": {
            "policy_id": config.policy_id,
            "version": config.version,
            "jurisdiction": config.jurisdiction,
            "version_hash": policy.version_hash,
        },
        "batch": {
            "calls": calls,
            "events": summary.events,
            "outcomes": summary.outcomes,
            "engine_faults": summary.engine_faults,
            "digest": summary.digest,
        },
        "verification": {
            "ledgers_verified": summary.ledgers_verified,
            "all_ledgers_verified": summary.ledgers_verified == calls,
            "ledger_cross_checks": dict(sorted(ledger_checks.items())),
        },
        "totals": {
            "violations": sum(by_invariant.values()),
            "calls_with_violations": summary.calls_with_violations,
            "compliant_calls": clean,
            "compliance_rate_permille": (1000 * clean) // calls if calls else 1000,
        },
        "by_category": {
            c.value: {"violations": by_category[c.value], "calls": calls_by_category[c.value]}
            for c in InvariantCategory
        },
        "by_severity": _ordered(severities, [s.value for s in Severity]),
        "by_remediation": _ordered(remediations, [a.value for a in RemediationAction]),
        "final_states": dict(sorted(states.items())),
        "call_actions": dict(sorted(actions.items())),
        "regulatory": {
            ref: {
                "title": titles[ref],
                "violations": by_reference[ref],
                "calls": calls_by_reference[ref],
                "invariants": sorted(i for i in by_invariant if ref in specs[i].regulatory_basis),
            }
            for ref in sorted(titles)
        },
        "invariants": [
            {
                "invariant_id": invariant_id,
                "title": specs[invariant_id].title,
                "category": specs[invariant_id].category.value,
                "enforcement": specs[invariant_id].enforcement.value,
                "regulatory_basis": list(specs[invariant_id].regulatory_basis),
                "violations": count,
                "calls": calls_by_invariant[invariant_id],
            }
            for invariant_id, count in sorted(by_invariant.items())
        ],
        "integrity": integrity,
    }
    report["report_digest"] = sha256_hex(canonical_json_bytes(report))
    return report


def report_json(report: dict[str, Any]) -> bytes:
    """Canonical JSON: sorted keys, no whitespace, UTF-8."""
    return canonical_json_bytes(report) + b"\n"


def report_markdown(report: dict[str, Any], *, max_integrity_rows: int = 20) -> str:
    policy, batch, verification = report["policy"], report["batch"], report["verification"]
    totals = report["totals"]
    rate = totals["compliance_rate_permille"]
    lines = [
        "# Compliance report",
        "",
        f"Policy `{policy['policy_id']}` v{policy['version']} ({policy['jurisdiction']}), "
        f"hash `{policy['version_hash']}`.",
        "",
        "## Summary",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Calls | {batch['calls']} |",
        f"| Events | {batch['events']} |",
        f"| Compliant calls | {totals['compliant_calls']} ({rate // 10}.{rate % 10}%) |",
        f"| Calls with violations | {totals['calls_with_violations']} |",
        f"| Violations | {totals['violations']} |",
        f"| Engine faults | {batch['engine_faults']} |",
        f"| Ledgers verified | {verification['ledgers_verified']} of {batch['calls']} |",
        f"| Batch digest | `{batch['digest']}` |",
        f"| Report digest | `{report['report_digest']}` |",
        "",
        "## By regulatory basis",
        "",
        "| Reference | Title | Violations | Calls | Invariants |",
        "|---|---|---|---|---|",
    ]
    for ref, row in report["regulatory"].items():
        invariants = ", ".join(row["invariants"]) or "-"
        lines.append(
            f"| {ref} | {row['title']} | {row['violations']} | {row['calls']} | {invariants} |"
        )
    lines += ["", "## By category", "", "| Category | Violations | Calls |", "|---|---|---|"]
    lines += [
        f"| {name} | {row['violations']} | {row['calls']} |"
        for name, row in report["by_category"].items()
    ]
    for title, key in (
        ("By severity", "by_severity"),
        ("By remediation", "by_remediation"),
        ("Final FSM state", "final_states"),
    ):
        lines += ["", f"## {title}", "", "| Value | Count |", "|---|---|"]
        lines += [f"| {name} | {count} |" for name, count in report[key].items()]
    lines += [
        "",
        "## Invariants raised",
        "",
        "| Invariant | Title | Enforcement | Basis | Violations | Calls |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {row['invariant_id']} | {row['title']} | {row['enforcement']} | "
        f"{', '.join(row['regulatory_basis']) or '-'} | {row['violations']} | {row['calls']} |"
        for row in report["invariants"]
    ]
    flagged = [
        row
        for row in report["integrity"]
        if row["outcome"] != CallOutcome.COMPLETED.value
        or not row["ledger_verified"]
        or row["ledger_check"] in ("mismatch", "broken")
    ]
    lines += [
        "",
        "## Ledger integrity",
        "",
        f"Cross-checks against exported ledgers: {verification['ledger_cross_checks']}.",
        "",
    ]
    if not flagged:
        lines.append("Every call completed and its ledger verified.")
    else:
        lines += ["| Call | Outcome | Verified | Cross-check |", "|---|---|---|---|"]
        lines += [
            f"| {row['call']} | {row['outcome']} | {row['ledger_verified']} | "
            f"{row['ledger_check']} |"
            for row in flagged[:max_integrity_rows]
        ]
        if len(flagged) > max_integrity_rows:
            lines.append(f"\n{len(flagged) - max_integrity_rows} more in the JSON report.")
    return "\n".join(lines) + "\n"
