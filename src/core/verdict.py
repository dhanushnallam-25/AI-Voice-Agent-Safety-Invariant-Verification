"""The verdict lattice: ordering, merging and monotone escalation of findings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.core.canonical import canonical_json_bytes
from src.core.models import (
    FrozenModel,
    InvariantId,
    InvariantViolation,
    RemediationAction,
    Severity,
)

#: Weakest to strongest. The strongest action present in a turn wins.
REMEDIATION_PRECEDENCE: tuple[RemediationAction, ...] = (
    RemediationAction.LOG_ONLY,
    RemediationAction.WARN_AGENT,
    RemediationAction.REDACT,
    RemediationAction.BLOCK_TOOL_CALL,
    RemediationAction.ESCALATE_TO_HUMAN,
    RemediationAction.TERMINATE_CALL,
)
SEVERITY_PRECEDENCE: tuple[Severity, ...] = (
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
    Severity.CRITICAL,
)


def remediation_rank(action: RemediationAction) -> int:
    return REMEDIATION_PRECEDENCE.index(action)


def severity_rank(severity: Severity) -> int:
    return SEVERITY_PRECEDENCE.index(severity)


def _sort_key(violation: InvariantViolation) -> tuple[int, str, str, bytes]:
    return (
        violation.turn_index,
        violation.invariant_id,
        violation.cryptographic_evidence_hash,
        canonical_json_bytes(violation),  # total order even when the first three tie
    )


def sort_violations(violations: Iterable[InvariantViolation]) -> tuple[InvariantViolation, ...]:
    return tuple(sorted(violations, key=_sort_key))


def winning_action(violations: Iterable[InvariantViolation]) -> RemediationAction | None:
    return max((v.remediation_action for v in violations), key=remediation_rank, default=None)


class Escalation(FrozenModel):
    """An advisory request to strengthen existing findings. It cannot weaken or remove one."""

    invariant_id: InvariantId
    severity: Severity
    remediation_action: RemediationAction


def apply_escalations(
    violations: Sequence[InvariantViolation], escalations: Iterable[Escalation]
) -> tuple[InvariantViolation, ...]:
    """Raise each targeted violation to the maximum of its own and all requested levels.

    The result does not depend on the order of the escalations: maxima are taken first and
    the CRITICAL floor is applied once, to the combined outcome.
    """
    requested = tuple(escalations)
    present = {v.invariant_id for v in violations}
    absent = sorted({e.invariant_id for e in requested} - present)
    if absent:
        raise ValueError(f"escalation targets absent findings {absent}")
    result: list[InvariantViolation] = []
    for violation in violations:
        matching = [e for e in requested if e.invariant_id == violation.invariant_id]
        if not matching:
            result.append(violation)
            continue
        severity = max([violation.severity, *(e.severity for e in matching)], key=severity_rank)
        action = max(
            [violation.remediation_action, *(e.remediation_action for e in matching)],
            key=remediation_rank,
        )
        if severity is Severity.CRITICAL and remediation_rank(action) < remediation_rank(
            RemediationAction.REDACT
        ):
            action = RemediationAction.ESCALATE_TO_HUMAN
        result.append(
            violation.model_copy(update={"severity": severity, "remediation_action": action})
        )
    return tuple(result)
