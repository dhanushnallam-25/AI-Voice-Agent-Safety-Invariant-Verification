"""Property-based tests of the verdict lattice's monotonicity and order independence."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from src.core.models import InvariantCategory, InvariantViolation, RemediationAction, Severity
from src.core.verdict import (
    Escalation,
    apply_escalations,
    remediation_rank,
    severity_rank,
    sort_violations,
    winning_action,
)

SETTINGS = settings(derandomize=True, deadline=None, max_examples=150)
PASSIVE = (RemediationAction.LOG_ONLY, RemediationAction.WARN_AGENT)


@st.composite
def violations(draw: st.DrawFn) -> InvariantViolation:
    number = draw(st.integers(1, 100))
    severity = draw(st.sampled_from(list(Severity)))
    actions = [
        a for a in RemediationAction if severity is not Severity.CRITICAL or a not in PASSIVE
    ]
    return InvariantViolation(
        call_id="c",
        invariant_id=f"INV-{number:03d}",
        category=list(InvariantCategory)[(number - 1) // 10],
        severity=severity,
        turn_index=draw(st.integers(0, 3)),
        cryptographic_evidence_hash=draw(st.sampled_from(["a" * 64, "b" * 64])),
        remediation_action=draw(st.sampled_from(actions)),
        description=draw(st.sampled_from(["x", "y"])),
    )


@SETTINGS
@given(st.lists(violations(), max_size=8), st.randoms(use_true_random=False))
def test_sorting_and_winner_ignore_input_order(
    items: list[InvariantViolation], rng: object
) -> None:
    shuffled = list(items)
    rng.shuffle(shuffled)  # type: ignore[attr-defined]
    assert sort_violations(items) == sort_violations(shuffled)
    assert winning_action(items) == winning_action(shuffled)


@SETTINGS
@given(st.lists(violations(), min_size=1, max_size=6), st.data())
def test_escalation_never_removes_or_weakens(
    items: list[InvariantViolation], data: st.DataObject
) -> None:
    escalations = data.draw(
        st.lists(
            st.builds(
                Escalation,
                invariant_id=st.sampled_from([v.invariant_id for v in items]),
                severity=st.sampled_from(list(Severity)),
                remediation_action=st.sampled_from(list(RemediationAction)),
            ),
            max_size=5,
        )
    )
    result = apply_escalations(items, escalations)
    assert len(result) == len(items)
    for before, after in zip(items, result, strict=True):
        assert after.invariant_id == before.invariant_id
        assert severity_rank(after.severity) >= severity_rank(before.severity)
        assert remediation_rank(after.remediation_action) >= remediation_rank(
            before.remediation_action
        )
    assert result == apply_escalations(items, list(reversed(escalations)))
