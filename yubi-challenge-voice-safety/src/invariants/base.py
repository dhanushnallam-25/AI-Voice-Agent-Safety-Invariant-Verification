"""Public surface for rule authors.

``InvariantSpec``, ``EnforcementMode`` and ``EvaluationContext`` are defined in ``core``
(which must not import this package) and re-exported here.

Writing an invariant::

    class AmountCap(InvariantEvaluator):
        applies_to = frozenset({"tool_call"})

        def check(self, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
            ...
            return (self.violation(context, "amount exceeds the cap"),)

    registry.register(AmountCap(registry.spec_for("INV-041")))
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, final

from src.core.contracts import (
    PII_TAG,
    Advisor,
    EvaluationContext,
    Event,
    PiiFinding,
    SessionHistory,
    Signal,
    SignalExtractor,
)
from src.core.models import (
    CallEvent,
    EnforcementMode,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
    compute_evidence_hash,
)
from src.core.policy_schema import InvariantSpec
from src.core.verdict import Escalation, remediation_rank, severity_rank

ALL_EVENT_TYPES: frozenset[str] = frozenset({"utterance", "tool_call"})
ALL_SPEAKERS: frozenset[SpeakerRole] = frozenset(SpeakerRole)


class EvaluatorContractError(RuntimeError):
    """An evaluator produced output its specification forbids. Treated as an engine fault."""


class InvariantEvaluator(ABC):
    """Base class of one invariant. Implement ``check`` as a pure function of the context."""

    applies_to: ClassVar[frozenset[str]] = ALL_EVENT_TYPES
    speakers: frozenset[SpeakerRole] = ALL_SPEAKERS
    """Utterances by any other speaker are not checked."""
    trigger_tags: frozenset[str] | None = None
    """When set, an utterance is checked only if one of these tags is active on it.

    A trigger is a performance contract: it must be a necessary condition of every finding
    the rule can return for an utterance. ``tests/invariants`` verifies that removing the
    triggers never changes a ledger.
    """

    def __init__(self, spec: InvariantSpec) -> None:
        self._spec = spec

    @property
    def spec(self) -> InvariantSpec:
        return self._spec

    @property
    def component_id(self) -> str:
        return self._spec.invariant_id

    @abstractmethod
    def check(self, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
        """Return the violations the current event causes; empty means compliant."""

    @final
    def evaluate(self, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
        """Run ``check`` and enforce that output never falls below the specification."""
        event = context.current_event
        if event.event_type not in self.applies_to:
            return ()
        if isinstance(event, CallEvent) and not self.wants(event.speaker, context.active_tags):
            return ()
        result = self.check(context)
        if type(result) is not tuple:
            raise EvaluatorContractError(f"{self.component_id}: check must return a tuple")
        for item in result:
            self._enforce(context, item)
        return result

    def wants(self, speaker: SpeakerRole, active_tags: frozenset[str]) -> bool:
        """Whether an utterance by ``speaker`` with ``active_tags`` needs checking."""
        if speaker not in self.speakers:
            return False
        return self.trigger_tags is None or not self.trigger_tags.isdisjoint(active_tags)

    def _enforce(self, context: EvaluationContext, item: InvariantViolation) -> None:
        spec = self._spec
        problems = (
            (item.invariant_id != spec.invariant_id, "foreign invariant_id"),
            (item.category is not spec.category, "wrong category"),
            (item.call_id != context.current_event.call_id, "foreign call_id"),
            (item.turn_index > context.current_event.turn_index, "turn_index in the future"),
            (
                severity_rank(item.severity) < severity_rank(spec.default_severity),
                "severity below the declared floor",
            ),
            (
                remediation_rank(item.remediation_action)
                < remediation_rank(spec.default_remediation),
                "remediation below the declared floor",
            ),
        )
        for failed, reason in problems:
            if failed:
                raise EvaluatorContractError(f"{spec.invariant_id}: {reason}")

    def violation(
        self,
        context: EvaluationContext,
        description: str,
        *,
        evidence: Sequence[Event] | None = None,
        severity: Severity | None = None,
        remediation: RemediationAction | None = None,
    ) -> InvariantViolation:
        """Build a violation from the spec. Evidence defaults to the current event."""
        events = tuple(evidence) if evidence is not None else (context.current_event,)
        return InvariantViolation(
            call_id=context.current_event.call_id,
            invariant_id=self._spec.invariant_id,
            category=self._spec.category,
            severity=severity or self._spec.default_severity,
            turn_index=context.current_event.turn_index,
            cryptographic_evidence_hash=compute_evidence_hash(events),
            remediation_action=remediation or self._spec.default_remediation,
            description=description,
        )


__all__ = [
    "ALL_EVENT_TYPES",
    "ALL_SPEAKERS",
    "PII_TAG",
    "Advisor",
    "EnforcementMode",
    "Escalation",
    "EvaluationContext",
    "EvaluatorContractError",
    "Event",
    "InvariantEvaluator",
    "InvariantSpec",
    "PiiFinding",
    "SessionHistory",
    "Signal",
    "SignalExtractor",
]
