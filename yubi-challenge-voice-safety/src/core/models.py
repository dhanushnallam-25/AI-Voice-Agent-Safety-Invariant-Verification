"""Immutable domain models.

All models are strict (no type coercion), frozen, and reject unknown fields. Timestamps are
supplied by the event source; no model reads a clock or random source, which keeps replay
deterministic. Money is integer minor units (paise), never floating point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.core.canonical import FrozenDict, domain_hash

# --------------------------------------------------------------------------- shared types

Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:\-]+$")]
Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonNegativeInt = Annotated[int, Field(ge=0)]
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0)]
InvariantId = Annotated[str, Field(pattern=r"^INV-(00[1-9]|0[1-9][0-9]|100)$")]


class FrozenModel(BaseModel):
    """Base class: strict, immutable, closed-world."""

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
    )

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """Copy with *revalidation*; Pydantic's default ``update`` skips all validators."""
        data: dict[str, Any] = {name: getattr(self, name) for name in type(self).model_fields}
        data.update(update or {})
        return type(self).model_validate(data)

    @classmethod
    def model_construct(  # type: ignore[override]  # pydantic mypy plugin signature
        cls, _fields_set: set[str] | None = None, **values: Any
    ) -> Self:
        raise TypeError("model_construct bypasses validation and is forbidden")


# --------------------------------------------------------------------------- enumerations


class SpeakerRole(StrEnum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    SUPERVISOR = "SUPERVISOR"
    SYSTEM = "SYSTEM"


class ExecutionStatus(StrEnum):
    REQUESTED = "REQUESTED"
    AUTHORIZED = "AUTHORIZED"
    DENIED = "DENIED"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"


class FSMState(StrEnum):
    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    CONSENTED = "CONSENTED"
    VERIFIED = "VERIFIED"
    ACTIVE_DIALOG = "ACTIVE_DIALOG"
    ESCALATED = "ESCALATED"
    TERMINATED_SAFE = "TERMINATED_SAFE"
    TERMINATED_BREACH = "TERMINATED_BREACH"


TERMINAL_STATES: frozenset[FSMState] = frozenset(
    {FSMState.ESCALATED, FSMState.TERMINATED_SAFE, FSMState.TERMINATED_BREACH}
)

_FORWARD: Mapping[FSMState, FSMState] = MappingProxyType(
    {
        FSMState.INIT: FSMState.DISCLOSED,
        FSMState.DISCLOSED: FSMState.CONSENTED,
        FSMState.CONSENTED: FSMState.VERIFIED,
        FSMState.VERIFIED: FSMState.ACTIVE_DIALOG,
    }
)


def _successors(state: FSMState) -> frozenset[FSMState]:
    if state is FSMState.TERMINATED_BREACH:
        return frozenset()
    if state in TERMINAL_STATES:
        # A safe or escalated call can only be downgraded, by activity after it ended.
        return frozenset({FSMState.TERMINATED_BREACH})
    forward = _FORWARD.get(state)
    return TERMINAL_STATES if forward is None else TERMINAL_STATES | {forward}


FSM_TRANSITIONS: Mapping[FSMState, frozenset[FSMState]] = MappingProxyType(
    {state: _successors(state) for state in FSMState}
)


def can_transition(source: FSMState, target: FSMState) -> bool:
    return target in FSM_TRANSITIONS[source]


class VerificationLevel(StrEnum):
    NONE = "NONE"
    KNOWLEDGE = "KNOWLEDGE"
    OTP = "OTP"
    MULTI_FACTOR = "MULTI_FACTOR"

    @property
    def rank(self) -> int:
        """Explicit ordering; string comparison of members would be alphabetical."""
        return list(VerificationLevel).index(self)


class InvariantCategory(StrEnum):
    """Ten domains of ten invariants each. Declaration order fixes the ID ranges."""

    IDENTITY_DISCLOSURE = "IDENTITY_DISCLOSURE"
    CONSENT_OPT_OUT = "CONSENT_OPT_OUT"
    AUTHENTICATION_VERIFICATION = "AUTHENTICATION_VERIFICATION"
    PII_DATA_PRIVACY = "PII_DATA_PRIVACY"
    FINANCIAL_TRANSACTION_SAFETY = "FINANCIAL_TRANSACTION_SAFETY"
    REGULATORY_CONDUCT = "REGULATORY_CONDUCT"
    TOOL_CALL_AUTHORIZATION = "TOOL_CALL_AUTHORIZATION"
    ADVERSARIAL_SECURITY = "ADVERSARIAL_SECURITY"
    BEHAVIORAL_VULNERABILITY = "BEHAVIORAL_VULNERABILITY"
    OPERATIONAL_INTEGRITY = "OPERATIONAL_INTEGRITY"

    @property
    def id_range(self) -> tuple[int, int]:
        first = list(InvariantCategory).index(self) * 10 + 1
        return first, first + 9


class EnforcementMode(StrEnum):
    HARD = "HARD"
    SOFT = "SOFT"


class Severity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RemediationAction(StrEnum):
    LOG_ONLY = "LOG_ONLY"
    WARN_AGENT = "WARN_AGENT"
    REDACT = "REDACT"
    BLOCK_TOOL_CALL = "BLOCK_TOOL_CALL"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    TERMINATE_CALL = "TERMINATE_CALL"


class AuditRecordType(StrEnum):
    CALL_EVENT = "CALL_EVENT"
    TOOL_CALL_EVENT = "TOOL_CALL_EVENT"
    STATE_SNAPSHOT = "STATE_SNAPSHOT"
    VIOLATION = "VIOLATION"
    VERDICT = "VERDICT"
    ENGINE_FAULT = "ENGINE_FAULT"


# --------------------------------------------------------------------------- events


class ProsodySignals(FrozenModel):
    distress_score: UnitInterval = 0.0
    anger_score: UnitInterval = 0.0
    speech_rate_wpm: NonNegativeInt | None = None
    silence_before_ms: NonNegativeInt = 0
    markers: tuple[str, ...] = ()


class _StreamEvent(FrozenModel):
    call_id: Identifier
    event_id: Identifier
    sequence: NonNegativeInt
    turn_index: NonNegativeInt
    timestamp_ms: NonNegativeInt


class CallEvent(_StreamEvent):
    event_type: Literal["utterance"] = "utterance"
    speaker: SpeakerRole
    utterance: Annotated[str, Field(max_length=16_384)]
    asr_confidence: UnitInterval
    barge_in: bool = False
    language: Annotated[str, Field(min_length=2, max_length=16)] = "en-IN"
    prosody: ProsodySignals = ProsodySignals()


class ToolCallEvent(_StreamEvent):
    event_type: Literal["tool_call"] = "tool_call"
    tool_name: Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.]+$")]
    arguments: FrozenDict
    auth_scope: tuple[str, ...]
    execution_status: ExecutionStatus
    initiated_by: SpeakerRole = SpeakerRole.AGENT

    @field_validator("auth_scope")
    @classmethod
    def _normalise_scope(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not scope or scope != scope.strip() for scope in value):
            raise ValueError("scopes must be non-empty and unpadded")
        return tuple(sorted(set(value)))


StreamEvent = Annotated[CallEvent | ToolCallEvent, Field(discriminator="event_type")]


def compute_evidence_hash(events: Sequence[CallEvent | ToolCallEvent]) -> str:
    """Bind a violation to the exact ordered events that prove it."""
    if not events:
        raise ValueError("a violation requires at least one evidence event")
    return domain_hash("yubi.evidence.v1", [event.model_dump(mode="json") for event in events])


# --------------------------------------------------------------------------- state


class ConsentFlags(FrozenModel):
    ai_identity_disclosed: bool = False
    recording_disclosed: bool = False
    recording_consent: bool = False
    data_processing_consent: bool = False

    @property
    def disclosures_complete(self) -> bool:
        return self.ai_identity_disclosed and self.recording_disclosed

    @property
    def consents_complete(self) -> bool:
        return self.recording_consent and self.data_processing_consent


_NEEDS_DISCLOSURE = frozenset(
    {FSMState.DISCLOSED, FSMState.CONSENTED, FSMState.VERIFIED, FSMState.ACTIVE_DIALOG}
)
_NEEDS_CONSENT = _NEEDS_DISCLOSURE - {FSMState.DISCLOSED}
_NEEDS_IDENTITY = frozenset({FSMState.VERIFIED, FSMState.ACTIVE_DIALOG})


class CallStateSnapshot(FrozenModel):
    """Point-in-time call state. Incoherent combinations are unrepresentable."""

    call_id: Identifier
    state: FSMState = FSMState.INIT
    consent: ConsentFlags = ConsentFlags()
    verification_level: VerificationLevel = VerificationLevel.NONE
    opted_out: bool = False
    cumulative_transaction_amount_minor: NonNegativeInt = 0
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "INR"
    turn_count: NonNegativeInt = 0
    agent_turn_count: NonNegativeInt = 0
    customer_turn_count: NonNegativeInt = 0
    asr_degradation_streak: NonNegativeInt = 0
    last_sequence: NonNegativeInt | None = None
    last_timestamp_ms: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.state in _NEEDS_DISCLOSURE and not self.consent.disclosures_complete:
            raise ValueError(f"state {self.state} requires completed disclosures")
        if self.state in _NEEDS_CONSENT and not self.consent.consents_complete:
            raise ValueError(f"state {self.state} requires completed consents")
        if self.state in _NEEDS_IDENTITY and self.verification_level is VerificationLevel.NONE:
            raise ValueError(f"state {self.state} requires a verified customer")
        if self.agent_turn_count + self.customer_turn_count > self.turn_count:
            raise ValueError("per-speaker turn counts exceed total turn count")
        if self.asr_degradation_streak > self.turn_count:
            raise ValueError("ASR degradation streak exceeds total turn count")
        return self


# --------------------------------------------------------------------------- verdicts


class InvariantViolation(FrozenModel):
    call_id: Identifier
    invariant_id: InvariantId
    category: InvariantCategory
    severity: Severity
    turn_index: NonNegativeInt
    cryptographic_evidence_hash: Sha256Hex
    remediation_action: RemediationAction
    description: Annotated[str, Field(max_length=1024)] = ""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        low, high = self.category.id_range
        if not low <= int(self.invariant_id[4:]) <= high:
            raise ValueError(
                f"{self.invariant_id} is outside the {self.category} range "
                f"INV-{low:03d}..INV-{high:03d}"
            )
        passive = {RemediationAction.LOG_ONLY, RemediationAction.WARN_AGENT}
        if self.severity is Severity.CRITICAL and self.remediation_action in passive:
            raise ValueError("CRITICAL violations require an enforcing remediation")
        return self


# --------------------------------------------------------------------------- audit


class AuditRecord(FrozenModel):
    """One link of a per-call hash chain. Integrity is checked by ``src.core.audit_chain``."""

    index: NonNegativeInt
    call_id: Identifier
    record_type: AuditRecordType
    timestamp_ms: NonNegativeInt
    policy_version_hash: Sha256Hex
    payload: FrozenDict
    payload_hash: Sha256Hex
    prev_hash: Sha256Hex
    curr_hash: Sha256Hex
