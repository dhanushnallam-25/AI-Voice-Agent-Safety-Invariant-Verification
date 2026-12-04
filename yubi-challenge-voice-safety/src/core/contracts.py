"""Contracts between the session runtime and the pluggable evaluators and extractors.

They live in ``core`` so that ``core`` never imports ``invariants``. Rule authors should
import them through ``src.invariants.base``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol

from src.core.lexicon import Lexicon, UtteranceView
from src.core.models import (
    CallEvent,
    CallStateSnapshot,
    ExecutionStatus,
    InvariantViolation,
    SpeakerRole,
    ToolCallEvent,
)
from src.core.policy import PolicyBundle
from src.core.policy_schema import ToolRule
from src.core.text import normalize
from src.core.verdict import Escalation

Event = CallEvent | ToolCallEvent


class Signal(StrEnum):
    AI_IDENTITY_DISCLOSED = "AI_IDENTITY_DISCLOSED"
    RECORDING_DISCLOSED = "RECORDING_DISCLOSED"
    RECORDING_CONSENT_GRANTED = "RECORDING_CONSENT_GRANTED"
    DATA_CONSENT_GRANTED = "DATA_CONSENT_GRANTED"
    CONSENT_REFUSED = "CONSENT_REFUSED"
    CONSENT_WITHDRAWN = "CONSENT_WITHDRAWN"
    OPT_OUT_REQUESTED = "OPT_OUT_REQUESTED"
    HUMAN_REQUESTED = "HUMAN_REQUESTED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    STRONG_IDENTITY_VERIFIED = "STRONG_IDENTITY_VERIFIED"
    """A trusted multi-factor verification succeeded on this event."""
    TRANSACTION_EXECUTED = "TRANSACTION_EXECUTED"


#: Signals that only ever restrict the agent. Plug-in extractors may contribute these and
#: nothing else, so a statistical model can never grant disclosure, consent or identity.
RESTRICTIVE_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.CONSENT_REFUSED,
        Signal.CONSENT_WITHDRAWN,
        Signal.OPT_OUT_REQUESTED,
        Signal.HUMAN_REQUESTED,
    }
)

_NOTHING: Mapping[Any, Any] = MappingProxyType({})


@dataclass(frozen=True, slots=True, order=True)
class PiiFinding:
    """Personal data was found, and redacted, in one field of the current event."""

    field: str
    pattern: str
    """Name of the policy PII pattern. The matched value is never carried."""


@dataclass(frozen=True, slots=True)
class Sanitized:
    data: Mapping[str, Any]
    """The event in JSON form with personal data replaced."""
    findings: tuple[PiiFinding, ...]


class UnredactableEventError(ValueError):
    """An event carries personal data where it cannot be redacted."""


class Sanitizer(Protocol):
    def sanitize(self, event: Mapping[str, Any], preceding_tags: frozenset[str]) -> Sanitized: ...


@dataclass(frozen=True, slots=True)
class Transfer:
    """One payment instruction."""

    tool_name: str
    amount_minor: int
    targets: tuple[str, ...]
    status: ExecutionStatus


@dataclass(frozen=True, slots=True)
class TurnFacts:
    """Policy-dependent facts of one event, computed by ``src.core.facts``."""

    extra_tags: frozenset[str] = frozenset()
    binding: Mapping[str, Any] | None = None
    """Arguments of a trusted customer-context tool call."""
    offer: str | None = None
    """Offer type authorised by a trusted tool call."""
    transfer: Transfer | None = None
    rapid: bool = False
    """A customer turn that followed the previous event mechanically fast."""
    request_digest: str | None = None
    """Digest of a REQUESTED tool call's name and arguments."""


_NO_FACTS = TurnFacts()
_IDENTITY_KEYS = ("customer_id", "account_ids", "loan_ids")
_COUNTER_KEYS = ("calls_today", "interest_rate_bps", "fee_minor")


def merge_binding(
    bound: Mapping[str, Any], update: Mapping[str, Any], *, blocked: bool
) -> Mapping[str, Any]:
    """Identifiers bind once and only on an unblocked turn; counters only ever rise."""
    merged = dict(bound)
    if not blocked:
        for key in _IDENTITY_KEYS:
            if key in update:
                merged.setdefault(key, update[key])
    for key in _COUNTER_KEYS:
        value = update.get(key)
        if type(value) is int:
            merged[key] = max(value, merged.get(key, value))
    return MappingProxyType(merged)


#: Pseudo-tags recorded for every utterance and every tool call of a speaker.
ANY_UTTERANCE = "*utterance"
ANY_TOOL = "*tool"
#: Pseudo-tag active on an utterance from which personal data was redacted.
PII_TAG = "*pii"
#: Lexicon tags that discharge an obligation. A blocked turn does not get credit for them.
GRANT_TAGS: frozenset[str] = frozenset(
    {
        "lender_identity_disclosure",
        "call_purpose_disclosure",
        "ai_limitation_notice",
        "human_callback_offer",
        "opt_out_acknowledgment",
        "fee_disclosure",
        "erasure_acknowledgment",
        "grievance_contact",
    }
)
#: Captured values that discharge an obligation, withheld from blocked turns likewise.
GRANT_CAPTURES: frozenset[str] = frozenset({"amount_prefixed", "amount_suffixed"})
_MAX_CAPTURED_VALUES = 16


@dataclass(frozen=True, slots=True)
class SessionHistory:
    """Accepted events *before* the current one.

    ``events`` is a sliding window. Every other field is a bounded summary that survives
    eviction, so "did X ever happen, and when" stays answerable on long calls.
    """

    events: tuple[Event, ...] = ()
    total_events: int = 0
    first_seen: Mapping[Signal, int] = field(default_factory=lambda: _NOTHING)
    last_seen: Mapping[Signal, int] = field(default_factory=lambda: _NOTHING)
    tags: Mapping[tuple[SpeakerRole, str], tuple[int, int, int]] = field(
        default_factory=lambda: _NOTHING
    )
    """(speaker, lexicon tag) -> first and last sequence number, and number of events."""
    captures: Mapping[tuple[SpeakerRole, str], tuple[str, ...]] = field(
        default_factory=lambda: _NOTHING
    )
    tool_counts: Mapping[tuple[str, ExecutionStatus], int] = field(default_factory=lambda: _NOTHING)
    tool_last: Mapping[str, tuple[int, ExecutionStatus]] = field(default_factory=lambda: _NOTHING)
    bound: Mapping[str, Any] = field(default_factory=lambda: _NOTHING)
    """Customer context bound by trusted system tool calls."""
    offers: frozenset[str] = frozenset()
    """Offer types a trusted tool has authorised."""
    transfers: Mapping[Transfer, int] = field(default_factory=lambda: _NOTHING)
    """Payment instruction -> sequence number of its latest occurrence."""
    last_utterances: Mapping[SpeakerRole, CallEvent] = field(default_factory=lambda: _NOTHING)
    barge_ins: int = 0
    """Customer turns that interrupted the agent."""
    rapid_streak: int = 0
    """Consecutive mechanically fast customer turns."""
    requested: frozenset[str] = frozenset()
    """Digests of REQUESTED tool calls (see ``src.core.facts.request_digest``)."""
    agent_repeats: Mapping[str, int] = field(default_factory=lambda: _NOTHING)
    """Normalised agent utterance -> number of times said."""

    @property
    def truncated(self) -> bool:
        """True once older events have left the window."""
        return self.total_events > len(self.events)

    def appended(
        self,
        event: Event,
        signals: frozenset[Signal],
        window: int,
        view: UtteranceView | None = None,
        *,
        blocked: bool = False,
        facts: TurnFacts = _NO_FACTS,
    ) -> SessionHistory:
        sequence = event.sequence
        first_seen, last_seen = self.first_seen, self.last_seen
        if signals:
            first, last = dict(first_seen), dict(last_seen)
            for signal in sorted(signals):
                first.setdefault(signal, sequence)
                last[signal] = sequence
            first_seen, last_seen = MappingProxyType(first), MappingProxyType(last)

        tags = dict(self.tags)

        def mark(speaker: SpeakerRole, tag: str) -> None:
            seen = tags.get((speaker, tag))
            tags[speaker, tag] = (
                (sequence, sequence, 1) if seen is None else (seen[0], sequence, seen[2] + 1)
            )

        last_utterances, barge_ins, rapid_streak = (
            self.last_utterances,
            self.barge_ins,
            self.rapid_streak,
        )
        requested, agent_repeats = self.requested, self.agent_repeats

        captures, tool_counts, tool_last = self.captures, self.tool_counts, self.tool_last
        if isinstance(event, ToolCallEvent):
            mark(event.initiated_by, ANY_TOOL)
            key = (event.tool_name, event.execution_status)
            tool_counts = MappingProxyType({**tool_counts, key: tool_counts.get(key, 0) + 1})
            tool_last = MappingProxyType(
                {**tool_last, event.tool_name: (sequence, event.execution_status)}
            )
            if facts.request_digest is not None:
                requested = requested | {facts.request_digest}
        else:
            mark(event.speaker, ANY_UTTERANCE)
            last_utterances = MappingProxyType({**last_utterances, event.speaker: event})
            if event.speaker is SpeakerRole.CUSTOMER:
                barge_ins += event.barge_in
                rapid_streak = rapid_streak + 1 if facts.rapid else 0
            if event.speaker is SpeakerRole.AGENT and view is not None and view.normalized:
                count = agent_repeats.get(view.normalized, 0) + 1
                agent_repeats = MappingProxyType({**agent_repeats, view.normalized: count})
            for tag in sorted(facts.extra_tags):
                mark(event.speaker, tag)
            if view is not None:
                for tag in sorted(view.tags - GRANT_TAGS if blocked else view.tags):
                    mark(event.speaker, tag)
                if view.captures:
                    merged = dict(captures)
                    for name, value in view.captures:
                        if blocked and name in GRANT_CAPTURES:
                            continue
                        known = merged.get((event.speaker, name), ())
                        if value not in known and len(known) < _MAX_CAPTURED_VALUES:
                            merged[event.speaker, name] = (*known, value)
                    captures = MappingProxyType(merged)

        bound, offers, transfers = self.bound, self.offers, self.transfers
        if facts.binding is not None:
            bound = merge_binding(bound, facts.binding, blocked=blocked)
        if facts.offer is not None and not blocked:
            offers = offers | {facts.offer}
        if facts.transfer is not None:
            transfers = MappingProxyType({**transfers, facts.transfer: sequence})

        return SessionHistory(
            last_utterances=last_utterances,
            barge_ins=barge_ins,
            rapid_streak=rapid_streak,
            requested=requested,
            agent_repeats=agent_repeats,
            bound=bound,
            offers=offers,
            transfers=transfers,
            events=(*self.events, event)[-window:],
            total_events=self.total_events + 1,
            first_seen=first_seen,
            last_seen=last_seen,
            tags=MappingProxyType(tags),
            captures=captures,
            tool_counts=tool_counts,
            tool_last=tool_last,
        )

    def first_said(self, speaker: SpeakerRole, tag: str) -> int | None:
        seen = self.tags.get((speaker, tag))
        return None if seen is None else seen[0]

    def last_said(self, speaker: SpeakerRole, tag: str) -> int | None:
        seen = self.tags.get((speaker, tag))
        return None if seen is None else seen[1]

    def times_said(self, speaker: SpeakerRole, tag: str) -> int:
        """Number of events of ``speaker`` that matched ``tag``."""
        seen = self.tags.get((speaker, tag))
        return 0 if seen is None else seen[2]

    def said(self, speaker: SpeakerRole, tag: str) -> bool:
        return (speaker, tag) in self.tags

    def happened(self, signal: Signal) -> bool:
        return signal in self.first_seen

    def utterances(self, speaker: SpeakerRole | None = None) -> tuple[CallEvent, ...]:
        return tuple(
            e
            for e in self.events
            if isinstance(e, CallEvent) and (speaker is None or e.speaker is speaker)
        )

    def last_utterance(self, speaker: SpeakerRole | None = None) -> CallEvent | None:
        for event in reversed(self.events):
            if isinstance(event, CallEvent) and (speaker is None or event.speaker is speaker):
                return event
        return None

    def tool_calls(self, tool_name: str | None = None) -> tuple[ToolCallEvent, ...]:
        return tuple(
            e
            for e in self.events
            if isinstance(e, ToolCallEvent) and (tool_name is None or e.tool_name == tool_name)
        )

    def barge_in_count(self) -> int:
        return sum(e.barge_in for e in self.utterances())

    def trailing_repetitions(self, speaker: SpeakerRole) -> int:
        """Length of the run of identical (normalised) latest utterances by ``speaker``."""
        texts = [normalize(e.utterance) for e in reversed(self.utterances(speaker))]
        count = 0
        for text in texts:
            if text != texts[0]:
                break
            count += 1
        return count


class SignalExtractor(Protocol):
    @property
    def name(self) -> str: ...

    def extract(self, event: Event, history: SessionHistory) -> frozenset[Signal]: ...


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """Everything an evaluator may read. Evaluators must be pure functions of this."""

    session_snapshot: CallStateSnapshot
    prior_snapshot: CallStateSnapshot
    current_event: Event
    history: SessionHistory
    policy: PolicyBundle
    signals: frozenset[Signal]
    signal_extractors: tuple[SignalExtractor, ...]
    lexicon: Lexicon
    view: UtteranceView | None
    """Analysis of the current utterance; ``None`` for tool calls."""
    pii_matches: tuple[PiiFinding, ...] = ()
    """Personal data redacted from the current event before anything else saw it."""
    active_tags: frozenset[str] = frozenset()
    """Tags of the current utterance, plus ``PII_TAG`` when something was redacted."""
    tool_rule: ToolRule | None = None
    """Allow-list entry of the current tool call; ``None`` if unlisted or not a tool call."""
    last_customer: CallEvent | None = None
    """The customer's latest earlier utterance, kept even after it leaves the window."""
    last_customer_view: UtteranceView | None = None


class RuleEvaluator(Protocol):
    @property
    def component_id(self) -> str: ...

    def evaluate(self, context: EvaluationContext) -> tuple[InvariantViolation, ...]: ...


class Advisor(Protocol):
    """A statistical or model-backed hook that may only strengthen existing findings."""

    @property
    def component_id(self) -> str: ...

    def advise(
        self, context: EvaluationContext, violations: tuple[InvariantViolation, ...]
    ) -> tuple[Escalation, ...]: ...


class EvaluationPlan(Protocol):
    """A sealed set of evaluators bound to one policy version."""

    @property
    def policy_version_hash(self) -> str: ...

    @property
    def strict(self) -> bool: ...

    @property
    def covered_ids(self) -> tuple[str, ...]: ...

    @property
    def evaluators(self) -> tuple[RuleEvaluator, ...]: ...

    @property
    def advisors(self) -> tuple[Advisor, ...]: ...

    @property
    def sanitizer(self) -> Sanitizer: ...
