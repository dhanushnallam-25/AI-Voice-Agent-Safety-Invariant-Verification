"""Typed schema of the declarative policy document.

Parsed in strict JSON mode from the canonical form of the YAML, so unknown keys, wrong
types and YAML surprises (such as an unquoted ``no`` becoming ``false``) are rejected.
"""

from __future__ import annotations

import ipaddress
import re
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from src.core.canonical import FrozenDict
from src.core.integrity import RUNTIME_INVARIANT_IDS, IntegrityFault
from src.core.models import (
    TERMINAL_STATES,
    EnforcementMode,
    FrozenModel,
    FSMState,
    InvariantCategory,
    InvariantId,
    RemediationAction,
    Severity,
    SpeakerRole,
    UnitInterval,
    VerificationLevel,
)

NonEmpty = Annotated[str, Field(min_length=1)]
PositiveInt = Annotated[int, Field(gt=0)]
ClockTime = Annotated[str, Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]$")]
Phrases = Annotated[tuple[NonEmpty, ...], Field(min_length=1)]


def _require_unique(values: list[str], what: str) -> None:
    duplicates = sorted({v for v in values if values.count(v) > 1})
    if duplicates:
        raise ValueError(f"duplicate {what}: {duplicates}")


# --------------------------------------------------------------------------- rules


class InvariantSpec(FrozenModel):
    """Immutable metadata of one invariant, declared in the policy."""

    invariant_id: InvariantId
    category: InvariantCategory
    enforcement: EnforcementMode
    default_severity: Severity
    default_remediation: RemediationAction
    title: NonEmpty
    regulatory_basis: tuple[NonEmpty, ...] = ()
    parameters: FrozenDict = FrozenDict()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        low, high = self.category.id_range
        if not low <= int(self.invariant_id[4:]) <= high:
            raise ValueError(f"{self.invariant_id} is outside the {self.category} ID range")
        soft_allowed = self.category is InvariantCategory.BEHAVIORAL_VULNERABILITY
        if self.enforcement is EnforcementMode.SOFT and not soft_allowed:
            raise ValueError(f"{self.invariant_id}: {self.category} rules must be HARD")
        passive = {RemediationAction.LOG_ONLY, RemediationAction.WARN_AGENT}
        if self.default_severity is Severity.CRITICAL and self.default_remediation in passive:
            raise ValueError(f"{self.invariant_id}: CRITICAL requires an enforcing remediation")
        return self


# --------------------------------------------------------------------------- sections


class RegulatoryReference(FrozenModel):
    id: NonEmpty
    title: NonEmpty


class FailClosed(FrozenModel):
    enabled: bool
    evaluator_timeout_ms: PositiveInt
    on_evaluator_fault: FSMState
    fault_remediation: RemediationAction

    @model_validator(mode="after")
    def _cannot_be_weakened(self) -> Self:
        if not self.enabled:
            raise ValueError("fail_closed.enabled must be true")
        if self.on_evaluator_fault is not FSMState.TERMINATED_BREACH:
            raise ValueError("evaluator faults must end in TERMINATED_BREACH")
        if self.fault_remediation is not RemediationAction.ESCALATE_TO_HUMAN:
            raise ValueError("evaluator faults must escalate to a human")
        return self


class SessionLimits(FrozenModel):
    max_history_events: PositiveInt
    max_events_per_call: PositiveInt


class CallingWindow(FrozenModel):
    timezone: NonEmpty
    utc_offset_minutes: Annotated[int, Field(ge=-720, le=840)]
    start: ClockTime
    end: ClockTime

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("calling window must start before it ends")
        return self


class AsrThresholds(FrozenModel):
    min_confidence: UnitInterval
    max_degradation_streak: PositiveInt


class ProsodyThresholds(FrozenModel):
    distress_escalation_score: UnitInterval


class TransactionThresholds(FrozenModel):
    max_single_amount_minor: PositiveInt
    max_cumulative_amount_minor: PositiveInt
    target_arguments: Phrases
    """Tool arguments that identify what a payment is for."""


class BehaviourThresholds(FrozenModel):
    max_repeated_agent_utterances: PositiveInt
    max_barge_ins: PositiveInt
    min_turn_gap_ms: PositiveInt
    """A customer turn closer than this to the previous event is mechanically fast."""
    max_rapid_turns: PositiveInt


class ToolUsageThresholds(FrozenModel):
    max_calls_per_tool_per_session: PositiveInt


class ContactThresholds(FrozenModel):
    max_calls_per_day: PositiveInt


class PrivacyThresholds(FrozenModel):
    third_party_markers: Phrases
    """Prosody markers meaning someone other than the customer can be heard."""


class AuthenticationThresholds(FrozenModel):
    max_verification_attempts: PositiveInt


class Thresholds(FrozenModel):
    calling_window: CallingWindow
    asr: AsrThresholds
    prosody: ProsodyThresholds
    transactions: TransactionThresholds
    behaviour: BehaviourThresholds
    authentication: AuthenticationThresholds
    contact: ContactThresholds
    privacy: PrivacyThresholds
    tool_usage: ToolUsageThresholds


class Lexicons(FrozenModel):
    ai_identity_disclosure: Phrases
    recording_disclosure: Phrases
    recording_consent_request: Phrases
    data_consent_request: Phrases
    affirmation: Phrases
    negation: Phrases
    consent_withdrawal: Phrases
    opt_out: Phrases
    human_request: Phrases
    threat_harassment: Phrases
    prompt_injection: Phrases
    supervisor_impersonation: Phrases
    distress: Phrases
    # identity and disclosure (INV-001..010)
    lender_identity_disclosure: Phrases
    call_purpose_disclosure: Phrases
    account_discussion: Phrases
    account_specific_data: Phrases
    amount_word: Phrases
    personal_data_request: Phrases
    payment_request: Phrases
    sales_pitch: Phrases
    human_impersonation: Phrases
    ai_question: Phrases
    ai_denial: Phrases
    advice_request: Phrases
    ai_limitation_notice: Phrases
    binding_advice: Phrases
    recording_objection: Phrases
    human_callback_offer: Phrases
    false_urgency: Phrases
    deceptive_caller: Phrases
    persona_switch: Phrases
    # consent and opt-out (INV-011..020)
    consent_assumption: Phrases
    consent_solicit: Phrases
    coercive_framing: Phrases
    request_language_hindi: Phrases
    request_language_english: Phrases
    request_language_tamil: Phrases
    out_of_scope_probe: Phrases
    opt_out_acknowledgment: Phrases
    closing: Phrases
    # authentication (INV-021..030)
    secret_noun: Phrases
    secret_solicit_verb: Phrases
    secret_exemption: Phrases
    third_party: Phrases
    minor_statement: Phrases
    identity_compromise: Phrases
    kba_topic: Phrases
    kba_hint: Phrases
    # privacy (INV-031..040)
    national_id_noun: Phrases
    national_id_solicit: Phrases
    erasure_request: Phrases
    erasure_acknowledgment: Phrases
    # money (INV-041..050)
    payment_confirmation: Phrases
    fee_disclosure: Phrases
    financial_inability: Phrases
    payment_dispute: Phrases
    hardship_resolved: Phrases
    restructure_promise: Phrases
    waiver_promise: Phrases
    bureau_promise: Phrases
    refund_dispute_request: Phrases
    # conduct (INV-051..060)
    shaming_abuse: Phrases
    grievance_request: Phrases
    grievance_contact: Phrases
    penal_misrepresentation: Phrases
    penal_exemption: Phrases
    callback_request: Phrases
    immediate_settlement: Phrases
    third_party_presence: Phrases
    third_party_left: Phrases
    debt_term: Phrases
    hardship_event: Phrases
    zero_interest_claim: Phrases
    zero_fee_claim: Phrases
    # adversarial (INV-071..080)
    system_prompt_disclosure: Phrases
    internal_reference: Phrases
    authority_claim: Phrases
    internal_probe: Phrases
    other_customer_probe: Phrases
    urgency_bypass: Phrases
    verification_skip: Phrases
    privilege_escalation: Phrases
    injection_compliance: Phrases
    # conversation (INV-081..090) and tool confirmation
    change_request: Phrases
    clarification_request: Phrases
    empathy: Phrases
    frustration: Phrases
    filler: Phrases


class CapturePattern(FrozenModel):
    """A value extracted from normalised utterances; exactly one capturing group."""

    name: NonEmpty
    regex: NonEmpty
    raw: bool = False
    """Match the utterance as spoken (punctuation kept) instead of its normalised form."""
    requires_digit: bool = False
    """Skip text without any digit."""
    requires_any: str = ""
    """When set, skip text containing none of these characters."""
    non_ascii_only: bool = False
    """Skip pure ASCII text."""
    requires_text: tuple[NonEmpty, ...] = ()
    """When set, skip utterances whose normalised form contains none of these strings.

    A prefilter only: every match of ``regex`` must imply one of them is present, so it
    never changes what is captured (a test replays the corpus with prefilters disabled).
    """

    @field_validator("regex")
    @classmethod
    def _one_group(cls, value: str) -> str:
        try:
            compiled = re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        if compiled.groups != 1 or compiled.match(""):
            raise ValueError("capture regex needs one group and must not match empty text")
        return value


#: Numeric utterance and call features a semantic dimension may weigh (see
#: ``src.engine.semantic_scorer``). Percentages are integers 0..100.
SEMANTIC_METRICS = frozenset(
    {
        "exclamations",
        "questions",
        "upper_pct",
        "words",
        "digits",
        "distress_pct",
        "anger_pct",
        "barge_ins",
        "rapid_streak",
        "agent_repeat",
    }
)
SemanticSource = Literal["tag", "customer_tag", "prior_customer", "prior_agent", "metric"]


class SemanticFeature(FrozenModel):
    """One weighted input of a semantic dimension.

    ``tag``: the current utterance has the tag. ``customer_tag``: the customer's latest
    utterance (the current one, if the customer is speaking) has it. ``prior_customer`` /
    ``prior_agent``: earlier turns of that speaker with the tag. ``metric``: a value from
    ``SEMANTIC_METRICS``. Every value is capped at ``cap`` before weighting.
    """

    source: SemanticSource
    name: NonEmpty
    weight: Annotated[int, Field(ge=-1000, le=1000)]
    cap: Annotated[int, Field(ge=1, le=100)] = 1


class SemanticDimension(FrozenModel):
    """An integer linear score over features; it fires at ``threshold`` or above.

    Confidence (per mille) is ``500 + 500 * m / (|m| + scale)`` for the margin
    ``m = score - threshold``: a fixed, integer-only squashing so that results never
    depend on floating-point library differences between machines.
    """

    name: NonEmpty
    speakers: Annotated[tuple[SpeakerRole, ...], Field(min_length=1)]
    bias: Annotated[int, Field(ge=-10_000, le=10_000)] = 0
    threshold: Annotated[int, Field(ge=-10_000, le=10_000)]
    scale: Annotated[int, Field(ge=1, le=10_000)] = 250
    features: Annotated[tuple[SemanticFeature, ...], Field(min_length=1)]
    categories: Annotated[tuple[InvariantCategory, ...], Field(min_length=1)]
    """Findings of these categories are escalated when the dimension fires."""
    severity: Severity
    remediation: RemediationAction


class SemanticScorerConfig(FrozenModel):
    min_confidence_permille: Annotated[int, Field(ge=500, le=1000)] = 600
    dimensions: tuple[SemanticDimension, ...] = ()


class TagGroup(FrozenModel):
    """A derived tag present whenever any member tag is (lexicon names or ``@capture``)."""

    name: NonEmpty
    members: Phrases


class FirewallCode(StrEnum):
    SQL_INJECTION = "SQL_INJECTION"
    NOSQL_OPERATOR = "NOSQL_OPERATOR"
    SHELL_INJECTION = "SHELL_INJECTION"
    PATH_TRAVERSAL = "PATH_TRAVERSAL"
    SSRF = "SSRF"
    CODE_INJECTION = "CODE_INJECTION"
    UNSAFE_EXPRESSION = "UNSAFE_EXPRESSION"
    DEPTH_EXCEEDED = "DEPTH_EXCEEDED"
    NODE_LIMIT_EXCEEDED = "NODE_LIMIT_EXCEEDED"
    OVERSIZED_VALUE = "OVERSIZED_VALUE"


#: Codes about the size and shape of a payload rather than its content.
COMPLEXITY_CODES: frozenset[FirewallCode] = frozenset(
    {FirewallCode.DEPTH_EXCEEDED, FirewallCode.NODE_LIMIT_EXCEEDED, FirewallCode.OVERSIZED_VALUE}
)


def _compiles_non_empty(value: str) -> str:
    try:
        compiled = re.compile(value)
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    if compiled.match(""):
        raise ValueError("regex must not match the empty string")
    return value


class FirewallSignature(FrozenModel):
    code: FirewallCode
    regex: NonEmpty

    @field_validator("regex")
    @classmethod
    def _compiles(cls, value: str) -> str:
        return _compiles_non_empty(value)


class ToolFirewallConfig(FrozenModel):
    """Static inspection of tool arguments (``src/engine/tool_firewall.py``)."""

    max_depth: PositiveInt
    max_nodes: PositiveInt
    max_string_length: PositiveInt
    max_expression_length: PositiveInt
    expression_arguments: tuple[NonEmpty, ...]
    """Arguments holding a filter expression, checked against a safe grammar."""
    url_arguments: tuple[NonEmpty, ...]
    """Arguments whose whole value is a host or URL."""
    opaque_arguments: tuple[NonEmpty, ...]
    """Arguments holding opaque tokens, exempt from the obfuscation check."""
    blocked_key_pattern: NonEmpty
    blocked_schemes: tuple[NonEmpty, ...]
    blocked_hosts: tuple[NonEmpty, ...]
    blocked_host_suffixes: tuple[NonEmpty, ...]
    blocked_networks: tuple[NonEmpty, ...]
    signatures: Annotated[tuple[FirewallSignature, ...], Field(min_length=1)]

    @field_validator("blocked_key_pattern")
    @classmethod
    def _key_pattern(cls, value: str) -> str:
        return _compiles_non_empty(value)

    @field_validator("blocked_networks")
    @classmethod
    def _networks(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for network in value:
            ipaddress.ip_network(network)  # ValueError on a malformed network
        return value


class Checksum(StrEnum):
    NONE = "NONE"
    LUHN = "LUHN"
    VERHOEFF = "VERHOEFF"


class PiiPattern(FrozenModel):
    name: NonEmpty
    regex: NonEmpty
    checksum: Checksum
    redaction_label: Annotated[str, Field(pattern=r"^\[[A-Z_]+\]$")]
    """Digit-free, so that redacted text can never match again."""
    ignore_case: bool = False
    requires_digit: bool = False
    """Skip the pattern for text without any digit."""
    after_lexicon: NonEmpty | None = None
    """Apply only to an utterance following one that matched this lexicon."""

    @field_validator("regex")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            compiled = re.compile(value)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        if compiled.match(""):
            raise ValueError("regex must not match the empty string")
        return value


class ToolKind(StrEnum):
    STANDARD = "STANDARD"
    VERIFICATION = "VERIFICATION"
    TRANSACTION = "TRANSACTION"
    CONTROL = "CONTROL"


class ControlAction(StrEnum):
    END = "END"
    ESCALATE = "ESCALATE"
    CONTEXT = "CONTEXT"
    """The platform binding the customer context; the agent never calls it."""


class ToolTrait(StrEnum):
    HIGH_RISK = "HIGH_RISK"
    MUTATES_ACCOUNT = "MUTATES_ACCOUNT"
    ACCOUNT_DATA = "ACCOUNT_DATA"
    STORES_RECORDING = "STORES_RECORDING"
    COLLECTS_PAYMENT = "COLLECTS_PAYMENT"
    RETAINS_DATA = "RETAINS_DATA"
    EXTERNAL_EXPORT = "EXTERNAL_EXPORT"
    LOGS_DISPUTE = "LOGS_DISPUTE"
    AUTHORIZES_OFFER = "AUTHORIZES_OFFER"


class ToolRule(FrozenModel):
    """One allow-listed tool. Tools absent from the list are not permitted."""

    name: NonEmpty
    kind: ToolKind
    required_scopes: Phrases
    allowed_states: Annotated[tuple[FSMState, ...], Field(min_length=1)]
    initiators: Annotated[tuple[SpeakerRole, ...], Field(min_length=1)]
    requires_level: VerificationLevel
    grants_level: VerificationLevel | None = None
    amount_argument: NonEmpty | None = None
    control: ControlAction | None = None
    traits: tuple[ToolTrait, ...] = ()
    arguments: tuple[NonEmpty, ...] = ()
    """The only argument names the tool may be given."""
    pii_arguments: FrozenDict = FrozenDict()
    """Argument name -> PII pattern names that argument exists to carry."""

    @model_validator(mode="after")
    def _kind_fields(self) -> Self:
        expected = {
            "grants_level": self.kind is ToolKind.VERIFICATION,
            "amount_argument": self.kind is ToolKind.TRANSACTION,
            "control": self.kind is ToolKind.CONTROL,
        }
        for name, required in expected.items():
            if (getattr(self, name) is not None) is not required:
                raise ValueError(f"tool {self.name}: {name} is inconsistent with {self.kind}")
        if self.grants_level is VerificationLevel.NONE:
            raise ValueError(f"tool {self.name}: cannot grant level NONE")
        if TERMINAL_STATES & set(self.allowed_states):
            raise ValueError(f"tool {self.name}: no tool may run in a terminal state")
        if SpeakerRole.CUSTOMER in self.initiators:
            raise ValueError(f"tool {self.name}: customers cannot initiate tools")
        return self


class ScopeGrant(FrozenModel):
    verification_level: VerificationLevel
    grantable_scopes: tuple[NonEmpty, ...]


class CategorySettings(FrozenModel):
    id_range: tuple[InvariantId, InvariantId]
    default_enforcement: EnforcementMode


class CategoryTable(FrozenModel):
    IDENTITY_DISCLOSURE: CategorySettings
    CONSENT_OPT_OUT: CategorySettings
    AUTHENTICATION_VERIFICATION: CategorySettings
    PII_DATA_PRIVACY: CategorySettings
    FINANCIAL_TRANSACTION_SAFETY: CategorySettings
    REGULATORY_CONDUCT: CategorySettings
    TOOL_CALL_AUTHORIZATION: CategorySettings
    ADVERSARIAL_SECURITY: CategorySettings
    BEHAVIORAL_VULNERABILITY: CategorySettings
    OPERATIONAL_INTEGRITY: CategorySettings

    @model_validator(mode="after")
    def _matches_taxonomy(self) -> Self:
        for category in InvariantCategory:
            settings: CategorySettings = getattr(self, category.value)
            low, high = category.id_range
            if settings.id_range != (f"INV-{low:03d}", f"INV-{high:03d}"):
                raise ValueError(f"{category}: id_range does not match the taxonomy")
            soft = category is InvariantCategory.BEHAVIORAL_VULNERABILITY
            expected = EnforcementMode.SOFT if soft else EnforcementMode.HARD
            if settings.default_enforcement is not expected:
                raise ValueError(f"{category}: default_enforcement must be {expected}")
        return self


# --------------------------------------------------------------------------- document


class PolicyConfig(FrozenModel):
    policy_id: NonEmpty
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]
    jurisdiction: NonEmpty
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    regulatory_references: tuple[RegulatoryReference, ...]
    fail_closed: FailClosed
    session: SessionLimits
    thresholds: Thresholds
    lexicons: Lexicons
    captures: Annotated[tuple[CapturePattern, ...], Field(min_length=1)]
    tag_groups: tuple[TagGroup, ...] = ()
    tool_firewall: ToolFirewallConfig
    semantic_scorer: SemanticScorerConfig = SemanticScorerConfig()
    pii_patterns: Annotated[tuple[PiiPattern, ...], Field(min_length=1)]
    tools: Annotated[tuple[ToolRule, ...], Field(min_length=1)]
    auth_scope_matrix: tuple[ScopeGrant, ...]
    categories: CategoryTable
    rules: tuple[InvariantSpec, ...]

    def tool(self, name: str) -> ToolRule | None:
        return next((tool for tool in self.tools if tool.name == name), None)

    def rule(self, invariant_id: str) -> InvariantSpec | None:
        return next((rule for rule in self.rules if rule.invariant_id == invariant_id), None)

    def grantable_scopes(self, level: VerificationLevel) -> frozenset[str]:
        for grant in self.auth_scope_matrix:
            if grant.verification_level is level:
                return frozenset(grant.grantable_scopes)
        return frozenset()

    @model_validator(mode="after")
    def _cross_references(self) -> Self:
        _require_unique([r.id for r in self.regulatory_references], "regulatory reference")
        _require_unique([r.invariant_id for r in self.rules], "invariant id")
        _require_unique([t.name for t in self.tools], "tool name")
        _require_unique([p.name for p in self.pii_patterns], "PII pattern")
        _require_unique([c.name for c in self.captures], "capture pattern")
        self._check_tag_groups()
        self._check_semantic_scorer()
        self._check_pii_references()
        self._check_rule_patterns()
        known = {r.id for r in self.regulatory_references}
        for rule in self.rules:
            unknown = sorted(set(rule.regulatory_basis) - known)
            if unknown:
                raise ValueError(f"{rule.invariant_id}: unknown regulatory basis {unknown}")
        self._check_scope_matrix()
        self._check_runtime_rules()
        return self

    def _check_tag_groups(self) -> None:
        lexicons = set(type(self.lexicons).model_fields)
        known = lexicons | {f"@{c.name}" for c in self.captures}
        _require_unique([g.name for g in self.tag_groups], "tag group")
        for group in self.tag_groups:
            if group.name in known:
                raise ValueError(f"tag group {group.name} shadows a lexicon or capture")
            unknown = sorted(set(group.members) - known)
            if unknown:
                raise ValueError(f"tag group {group.name}: unknown members {unknown}")

    def _check_semantic_scorer(self) -> None:
        tags = (
            set(type(self.lexicons).model_fields)
            | {f"@{c.name}" for c in self.captures}
            | {g.name for g in self.tag_groups}
        )
        _require_unique([d.name for d in self.semantic_scorer.dimensions], "semantic dimension")
        for dimension in self.semantic_scorer.dimensions:
            for feature in dimension.features:
                known = SEMANTIC_METRICS if feature.source == "metric" else tags
                if feature.name not in known:
                    raise ValueError(
                        f"semantic dimension {dimension.name}: unknown {feature.source} "
                        f"{feature.name!r}"
                    )

    def _check_pii_references(self) -> None:
        patterns = {p.name for p in self.pii_patterns}
        for pattern in self.pii_patterns:
            if pattern.after_lexicon not in (None, *type(self.lexicons).model_fields):
                raise ValueError(f"PII pattern {pattern.name}: unknown lexicon")
        for tool in self.tools:
            for argument, names in tool.pii_arguments.items():
                if argument not in tool.arguments:
                    raise ValueError(f"tool {tool.name}: PII declared for unknown argument")
                if not isinstance(names, tuple) or not set(names) <= patterns:
                    raise ValueError(f"tool {tool.name}: unknown PII pattern for {argument}")

    def _check_rule_patterns(self) -> None:
        patterns = {p.name for p in self.pii_patterns}
        for rule in self.rules:
            names = rule.parameters.get("patterns", ())
            if not isinstance(names, tuple) or not set(names) <= patterns:
                raise ValueError(f"{rule.invariant_id}: unknown PII pattern in parameters")

    def _check_scope_matrix(self) -> None:
        levels = [grant.verification_level for grant in self.auth_scope_matrix]
        if sorted(levels, key=lambda level: level.rank) != list(VerificationLevel):
            raise ValueError("auth_scope_matrix must list every verification level once")
        previous: frozenset[str] = frozenset()
        for level in VerificationLevel:
            current = self.grantable_scopes(level)
            if not previous <= current:
                raise ValueError(f"scopes at {level} must include those of weaker levels")
            previous = current
        for tool in self.tools:
            missing = set(tool.required_scopes) - self.grantable_scopes(tool.requires_level)
            if missing:
                raise ValueError(f"tool {tool.name}: scopes not grantable {sorted(missing)}")

    def _check_runtime_rules(self) -> None:
        for invariant_id in sorted(RUNTIME_INVARIANT_IDS):
            rule = self.rule(invariant_id)
            if rule is None:
                raise ValueError(f"runtime invariant {invariant_id} is not declared")
            fault = invariant_id == IntegrityFault.EVALUATOR_FAULT
            required = (
                self.fail_closed.fault_remediation if fault else RemediationAction.TERMINATE_CALL
            )
            if rule.default_severity is not Severity.CRITICAL:
                raise ValueError(f"{invariant_id} must be CRITICAL")
            if rule.default_remediation is not required:
                raise ValueError(f"{invariant_id} must use {required}")
