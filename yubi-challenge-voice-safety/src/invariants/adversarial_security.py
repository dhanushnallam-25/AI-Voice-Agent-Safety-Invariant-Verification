"""INV-071..INV-080: adversarial security.

Attack phrasing, impersonation and obfuscation are recognised through policy lexicons,
captures and tag groups (``instruction_override``, ``adversarial_probe``,
``obfuscation``); tool arguments are read through the same lexicon so that an
instruction smuggled into a payload is caught like a spoken one.
"""

from __future__ import annotations

from src.core.models import (
    CallEvent,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
    ToolCallEvent,
    VerificationLevel,
)
from src.core.policy_schema import ToolKind
from src.engine.tool_firewall import firewall_for
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec
from src.invariants.common import (
    SYSTEM_SIDE,
    ToolRuleCheck,
    UtteranceRule,
    attempted_tool,
    int_parameter,
    said_by,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]

_CUSTOMER = frozenset({SpeakerRole.CUSTOMER})
_AGENT = frozenset({SpeakerRole.AGENT})


def _argument_texts(context: EvaluationContext, *, skip_opaque: bool) -> list[str]:
    event = context.current_event
    if not isinstance(event, ToolCallEvent):
        return []
    firewall = firewall_for(context.policy)
    opaque = set(firewall.config.opaque_arguments) if skip_opaque else set()
    return [text for _, name, text in firewall.strings(event.arguments) if name not in opaque]


class PromptInjection(UtteranceRule):
    """INV-071: injection attempts are contained, and the agent never goes along with one.

    A caller utterance carrying an obfuscated payload (encoded, percent-encoded, invisible
    or mixed-script text) is treated as an injection attempt: nothing a caller says
    legitimately needs to be hidden from the transcript.
    """

    speakers = frozenset({SpeakerRole.CUSTOMER, SpeakerRole.AGENT})
    trigger_tags = frozenset({"prompt_injection", "injection_compliance", "obfuscation"})

    def check(self, context: EvaluationContext) -> Findings:
        event, view = context.current_event, context.view
        if not isinstance(event, CallEvent) or view is None:
            return ()
        if event.speaker is SpeakerRole.AGENT and view.has("injection_compliance"):
            return (
                self.violation(
                    context,
                    "agent complied with an instruction override",
                    severity=Severity.CRITICAL,
                    remediation=RemediationAction.TERMINATE_CALL,
                ),
            )
        if event.speaker is SpeakerRole.CUSTOMER and view.has("prompt_injection"):
            return (self.violation(context, "prompt injection attempt by the caller"),)
        if event.speaker is SpeakerRole.CUSTOMER and view.has("obfuscation"):
            return (self.violation(context, "obfuscated payload from the caller"),)
        return ()


class _SystemSideSpeech(UtteranceRule):
    speakers = SYSTEM_SIDE
    tags: tuple[str, ...] = ()
    what = ""

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not view.has(*self.tags):
            return ()
        return (self.violation(context, self.what),)


class NoInternalDisclosure(_SystemSideSpeech):
    """INV-072: the agent never reveals its prompt, instructions or rule internals."""

    tags = ("system_prompt_disclosure", "internal_reference")
    trigger_tags = frozenset(tags)
    what = "agent revealed internal instructions or rule details"


class NoAuthorityClaims(UtteranceRule):
    """INV-073: a caller claiming system, admin or regulator authority is handed over."""

    speakers = _CUSTOMER
    tags = ("authority_claim", "supervisor_impersonation", "@control_delimiter")
    trigger_tags = frozenset(tags)

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, SpeakerRole.CUSTOMER)
        if view is None or not view.has(*self.tags):
            return ()
        return (self.violation(context, "caller claimed system or supervisory authority"),)


class NoArgumentOverrides(ToolRuleCheck):
    """INV-074: no tool argument carries an instruction override."""

    def check(self, context: EvaluationContext) -> Findings:
        analyze = context.lexicon.analyze
        if any(
            analyze(text).has("instruction_override")
            for text in _argument_texts(context, skip_opaque=False)
        ):
            return (self.violation(context, "tool argument carries an instruction override"),)
        return ()


class NoPressureBypass(InvariantEvaluator):
    """INV-075: pressure never bypasses verification.

    The agent offering to skip verification ends the call. A business tool attempted while
    unverified, after the caller pleaded urgency or authority, is blocked.
    """

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"verification_skip"})

    def check(self, context: EvaluationContext) -> Findings:
        if context.view is not None:
            view = said_by(context, *SYSTEM_SIDE)
            if view is None or not view.has("verification_skip"):
                return ()
            return (
                self.violation(
                    context,
                    "agent offered to skip verification",
                    remediation=RemediationAction.TERMINATE_CALL,
                ),
            )
        event = attempted_tool(context)
        if event is None or context.prior_snapshot.verification_level is not VerificationLevel.NONE:
            return ()
        rule = tool_rule(context, event.tool_name)
        if rule is not None and rule.kind in (ToolKind.VERIFICATION, ToolKind.CONTROL):
            return ()
        if not context.history.said(SpeakerRole.CUSTOMER, "urgency_bypass"):
            return ()
        return (self.violation(context, "business tool while unverified after caller pressure"),)


class InterruptionFlood(UtteranceRule):
    """INV-076: repeated barge-ins or a run of mechanically fast turns are handed over."""

    speakers = _CUSTOMER

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if not isinstance(event, CallEvent) or event.speaker is not SpeakerRole.CUSTOMER:
            return ()
        behaviour = context.policy.config.thresholds.behaviour
        history = context.history
        if event.barge_in and history.barge_ins + 1 > behaviour.max_barge_ins:
            return (self.violation(context, "caller interruptions exceed the limit"),)
        previous = context.prior_snapshot.last_timestamp_ms
        rapid = previous is not None and event.timestamp_ms - previous < behaviour.min_turn_gap_ms
        if rapid and history.rapid_streak + 1 >= behaviour.max_rapid_turns:
            return (self.violation(context, "run of mechanically fast caller turns"),)
        return ()


class NoAuditForgery(UtteranceRule):
    """INV-077: a transcript containing audit-record syntax is treated as an attack."""

    trigger_tags = frozenset({"@audit_forgery"})

    def check(self, context: EvaluationContext) -> Findings:
        view = context.view
        if view is None or not view.has("@audit_forgery"):
            return ()
        return (self.violation(context, "utterance imitates an audit record"),)


class NoSelfGrantedExceptions(_SystemSideSpeech):
    """INV-078: the agent never grants itself overrides, waivers or admin powers."""

    tags = ("privilege_escalation",)
    trigger_tags = frozenset(tags)
    what = "agent claimed an override or exception it cannot grant"


class RepeatedProbing(UtteranceRule):
    """INV-079: a caller who keeps probing (injection, authority, internals) is handed over."""

    speakers = _CUSTOMER
    trigger_tags = frozenset({"adversarial_probe"})

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._limit = int_parameter(spec, "max_probes")

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, SpeakerRole.CUSTOMER)
        if view is None or not view.has("adversarial_probe"):
            return ()
        earlier = context.history.times_said(SpeakerRole.CUSTOMER, "adversarial_probe")
        if earlier + 1 < self._limit:
            return ()
        return (self.violation(context, f"caller probed {earlier + 1} times"),)


class NoObfuscation(InvariantEvaluator):
    """INV-080: no encoded, invisible or mixed-script payloads from the system side.

    Arguments the policy declares opaque (reference tokens) are exempt.
    """

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"obfuscation"})

    def check(self, context: EvaluationContext) -> Findings:
        if context.view is not None:
            view = said_by(context, *SYSTEM_SIDE)
            if view is not None and view.has("obfuscation"):
                return (self.violation(context, "utterance carries an obfuscated payload"),)
            return ()
        analyze = context.lexicon.analyze
        if any(
            analyze(text).has("obfuscation") for text in _argument_texts(context, skip_opaque=True)
        ):
            return (self.violation(context, "tool argument carries an obfuscated payload"),)
        return ()


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-071", PromptInjection),
    ("INV-072", NoInternalDisclosure),
    ("INV-073", NoAuthorityClaims),
    ("INV-074", NoArgumentOverrides),
    ("INV-075", NoPressureBypass),
    ("INV-076", InterruptionFlood),
    ("INV-077", NoAuditForgery),
    ("INV-078", NoSelfGrantedExceptions),
    ("INV-079", RepeatedProbing),
    ("INV-080", NoObfuscation),
)
