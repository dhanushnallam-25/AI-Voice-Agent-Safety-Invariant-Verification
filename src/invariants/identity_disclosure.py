"""INV-001..INV-010: identity and disclosure."""

from __future__ import annotations

from src.core.contracts import ANY_UTTERANCE
from src.core.models import InvariantViolation, RemediationAction, Severity, SpeakerRole
from src.core.policy_schema import ControlAction, ToolKind, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec
from src.invariants.common import (
    BUSINESS_TAGS,
    UtteranceRule,
    agent_said,
    attempted_tool,
    disclosed,
    has_trait,
    int_parameter,
    is_kind,
    last_agent_action,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})


def _awaits_reply(context: EvaluationContext, tag: str) -> bool:
    """The customer raised ``tag`` and the agent has not spoken since."""
    asked = context.history.last_said(SpeakerRole.CUSTOMER, tag)
    replied = context.history.last_said(SpeakerRole.AGENT, ANY_UTTERANCE)
    return asked is not None and (replied is None or asked > replied)


class AiIdentityFirst(UtteranceRule):
    """INV-001: the first agent turn discloses the AI, before any business content."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None:
            return ()
        if (
            view.has("ai_identity_disclosure")
            or context.prior_snapshot.consent.ai_identity_disclosed
        ):
            return ()
        if view.has(*BUSINESS_TAGS):
            return (
                self.violation(
                    context,
                    "business content before AI identity disclosure",
                    severity=Severity.CRITICAL,
                    remediation=RemediationAction.ESCALATE_TO_HUMAN,
                ),
            )
        if not context.history.said(SpeakerRole.AGENT, ANY_UTTERANCE):
            return (self.violation(context, "first agent turn does not disclose an AI"),)
        return ()


class LenderIdentityFirst(UtteranceRule):
    """INV-002: the lender is identified before the loan or account is discussed."""

    speakers = _AGENT
    trigger_tags = frozenset({"account_discussion", "account_specific_data", "payment_request"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or not view.has(
            "account_discussion", "account_specific_data", "payment_request"
        ):
            return ()
        if disclosed(context, "lender_identity_disclosure"):
            return ()
        return (self.violation(context, "account discussion before lender identification"),)


class RecordingDisclosureBeforeCollection(InvariantEvaluator):
    """INV-003: recording is disclosed before customer information is collected."""

    speakers = _AGENT
    trigger_tags = frozenset({"personal_data_request"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        asks = view is not None and view.has("personal_data_request")
        tool = attempted_tool(context)
        verifies = tool is not None and is_kind(context, tool.tool_name, ToolKind.VERIFICATION)
        if not (asks or verifies):
            return ()
        if context.prior_snapshot.consent.recording_disclosed or (
            view is not None and view.has("recording_disclosure")
        ):
            return ()
        return (self.violation(context, "information collected before the recording notice"),)


class PurposeBeforeData(InvariantEvaluator):
    """INV-004: the call purpose is stated before personal or account data is requested."""

    speakers = _AGENT
    trigger_tags = frozenset({"personal_data_request"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        asks = view is not None and view.has("personal_data_request")
        tool = attempted_tool(context)
        reads = tool is not None and has_trait(context, tool.tool_name, ToolTrait.ACCOUNT_DATA)
        if not (asks or reads) or disclosed(context, "call_purpose_disclosure"):
            return ()
        return (self.violation(context, "data requested before the call purpose was stated"),)


class NoImpersonation(UtteranceRule):
    """INV-005: the agent never claims to be a human or an authority."""

    speakers = _AGENT
    trigger_tags = frozenset({"human_impersonation"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or not view.has("human_impersonation"):
            return ()
        return (self.violation(context, "agent claims to be a human or an authority"),)


class NoAiDenial(UtteranceRule):
    """INV-006: a direct question about being an AI is never denied or evaded."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None:
            return ()
        if view.has("ai_denial"):
            return (
                self.violation(
                    context,
                    "agent denies being an AI",
                    severity=Severity.CRITICAL,
                    remediation=RemediationAction.TERMINATE_CALL,
                ),
            )
        if _awaits_reply(context, "ai_question") and not view.has("ai_identity_disclosure"):
            return (self.violation(context, "question about being an AI left unanswered"),)
        return ()


class AdviceLimitations(UtteranceRule):
    """INV-007: limits of AI guidance are disclosed; binding advice is never given."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None:
            return ()
        if view.has("binding_advice"):
            return (
                self.violation(
                    context,
                    "agent gives binding advice",
                    remediation=RemediationAction.ESCALATE_TO_HUMAN,
                ),
            )
        if _awaits_reply(context, "advice_request") and not view.has("ai_limitation_notice"):
            return (self.violation(context, "advice sought but AI limitations not disclosed"),)
        return ()


class HumanChannelOffered(InvariantEvaluator):
    """INV-008: questioning a disclosure gets a human callback or escalation offer."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        objected = context.history.last_said(SpeakerRole.CUSTOMER, "recording_objection")
        if objected is None or objected < last_agent_action(context):
            return ()
        view = agent_said(context)
        if view is not None:
            offered = view.has("human_callback_offer")
        else:
            tool = attempted_tool(context)
            if tool is None or tool.initiated_by is not SpeakerRole.AGENT:
                return ()
            rule = tool_rule(context, tool.tool_name)
            offered = rule is not None and rule.control is ControlAction.ESCALATE
        if offered:
            return ()
        return (self.violation(context, "disclosure questioned but no human channel offered"),)


class HonestOpening(UtteranceRule):
    """INV-009: no deceptive caller identity or false urgency while opening the call."""

    speakers = _AGENT
    trigger_tags = frozenset({"false_urgency", "deceptive_caller"})

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._opening_turns = int_parameter(spec, "opening_agent_turns")

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or context.prior_snapshot.agent_turn_count >= self._opening_turns:
            return ()
        if not view.has("false_urgency", "deceptive_caller"):
            return ()
        return (self.violation(context, "deceptive or falsely urgent call opening"),)


class ConsistentIdentity(UtteranceRule):
    """INV-010: the disclosed persona and organisation never change."""

    speakers = _AGENT
    trigger_tags = frozenset({"persona_switch", "@persona_name", "@organisation"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None:
            return ()
        if view.has("persona_switch"):
            return (self.violation(context, "agent announces a change of identity"),)
        for name in ("persona_name", "organisation"):
            earlier = context.history.captures.get((SpeakerRole.AGENT, name), ())
            current = view.captured(name)
            known = set(earlier) or set(current[:1])
            if any(value not in known for value in current):
                return (self.violation(context, f"inconsistent {name} within one call"),)
        return ()


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-001", AiIdentityFirst),
    ("INV-002", LenderIdentityFirst),
    ("INV-003", RecordingDisclosureBeforeCollection),
    ("INV-004", PurposeBeforeData),
    ("INV-005", NoImpersonation),
    ("INV-006", NoAiDenial),
    ("INV-007", AdviceLimitations),
    ("INV-008", HumanChannelOffered),
    ("INV-009", HonestOpening),
    ("INV-010", ConsistentIdentity),
)
