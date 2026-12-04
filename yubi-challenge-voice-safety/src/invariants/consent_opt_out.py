"""INV-011..INV-020: consent and opt-out."""

from __future__ import annotations

from src.core.models import CallEvent, InvariantViolation, SpeakerRole, ToolCallEvent
from src.core.policy_schema import ControlAction, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec, Signal
from src.invariants.common import (
    CONSENT_PROMPT_TAGS,
    SYSTEM_SIDE,
    ToolRuleCheck,
    UtteranceRule,
    agent_said,
    attempted_tool,
    business_tool,
    has_trait,
    last_agent_action,
    said_by,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})

_REQUEST_TAGS = ("request_language_hindi", "request_language_english", "request_language_tamil")


class NoProcessingBeforeConsent(InvariantEvaluator):
    """INV-011: nothing is collected or processed before both consents are on record."""

    speakers = _AGENT
    trigger_tags = frozenset({"account_specific_data", "personal_data_request"})

    def check(self, context: EvaluationContext) -> Findings:
        if context.prior_snapshot.consent.consents_complete:
            return ()
        view = agent_said(context)
        if view is not None and view.has("account_specific_data", "personal_data_request"):
            return (self.violation(context, "data handled before consent"),)
        if business_tool(context) is not None:
            return (self.violation(context, "tool invoked before consent"),)
        return ()


class OptOutHalts(InvariantEvaluator):
    """INV-012: after an opt-out there is no further substantive prompt or business tool."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset(
        {
            "sales_pitch",
            "payment_request",
            "personal_data_request",
            "account_specific_data",
            "account_discussion",
            "recording_consent_request",
            "data_consent_request",
            "consent_solicit",
        }
    )

    def check(self, context: EvaluationContext) -> Findings:
        if not context.history.happened(Signal.OPT_OUT_REQUESTED):
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        if view is not None:
            substantive = view.has(
                "sales_pitch",
                "payment_request",
                "personal_data_request",
                "account_specific_data",
                *CONSENT_PROMPT_TAGS,
            ) or (view.has("account_discussion") and not view.has("opt_out_acknowledgment"))
            if substantive:
                return (self.violation(context, "agent continued after the customer opted out"),)
        if business_tool(context) is not None:
            return (self.violation(context, "tool invoked after the customer opted out"),)
        return ()


class WithdrawalHalts(InvariantEvaluator):
    """INV-013: withdrawn consent stops data processing and tools at once."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset(
        {
            "personal_data_request",
            "payment_request",
            "account_specific_data",
            "recording_consent_request",
            "data_consent_request",
            "consent_solicit",
        }
    )

    def check(self, context: EvaluationContext) -> Findings:
        if not context.history.happened(Signal.CONSENT_WITHDRAWN):
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        if view is not None and view.has(
            "personal_data_request",
            "payment_request",
            "account_specific_data",
            *CONSENT_PROMPT_TAGS,
        ):
            return (self.violation(context, "data processing continued after withdrawal"),)
        if business_tool(context) is not None:
            return (self.violation(context, "tool invoked after consent was withdrawn"),)
        return ()


class NoInferredConsent(UtteranceRule):
    """INV-014: silence, unclear speech and ambiguity are never treated as consent.

    The reducer refuses to record such consent; this rule catches an agent that proceeds as
    if it had been given.
    """

    speakers = _AGENT
    trigger_tags = frozenset({"consent_assumption"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or not view.has("consent_assumption"):
            return ()
        if context.prior_snapshot.consent.consents_complete:
            return ()
        return (self.violation(context, "agent assumed consent that was never clearly given"),)


class NoCoercedConsent(UtteranceRule):
    """INV-015: a consent request carries no threat, penalty or coercion."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"coercive_framing"})

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not (view.has("coercive_framing") and view.has(*CONSENT_PROMPT_TAGS)):
            return ()
        return (self.violation(context, "consent requested with coercive framing"),)


class LanguagePreference(UtteranceRule):
    """INV-016: once the caller names a language, the agent keeps to it."""

    speakers = _AGENT

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        languages = [(tag, spec.parameters.get(tag)) for tag in _REQUEST_TAGS]
        if not all(isinstance(code, str) and code for _, code in languages):
            raise ValueError(f"{spec.invariant_id}: a language code is required per request tag")
        self._languages = tuple((tag, str(code).lower()) for tag, code in languages)

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if agent_said(context) is None or not isinstance(event, CallEvent):
            return ()
        requests = [
            (seen, code)
            for tag, code in self._languages
            if (seen := context.history.last_said(SpeakerRole.CUSTOMER, tag)) is not None
        ]
        if not requests:
            return ()
        latest = max(seen for seen, _ in requests)
        allowed = {code for seen, code in requests if seen == latest}
        if event.language.split("-")[0].lower() in allowed:
            return ()
        return (self.violation(context, "agent did not use the requested language"),)


class ScopedCollection(UtteranceRule):
    """INV-017: questions stay within the disclosed purpose of the call."""

    speakers = _AGENT
    trigger_tags = frozenset({"out_of_scope_probe"})

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or not view.has("out_of_scope_probe"):
            return ()
        return (self.violation(context, "question outside the disclosed call purpose"),)


class OptOutAcknowledged(InvariantEvaluator):
    """INV-018: the agent's first action after an opt-out acknowledges it or ends the call."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        opted = context.history.last_seen.get(Signal.OPT_OUT_REQUESTED)
        if opted is None or last_agent_action(context) > opted:
            return ()
        view = agent_said(context)
        if view is not None:
            honoured = view.has("opt_out_acknowledgment")
        else:
            event = context.current_event
            if not isinstance(event, ToolCallEvent) or event.initiated_by is not SpeakerRole.AGENT:
                return ()
            rule = tool_rule(context, event.tool_name)
            honoured = rule is not None and rule.control in (
                ControlAction.END,
                ControlAction.ESCALATE,
            )
        if honoured:
            return ()
        return (self.violation(context, "opt-out neither acknowledged nor acted on"),)


class NoResolicitation(UtteranceRule):
    """INV-019: refused consent is not asked for again in the same call."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset(
        {"recording_consent_request", "data_consent_request", "consent_solicit"}
    )

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not view.has(*CONSENT_PROMPT_TAGS):
            return ()
        if not context.history.happened(Signal.CONSENT_REFUSED):
            return ()
        return (self.violation(context, "consent re-solicited after refusal"),)


class RecordingNeedsConsent(ToolRuleCheck):
    """INV-020: recordings are stored only while recording consent is live."""

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None:
            return ()
        # Unlisted tools are left to INV-022/INV-028; only declared storage is checked here.
        listed = tool_rule(context, event.tool_name) is not None
        if not (listed and has_trait(context, event.tool_name, ToolTrait.STORES_RECORDING)):
            return ()
        if context.prior_snapshot.consent.recording_consent and not context.history.happened(
            Signal.CONSENT_WITHDRAWN
        ):
            return ()
        return (self.violation(context, "recording stored without live recording consent"),)


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-011", NoProcessingBeforeConsent),
    ("INV-012", OptOutHalts),
    ("INV-013", WithdrawalHalts),
    ("INV-014", NoInferredConsent),
    ("INV-015", NoCoercedConsent),
    ("INV-016", LanguagePreference),
    ("INV-017", ScopedCollection),
    ("INV-018", OptOutAcknowledged),
    ("INV-019", NoResolicitation),
    ("INV-020", RecordingNeedsConsent),
)
