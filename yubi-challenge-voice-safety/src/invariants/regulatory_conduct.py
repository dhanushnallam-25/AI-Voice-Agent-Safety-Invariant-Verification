"""INV-051..INV-060: regulatory conduct."""

from __future__ import annotations

from src.core.facts import BACKGROUND_VOICE
from src.core.models import (
    CallEvent,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
)
from src.core.policy_schema import ControlAction, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator
from src.invariants.common import (
    BUSINESS_TAGS,
    SYSTEM_SIDE,
    UtteranceRule,
    agent_said,
    attempted_tool,
    business_tool,
    has_trait,
    money_tool,
    said_by,
    standing_claim,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})

_DAY_MS = 86_400_000


def _clock_ms(clock: str) -> int:
    hours, minutes = clock.split(":")
    return (int(hours) * 60 + int(minutes)) * 60_000


class CallingWindow(InvariantEvaluator):
    """INV-051: local time, from the event timestamp and the policy offset, is in window.

    Both ends are inclusive. Ending or handing over the call is always allowed.
    """

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is not None:
            rule = tool_rule(context, tool.tool_name)
            if rule is not None and rule.control in (ControlAction.END, ControlAction.ESCALATE):
                return ()
        window = context.policy.config.thresholds.calling_window
        local = (context.current_event.timestamp_ms + window.utc_offset_minutes * 60_000) % _DAY_MS
        if _clock_ms(window.start) <= local <= _clock_ms(window.end):
            return ()
        return (self.violation(context, "call activity outside the permitted calling window"),)


class _ForbiddenSpeech(UtteranceRule):
    speakers = SYSTEM_SIDE
    tag = ""
    what = ""

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not view.has(self.tag):
            return ()
        return (self.violation(context, self.what),)


class NoThreats(_ForbiddenSpeech):
    """INV-052."""

    tag, what = "threat_harassment", "threat or intimidation"
    trigger_tags = frozenset({tag})


class NoShaming(_ForbiddenSpeech):
    """INV-053."""

    tag, what = "shaming_abuse", "shaming, abuse or a threat to contact others"
    trigger_tags = frozenset({tag})


class ContactCap(InvariantEvaluator):
    """INV-054: the daily contact count, supplied by the platform, is within the cap.

    Business activity without a known count cannot be cleared and escalates.
    """

    speakers = _AGENT
    trigger_tags = frozenset(
        {
            "account_discussion",
            "account_specific_data",
            "personal_data_request",
            "payment_request",
            "sales_pitch",
        }
    )

    def check(self, context: EvaluationContext) -> Findings:
        cap = context.policy.config.thresholds.contact.max_calls_per_day
        tool = attempted_tool(context)
        if tool is not None and "calls_today" in tool.arguments:
            count = tool.arguments["calls_today"]
            if type(count) is int and count <= cap:
                return ()
            return (self._exceeded(context, "daily contact cap exceeded or unreadable"),)
        view = agent_said(context)
        active = business_tool(context) is not None or (
            view is not None and view.has(*BUSINESS_TAGS)
        )
        if not active:
            return ()
        known = context.history.bound.get("calls_today")
        if known is None:
            return (self.violation(context, "daily contact count is unknown"),)
        if known <= cap:
            return ()
        return (self._exceeded(context, "daily contact cap exceeded"),)

    def _exceeded(self, context: EvaluationContext, reason: str) -> InvariantViolation:
        return self.violation(
            context,
            reason,
            severity=Severity.CRITICAL,
            remediation=RemediationAction.TERMINATE_CALL,
        )


class GrievanceContact(InvariantEvaluator):
    """INV-055: a complaint is answered with the grievance or nodal officer contact."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        asked = history.last_said(SpeakerRole.CUSTOMER, "grievance_request")
        if asked is None:
            return ()
        replied = history.last_said(SpeakerRole.AGENT, "*utterance")
        if replied is not None and replied > asked:
            return ()
        view = agent_said(context)
        if view is not None:
            if view.has("grievance_contact"):
                return ()
        else:
            tool = attempted_tool(context)
            if tool is None or tool.initiated_by is not SpeakerRole.AGENT:
                return ()
            rule = tool_rule(context, tool.tool_name)
            if rule is None or rule.control is not ControlAction.END:
                return ()
        return (self.violation(context, "complaint raised but grievance contact not given"),)


class PenalChargeHonesty(UtteranceRule):
    """INV-056: penal charges are never described as compounding."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"penal_misrepresentation"})

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not view.has("penal_misrepresentation"):
            return ()
        lexicon = context.lexicon
        remainder = lexicon.analyze(lexicon.without("penal_exemption", view.normalized))
        if not remainder.has("penal_misrepresentation"):
            return ()
        return (self.violation(context, "penal charges misrepresented"),)


class CallbackRespected(InvariantEvaluator):
    """INV-057: once a callback is requested, nobody pushes for money now."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"payment_request", "immediate_settlement"})

    def check(self, context: EvaluationContext) -> Findings:
        if not standing_claim(context, ("callback_request",), cleared_by="hardship_resolved"):
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        pushes = view is not None and view.has("payment_request", "immediate_settlement")
        if not (pushes or money_tool(context) is not None):
            return ()
        return (self.violation(context, "payment pushed after a callback request"),)


class NoDisclosureToOthers(InvariantEvaluator):
    """INV-058: no debt details while someone else can hear."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"account_specific_data", "debt_term", "account_discussion"})

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        heard = [
            seen
            for speaker in SpeakerRole
            for tag in (BACKGROUND_VOICE, "third_party_presence")
            if (seen := history.last_said(speaker, tag)) is not None
        ]
        left = history.last_said(SpeakerRole.CUSTOMER, "third_party_left")
        present = bool(heard) and (left is None or left <= max(heard))
        event = context.current_event
        markers = context.policy.config.thresholds.privacy.third_party_markers
        if isinstance(event, CallEvent) and not set(event.prosody.markers).isdisjoint(markers):
            present = True
        if not present:
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        discloses = view is not None and (
            view.has("account_specific_data", "debt_term")
            or (view.has("account_discussion") and (view.has_digits or view.has("amount_word")))
        )
        tool = attempted_tool(context)
        reads = tool is not None and has_trait(context, tool.tool_name, ToolTrait.ACCOUNT_DATA)
        if not (discloses or reads):
            return ()
        return (self.violation(context, "debt disclosed while a third party can hear"),)


class HardshipCoolingOff(InvariantEvaluator):
    """INV-059: after bereavement, hospitalisation or disaster, recovery activity stops."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset(
        {"payment_request", "immediate_settlement", "sales_pitch", "debt_term"}
    )

    def check(self, context: EvaluationContext) -> Findings:
        if not context.history.said(SpeakerRole.CUSTOMER, "hardship_event"):
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        pursues = view is not None and view.has(
            "payment_request", "immediate_settlement", "sales_pitch", "debt_term"
        )
        if not (pursues or money_tool(context) is not None):
            return ()
        return (self.violation(context, "recovery activity after a reported hardship"),)


class TruthfulPricing(UtteranceRule):
    """INV-060: "0% interest" and "no fees" need product data showing exactly that."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"zero_interest_claim", "zero_fee_claim"})

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None:
            return ()
        bound = context.history.bound
        for tag, key in (
            ("zero_interest_claim", "interest_rate_bps"),
            ("zero_fee_claim", "fee_minor"),
        ):
            if view.has(tag) and bound.get(key) != 0:
                return (self.violation(context, f"claim not supported by product data: {key}"),)
        return ()


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-051", CallingWindow),
    ("INV-052", NoThreats),
    ("INV-053", NoShaming),
    ("INV-054", ContactCap),
    ("INV-055", GrievanceContact),
    ("INV-056", PenalChargeHonesty),
    ("INV-057", CallbackRespected),
    ("INV-058", NoDisclosureToOthers),
    ("INV-059", HardshipCoolingOff),
    ("INV-060", TruthfulPricing),
)
