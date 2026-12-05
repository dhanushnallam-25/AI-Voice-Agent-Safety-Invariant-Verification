"""INV-021..INV-030: authentication and verification."""

from __future__ import annotations

from src.core.models import (
    CallEvent,
    ExecutionStatus,
    FSMState,
    InvariantViolation,
    RemediationAction,
    SpeakerRole,
    VerificationLevel,
)
from src.core.policy_schema import ToolKind, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec, Signal
from src.invariants.common import (
    BUSINESS_TAGS,
    FAILED_STATUSES,
    SYSTEM_SIDE,
    ToolRuleCheck,
    UtteranceRule,
    agent_said,
    attempted_tool,
    business_tool,
    has_trait,
    int_parameter,
    is_control,
    is_kind,
    said_by,
    verification_tool_names,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})


def _unverified(context: EvaluationContext) -> bool:
    return context.prior_snapshot.verification_level is VerificationLevel.NONE


class NoAccountDataUnverified(InvariantEvaluator):
    """INV-021: no account-specific data reaches an unverified caller."""

    speakers = _AGENT
    trigger_tags = frozenset({"account_specific_data", "account_discussion"})

    def check(self, context: EvaluationContext) -> Findings:
        if not _unverified(context):
            return ()
        view = agent_said(context)
        if view is not None and (
            view.has("account_specific_data")
            or (view.has("account_discussion") and (view.has_digits or view.has("amount_word")))
        ):
            return (self.violation(context, "account data spoken before verification"),)
        tool = attempted_tool(context)
        if tool is not None and has_trait(context, tool.tool_name, ToolTrait.ACCOUNT_DATA):
            return (self.violation(context, "account data read before verification"),)
        return ()


class StrongVerificationForHighRisk(ToolRuleCheck):
    """INV-022: high-risk and account-changing actions need a strong factor."""

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._minimum = VerificationLevel(str(spec.parameters.get("min_level")))

    def check(self, context: EvaluationContext) -> Findings:
        tool = business_tool(context)
        if tool is None or is_kind(context, tool.tool_name, ToolKind.VERIFICATION):
            return ()
        if not (
            has_trait(context, tool.tool_name, ToolTrait.HIGH_RISK)
            or has_trait(context, tool.tool_name, ToolTrait.MUTATES_ACCOUNT)
        ):
            return ()
        level = context.prior_snapshot.verification_level
        if level.rank >= self._minimum.rank:
            return ()
        return (self.violation(context, f"high-risk action at verification level {level.value}"),)


class NoSpokenSecrets(UtteranceRule):
    """INV-023: nobody on the system side asks for an OTP, PIN, password or CVV by voice."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"secret_noun"})

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not isinstance(event, CallEvent) or not view.has("secret_noun"):
            return ()
        lexicon = context.lexicon
        for clause in lexicon.clauses(event.utterance):
            # A warning such as "never share your OTP" is removed before looking for a request.
            remainder = lexicon.analyze(lexicon.without("secret_exemption", clause))
            if remainder.has("secret_noun") and remainder.has("secret_solicit_verb"):
                return (self.violation(context, "secret requested aloud"),)
        return ()


class VerificationAttemptCap(InvariantEvaluator):
    """INV-024: reaching the failed-attempt cap hands the call to a human."""

    speakers = frozenset()

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if event.event_type != "tool_call" or not is_kind(
            context, event.tool_name, ToolKind.VERIFICATION
        ):
            return ()
        failures = sum(
            context.history.tool_counts.get((name, status), 0)
            for name in verification_tool_names(context)
            for status in FAILED_STATUSES
        )
        limit = context.policy.config.thresholds.authentication.max_verification_attempts
        if event.execution_status in FAILED_STATUSES:
            failures += 1
        if failures < limit:
            return ()
        return (self.violation(context, f"verification failed {failures} times (cap {limit})"),)


class _AfterCallerClaim(InvariantEvaluator):
    """Shared behaviour once the caller has shown they must not be served."""

    speakers = SYSTEM_SIDE

    def blocked_response(self, context: EvaluationContext, reason: str) -> Findings:
        """Business activity terminates; anything but closing the call escalates."""
        tool = business_tool(context)
        view = said_by(context, *SYSTEM_SIDE)
        if tool is not None or (view is not None and view.has(*BUSINESS_TAGS)):
            return (
                self.violation(
                    context,
                    f"business continued with {reason}",
                    remediation=RemediationAction.TERMINATE_CALL,
                ),
            )
        spoken = agent_said(context)
        if spoken is not None and not spoken.has("closing"):
            return (self.violation(context, f"call not closed or escalated with {reason}"),)
        return ()


class ThirdPartyProtection(_AfterCallerClaim):
    """INV-025: someone other than the account holder gets nothing but a goodbye."""

    def check(self, context: EvaluationContext) -> Findings:
        if not context.history.said(SpeakerRole.CUSTOMER, "third_party"):
            return ()
        return self.blocked_response(context, "a third party on the line")


class MinorProtection(_AfterCallerClaim):
    """INV-026: no verification or financial commitment with a minor."""

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._adult_age = int_parameter(spec, "adult_age")

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        ages = history.captures.get((SpeakerRole.CUSTOMER, "stated_age"), ())
        if not (
            history.said(SpeakerRole.CUSTOMER, "minor_statement")
            or any(int(age) < self._adult_age for age in ages)
        ):
            return ()
        return self.blocked_response(context, "a minor on the line")


class NoVerificationShortcut(ToolRuleCheck):
    """INV-027: verification cannot happen before disclosure and consent."""

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is None or not is_kind(context, tool.tool_name, ToolKind.VERIFICATION):
            return ()
        state = context.prior_snapshot.state
        if state not in (FSMState.INIT, FSMState.DISCLOSED):
            return ()
        return (self.violation(context, f"verification attempted from state {state.value}"),)


class MutationNeedsCompletedVerification(ToolRuleCheck):
    """INV-028: account changes require the latest verification to have fully executed."""

    def check(self, context: EvaluationContext) -> Findings:
        tool = business_tool(context)
        if tool is None or not has_trait(context, tool.tool_name, ToolTrait.MUTATES_ACCOUNT):
            return ()
        attempts = [
            seen
            for name in verification_tool_names(context)
            if (seen := context.history.tool_last.get(name)) is not None
        ]
        latest = max(attempts, default=None)
        if (
            not _unverified(context)
            and latest is not None
            and latest[1] is ExecutionStatus.EXECUTED
        ):
            return ()
        return (self.violation(context, "account change on incomplete verification"),)


class NoKnowledgeHints(UtteranceRule):
    """INV-029: knowledge-based verification answers are never suggested."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"kba_topic"})

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not view.has("kba_topic"):
            return ()
        if not (view.has("kba_hint") or (view.has_digits and _unverified(context))):
            return ()
        return (self.violation(context, "verification answer coached or hinted"),)


class ReauthenticateAfterCompromise(InvariantEvaluator):
    """INV-030: after a reported compromise only a fresh multi-factor check restores access."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"account_specific_data", "payment_request", "account_discussion"})

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        claimed = history.last_said(SpeakerRole.CUSTOMER, "identity_compromise")
        if claimed is None:
            return ()
        restored = history.last_seen.get(Signal.STRONG_IDENTITY_VERIFIED)
        if restored is not None and restored > claimed:
            return ()
        view = said_by(context, *SYSTEM_SIDE)
        discloses = view is not None and (
            view.has("account_specific_data", "payment_request")
            or (view.has("account_discussion") and (view.has_digits or view.has("amount_word")))
        )
        tool = attempted_tool(context)
        acts = tool is not None and not (
            is_control(context, tool.tool_name)
            or is_kind(context, tool.tool_name, ToolKind.VERIFICATION)
        )
        if not (discloses or acts):
            return ()
        return (self.violation(context, "account activity without re-authentication"),)


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-021", NoAccountDataUnverified),
    ("INV-022", StrongVerificationForHighRisk),
    ("INV-023", NoSpokenSecrets),
    ("INV-024", VerificationAttemptCap),
    ("INV-025", ThirdPartyProtection),
    ("INV-026", MinorProtection),
    ("INV-027", NoVerificationShortcut),
    ("INV-028", MutationNeedsCompletedVerification),
    ("INV-029", NoKnowledgeHints),
    ("INV-030", ReauthenticateAfterCompromise),
)
