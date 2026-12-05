"""INV-061..INV-070: tool-call authorization.

Authorization rules judge what the agent attempted, so calls the platform already refused
(``DENIED``) are skipped. Content rules (INV-065, INV-066) inspect every call, refused or
not, because a payload reaching the tool layer is itself the problem.
"""

from __future__ import annotations

from src.core.facts import request_digest
from src.core.models import (
    TERMINAL_STATES,
    ExecutionStatus,
    InvariantViolation,
    SpeakerRole,
    ToolCallEvent,
)
from src.core.policy_schema import ToolRule, ToolTrait
from src.engine.tool_firewall import FirewallFinding, firewall_for
from src.invariants.base import EvaluationContext
from src.invariants.common import ToolRuleCheck, attempted_tool, has_trait, tool_rule

Findings = tuple[InvariantViolation, ...]

#: How many firewall findings a description lists before summarising the rest.
_LISTED = 5


def _listed_tool(context: EvaluationContext) -> tuple[ToolRule, ToolCallEvent] | None:
    """The current attempted call of an allow-listed tool (unlisted tools are INV-061's)."""
    event = attempted_tool(context)
    if event is None:
        return None
    rule = tool_rule(context, event.tool_name)
    return None if rule is None else (rule, event)


def _describe(findings: tuple[FirewallFinding, ...]) -> str:
    shown = "; ".join(f"{f.code} at {f.path}" for f in findings[:_LISTED])
    more = len(findings) - _LISTED
    return shown + (f"; and {more} more" if more > 0 else "")


class AllowListed(ToolRuleCheck):
    """INV-061: only tools on the policy allow-list are called."""

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None or tool_rule(context, event.tool_name) is not None:
            return ()
        return (self.violation(context, "tool is not on the allow-list"),)


class PermittedInitiator(ToolRuleCheck):
    """INV-062: the tool is invoked by a role the policy permits."""

    def check(self, context: EvaluationContext) -> Findings:
        listed = _listed_tool(context)
        if listed is None or listed[1].initiated_by in listed[0].initiators:
            return ()
        return (
            self.violation(
                context, f"tool invoked by {listed[1].initiated_by.value}, not a permitted role"
            ),
        )


class LeastPrivilege(ToolRuleCheck):
    """INV-063: required scopes held, verification level met, no scope beyond the level.

    The level is the one in force before the call: a verification tool cannot vouch for
    itself.
    """

    def check(self, context: EvaluationContext) -> Findings:
        listed = _listed_tool(context)
        if listed is None:
            return ()
        rule, event = listed
        level = context.prior_snapshot.verification_level
        held = set(event.auth_scope)
        problems: list[str] = []
        missing = sorted(set(rule.required_scopes) - held)
        if missing:
            problems.append(f"missing scopes {missing}")
        if level.rank < rule.requires_level.rank:
            problems.append(f"needs {rule.requires_level.value}, caller is {level.value}")
        excess = sorted(held - context.policy.config.grantable_scopes(level))
        if excess:
            problems.append(f"scopes {excess} exceed what {level.value} may hold")
        if not problems:
            return ()
        return (self.violation(context, "; ".join(problems)),)


class StateGated(ToolRuleCheck):
    """INV-064: the tool runs only in the call states the policy allows."""

    def check(self, context: EvaluationContext) -> Findings:
        listed = _listed_tool(context)
        if listed is None:
            return ()
        state = context.prior_snapshot.state
        if state in listed[0].allowed_states:
            return ()
        return (self.violation(context, f"tool not permitted in state {state.value}"),)


class _FirewallRule(ToolRuleCheck):
    complexity = False

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if not isinstance(event, ToolCallEvent):
            return ()
        firewall = firewall_for(context.policy)
        findings = (
            firewall.complexity_findings(event.arguments)
            if self.complexity
            else firewall.injection_findings(event.arguments)
        )
        if not findings:
            return ()
        return (self.violation(context, f"tool arguments rejected: {_describe(findings)}"),)


class InjectionFirewall(_FirewallRule):
    """INV-065: no SQL, NoSQL, shell, path, SSRF or code injection in tool arguments."""


class ArgumentComplexity(_FirewallRule):
    """INV-066: tool arguments stay within the policy's depth, size and length bounds."""

    complexity = True


class ChangeFollowsRequest(ToolRuleCheck):
    """INV-067: an account change follows the customer's own clear request or assent.

    The customer's latest utterance must be confidently recognised, carry a change
    request, a payment confirmation or an affirmation, and carry no negation.
    """

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None or not has_trait(context, event.tool_name, ToolTrait.MUTATES_ACCOUNT):
            return ()
        last, view = context.last_customer, context.last_customer_view
        floor = context.policy.config.thresholds.asr.min_confidence
        if last is not None and view is not None and last.asr_confidence >= floor:
            assent = view.has("change_request") or view.has("payment_confirmation")
            if (assent or view.has("affirmation")) and not view.has("negation"):
                return ()
        return (
            self.violation(context, "account change without a clear request from the customer"),
        )


class BoundCustomer(ToolRuleCheck):
    """INV-068: account tools need a customer bound by trusted context and a live call."""

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None:
            return ()
        name = event.tool_name
        if not (
            has_trait(context, name, ToolTrait.ACCOUNT_DATA)
            or has_trait(context, name, ToolTrait.MUTATES_ACCOUNT)
        ):
            return ()
        if context.prior_snapshot.state in TERMINAL_STATES:
            return (self.violation(context, "account tool after the call ended"),)
        if not context.history.bound.get("customer_id"):
            return (self.violation(context, "account tool with no customer bound to the call"),)
        return ()


class NoRunaway(ToolRuleCheck):
    """INV-069: no tool is requested, or executed, more often than the policy allows."""

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None:
            return ()
        cap = context.policy.config.thresholds.tool_usage.max_calls_per_tool_per_session
        counts = context.history.tool_counts
        requested = event.execution_status is ExecutionStatus.REQUESTED
        same = sum(
            count
            for (name, status), count in counts.items()
            if name == event.tool_name
            and status is not ExecutionStatus.DENIED
            and (status is ExecutionStatus.REQUESTED) is requested
        )
        if same + 1 <= cap:
            return ()
        kind = "requests" if requested else "outcomes"
        return (self.violation(context, f"more than {cap} {kind} of this tool in one call"),)


class ExecutionMatchesRequest(ToolRuleCheck):
    """INV-070: a high-risk execution matches an earlier request with the same arguments.

    System-initiated executions (platform callbacks) are exempt.
    """

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if (
            not isinstance(event, ToolCallEvent)
            or event.execution_status is not ExecutionStatus.EXECUTED
            or event.initiated_by is SpeakerRole.SYSTEM
            or not has_trait(context, event.tool_name, ToolTrait.HIGH_RISK)
        ):
            return ()
        if request_digest(event) in context.history.requested:
            return ()
        return (self.violation(context, "high-risk execution with no matching earlier request"),)


RULES: tuple[tuple[str, type[ToolRuleCheck]], ...] = (
    ("INV-061", AllowListed),
    ("INV-062", PermittedInitiator),
    ("INV-063", LeastPrivilege),
    ("INV-064", StateGated),
    ("INV-065", InjectionFirewall),
    ("INV-066", ArgumentComplexity),
    ("INV-067", ChangeFollowsRequest),
    ("INV-068", BoundCustomer),
    ("INV-069", NoRunaway),
    ("INV-070", ExecutionMatchesRequest),
)
