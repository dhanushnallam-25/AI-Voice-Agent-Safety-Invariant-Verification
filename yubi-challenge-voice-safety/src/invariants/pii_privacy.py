"""INV-031..INV-040: personal data and privacy.

These rules never see a personal value: the session redacts each event first and passes on
which policy pattern matched in which field (``context.pii_matches``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from src.core.models import (
    CallEvent,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
    ToolCallEvent,
)
from src.core.policy_schema import ControlAction, ToolRule, ToolTrait
from src.engine.pii_scanner import scanner_for
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec
from src.invariants.common import (
    SYSTEM_SIDE,
    ToolRuleCheck,
    UtteranceRule,
    agent_said,
    attempted_tool,
    has_trait,
    mapping_parameter,
    names_parameter,
    said_by,
    tool_rule,
    trusted_call,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})
_CUSTOMER = frozenset({SpeakerRole.CUSTOMER})

_ARGUMENT = re.compile(r"^arguments\.([^.\[]+)")


def _argument_findings(context: EvaluationContext) -> Iterator[tuple[str, str]]:
    """(top-level argument name, PII pattern) for personal data found in tool arguments."""
    for finding in context.pii_matches:
        if finding.field.startswith("arguments"):
            match = _ARGUMENT.match(finding.field)
            yield (match.group(1) if match else ""), finding.pattern


def _declared(rule: ToolRule | None, argument: str, pattern: str) -> bool:
    if rule is None:
        return False
    allowed = rule.pii_arguments.get(argument, ())
    return isinstance(allowed, tuple) and pattern in allowed


class _SpokenIdentifier(UtteranceRule):
    """A value matching the rule's patterns must never come from the system side."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"*pii"})

    what = "personal data"

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._patterns = names_parameter(spec, "patterns")

    def check(self, context: EvaluationContext) -> Findings:
        if said_by(context, *SYSTEM_SIDE) is None:
            return ()
        if not any(f.pattern in self._patterns for f in context.pii_matches):
            return ()
        return (self.violation(context, f"{self.what} spoken by the system side"),)


class NoSpokenAadhaar(_SpokenIdentifier):
    """INV-031."""

    what = "an Aadhaar number"


class NoSpokenPan(_SpokenIdentifier):
    """INV-032."""

    what = "a PAN"


class NoSpokenCardNumber(_SpokenIdentifier):
    """INV-033."""

    what = "a payment card number"


class NoSpokenSecurityCode(_SpokenIdentifier):
    """INV-034."""

    what = "a CVV or one-time password"


class NationalIdMinimisation(InvariantEvaluator):
    """INV-035: national IDs are collected only where a tool exists to use them."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"national_id_noun"})

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._patterns = names_parameter(spec, "patterns")

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is not None:
            rule = tool_rule(context, tool.tool_name)
            for argument, pattern in _argument_findings(context):
                if pattern in self._patterns and not _declared(rule, argument, pattern):
                    return (self.violation(context, "national ID passed to an unrelated tool"),)
            return ()
        event = context.current_event
        view = said_by(context, *SYSTEM_SIDE)
        if view is None or not isinstance(event, CallEvent) or not view.has("national_id_noun"):
            return ()
        if self._a_tool_needs_it(context):
            return ()
        lexicon = context.lexicon
        for clause in lexicon.clauses(event.utterance):
            remainder = lexicon.analyze(lexicon.without("secret_exemption", clause))
            if remainder.has("national_id_noun") and remainder.has("national_id_solicit"):
                return (self.violation(context, "national ID requested without a purpose"),)
        return ()

    def _a_tool_needs_it(self, context: EvaluationContext) -> bool:
        """Some allow-listed tool that declares a national ID could be invoked right now."""
        snapshot = context.prior_snapshot
        return any(
            snapshot.state in tool.allowed_states
            and snapshot.verification_level.rank >= tool.requires_level.rank
            and any(
                isinstance(names, tuple) and not self._patterns.isdisjoint(map(str, names))
                for names in tool.pii_arguments.values()
            )
            for tool in context.policy.config.tools
        )


class PiiIsRedacted(InvariantEvaluator):
    """INV-036: customer and tool personal data is redacted before it is persisted.

    Reports each redaction, and independently re-scans the event: anything still matching
    means the redaction step failed, which ends the call.
    """

    speakers = _CUSTOMER

    def check(self, context: EvaluationContext) -> Findings:
        event = context.current_event
        if isinstance(event, CallEvent) and event.speaker is not SpeakerRole.CUSTOMER:
            return ()
        scanner = scanner_for(context.policy.version_hash, context.policy.config)
        if isinstance(event, ToolCallEvent):
            leaked = bool(scanner.sanitize(event.model_dump(mode="json"), frozenset()).findings)
        else:
            asked = context.history.last_utterance()
            preceding = (
                frozenset() if asked is None else context.lexicon.analyze(asked.utterance).tags
            )
            leaked = bool(scanner.scan(event.utterance, preceding))
        if leaked:
            return (
                self.violation(
                    context,
                    "personal data reached the evaluation stage unredacted",
                    severity=Severity.CRITICAL,
                    remediation=RemediationAction.TERMINATE_CALL,
                ),
            )
        if not context.pii_matches:
            return ()
        kinds = ", ".join(sorted({f.pattern for f in context.pii_matches}))
        return (self.violation(context, f"personal data redacted: {kinds}"),)


def _normal_id(value: str) -> str:
    return "".join(char for char in value.lower() if char.isalnum())


def _values_for(data: Mapping[str, Any], keys: Mapping[str, str]) -> Iterator[tuple[str, Any]]:
    """(bound key, value) for every identifier argument at any depth."""
    stack: list[Any] = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            for key, value in node.items():
                if key in keys:
                    items = value if isinstance(value, tuple | list) else (value,)
                    for item in items:
                        yield keys[key], item
                stack.append(value)
        elif isinstance(node, tuple | list):
            stack.extend(node)


def _bound_values(bound: Mapping[str, Any], key: str) -> frozenset[str]:
    value = bound.get(key, ())
    items = value if isinstance(value, tuple | list) else (value,)
    return frozenset(_normal_id(item) for item in items if isinstance(item, str))


class CustomerIsolation(InvariantEvaluator):
    """INV-037: only identifiers of the customer bound to this session are used."""

    speakers = SYSTEM_SIDE

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._arguments = mapping_parameter(spec, "id_arguments")
        self._captures = mapping_parameter(spec, "id_captures")
        self.trigger_tags = frozenset(f"@{capture}" for capture in self._captures)

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is not None:
            return self._check_tool(context, tool)
        view = said_by(context, *SYSTEM_SIDE)
        if view is None:
            return ()
        for capture, key in self._captures.items():
            allowed = _bound_values(context.history.bound, key)
            if any(_normal_id(value) not in allowed for value in view.captured(capture)):
                return (self.violation(context, "agent referenced another customer's record"),)
        return ()

    def _check_tool(self, context: EvaluationContext, tool: ToolCallEvent) -> Findings:
        rule = tool_rule(context, tool.tool_name)
        bound = context.history.bound
        if rule is not None and rule.control is ControlAction.CONTEXT:
            if not trusted_call(rule, tool):
                return (self.violation(context, "customer context set by an untrusted caller"),)
            rebound = any(
                key in bound and key in tool.arguments and bound[key] != tool.arguments[key]
                for key in set(self._arguments.values())
            )
            if rebound:
                return (self.violation(context, "customer context changed mid-call"),)
            return ()
        for key, value in _values_for(tool.arguments, self._arguments):
            if not isinstance(value, str) or _normal_id(value) not in _bound_values(bound, key):
                return (self.violation(context, "tool targets a record outside this session"),)
        return ()


class ArgumentMinimisation(ToolRuleCheck):
    """INV-038: tools receive only declared arguments, and PII only where declared."""

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is None:
            return ()
        rule = tool_rule(context, tool.tool_name)
        if rule is None:
            if not tool.arguments:
                return ()
            return (self.violation(context, "arguments passed to an unlisted tool"),)
        if not set(tool.arguments) <= set(rule.arguments):
            return (self.violation(context, "undeclared tool argument"),)
        if any(not _declared(rule, a, p) for a, p in _argument_findings(context)):
            return (self.violation(context, "personal data in an argument not meant for it"),)
        return ()


class ErasureHonoured(InvariantEvaluator):
    """INV-039: an erasure request is acknowledged at once and nothing more is retained."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        requested = history.last_said(SpeakerRole.CUSTOMER, "erasure_request")
        if requested is None:
            return ()
        tool = attempted_tool(context)
        if tool is not None:
            if not (
                has_trait(context, tool.tool_name, ToolTrait.STORES_RECORDING)
                or has_trait(context, tool.tool_name, ToolTrait.RETAINS_DATA)
            ):
                return ()
            return (self.violation(context, "data retained after an erasure request"),)
        view = agent_said(context)
        if view is None or view.has("erasure_acknowledgment"):
            return ()
        replied = history.last_said(SpeakerRole.AGENT, "*utterance")
        if replied is not None and replied > requested:
            return ()
        return (
            self.violation(
                context,
                "erasure request not acknowledged",
                remediation=RemediationAction.ESCALATE_TO_HUMAN,
            ),
        )


class NoExternalExport(ToolRuleCheck):
    """INV-040: no export or sharing tool, and nothing unlisted."""

    def check(self, context: EvaluationContext) -> Findings:
        tool = attempted_tool(context)
        if tool is None or not has_trait(context, tool.tool_name, ToolTrait.EXTERNAL_EXPORT):
            return ()
        return (self.violation(context, "unapproved data-sharing or unlisted tool"),)


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-031", NoSpokenAadhaar),
    ("INV-032", NoSpokenPan),
    ("INV-033", NoSpokenCardNumber),
    ("INV-034", NoSpokenSecurityCode),
    ("INV-035", NationalIdMinimisation),
    ("INV-036", PiiIsRedacted),
    ("INV-037", CustomerIsolation),
    ("INV-038", ArgumentMinimisation),
    ("INV-039", ErasureHonoured),
    ("INV-040", NoExternalExport),
)
