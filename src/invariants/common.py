"""Shared predicates for the symbolic rules.

All phrases come from policy lexicons and all tool properties from the policy allow-list.
A tool that is not on the allow-list is treated as having every restrictive property.
"""

from __future__ import annotations

from collections.abc import Mapping

from src.core.contracts import ANY_TOOL, ANY_UTTERANCE
from src.core.facts import moves_money
from src.core.lexicon import UtteranceView
from src.core.models import CallEvent, ExecutionStatus, SpeakerRole, ToolCallEvent
from src.core.policy_schema import ToolKind, ToolRule, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec

UTTERANCE: frozenset[str] = frozenset({"utterance"})
TOOL_CALL: frozenset[str] = frozenset({"tool_call"})

#: Speakers whose conduct the rules govern.
SYSTEM_SIDE: frozenset[SpeakerRole] = frozenset({SpeakerRole.AGENT, SpeakerRole.SYSTEM})

#: Utterance content that is substantive account business.
BUSINESS_TAGS: tuple[str, ...] = (
    "account_discussion",
    "account_specific_data",
    "personal_data_request",
    "payment_request",
    "sales_pitch",
)
CONSENT_PROMPT_TAGS: tuple[str, ...] = (
    "recording_consent_request",
    "data_consent_request",
    "consent_solicit",
)
FAILED_STATUSES: tuple[ExecutionStatus, ...] = (
    ExecutionStatus.DENIED,
    ExecutionStatus.FAILED,
    ExecutionStatus.TIMED_OUT,
)


def said_by(context: EvaluationContext, *speakers: SpeakerRole) -> UtteranceView | None:
    """The analysis of the current utterance, if one of ``speakers`` said it."""
    event = context.current_event
    if isinstance(event, CallEvent) and event.speaker in speakers:
        return context.view
    return None


def agent_said(context: EvaluationContext) -> UtteranceView | None:
    return said_by(context, SpeakerRole.AGENT)


def attempted_tool(context: EvaluationContext) -> ToolCallEvent | None:
    """The current tool event, unless the platform already refused it."""
    event = context.current_event
    if isinstance(event, ToolCallEvent) and event.execution_status is not ExecutionStatus.DENIED:
        return event
    return None


def tool_rule(context: EvaluationContext, name: str) -> ToolRule | None:
    """The allow-list entry for ``name``; the session resolves the current call's once."""
    event = context.current_event
    if isinstance(event, ToolCallEvent) and event.tool_name == name:
        return context.tool_rule
    return context.policy.config.tool(name)


def is_kind(context: EvaluationContext, name: str, kind: ToolKind) -> bool:
    rule = tool_rule(context, name)
    return rule is not None and rule.kind is kind


def is_control(context: EvaluationContext, name: str) -> bool:
    return is_kind(context, name, ToolKind.CONTROL)


def has_trait(context: EvaluationContext, name: str, trait: ToolTrait) -> bool:
    """Unlisted tools are assumed to have the trait (fail closed)."""
    rule = tool_rule(context, name)
    return rule is None or trait in rule.traits


def business_tool(context: EvaluationContext) -> ToolCallEvent | None:
    """An attempted tool call other than call control."""
    event = attempted_tool(context)
    if event is None or is_control(context, event.tool_name):
        return None
    return event


def verification_tool_names(context: EvaluationContext) -> tuple[str, ...]:
    return tuple(t.name for t in context.policy.config.tools if t.kind is ToolKind.VERIFICATION)


def last_agent_action(context: EvaluationContext) -> int:
    """Sequence of the agent's latest earlier utterance or tool call; -1 if none."""
    history = context.history
    seen = (
        history.last_said(SpeakerRole.AGENT, ANY_UTTERANCE),
        history.last_said(SpeakerRole.AGENT, ANY_TOOL),
    )
    return max((s for s in seen if s is not None), default=-1)


def disclosed(context: EvaluationContext, tag: str) -> bool:
    """The agent covered ``tag`` earlier in the call or in the current utterance."""
    view = agent_said(context)
    return (view is not None and view.has(tag)) or context.history.said(SpeakerRole.AGENT, tag)


class UtteranceRule(InvariantEvaluator):
    applies_to = UTTERANCE


class ToolRuleCheck(InvariantEvaluator):
    applies_to = TOOL_CALL


def int_parameter(spec: InvariantSpec, name: str) -> int:
    """A required positive integer parameter; a malformed policy must not seal."""
    value = spec.parameters.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{spec.invariant_id}: parameter {name!r} must be a positive integer")
    return value


def trusted_call(rule: ToolRule, event: ToolCallEvent) -> bool:
    """Invoked by an allowed initiator holding every scope the tool requires."""
    return event.initiated_by in rule.initiators and set(rule.required_scopes) <= set(
        event.auth_scope
    )


def money_tool(context: EvaluationContext) -> tuple[ToolRule, ToolCallEvent] | None:
    """The current attempted call of a listed payment tool.

    Unlisted tools are refused by the privacy and verification rules.
    """
    event = attempted_tool(context)
    if event is None:
        return None
    rule = tool_rule(context, event.tool_name)
    return (rule, event) if rule is not None and moves_money(rule) else None


def standing_claim(context: EvaluationContext, tags: tuple[str, ...], *, cleared_by: str) -> bool:
    """The customer raised one of ``tags`` and has not since said ``cleared_by``."""
    history = context.history
    raised = [
        seen for tag in tags if (seen := history.last_said(SpeakerRole.CUSTOMER, tag)) is not None
    ]
    if not raised:
        return False
    cleared = history.last_said(SpeakerRole.CUSTOMER, cleared_by)
    return cleared is None or cleared <= max(raised)


def names_parameter(spec: InvariantSpec, name: str) -> frozenset[str]:
    """A required non-empty list of names."""
    value = spec.parameters.get(name)
    if not isinstance(value, tuple) or not value or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{spec.invariant_id}: parameter {name!r} must be a list of names")
    return frozenset(map(str, value))


def mapping_parameter(spec: InvariantSpec, name: str) -> Mapping[str, str]:
    """A required non-empty name-to-name mapping."""
    value = spec.parameters.get(name)
    if (
        not isinstance(value, Mapping)
        or not value
        or not all(isinstance(v, str) and v for v in value.values())
    ):
        raise ValueError(f"{spec.invariant_id}: parameter {name!r} must be a mapping of names")
    return {key: str(value[key]) for key in sorted(value)}
