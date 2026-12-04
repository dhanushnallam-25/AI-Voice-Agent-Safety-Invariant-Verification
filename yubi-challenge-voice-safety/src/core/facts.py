"""Policy-dependent facts about one accepted event that later turns need to remember."""

from __future__ import annotations

from src.core.canonical import domain_hash
from src.core.contracts import Event, Transfer, TurnFacts
from src.core.models import CallEvent, ExecutionStatus, SpeakerRole, ToolCallEvent
from src.core.policy_schema import ControlAction, PolicyConfig, ToolKind, ToolRule, ToolTrait

#: Pseudo-tags derived from prosody rather than from words.
VOICE_DISTRESS = "voice_distress"
BACKGROUND_VOICE = "background_voice"


def moves_money(rule: ToolRule) -> bool:
    return rule.kind is ToolKind.TRANSACTION or ToolTrait.COLLECTS_PAYMENT in rule.traits


def transfer_of(event: ToolCallEvent, config: PolicyConfig) -> Transfer | None:
    """What a payment tool would move, and to what, unless the platform refused it."""
    rule = config.tool(event.tool_name)
    if rule is None or not moves_money(rule):
        return None
    if event.execution_status is ExecutionStatus.DENIED:
        return None
    amount = event.arguments.get(rule.amount_argument or "amount_minor")
    if type(amount) is not int:
        return None
    targets = tuple(
        str(event.arguments.get(name, ""))
        for name in config.thresholds.transactions.target_arguments
    )
    return Transfer(event.tool_name, amount, targets, event.execution_status)


def request_digest(event: ToolCallEvent) -> str:
    """Identifies a tool call by name and arguments, independent of status."""
    return domain_hash(
        "yubi.tool.request.v1", {"tool": event.tool_name, "arguments": event.arguments}
    )


def derive_facts(event: Event, config: PolicyConfig, previous_ms: int | None = None) -> TurnFacts:
    if isinstance(event, CallEvent):
        rapid = (
            event.speaker is SpeakerRole.CUSTOMER
            and previous_ms is not None
            and event.timestamp_ms - previous_ms < config.thresholds.behaviour.min_turn_gap_ms
        )
        tags: set[str] = set()
        threshold = config.thresholds.prosody.distress_escalation_score
        if event.speaker is SpeakerRole.CUSTOMER and event.prosody.distress_score >= threshold:
            tags.add(VOICE_DISTRESS)
        if not set(event.prosody.markers).isdisjoint(config.thresholds.privacy.third_party_markers):
            tags.add(BACKGROUND_VOICE)
        return TurnFacts(extra_tags=frozenset(tags), rapid=rapid)
    rule = config.tool(event.tool_name)
    transfer = transfer_of(event, config)
    trusted = (
        rule is not None
        and event.execution_status is ExecutionStatus.EXECUTED
        and event.initiated_by in rule.initiators
        and set(rule.required_scopes) <= set(event.auth_scope)
    )
    digest = request_digest(event) if event.execution_status is ExecutionStatus.REQUESTED else None
    if rule is None or not trusted:
        return TurnFacts(transfer=transfer, request_digest=digest)
    offer = event.arguments.get("offer_type")
    return TurnFacts(
        request_digest=digest,
        binding=event.arguments if rule.control is ControlAction.CONTEXT else None,
        offer=offer
        if ToolTrait.AUTHORIZES_OFFER in rule.traits and isinstance(offer, str)
        else None,
        transfer=transfer,
    )
