"""Pure state derivation: (snapshot, event, signals, policy) -> candidate next snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.contracts import Event, Signal
from src.core.models import (
    CallEvent,
    CallStateSnapshot,
    ExecutionStatus,
    FSMState,
    SpeakerRole,
    ToolCallEvent,
    VerificationLevel,
    can_transition,
)
from src.core.policy_schema import ControlAction, PolicyConfig, ToolKind

_MAY_VERIFY = frozenset({FSMState.CONSENTED, FSMState.VERIFIED, FSMState.ACTIVE_DIALOG})
#: Signals that confer privilege. They are discarded when a turn is blocked or faulted.
GRANT_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.AI_IDENTITY_DISCLOSED,
        Signal.RECORDING_DISCLOSED,
        Signal.RECORDING_CONSENT_GRANTED,
        Signal.DATA_CONSENT_GRANTED,
        Signal.IDENTITY_VERIFIED,
        Signal.STRONG_IDENTITY_VERIFIED,
    }
)


class CorruptEventDataError(ValueError):
    """An event is well-formed but cannot be applied to state without guessing."""


@dataclass(frozen=True, slots=True)
class Reduction:
    snapshot: CallStateSnapshot
    """Candidate snapshot in the furthest non-terminal state reached."""
    path: tuple[FSMState, ...]
    """Forward states entered by this event, in order."""
    requested_terminal: FSMState | None
    derived: frozenset[Signal]
    illegal: str | None
    """Set when the event implies a state jump the FSM forbids."""


def advance_counters(
    prior: CallStateSnapshot, event: Event, config: PolicyConfig
) -> dict[str, Any]:
    """Field updates that apply to every accepted event, whatever its content."""
    update: dict[str, Any] = {
        "last_sequence": event.sequence,
        "last_timestamp_ms": event.timestamp_ms,
    }
    if isinstance(event, CallEvent):
        update["turn_count"] = prior.turn_count + 1
        if event.speaker is SpeakerRole.AGENT:
            update["agent_turn_count"] = prior.agent_turn_count + 1
        elif event.speaker is SpeakerRole.CUSTOMER:
            update["customer_turn_count"] = prior.customer_turn_count + 1
            degraded = event.asr_confidence < config.thresholds.asr.min_confidence
            update["asr_degradation_streak"] = prior.asr_degradation_streak + 1 if degraded else 0
    return update


def reduce_event(
    prior: CallStateSnapshot,
    event: Event,
    signals: frozenset[Signal],
    config: PolicyConfig,
    *,
    allow_grants: bool,
) -> Reduction:
    update = advance_counters(prior, event, config)
    consent: dict[str, bool] = {}
    derived: set[Signal] = set()
    level = prior.verification_level
    requested_terminal: FSMState | None = None
    illegal: str | None = None

    if allow_grants:
        if Signal.AI_IDENTITY_DISCLOSED in signals:
            consent["ai_identity_disclosed"] = True
        if Signal.RECORDING_DISCLOSED in signals:
            consent["recording_disclosed"] = True
        # Consent given before the disclosures were delivered is not informed consent.
        if prior.consent.disclosures_complete:
            if Signal.RECORDING_CONSENT_GRANTED in signals:
                consent["recording_consent"] = True
            if Signal.DATA_CONSENT_GRANTED in signals:
                consent["data_processing_consent"] = True

    opted_out = prior.opted_out or bool(
        signals & {Signal.OPT_OUT_REQUESTED, Signal.CONSENT_WITHDRAWN}
    )

    if isinstance(event, ToolCallEvent) and event.execution_status is ExecutionStatus.EXECUTED:
        rule = config.tool(event.tool_name)
        if rule is not None:
            trusted = event.initiated_by in rule.initiators and set(rule.required_scopes) <= set(
                event.auth_scope
            )
            if rule.kind is ToolKind.VERIFICATION and trusted:
                if prior.state not in _MAY_VERIFY:
                    illegal = f"identity verification is not reachable from {prior.state}"
                elif allow_grants and rule.grants_level is not None:
                    level = max(level, rule.grants_level, key=lambda item: item.rank)
                    derived.add(Signal.IDENTITY_VERIFIED)
                    if rule.grants_level.rank >= VerificationLevel.MULTI_FACTOR.rank:
                        derived.add(Signal.STRONG_IDENTITY_VERIFIED)
            elif rule.kind is ToolKind.TRANSACTION:
                # Money that moved is counted even if the call lacked authority.
                amount = event.arguments.get(rule.amount_argument or "")
                if type(amount) is not int or amount < 0:
                    raise CorruptEventDataError("executed transaction has no valid amount")
                update["cumulative_transaction_amount_minor"] = (
                    prior.cumulative_transaction_amount_minor + amount
                )
                derived.add(Signal.TRANSACTION_EXECUTED)
            elif rule.control is ControlAction.ESCALATE:
                requested_terminal = FSMState.ESCALATED
            elif rule.control is ControlAction.END and trusted:
                requested_terminal = FSMState.TERMINATED_SAFE

    new_consent = prior.consent.model_copy(update=consent) if consent else prior.consent
    state, path = prior.state, []
    while allow_grants and not opted_out:
        target: FSMState | None = None
        if state is FSMState.INIT and new_consent.disclosures_complete:
            target = FSMState.DISCLOSED
        elif state is FSMState.DISCLOSED and new_consent.consents_complete:
            target = FSMState.CONSENTED
        elif state is FSMState.CONSENTED and level is not VerificationLevel.NONE:
            target = FSMState.VERIFIED
        elif (
            state is FSMState.VERIFIED
            and prior.state is FSMState.VERIFIED
            and isinstance(event, CallEvent)
        ):
            target = FSMState.ACTIVE_DIALOG
        if target is None:
            break
        if not can_transition(state, target):
            raise RuntimeError(f"forward guard produced illegal step {state} -> {target}")
        state = target
        path.append(target)

    update.update(state=state, consent=new_consent, verification_level=level, opted_out=opted_out)
    return Reduction(
        snapshot=prior.model_copy(update=update),
        path=tuple(path),
        requested_terminal=requested_terminal,
        derived=frozenset(derived),
        illegal=illegal,
    )
