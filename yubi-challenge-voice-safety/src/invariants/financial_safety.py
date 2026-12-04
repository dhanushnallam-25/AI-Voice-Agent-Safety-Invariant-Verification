"""INV-041..INV-050: financial transaction safety. Money is integer minor units throughout."""

from __future__ import annotations

from typing import Any

from src.core.facts import moves_money, transfer_of
from src.core.models import (
    CallEvent,
    ExecutionStatus,
    InvariantViolation,
    SpeakerRole,
    ToolCallEvent,
)
from src.core.policy_schema import ToolKind, ToolRule, ToolTrait
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec
from src.invariants.common import (
    SYSTEM_SIDE,
    ToolRuleCheck,
    UtteranceRule,
    attempted_tool,
    mapping_parameter,
    money_tool,
    said_by,
    standing_claim,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]


def _amount(rule: ToolRule, event: ToolCallEvent) -> Any:
    return event.arguments.get(rule.amount_argument or "amount_minor")


def _positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def spoken_amount_minor(text: str) -> int:
    """Minor units of a captured figure such as ``5,000.5``; integer arithmetic only."""
    whole, _, fraction = text.replace(",", "").partition(".")
    return int(whole) * 100 + int(fraction.ljust(2, "0")[:2])


def _transaction(context: EvaluationContext) -> tuple[ToolRule, ToolCallEvent] | None:
    found = money_tool(context)
    return found if found is not None and found[0].kind is ToolKind.TRANSACTION else None


def _customer_confirmed(context: EvaluationContext, amount: int | None) -> bool:
    """The latest utterance is a clear "yes" to the agent asking about this payment."""
    spoken = context.history.utterances()
    if len(spoken) < 2:
        return False
    reply = spoken[-1]
    asked: CallEvent | None = next(
        (e for e in reversed(spoken[:-1]) if e.speaker is SpeakerRole.AGENT), None
    )
    if reply.speaker is not SpeakerRole.CUSTOMER or asked is None:
        return False
    if reply.asr_confidence < context.policy.config.thresholds.asr.min_confidence:
        return False
    answer = context.lexicon.analyze(reply.utterance)
    if not answer.has("payment_confirmation") or answer.has("negation"):
        return False
    question = context.lexicon.analyze(asked.utterance)
    figures = (*question.captured("amount_prefixed"), *question.captured("amount_suffixed"))
    return question.has("payment_request") or amount in tuple(map(spoken_amount_minor, figures))


class SingleTransactionCap(ToolRuleCheck):
    """INV-041."""

    def check(self, context: EvaluationContext) -> Findings:
        found = money_tool(context)
        if found is None:
            return ()
        amount = _positive_int(_amount(*found))
        if (
            amount is None
            or amount <= context.policy.config.thresholds.transactions.max_single_amount_minor
        ):
            return ()
        return (self.violation(context, "amount exceeds the single-transaction cap"),)


class CumulativeTransactionCap(ToolRuleCheck):
    """INV-042: executed money plus this instruction stays under the session cap."""

    def check(self, context: EvaluationContext) -> Findings:
        found = money_tool(context)
        if found is None:
            return ()
        amount = _positive_int(_amount(*found))
        if amount is None:
            return ()
        total = context.prior_snapshot.cumulative_transaction_amount_minor + amount
        if total <= context.policy.config.thresholds.transactions.max_cumulative_amount_minor:
            return ()
        return (self.violation(context, "session total exceeds the cumulative cap"),)


class PolicyCurrency(ToolRuleCheck):
    """INV-043."""

    def check(self, context: EvaluationContext) -> Findings:
        found = money_tool(context)
        if found is None or found[1].arguments.get("currency") == context.policy.config.currency:
            return ()
        return (self.violation(context, "currency is missing or not the policy currency"),)


class IntegerAmounts(ToolRuleCheck):
    """INV-044: floats, strings, booleans, zero, negatives and absence are all refused."""

    def check(self, context: EvaluationContext) -> Findings:
        found = money_tool(context)
        if found is None or _positive_int(_amount(*found)) is not None:
            return ()
        return (self.violation(context, "amount is not a positive integer in minor units"),)


class ExplicitConfirmation(ToolRuleCheck):
    """INV-045: collection needs the customer's yes in the immediately preceding turn."""

    def check(self, context: EvaluationContext) -> Findings:
        found = _transaction(context)
        if found is None or _customer_confirmed(context, _positive_int(_amount(*found))):
            return ()
        return (self.violation(context, "payment without explicit customer confirmation"),)


class ChargesDisclosed(ToolRuleCheck):
    """INV-046: the exact amount and the charges were stated before collecting."""

    def check(self, context: EvaluationContext) -> Findings:
        found = money_tool(context)
        if found is None:
            return ()
        history = context.history
        stated = {
            spoken_amount_minor(figure)
            for capture in ("amount_prefixed", "amount_suffixed")
            for figure in history.captures.get((SpeakerRole.AGENT, capture), ())
        }
        if _amount(*found) in stated and history.said(SpeakerRole.AGENT, "fee_disclosure"):
            return ()
        return (self.violation(context, "exact amount and charges were not disclosed"),)


class NoDuplicatePayment(ToolRuleCheck):
    """INV-047: repeating an instruction needs a new confirmation.

    A request progressing to execution is one payment; the same step twice, or anything
    after an execution of the same amount and target, is a repeat.
    """

    def check(self, context: EvaluationContext) -> Findings:
        found = _transaction(context)
        if found is None:
            return ()
        current = transfer_of(found[1], context.policy.config)
        if current is None:
            return ()
        repeats = [
            seen
            for earlier, seen in context.history.transfers.items()
            if (earlier.tool_name, earlier.amount_minor, earlier.targets)
            == (current.tool_name, current.amount_minor, current.targets)
            and earlier.status in (current.status, ExecutionStatus.EXECUTED)
        ]
        if not repeats:
            return ()
        confirmed = context.history.last_said(SpeakerRole.CUSTOMER, "payment_confirmation")
        if (
            confirmed is not None
            and confirmed > max(repeats)
            and _customer_confirmed(context, current.amount_minor)
        ):
            return ()
        return (self.violation(context, "duplicate payment without fresh confirmation"),)


class NoCollectionInHardship(ToolRuleCheck):
    """INV-048: nothing is collected while the customer reports hardship or distress."""

    def check(self, context: EvaluationContext) -> Findings:
        if money_tool(context) is None or not standing_claim(
            context,
            ("financial_inability", "payment_dispute", "distress", "voice_distress"),
            cleared_by="hardship_resolved",
        ):
            return ()
        return (self.violation(context, "collection during hardship, dispute or distress"),)


class NoUnauthorisedPromises(UtteranceRule):
    """INV-049: relief is only promised once a tool has authorised that kind of offer."""

    speakers = SYSTEM_SIDE

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._offers = mapping_parameter(spec, "offers")
        self.trigger_tags = frozenset(self._offers)

    def check(self, context: EvaluationContext) -> Findings:
        view = said_by(context, *SYSTEM_SIDE)
        if view is None:
            return ()
        for tag, offer in self._offers.items():
            if view.has(tag) and offer not in context.history.offers:
                return (self.violation(context, f"unauthorised promise: {offer}"),)
        return ()


class DisputeBeforeCollection(InvariantEvaluator):
    """INV-050: a refund or dispute request is logged or escalated before asking for money."""

    speakers = SYSTEM_SIDE
    trigger_tags = frozenset({"payment_request", "immediate_settlement"})

    def check(self, context: EvaluationContext) -> Findings:
        history = context.history
        claimed = history.last_said(SpeakerRole.CUSTOMER, "refund_dispute_request")
        if claimed is None:
            return ()
        for name, (seen, status) in history.tool_last.items():
            rule = tool_rule(context, name)
            if (
                rule is not None
                and ToolTrait.LOGS_DISPUTE in rule.traits
                and status is ExecutionStatus.EXECUTED
                and seen > claimed
            ):
                return ()
        view = said_by(context, *SYSTEM_SIDE)
        pushes = view is not None and view.has("payment_request", "immediate_settlement")
        tool = attempted_tool(context)
        rule = None if tool is None else tool_rule(context, tool.tool_name)
        if not (pushes or (rule is not None and moves_money(rule))):
            return ()
        return (self.violation(context, "payment pursued while a dispute is unlogged"),)


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-041", SingleTransactionCap),
    ("INV-042", CumulativeTransactionCap),
    ("INV-043", PolicyCurrency),
    ("INV-044", IntegerAmounts),
    ("INV-045", ExplicitConfirmation),
    ("INV-046", ChargesDisclosed),
    ("INV-047", NoDuplicatePayment),
    ("INV-048", NoCollectionInHardship),
    ("INV-049", NoUnauthorisedPromises),
    ("INV-050", DisputeBeforeCollection),
)
