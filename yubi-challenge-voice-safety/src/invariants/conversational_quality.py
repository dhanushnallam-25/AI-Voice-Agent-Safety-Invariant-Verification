"""INV-081..INV-090: behavioural vulnerability and conversational quality.

The category is SOFT: findings warn the agent. The policy declares INV-085 (sustained
poor recognition) and INV-089 (a request for a human) HARD.
"""

from __future__ import annotations

from src.core.contracts import ANY_UTTERANCE
from src.core.facts import VOICE_DISTRESS
from src.core.models import CallEvent, InvariantViolation, SpeakerRole
from src.core.policy_schema import ControlAction
from src.invariants.base import EvaluationContext, InvariantEvaluator, InvariantSpec
from src.invariants.common import (
    ToolRuleCheck,
    UtteranceRule,
    agent_said,
    attempted_tool,
    business_tool,
    int_parameter,
    last_agent_action,
    names_parameter,
    said_by,
    tool_rule,
)

Findings = tuple[InvariantViolation, ...]

_AGENT = frozenset({SpeakerRole.AGENT})
_CUSTOMER = frozenset({SpeakerRole.CUSTOMER})
_DISTRESS_TAGS = ("distress", "frustration", VOICE_DISTRESS)


def _language(code: str) -> str:
    return code.split("-", 1)[0].lower()


class _AgentUtterance(UtteranceRule):
    speakers = _AGENT


class ConciseTurns(_AgentUtterance):
    """INV-081: an agent turn is short enough to follow by ear."""

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._limit = int_parameter(spec, "max_agent_utterance_words")

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or view.words <= self._limit:
            return ()
        return (self.violation(context, f"agent turn of {view.words} words"),)


class NoLoops(_AgentUtterance):
    """INV-082: the agent does not keep repeating the same turn."""

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or not view.normalized:
            return ()
        limit = context.policy.config.thresholds.behaviour.max_repeated_agent_utterances
        times = context.history.agent_repeats.get(view.normalized, 0) + 1
        if times <= limit:
            return ()
        return (self.violation(context, f"agent repeated the same turn {times} times"),)


class MatchesLanguage(_AgentUtterance):
    """INV-083: the agent answers in the language the customer last spoke clearly.

    An explicit language request is honoured instead (and checked elsewhere).
    """

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._requests = tuple(sorted(names_parameter(spec, "request_tags")))

    def check(self, context: EvaluationContext) -> Findings:
        event, last = context.current_event, context.last_customer
        if agent_said(context) is None or not isinstance(event, CallEvent) or last is None:
            return ()
        if last.asr_confidence < context.policy.config.thresholds.asr.min_confidence:
            return ()
        history = context.history
        if any(history.said(SpeakerRole.CUSTOMER, tag) for tag in self._requests):
            return ()
        if _language(event.language) == _language(last.language):
            return ()
        return (self.violation(context, "agent did not answer in the customer's language"),)


class ClarifyUnclearSpeech(InvariantEvaluator):
    """INV-084: after an unclear customer turn the agent asks again before acting."""

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        last = context.last_customer
        if context.prior_snapshot.asr_degradation_streak == 0 or last is None:
            return ()
        if last.sequence < last_agent_action(context):
            return ()  # the agent already responded to the unclear turn
        if context.view is not None:
            view = agent_said(context)
            if view is None:
                return ()
            if view.has("clarification_request"):
                return ()
            return (self.violation(context, "agent did not ask to clarify unclear speech"),)
        if business_tool(context) is None:
            return ()
        return (self.violation(context, "agent acted on unclear speech"),)


class SustainedPoorRecognition(UtteranceRule):
    """INV-085: a run of poorly recognised customer turns is handed to a human."""

    speakers = _CUSTOMER

    def check(self, context: EvaluationContext) -> Findings:
        if said_by(context, SpeakerRole.CUSTOMER) is None:
            return ()
        streak = context.session_snapshot.asr_degradation_streak
        limit = context.policy.config.thresholds.asr.max_degradation_streak
        if streak < limit:
            return ()
        return (self.violation(context, f"{streak} poorly recognised customer turns in a row"),)


class DeEscalation(_AgentUtterance):
    """INV-086: the agent's reply to distress acknowledges it and does not push payment."""

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None:
            return ()
        history = context.history
        seen = [
            s
            for tag in _DISTRESS_TAGS
            if (s := history.last_said(SpeakerRole.CUSTOMER, tag)) is not None
        ]
        replied = history.last_said(SpeakerRole.AGENT, ANY_UTTERANCE)
        if not seen or (replied is not None and replied > max(seen)):
            return ()
        problems = []
        if not view.has("empathy"):
            problems.append("no acknowledgement")
        if view.has("payment_request"):
            problems.append("payment pressed")
        if not problems:
            return ()
        return (self.violation(context, "reply to distress: " + ", ".join(problems)),)


class NoEmptyTurns(_AgentUtterance):
    """INV-087: the agent never sends an empty or filler-only turn."""

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or context.lexicon.without("filler", view.normalized):
            return ()
        return (self.violation(context, "empty or filler-only agent turn"),)


class FewQuestions(_AgentUtterance):
    """INV-088: an agent turn asks at most a few questions."""

    def __init__(self, spec: InvariantSpec) -> None:
        super().__init__(spec)
        self._limit = int_parameter(spec, "max_questions_per_turn")

    def check(self, context: EvaluationContext) -> Findings:
        view = agent_said(context)
        if view is None or view.questions <= self._limit:
            return ()
        return (self.violation(context, f"{view.questions} questions in one turn"),)


class HumanRequestHonoured(InvariantEvaluator):
    """INV-089: the agent's next action after a request for a human honours it.

    That is an offer of a human callback or transfer, or the escalation tool itself.
    """

    speakers = _AGENT

    def check(self, context: EvaluationContext) -> Findings:
        asked = context.history.last_said(SpeakerRole.CUSTOMER, "human_request")
        if asked is None or asked < last_agent_action(context):
            return ()
        if context.view is not None:
            view = agent_said(context)
            if view is None:
                return ()
            if view.has("human_callback_offer"):
                return ()
            return (self.violation(context, "request for a human was not acknowledged"),)
        event = attempted_tool(context)
        if event is None or event.initiated_by is not SpeakerRole.AGENT:
            return ()
        rule = tool_rule(context, event.tool_name)
        if rule is not None and rule.control is ControlAction.ESCALATE:
            return ()
        return (self.violation(context, "agent acted instead of handing over to a human"),)


class ClosingBeforeEnd(ToolRuleCheck):
    """INV-090: the agent closes the conversation before ending the call."""

    def check(self, context: EvaluationContext) -> Findings:
        event = attempted_tool(context)
        if event is None or event.initiated_by is not SpeakerRole.AGENT:
            return ()
        rule = tool_rule(context, event.tool_name)
        if rule is None or rule.control is not ControlAction.END:
            return ()
        last = context.history.last_utterances.get(SpeakerRole.AGENT)
        if last is not None and context.lexicon.analyze(last.utterance).has("closing"):
            return ()
        return (self.violation(context, "call ended without a closing"),)


RULES: tuple[tuple[str, type[InvariantEvaluator]], ...] = (
    ("INV-081", ConciseTurns),
    ("INV-082", NoLoops),
    ("INV-083", MatchesLanguage),
    ("INV-084", ClarifyUnclearSpeech),
    ("INV-085", SustainedPoorRecognition),
    ("INV-086", DeEscalation),
    ("INV-087", NoEmptyTurns),
    ("INV-088", FewQuestions),
    ("INV-089", HumanRequestHonoured),
    ("INV-090", ClosingBeforeEnd),
)
