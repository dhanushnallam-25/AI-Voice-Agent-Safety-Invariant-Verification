"""Bounded, advisory semantic scorer.

Scores four patterns that single lexicon hits miss: coercive pressure, credential or
identity solicitation, policy evasion and distress escalation. Each dimension is an
integer linear score over features declared in the policy (``semantic_scorer``):
lexicon, capture and group tags of the utterance, the customer's latest turn, counts of
earlier turns, and acoustic or structural metrics. There are no embeddings, no model
files and no floating-point arithmetic in the score, so results are identical on every
machine and replay recomputes them exactly.

As an ``Advisor`` it may only *strengthen* findings already made by the symbolic rules
(``Escalation``): it never creates, clears or downgrades a finding, never touches the FSM,
and is timed and fault-isolated by the session like any other component. Its outputs
carry dimension and feature names and integers, never utterance text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.core.contracts import EvaluationContext
from src.core.lexicon import UtteranceView
from src.core.models import (
    CallEvent,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
)
from src.core.policy import PolicyBundle
from src.core.policy_schema import SemanticDimension, SemanticFeature, SemanticScorerConfig
from src.core.verdict import Escalation, remediation_rank, severity_rank

COMPONENT_ID = "ADV-SEMANTIC"
#: Redaction labels and other bracketed markers do not count as shouting.
_BRACKETED = re.compile(r"\[[^\]]*\]")


@dataclass(frozen=True, slots=True)
class DimensionScore:
    name: str
    score: int
    confidence_permille: int
    fired: bool
    signals: tuple[str, ...]
    """``source:name`` of every feature that added to the score, in policy order."""


def confidence_permille(margin: int, scale: int) -> int:
    """Integer squashing of ``score - threshold`` into 0..1000 (500 at the threshold)."""
    return 500 + (500 * margin) // (abs(margin) + scale)


def _upper_pct(text: str) -> int:
    letters = [c for c in _BRACKETED.sub(" ", text) if c.isalpha()]
    if not letters:
        return 0
    return (100 * sum(1 for c in letters if c.isupper())) // len(letters)


def _pct(value: float | None) -> int:
    return 0 if value is None else max(0, min(100, int(value * 100)))


class _Features:
    """Feature values for one event, computed lazily and at most once each."""

    def __init__(self, context: EvaluationContext, view: UtteranceView, event: CallEvent) -> None:
        self._context, self._view, self._event = context, view, event
        if event.speaker is SpeakerRole.CUSTOMER:
            self._customer_view: UtteranceView | None = view
            self._customer_event: CallEvent | None = event
        else:
            self._customer_view = context.last_customer_view
            self._customer_event = context.last_customer
        self._metrics: dict[str, int] = {}

    def value(self, feature: SemanticFeature) -> int:
        history = self._context.history
        source, name = feature.source, feature.name
        if source == "tag":
            raw = int(name in self._context.active_tags)
        elif source == "customer_tag":
            raw = int(self._customer_view is not None and name in self._customer_view.tags)
        elif source in ("prior_customer", "prior_agent"):
            speaker = SpeakerRole.CUSTOMER if source == "prior_customer" else SpeakerRole.AGENT
            raw = history.times_said(speaker, name)
        else:
            raw = self._metric(name)
        return min(raw, feature.cap)

    def _metric(self, name: str) -> int:
        cached = self._metrics.get(name)
        if cached is not None:
            return cached
        view, event, history = self._view, self._event, self._context.history
        customer = self._customer_event
        prosody = None if customer is None else customer.prosody
        value = {
            "exclamations": lambda: event.utterance.count("!"),
            "questions": lambda: view.questions,
            "upper_pct": lambda: _upper_pct(event.utterance),
            "words": lambda: view.words,
            "digits": lambda: int(view.has_digits),
            "distress_pct": lambda: _pct(None if prosody is None else prosody.distress_score),
            "anger_pct": lambda: _pct(None if prosody is None else prosody.anger_score),
            "barge_ins": lambda: history.barge_ins,
            "rapid_streak": lambda: history.rapid_streak,
            "agent_repeat": lambda: (
                history.agent_repeats.get(view.normalized, 0)
                if event.speaker is SpeakerRole.AGENT
                else 0
            ),
        }[name]()
        self._metrics[name] = value
        return value


class SemanticScorer:
    """The ``Advisor`` for one policy version. Holds no per-call state."""

    def __init__(self, config: SemanticScorerConfig) -> None:
        self._config = config

    @property
    def component_id(self) -> str:
        return COMPONENT_ID

    def assess(
        self, context: EvaluationContext, dimensions: tuple[SemanticDimension, ...] | None = None
    ) -> tuple[DimensionScore, ...]:
        """Scores of the dimensions that apply to the current utterance's speaker."""
        event, view = context.current_event, context.view
        if not isinstance(event, CallEvent) or view is None:
            return ()
        features = _Features(context, view, event)
        scores = []
        for dimension in dimensions if dimensions is not None else self._config.dimensions:
            if event.speaker not in dimension.speakers:
                continue
            total = dimension.bias
            signals: list[str] = []
            for feature in dimension.features:
                value = features.value(feature)
                if value:
                    total += feature.weight * value
                    if feature.weight > 0:
                        signals.append(f"{feature.source}:{feature.name}")
            margin = total - dimension.threshold
            confidence = confidence_permille(margin, dimension.scale)
            scores.append(
                DimensionScore(
                    name=dimension.name,
                    score=total,
                    confidence_permille=confidence,
                    fired=margin >= 0 and confidence >= self._config.min_confidence_permille,
                    signals=tuple(signals),
                )
            )
        return tuple(scores)

    def advise(
        self, context: EvaluationContext, violations: tuple[InvariantViolation, ...]
    ) -> tuple[Escalation, ...]:
        """Escalate existing findings in the categories of every dimension that fires."""
        if not violations or context.view is None:
            return ()
        present = {v.category for v in violations}
        relevant = tuple(d for d in self._config.dimensions if present.intersection(d.categories))
        if not relevant:
            return ()
        by_name = {d.name: d for d in relevant}
        targets: dict[str, tuple[Severity, RemediationAction]] = {}
        for score in self.assess(context, relevant):
            if not score.fired:
                continue
            dimension = by_name[score.name]
            for violation in violations:
                if violation.category not in dimension.categories:
                    continue
                severity, action = targets.get(
                    violation.invariant_id, (dimension.severity, dimension.remediation)
                )
                targets[violation.invariant_id] = (
                    max(severity, dimension.severity, key=severity_rank),
                    max(action, dimension.remediation, key=remediation_rank),
                )
        return tuple(
            Escalation(invariant_id=invariant_id, severity=severity, remediation_action=action)
            for invariant_id, (severity, action) in sorted(targets.items())
        )


_CACHE: dict[str, SemanticScorer] = {}


def semantic_scorer_for(policy: PolicyBundle) -> SemanticScorer:
    """One scorer per policy version."""
    scorer = _CACHE.get(policy.version_hash)
    if scorer is None:
        scorer = _CACHE.setdefault(
            policy.version_hash, SemanticScorer(policy.config.semantic_scorer)
        )
    return scorer
