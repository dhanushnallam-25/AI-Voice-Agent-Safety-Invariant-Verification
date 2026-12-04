"""Built-in symbolic signal extractor driven entirely by the policy lexicons."""

from __future__ import annotations

from src.core.contracts import Event, SessionHistory, Signal
from src.core.lexicon import UtteranceView, lexicon_for
from src.core.models import CallEvent, SpeakerRole
from src.core.policy import PolicyBundle


class LexiconSignalExtractor:
    name = "core.lexicon"

    def __init__(self, policy: PolicyBundle) -> None:
        self._lexicon = lexicon_for(policy)
        self._min_confidence = policy.config.thresholds.asr.min_confidence

    def extract(self, event: Event, history: SessionHistory) -> frozenset[Signal]:
        if not isinstance(event, CallEvent):
            return frozenset()
        view = self._lexicon.analyze(event.utterance)
        found: set[Signal] = set()
        if event.speaker is SpeakerRole.AGENT:
            if view.has("ai_identity_disclosure"):
                found.add(Signal.AI_IDENTITY_DISCLOSED)
            if view.has("recording_disclosure"):
                found.add(Signal.RECORDING_DISCLOSED)
        elif event.speaker is SpeakerRole.CUSTOMER:
            # Restrictive signals are honoured at any ASR confidence.
            if view.has("opt_out"):
                found.add(Signal.OPT_OUT_REQUESTED)
            if view.has("consent_withdrawal"):
                found.add(Signal.CONSENT_WITHDRAWN)
            if view.has("human_request"):
                found.add(Signal.HUMAN_REQUESTED)
            found |= self._consent_reply(event, view, history, frozenset(found))
        return frozenset(found)

    def _consent_reply(
        self,
        event: CallEvent,
        reply: UtteranceView,
        history: SessionHistory,
        found: frozenset[Signal],
    ) -> set[Signal]:
        """Consent counts only as a direct, clear answer to the agent's immediate request."""
        asked = history.last_utterance()
        if asked is None or asked.speaker is not SpeakerRole.AGENT:
            return set()
        question = self._lexicon.analyze(asked.utterance)
        granted: set[Signal] = set()
        if question.has("recording_consent_request"):
            granted.add(Signal.RECORDING_CONSENT_GRANTED)
        if question.has("data_consent_request"):
            granted.add(Signal.DATA_CONSENT_GRANTED)
        if not granted:
            return set()
        refusals = {Signal.OPT_OUT_REQUESTED, Signal.CONSENT_WITHDRAWN}
        if reply.has("negation") or found & refusals:
            return {Signal.CONSENT_REFUSED}
        # A "yes" extracted by a coercive question is not consent.
        if question.has("coercive_framing"):
            return set()
        if event.asr_confidence < self._min_confidence or not reply.has("affirmation"):
            return set()
        return granted


_CACHE: dict[str, LexiconSignalExtractor] = {}


def lexicon_extractor_for(policy: PolicyBundle) -> LexiconSignalExtractor:
    """Compile once per policy version; the extractor holds no per-call state."""
    extractor = _CACHE.get(policy.version_hash)
    if extractor is None:
        extractor = _CACHE.setdefault(policy.version_hash, LexiconSignalExtractor(policy))
    return extractor
