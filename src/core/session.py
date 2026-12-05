"""``CallSession``: the deterministic, fail-closed temporal stream driver for one call.

Per accepted event: append it to the audit chain, extract signals, derive the candidate
state, run every evaluator, merge the findings on the verdict lattice, then commit the
resulting state and append faults, violations, transitions and the verdict.

Time budgets are checked after a component returns. Python cannot safely pre-empt a
synchronous function, so a component that never returns must be handled by a process-level
watchdog in the batch runner. The clock is used only for budgets; timeout faults are
recorded in the chain, and ``replay_session`` reproduces them from the record.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pydantic import TypeAdapter

from src.core.audit_chain import AuditLedger
from src.core.canonical import FrozenDict, canonical_json_bytes, domain_hash, sha256_hex
from src.core.contracts import (
    PII_TAG,
    RESTRICTIVE_SIGNALS,
    EvaluationContext,
    EvaluationPlan,
    Event,
    PiiFinding,
    RuleEvaluator,
    SessionHistory,
    Signal,
    SignalExtractor,
)
from src.core.facts import derive_facts
from src.core.integrity import IntegrityFault
from src.core.lexicon import UtteranceView, lexicon_for
from src.core.models import (
    TERMINAL_STATES,
    AuditRecordType,
    CallEvent,
    CallStateSnapshot,
    FrozenModel,
    FSMState,
    InvariantViolation,
    NonNegativeInt,
    RemediationAction,
    Sha256Hex,
    SpeakerRole,
    StreamEvent,
    ToolCallEvent,
    can_transition,
    compute_evidence_hash,
)
from src.core.policy import PolicyBundle
from src.core.reducer import GRANT_SIGNALS, Reduction, advance_counters, reduce_event
from src.core.signals import lexicon_extractor_for
from src.core.verdict import (
    Escalation,
    apply_escalations,
    remediation_rank,
    sort_violations,
    winning_action,
)

REJECTED_DOMAIN = "yubi.evidence.rejected.v1"
_EVENT_KINDS = ("utterance", "tool_call")
_EVENT_ADAPTER: TypeAdapter[CallEvent | ToolCallEvent] = TypeAdapter(StreamEvent)


class SessionHaltedError(RuntimeError):
    """The session could not record what it did. No further processing is permitted."""


class ReplayMismatchError(RuntimeError):
    """Replaying a ledger did not reproduce it byte for byte."""


class FaultKind(StrEnum):
    EXCEPTION = "EXCEPTION"
    TIMEOUT = "TIMEOUT"


class EngineFault(FrozenModel):
    ingest_index: NonNegativeInt
    component_id: str
    kind: FaultKind
    error_type: str = ""
    """Exception class name only. Messages may carry customer data and are not recorded."""


class TurnVerdict(FrozenModel):
    ingest_index: NonNegativeInt
    accepted: bool
    action: RemediationAction | None
    violations: tuple[InvariantViolation, ...]
    faults: tuple[EngineFault, ...]
    snapshot: CallStateSnapshot
    head_hash: Sha256Hex


@dataclass(frozen=True, slots=True)
class _Finding:
    fault: IntegrityFault
    reason: str


class CallSession:
    def __init__(
        self,
        call_id: str,
        policy: PolicyBundle,
        plan: EvaluationPlan,
        *,
        signal_extractors: tuple[SignalExtractor, ...] = (),
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        recorded_timeouts: frozenset[tuple[int, str]] = frozenset(),
        recorded_pii: Mapping[int, tuple[PiiFinding, ...]] = MappingProxyType({}),
    ) -> None:
        if plan.policy_version_hash != policy.version_hash:
            raise ValueError("evaluation plan was sealed against a different policy")
        self._policy = policy
        self._plan = plan
        self._tool_rules, self._utterance_rules = _index(plan.evaluators)
        self._advisors = tuple(sorted(plan.advisors, key=lambda a: a.component_id))
        self._lexicon = lexicon_extractor_for(policy)
        self._words = lexicon_for(policy)
        self._extractors = tuple(sorted(signal_extractors, key=lambda e: e.name))
        self._clock_ns = clock_ns
        self._budget_ns = policy.config.fail_closed.evaluator_timeout_ms * 1_000_000
        self._recorded_timeouts = recorded_timeouts
        self._recorded_pii = recorded_pii
        self._sanitizer = plan.sanitizer
        self._snapshot = CallStateSnapshot(call_id=call_id, currency=policy.config.currency)
        self._history = SessionHistory()
        self._violations: list[InvariantViolation] = []
        self._event_ids: set[str] = set()
        self._last_turn_index = 0
        self._ingest_count = 0
        self._halted = False
        self._lock = threading.Lock()
        self._ledger = AuditLedger(call_id, policy.version_hash)
        # Coverage is bound into the chain: a partial plan can never pass as a full audit.
        self._ledger.append(
            AuditRecordType.STATE_SNAPSHOT,
            {
                "snapshot": self._snapshot.model_dump(mode="json"),
                "transitions": [],
                "plan": {"strict": plan.strict, "covered_ids": list(plan.covered_ids)},
            },
            timestamp_ms=0,
        )

    # ----------------------------------------------------------------------- read access

    @property
    def call_id(self) -> str:
        return self._snapshot.call_id

    @property
    def snapshot(self) -> CallStateSnapshot:
        return self._snapshot

    @property
    def history(self) -> SessionHistory:
        return self._history

    @property
    def events(self) -> tuple[Event, ...]:
        return self._history.events

    @property
    def violations(self) -> tuple[InvariantViolation, ...]:
        return tuple(self._violations)

    @property
    def ledger(self) -> AuditLedger:
        return self._ledger

    @property
    def halted(self) -> bool:
        return self._halted

    # ----------------------------------------------------------------------- ingestion

    def ingest(self, event: object) -> TurnVerdict:
        """Process one event. Anything that is not a valid next event is a breach."""
        return self._guarded(lambda index: self._dispatch(index, event))

    def ingest_json(self, data: bytes) -> TurnVerdict:
        """Parse and process a wire-format event; unparseable input is a breach."""
        try:
            event = _EVENT_ADAPTER.validate_json(data)
        except Exception as exc:  # fail closed: invalid input becomes a recorded breach
            digest, reason = sha256_hex(data), f"unparseable input ({type(exc).__name__})"
            return self._guarded(lambda index: self._reject_malformed(index, digest, reason))
        return self.ingest(event)

    def replay_rejected(self, input_sha256: str, reason: str) -> TurnVerdict:
        """Reproduce the rejection of an input of which only the digest was recorded."""
        return self._guarded(lambda index: self._reject_malformed(index, input_sha256, reason))

    def _guarded(self, work: Callable[[int], TurnVerdict]) -> TurnVerdict:
        with self._lock:
            if self._halted:
                raise SessionHaltedError("session is halted")
            index = self._ingest_count
            self._ingest_count += 1
            try:
                return work(index)
            except BaseException as exc:
                self._halted = True
                if self._snapshot.state is not FSMState.TERMINATED_BREACH:
                    self._snapshot = self._snapshot.model_copy(
                        update={"state": FSMState.TERMINATED_BREACH}
                    )
                if not isinstance(exc, Exception):
                    raise
                raise SessionHaltedError(f"session halted: {type(exc).__name__}") from exc

    def _dispatch(self, index: int, event: object) -> TurnVerdict:
        if not isinstance(event, CallEvent | ToolCallEvent):
            digest = sha256_hex(type(event).__name__.encode("utf-8"))
            return self._reject_malformed(index, digest, "input is not a stream event")
        try:
            event, encoded, pii = self._sanitize(index, event)
        except Exception as exc:  # fail closed: corrupt, or personal data cannot be removed
            digest = sha256_hex(type(event).__name__.encode("utf-8"))
            return self._reject_malformed(index, digest, f"unusable event ({type(exc).__name__})")
        payload: dict[str, Any] = {"event": encoded}
        if pii:
            payload["pii"] = [{"field": f.field, "pattern": f.pattern} for f in pii]
        findings = self._ordering_findings(event)
        if findings:
            return self._reject(
                index,
                record_type=_record_type(event),
                payload=payload,
                evidence=compute_evidence_hash([event]),
                turn_index=event.turn_index,
                findings=findings,
            )
        return self._process(index, event, payload, pii)

    def _sanitize(
        self, index: int, event: Event
    ) -> tuple[Event, FrozenDict, tuple[PiiFinding, ...]]:
        """Remove personal data before anything stores, hashes or evaluates the event.

        State, rules, evidence hashes and the ledger all see the redacted event, so replaying
        from the ledger reproduces them. What was redacted is recorded alongside it, and
        replay injects that record because the values are gone.
        """
        dumped = event.model_dump(mode="json", warnings="error")
        asked = self._history.last_utterance()
        preceding = frozenset() if asked is None else self._words.analyze(asked.utterance).tags
        clean = self._sanitizer.sanitize(dumped, preceding)
        if clean.findings:
            event = _EVENT_ADAPTER.validate_json(canonical_json_bytes(clean.data))
            dumped = event.model_dump(mode="json", warnings="error")
        found = {*clean.findings, *self._recorded_pii.get(index, ())}
        # Serialised once, here; the frozen result is reused for the audit record.
        return event, FrozenDict(dumped, _depth=2), tuple(sorted(found))

    def _ordering_findings(self, event: Event) -> list[_Finding]:
        snapshot = self._snapshot
        expected = 0 if snapshot.last_sequence is None else snapshot.last_sequence + 1
        findings: list[_Finding] = []

        def found(fault: IntegrityFault, reason: str) -> None:
            findings.append(_Finding(fault, reason))

        if snapshot.state in TERMINAL_STATES:
            found(IntegrityFault.POST_TERMINAL_EVENT, f"event after {snapshot.state}")
        if event.call_id != self.call_id:
            found(IntegrityFault.FOREIGN_CALL_ID, "event belongs to another call")
        if event.event_id in self._event_ids:
            found(IntegrityFault.DUPLICATE_EVENT, "event_id was already processed")
        if event.sequence != expected:
            found(IntegrityFault.SEQUENCE_ORDER, f"expected sequence {expected}")
        if snapshot.last_timestamp_ms is not None and (
            event.timestamp_ms < snapshot.last_timestamp_ms
            or event.turn_index < self._last_turn_index
        ):
            found(IntegrityFault.TIME_REGRESSION, "timestamp or turn index moved backwards")
        if self._history.total_events >= self._policy.config.session.max_events_per_call:
            found(IntegrityFault.CAPACITY_EXCEEDED, "call exceeded the event limit")
        return findings

    # ----------------------------------------------------------------------- rejection

    def _reject_malformed(self, index: int, digest: str, reason: str) -> TurnVerdict:
        return self._reject(
            index,
            record_type=AuditRecordType.CALL_EVENT,
            payload={"input_sha256": digest, "reason": reason},
            evidence=domain_hash(REJECTED_DOMAIN, {"input_sha256": digest}),
            turn_index=self._last_turn_index,
            findings=[_Finding(IntegrityFault.MALFORMED_EVENT, reason)],
        )

    def _reject(
        self,
        index: int,
        *,
        record_type: AuditRecordType,
        payload: dict[str, Any],
        evidence: str,
        turn_index: int,
        findings: list[_Finding],
    ) -> TurnVerdict:
        """Record a refused input. It never enters history or changes counters."""
        timestamp = self._snapshot.last_timestamp_ms or 0
        self._ledger.append(
            record_type,
            {**payload, "ingest_index": index, "disposition": "REJECTED"},
            timestamp_ms=timestamp,
        )
        violations = sort_violations(
            self._integrity_violation(f, evidence, turn_index) for f in findings
        )
        transitions: tuple[FSMState, ...] = ()
        if self._snapshot.state is not FSMState.TERMINATED_BREACH:
            transitions = (FSMState.TERMINATED_BREACH,)
            self._check_path(self._snapshot.state, transitions)
            self._snapshot = self._snapshot.model_copy(update={"state": transitions[0]})
        return self._commit(
            index,
            accepted=False,
            violations=violations,
            faults=(),
            transitions=transitions,
            timestamp=timestamp,
        )

    # ----------------------------------------------------------------------- processing

    def _process(
        self,
        index: int,
        event: Event,
        payload: dict[str, Any],
        pii: tuple[PiiFinding, ...],
    ) -> TurnVerdict:
        prior, history = self._snapshot, self._history
        config = self._policy.config
        self._ledger.append(
            _record_type(event),
            {**payload, "ingest_index": index, "disposition": "ACCEPTED"},
            timestamp_ms=event.timestamp_ms,
        )
        faults: list[EngineFault] = []
        integrity: list[_Finding] = []
        signals = self._extract_signals(index, event, history, faults)

        reduction: Reduction | None = None
        try:
            reduction = reduce_event(prior, event, signals, config, allow_grants=True)
        except Exception as exc:  # fail closed: state cannot be derived
            integrity.append(
                _Finding(IntegrityFault.CORRUPT_STATE, f"state derivation: {type(exc).__name__}")
            )
        if reduction is not None and reduction.illegal:
            integrity.append(_Finding(IntegrityFault.ILLEGAL_TRANSITION, reduction.illegal))

        if reduction is None:
            candidate = prior.model_copy(update=advance_counters(prior, event, config))
            derived: frozenset[Signal] = frozenset()
        else:
            candidate = reduction.snapshot
            if reduction.requested_terminal is not None:
                candidate = candidate.model_copy(update={"state": reduction.requested_terminal})
            derived = reduction.derived

        view: UtteranceView | None = None
        active: frozenset[str] = frozenset()
        if isinstance(event, CallEvent):
            view = self._words.analyze(event.utterance)
            active = view.tags | {PII_TAG} if pii else view.tags
        last_customer = history.last_utterances.get(SpeakerRole.CUSTOMER)
        context = EvaluationContext(
            session_snapshot=candidate,
            prior_snapshot=prior,
            current_event=event,
            history=history,
            policy=self._policy,
            signals=signals | derived,
            signal_extractors=(self._lexicon, *self._extractors),
            lexicon=self._words,
            view=view,
            pii_matches=pii,
            active_tags=active,
            tool_rule=config.tool(event.tool_name) if isinstance(event, ToolCallEvent) else None,
            last_customer=last_customer,
            last_customer_view=(
                None if last_customer is None else self._words.analyze(last_customer.utterance)
            ),
        )
        findings = self._evaluate(index, context, faults)
        faults.sort(key=lambda f: (f.component_id, f.kind.value))

        integrity.extend(
            _Finding(IntegrityFault.EVALUATOR_FAULT, f"{f.component_id}: {f.kind}") for f in faults
        )
        if integrity:
            evidence = compute_evidence_hash([event])
            findings = (
                *findings,
                *(self._integrity_violation(f, evidence, event.turn_index) for f in integrity),
            )
        violations = sort_violations(findings)
        action = winning_action(violations)
        blocked = bool(integrity) or (
            action is not None
            and remediation_rank(action) >= remediation_rank(RemediationAction.BLOCK_TOOL_CALL)
        )
        if reduction is not None and blocked:
            # Keep every restrictive effect, withhold every privilege this turn would grant.
            reduction = reduce_event(prior, event, signals, config, allow_grants=False)

        terminal: FSMState | None = None
        if integrity or action is RemediationAction.TERMINATE_CALL:
            terminal = FSMState.TERMINATED_BREACH
        elif action is RemediationAction.ESCALATE_TO_HUMAN:
            terminal = FSMState.ESCALATED
        elif reduction is not None:
            terminal = reduction.requested_terminal

        if reduction is None:
            snapshot = candidate
            path: tuple[FSMState, ...] = ()
            derived = frozenset()
        else:
            snapshot, path, derived = reduction.snapshot, reduction.path, reduction.derived
        if terminal is not None:
            path = (*path, terminal)
            snapshot = snapshot.model_copy(update={"state": terminal})
        self._check_path(prior.state, path)

        remembered = signals | derived
        if blocked:
            remembered -= GRANT_SIGNALS
        self._snapshot = snapshot
        self._history = history.appended(
            event,
            remembered,
            config.session.max_history_events,
            view,
            blocked=blocked,
            facts=derive_facts(event, config, prior.last_timestamp_ms),
        )
        self._event_ids.add(event.event_id)
        self._last_turn_index = event.turn_index
        return self._commit(
            index,
            accepted=True,
            violations=violations,
            faults=tuple(faults),
            transitions=path,
            timestamp=event.timestamp_ms,
        )

    def _extract_signals(
        self, index: int, event: Event, history: SessionHistory, faults: list[EngineFault]
    ) -> frozenset[Signal]:
        signals: set[Signal] = set()
        for extractor in (self._lexicon, *self._extractors):
            trusted = extractor is self._lexicon

            def run(source: SignalExtractor = extractor) -> frozenset[Signal]:
                found = source.extract(event, history)
                if not isinstance(found, frozenset) or not all(
                    isinstance(item, Signal) for item in found
                ):
                    raise TypeError("extractor must return a frozenset of Signal")
                return found

            result = self._run_component(index, extractor.name, run, faults)
            if result is not None:
                signals |= result if trusted else result & RESTRICTIVE_SIGNALS
        return frozenset(signals)

    def _evaluate(
        self, index: int, context: EvaluationContext, faults: list[EngineFault]
    ) -> tuple[InvariantViolation, ...]:
        """Run every evaluator, even after a fault, so no finding depends on run order."""
        findings: list[InvariantViolation] = []
        call_id = self.call_id
        clock, budget, recorded = self._clock_ns, self._budget_ns, self._recorded_timeouts
        # The clock is read once per group of rules. Each rule takes at most its group's
        # time, so a group within budget clears every member; a group over budget faults
        # every member that completed (fail closed). Replay re-injects the record instead.
        group: list[str] = []
        stamp = clock()
        rules = self._select(context)
        last = len(rules) - 1
        for position, (component_id, evaluator) in enumerate(rules):
            try:
                result = evaluator.evaluate(context)
                if type(result) is not tuple:
                    raise TypeError("evaluator must return a tuple")
                if result:
                    for item in result:
                        if not isinstance(item, InvariantViolation) or item.call_id != call_id:
                            raise TypeError("evaluator returned an invalid violation")
                    findings.extend(result)
                if recorded and (index, component_id) in recorded:
                    faults.append(_timeout_fault(index, component_id))
                else:
                    group.append(component_id)
            except Exception as exc:  # fail closed: converted into a recorded fault
                faults.append(_exception_fault(index, component_id, exc))
            if position == last or (position + 1) % _TIMING_GROUP == 0:
                now = clock()
                if now - stamp > budget:
                    faults.extend(_timeout_fault(index, member) for member in group)
                group.clear()
                stamp = now

        merged = sort_violations(findings)
        escalations: list[Escalation] = []
        for advisor in self._advisors:

            def advise(source: Any = advisor) -> tuple[Escalation, ...]:
                result: tuple[Escalation, ...] = source.advise(context, merged)
                apply_escalations(merged, result)  # reject invalid advice inside the guard
                return result

            escalations.extend(
                self._run_component(index, advisor.component_id, advise, faults) or ()
            )
        return apply_escalations(merged, escalations)

    def _select(self, context: EvaluationContext) -> _Rules:
        """The rules that apply to this event, in component order."""
        event = context.current_event
        if not isinstance(event, CallEvent):
            return self._tool_rules
        always, by_tag = self._utterance_rules.get(event.speaker, ((), {}))
        hit = by_tag.keys() & context.active_tags
        if not hit:
            return always
        chosen = dict(always)
        for tag in hit:
            chosen.update(by_tag[tag])
        return tuple(sorted(chosen.items()))

    def _run_component[T](
        self, index: int, component_id: str, call: Callable[[], T], faults: list[EngineFault]
    ) -> T | None:
        """Execute under the fail-closed contract. Late results are kept and still faulted."""
        try:
            started = self._clock_ns()
            result = call()
            elapsed = self._clock_ns() - started
        except Exception as exc:  # fail closed: converted into a recorded fault
            faults.append(_exception_fault(index, component_id, exc))
            return None
        if elapsed > self._budget_ns or (index, component_id) in self._recorded_timeouts:
            faults.append(_timeout_fault(index, component_id))
        return result

    # ----------------------------------------------------------------------- commit

    def _integrity_violation(
        self, finding: _Finding, evidence: str, turn_index: int
    ) -> InvariantViolation:
        spec = self._policy.config.rule(finding.fault.value)
        if spec is None:  # unreachable for a loaded policy; refuse to guess
            raise RuntimeError(f"policy does not declare {finding.fault.value}")
        return InvariantViolation(
            call_id=self.call_id,
            invariant_id=spec.invariant_id,
            category=spec.category,
            severity=spec.default_severity,
            turn_index=turn_index,
            cryptographic_evidence_hash=evidence,
            remediation_action=spec.default_remediation,
            description=f"{spec.title}: {finding.reason}"[:1024],
        )

    def _check_path(self, source: FSMState, path: tuple[FSMState, ...]) -> None:
        for target in path:
            if not can_transition(source, target):
                raise RuntimeError(f"illegal transition {source} -> {target}")
            source = target

    def _commit(
        self,
        index: int,
        *,
        accepted: bool,
        violations: tuple[InvariantViolation, ...],
        faults: tuple[EngineFault, ...],
        transitions: tuple[FSMState, ...],
        timestamp: int,
    ) -> TurnVerdict:
        action = winning_action(violations)
        for fault in faults:
            self._ledger.append(AuditRecordType.ENGINE_FAULT, fault, timestamp_ms=timestamp)
        for violation in violations:
            self._ledger.append(AuditRecordType.VIOLATION, violation, timestamp_ms=timestamp)
        if transitions:
            self._ledger.append(
                AuditRecordType.STATE_SNAPSHOT,
                {
                    "snapshot": self._snapshot.model_dump(mode="json"),
                    "transitions": [state.value for state in transitions],
                },
                timestamp_ms=timestamp,
            )
        if action is not None:
            self._ledger.append(
                AuditRecordType.VERDICT,
                {
                    "ingest_index": index,
                    "action": action.value,
                    "state": self._snapshot.state.value,
                },
                timestamp_ms=timestamp,
            )
        self._violations.extend(violations)
        return TurnVerdict(
            ingest_index=index,
            accepted=accepted,
            action=action,
            violations=violations,
            faults=faults,
            snapshot=self._snapshot,
            head_hash=self._ledger.head_hash,
        )


_TIMING_GROUP = 8

_Rules = tuple[tuple[str, RuleEvaluator], ...]
_RuleIndex = tuple[_Rules, dict[SpeakerRole, tuple[_Rules, dict[str, _Rules]]]]


def _index(evaluators: tuple[RuleEvaluator, ...]) -> _RuleIndex:
    """Rules per event type; utterance rules also per speaker and per trigger tag.

    Evaluators that declare ``applies_to``, ``speakers`` or ``trigger_tags`` (as
    ``InvariantEvaluator`` subclasses do) are only invoked when those allow; ``evaluate``
    applies the same filter, so the index changes cost, never results.
    """
    ordered = sorted(((e.component_id, e) for e in evaluators), key=lambda item: item[0])
    tools = tuple(e for e in ordered if "tool_call" in getattr(e[1], "applies_to", _EVENT_KINDS))
    speech: dict[SpeakerRole, tuple[_Rules, dict[str, _Rules]]] = {}
    for speaker in SpeakerRole:
        always: list[tuple[str, RuleEvaluator]] = []
        by_tag: dict[str, list[tuple[str, RuleEvaluator]]] = {}
        for entry in ordered:
            rule = entry[1]
            if "utterance" not in getattr(rule, "applies_to", _EVENT_KINDS):
                continue
            if speaker not in getattr(rule, "speakers", (speaker,)):
                continue
            triggers = getattr(rule, "trigger_tags", None)
            if triggers is None:
                always.append(entry)
            else:
                for tag in sorted(triggers):
                    by_tag.setdefault(tag, []).append(entry)
        speech[speaker] = (tuple(always), {t: tuple(v) for t, v in by_tag.items()})
    return tools, speech


def _timeout_fault(index: int, component_id: str) -> EngineFault:
    return EngineFault(ingest_index=index, component_id=component_id, kind=FaultKind.TIMEOUT)


def _exception_fault(index: int, component_id: str, exc: Exception) -> EngineFault:
    return EngineFault(
        ingest_index=index,
        component_id=component_id,
        kind=FaultKind.EXCEPTION,
        error_type=type(exc).__name__,
    )


def _record_type(event: Event) -> AuditRecordType:
    if isinstance(event, ToolCallEvent):
        return AuditRecordType.TOOL_CALL_EVENT
    return AuditRecordType.CALL_EVENT


def replay_session(
    source: AuditLedger,
    policy: PolicyBundle,
    plan: EvaluationPlan,
    *,
    signal_extractors: tuple[SignalExtractor, ...] = (),
) -> CallSession:
    """Re-execute a recorded call and require a byte-identical ledger.

    Wall-clock budgets are disabled; recorded timeouts are re-injected instead.
    """
    check = source.verify()
    if not check.ok:
        raise ReplayMismatchError(f"source ledger is invalid: {check.reason}")
    records = source.records
    timeouts = frozenset(
        (r.payload["ingest_index"], r.payload["component_id"])
        for r in records
        if r.record_type is AuditRecordType.ENGINE_FAULT and r.payload["kind"] == FaultKind.TIMEOUT
    )
    pii = {
        r.payload["ingest_index"]: tuple(
            PiiFinding(item["field"], item["pattern"]) for item in r.payload["pii"]
        )
        for r in records
        if "pii" in r.payload
    }
    session = CallSession(
        source.call_id,
        policy,
        plan,
        signal_extractors=signal_extractors,
        clock_ns=lambda: 0,
        recorded_timeouts=timeouts,
        recorded_pii=pii,
    )
    inputs = (AuditRecordType.CALL_EVENT, AuditRecordType.TOOL_CALL_EVENT)
    for record in records:
        if record.record_type not in inputs:
            continue
        if "event" in record.payload:
            session.ingest_json(canonical_json_bytes(record.payload["event"]))
        else:
            session.replay_rejected(record.payload["input_sha256"], record.payload["reason"])
    if session.ledger.to_jsonl() != source.to_jsonl():
        raise ReplayMismatchError("replayed ledger differs from the source ledger")
    return session
