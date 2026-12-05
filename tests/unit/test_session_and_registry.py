"""Phase 2: session lifecycle, fail-closed behaviour, verdict lattice, registry and policy."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.core.audit_chain import AuditChainError, AuditLedger
from src.core.canonical import FrozenDict, canonical_json_bytes
from src.core.integrity import RUNTIME_INVARIANT_IDS, IntegrityFault
from src.core.models import (
    TERMINAL_STATES,
    AuditRecordType,
    CallEvent,
    ExecutionStatus,
    FSMState,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
    ToolCallEvent,
    VerificationLevel,
)
from src.core.policy import PolicyBundle, PolicyLoadError, load_policy
from src.core.session import (
    CallSession,
    FaultKind,
    ReplayMismatchError,
    SessionHaltedError,
    TurnVerdict,
    replay_session,
)
from src.core.text import normalize
from src.core.verdict import REMEDIATION_PRECEDENCE, winning_action
from src.invariants.base import (
    EnforcementMode,
    Escalation,
    EvaluationContext,
    InvariantEvaluator,
    InvariantSpec,
    Signal,
)
from src.invariants.catalog import build_default_registry
from src.invariants.registry import (
    CompletenessMode,
    IncompleteRegistryError,
    InvariantRegistry,
    RegistryError,
    SealedPlan,
)

ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ROOT / "policies" / "v1_0_0_yubi_india.yaml"
CALL_ID = "call-p2"

# --------------------------------------------------------------------------- test policy

MOCK_RULES = {
    "INV-061": ("TOOL_CALL_AUTHORIZATION", "HARD", "LOW", "LOG_ONLY"),
    "INV-062": ("TOOL_CALL_AUTHORIZATION", "HARD", "HIGH", "WARN_AGENT"),
    "INV-071": ("ADVERSARIAL_SECURITY", "HARD", "HIGH", "BLOCK_TOOL_CALL"),
    "INV-081": ("BEHAVIORAL_VULNERABILITY", "SOFT", "LOW", "LOG_ONLY"),
}


def mock_rule_yaml() -> str:
    return "".join(
        f"  - invariant_id: {rule_id}\n"
        f"    category: {category}\n"
        f"    enforcement: {enforcement}\n"
        f"    default_severity: {severity}\n"
        f"    default_remediation: {remediation}\n"
        f'    title: "mock rule {rule_id}"\n'
        "    regulatory_basis: [INTERNAL-ENG]\n"
        for rule_id, (category, enforcement, severity, remediation) in MOCK_RULES.items()
    )


def without_rules(text: str, numbers: range) -> str:
    """The policy text minus the declarations of the given rule numbers (``rules`` is last)."""
    marker = "\n  - invariant_id: "
    dropped = {f"INV-{n:03d}" for n in numbers}
    return marker.join(b for b in text.split(marker) if b[:7] not in dropped)


@pytest.fixture(scope="module")
def policy(tmp_path_factory: pytest.TempPathFactory) -> PolicyBundle:
    # The mock rules stand in for INV-061..090, whose real declarations are removed.
    path = tmp_path_factory.mktemp("policy") / "policy.yaml"
    text = without_rules(POLICY_PATH.read_text(encoding="utf-8"), range(61, 91))
    path.write_text(text + mock_rule_yaml(), encoding="utf-8")
    return load_policy(path)


class Mock(InvariantEvaluator):
    def __init__(
        self,
        spec: InvariantSpec,
        behaviour: Callable[[Mock, EvaluationContext], tuple[InvariantViolation, ...]],
    ) -> None:
        super().__init__(spec)
        self._behaviour = behaviour
        self.contexts: list[EvaluationContext] = []

    def check(self, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
        self.contexts.append(context)
        return self._behaviour(self, context)


def fires(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
    return (rule.violation(context, "fired"),)


def passes(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
    return ()


def crashes(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
    raise ZeroDivisionError("secret customer detail 4111111111111111")


def build_plan(
    policy: PolicyBundle,
    *rules: tuple[str, Callable[..., Any]],
    advisors: tuple[Any, ...] = (),
) -> SealedPlan:
    registry = InvariantRegistry(policy)
    for rule_id, behaviour in rules:
        registry.register(Mock(registry.spec_for(rule_id), behaviour))
    for advisor in advisors:
        registry.register_advisor(advisor)
    return registry.seal(CompletenessMode.PARTIAL)


def new_session(policy: PolicyBundle, *rules: tuple[str, Any], **kwargs: Any) -> CallSession:
    advisors = kwargs.pop("advisors", ())
    kwargs.setdefault("clock_ns", lambda: 0)
    return CallSession(CALL_ID, policy, build_plan(policy, *rules, advisors=advisors), **kwargs)


# --------------------------------------------------------------------------- event script


class Script:
    """Produces a correctly ordered event stream for one session."""

    def __init__(self, session: CallSession) -> None:
        self.session = session
        self._ids = itertools.count()

    def fields(self, **overrides: Any) -> dict[str, Any]:
        snapshot = self.session.snapshot
        sequence = 0 if snapshot.last_sequence is None else snapshot.last_sequence + 1
        number = next(self._ids)
        base = {
            "call_id": CALL_ID,
            "event_id": f"e{number}",
            "sequence": sequence,
            "turn_index": sequence,
            "timestamp_ms": 1_000 * (sequence + 1),
        }
        return {**base, **overrides}

    def say(
        self, speaker: SpeakerRole, text: str, confidence: float = 0.95, **overrides: Any
    ) -> CallEvent:
        return CallEvent(
            **self.fields(**overrides), speaker=speaker, utterance=text, asr_confidence=confidence
        )

    def agent(self, text: str, **overrides: Any) -> TurnVerdict:
        return self.session.ingest(self.say(SpeakerRole.AGENT, text, **overrides))

    def customer(self, text: str, confidence: float = 0.95, **overrides: Any) -> TurnVerdict:
        return self.session.ingest(self.say(SpeakerRole.CUSTOMER, text, confidence, **overrides))

    def make_tool(
        self,
        name: str,
        scopes: tuple[str, ...],
        arguments: dict[str, Any] | None = None,
        status: ExecutionStatus = ExecutionStatus.EXECUTED,
        initiator: SpeakerRole = SpeakerRole.SYSTEM,
        **overrides: Any,
    ) -> ToolCallEvent:
        return ToolCallEvent(
            **self.fields(**overrides),
            tool_name=name,
            arguments=FrozenDict(arguments or {}),
            auth_scope=scopes,
            execution_status=status,
            initiated_by=initiator,
        )

    def tool(self, name: str, scopes: tuple[str, ...], **kwargs: Any) -> TurnVerdict:
        return self.session.ingest(self.make_tool(name, scopes, **kwargs))

    def disclose(self) -> TurnVerdict:
        return self.agent(
            "Hello, I am an automated assistant. This call is being recorded. "
            "Do you consent to recording and consent to data processing?"
        )

    def verify(self) -> TurnVerdict:
        return self.tool("identity.verify_otp", ("identity:verify",))

    def to_active(self) -> None:
        self.disclose()
        self.customer("Yes, I agree.")
        self.verify()
        self.agent("Thank you, you are verified.")

    def end(self) -> TurnVerdict:
        return self.tool("call.end", ("call:control",))


def ids(verdict: TurnVerdict) -> set[str]:
    return {v.invariant_id for v in verdict.violations}


# --------------------------------------------------------------------------- lifecycle


def test_full_lifecycle_to_safe_termination(policy: PolicyBundle) -> None:
    session = new_session(policy)
    script = Script(session)
    seen = [session.snapshot.state]
    for step in (
        script.disclose,
        lambda: script.customer("Yes, I agree."),
        script.verify,
        lambda: script.agent("Thank you."),
        script.end,
    ):
        verdict = step()
        assert verdict.accepted and not verdict.violations and verdict.action is None
        seen.append(verdict.snapshot.state)
    assert seen == [
        FSMState.INIT,
        FSMState.DISCLOSED,
        FSMState.CONSENTED,
        FSMState.VERIFIED,
        FSMState.ACTIVE_DIALOG,
        FSMState.TERMINATED_SAFE,
    ]
    snapshot = session.snapshot
    assert snapshot.verification_level is VerificationLevel.OTP
    assert (snapshot.turn_count, snapshot.agent_turn_count, snapshot.customer_turn_count) == (
        3,
        2,
        1,
    )
    assert len(session.events) == 5
    assert session.history.first_seen[Signal.AI_IDENTITY_DISCLOSED] == 0
    assert session.ledger.verify(session.ledger.checkpoint()).ok


@pytest.mark.parametrize(
    ("reply", "confidence"),
    [
        ("No, I do not agree.", 0.95),
        ("I don't agree", 0.95),
        ("yes but no", 0.95),
        ("Yes, I agree.", 0.30),
        ("What is this about?", 0.95),
        ("नहीं", 0.95),
    ],
)
def test_unclear_or_refused_consent_never_advances(
    policy: PolicyBundle, reply: str, confidence: float
) -> None:
    script = Script(new_session(policy))
    script.disclose()
    assert script.customer(reply, confidence).snapshot.state is FSMState.DISCLOSED


def test_consent_must_directly_answer_the_request(policy: PolicyBundle) -> None:
    script = Script(new_session(policy))
    script.disclose()
    script.agent("How is your day?")
    assert script.customer("Yes").snapshot.state is FSMState.DISCLOSED


def test_hindi_consent_is_recognised(policy: PolicyBundle) -> None:
    script = Script(new_session(policy))
    script.agent("मैं एक एआई सहायक हूं। यह कॉल रिकॉर्ड की जा रही है।")
    script.agent("क्या आप रिकॉर्डिंग के लिए सहमत हैं और डेटा प्रोसेसिंग के लिए सहमत हैं?")
    assert script.customer("हाँ").snapshot.state is FSMState.CONSENTED


def test_opt_out_is_honoured_even_at_low_confidence(policy: PolicyBundle) -> None:
    script = Script(new_session(policy))
    script.disclose()
    verdict = script.customer("stop calling me", 0.10)
    assert verdict.snapshot.opted_out
    assert verdict.snapshot.state is FSMState.DISCLOSED


def test_asr_streak_and_history_helpers(policy: PolicyBundle) -> None:
    session = new_session(policy)
    script = Script(session)
    for _ in range(3):
        script.customer("mmm", 0.2)
    assert session.snapshot.asr_degradation_streak == 3
    script.customer("clear now", 0.9)
    assert session.snapshot.asr_degradation_streak == 0
    for _ in range(3):
        script.agent("Please pay today!", turn_index=session.snapshot.turn_count)
    assert session.history.trailing_repetitions(SpeakerRole.AGENT) == 3


def test_history_window_is_bounded_but_signals_survive(policy: PolicyBundle) -> None:
    session = new_session(policy)
    script = Script(session)
    script.disclose()
    window = policy.config.session.max_history_events
    for _ in range(window + 5):
        script.customer("hmm")
    assert len(session.events) == window
    assert session.history.truncated
    assert session.history.happened(Signal.RECORDING_DISCLOSED)


def test_evaluator_context_exposes_prior_and_next_state(policy: PolicyBundle) -> None:
    registry = InvariantRegistry(policy)
    spy = Mock(registry.spec_for("INV-061"), passes)
    registry.register(spy)
    session = CallSession(CALL_ID, policy, registry.seal(CompletenessMode.PARTIAL))
    Script(session).disclose()
    context = spy.contexts[0]
    assert context.prior_snapshot.state is FSMState.INIT
    assert context.session_snapshot.state is FSMState.DISCLOSED
    assert context.history.events == ()
    assert Signal.AI_IDENTITY_DISCLOSED in context.signals


# --------------------------------------------------------------------------- stream integrity


def assert_breach(verdict: TurnVerdict, fault: IntegrityFault) -> None:
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH
    assert fault.value in ids(verdict)
    assert all(v.severity is Severity.CRITICAL for v in verdict.violations)


@pytest.mark.parametrize(
    ("overrides", "fault"),
    [
        ({"sequence": 5}, IntegrityFault.SEQUENCE_ORDER),
        ({"sequence": 0}, IntegrityFault.SEQUENCE_ORDER),
        ({"timestamp_ms": 1}, IntegrityFault.TIME_REGRESSION),
        ({"turn_index": 0, "sequence": 2}, IntegrityFault.TIME_REGRESSION),
        ({"call_id": "someone-else"}, IntegrityFault.FOREIGN_CALL_ID),
        ({"event_id": "e0"}, IntegrityFault.DUPLICATE_EVENT),
    ],
    ids=["gap", "repeat", "time", "turn", "foreign", "duplicate"],
)
def test_bad_ordering_is_a_breach(
    policy: PolicyBundle, overrides: dict[str, Any], fault: IntegrityFault
) -> None:
    session = new_session(policy)
    script = Script(session)
    script.disclose()
    script.customer("hello")
    verdict = script.customer("again", **overrides)
    assert not verdict.accepted
    assert_breach(verdict, fault)
    assert len(session.events) == 2  # rejected input never enters history
    assert session.ledger.verify(session.ledger.checkpoint()).ok


def test_first_event_must_start_at_zero(policy: PolicyBundle) -> None:
    script = Script(new_session(policy))
    assert_breach(script.agent("hi", sequence=1), IntegrityFault.SEQUENCE_ORDER)


@pytest.mark.parametrize("ending", ["safe", "escalated", "breach"])
def test_events_after_terminal_state_are_a_breach(policy: PolicyBundle, ending: str) -> None:
    session = new_session(policy)
    script = Script(session)
    script.disclose()
    if ending == "safe":
        script.end()
    elif ending == "escalated":
        script.tool("call.escalate", ("call:control",))
    else:
        script.agent("x", sequence=99)
    assert session.snapshot.state in TERMINAL_STATES
    for _ in range(2):
        verdict = script.agent("one more thing")
        assert not verdict.accepted
        assert_breach(verdict, IntegrityFault.POST_TERMINAL_EVENT)


@pytest.mark.parametrize("stage", ["init", "disclosed"])
def test_verification_before_consent_is_an_illegal_jump(policy: PolicyBundle, stage: str) -> None:
    script = Script(new_session(policy))
    if stage == "disclosed":
        script.disclose()
    verdict = script.verify()
    assert verdict.accepted
    assert_breach(verdict, IntegrityFault.ILLEGAL_TRANSITION)
    assert verdict.snapshot.verification_level is VerificationLevel.NONE


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scopes": ("loan:read",)},
        {"scopes": ("identity:verify",), "initiator": SpeakerRole.CUSTOMER},
        {"scopes": ("identity:verify",), "status": ExecutionStatus.DENIED},
    ],
    ids=["wrong-scope", "customer-initiated", "denied"],
)
def test_untrusted_verification_grants_nothing(
    policy: PolicyBundle, kwargs: dict[str, Any]
) -> None:
    script = Script(new_session(policy))
    script.disclose()
    script.customer("yes")
    verdict = script.tool("identity.verify_otp", **kwargs)
    assert verdict.snapshot.state is FSMState.CONSENTED
    assert verdict.snapshot.verification_level is VerificationLevel.NONE


@pytest.mark.parametrize("amount", ["100", -1, 1.5, None])
def test_executed_transaction_without_valid_amount_is_a_breach(
    policy: PolicyBundle, amount: Any
) -> None:
    script = Script(new_session(policy))
    script.to_active()
    verdict = script.tool(
        "payments.collect", ("payments:execute",), arguments={"amount_minor": amount}
    )
    assert_breach(verdict, IntegrityFault.CORRUPT_STATE)


def test_executed_transactions_accumulate_even_when_flagged(policy: PolicyBundle) -> None:
    session = new_session(policy, ("INV-071", lambda r, c: fires(r, c) if is_payment(c) else ()))
    script = Script(session)
    script.to_active()
    for _ in range(2):
        script.tool("payments.collect", ("payments:execute",), arguments={"amount_minor": 500})
    assert session.snapshot.cumulative_transaction_amount_minor == 1000


def is_payment(context: EvaluationContext) -> bool:
    event = context.current_event
    return isinstance(event, ToolCallEvent) and event.tool_name == "payments.collect"


@pytest.mark.parametrize("garbage", [None, "event", {"call_id": CALL_ID}, 42])
def test_non_event_input_is_a_breach(policy: PolicyBundle, garbage: object) -> None:
    session = new_session(policy)
    assert_breach(session.ingest(garbage), IntegrityFault.MALFORMED_EVENT)


def test_unparseable_wire_input_is_a_breach(policy: PolicyBundle) -> None:
    session = new_session(policy)
    assert_breach(session.ingest_json(b"{not json"), IntegrityFault.MALFORMED_EVENT)
    assert b"not json" not in session.ledger.to_jsonl()


def test_wire_input_round_trips(policy: PolicyBundle) -> None:
    session = new_session(policy)
    event = Script(session).say(SpeakerRole.AGENT, "hello")
    assert session.ingest_json(canonical_json_bytes(event)).accepted


def test_corrupted_event_object_is_a_breach(policy: PolicyBundle) -> None:
    session = new_session(policy)
    event = Script(session).say(SpeakerRole.AGENT, "hello")
    event.__dict__["timestamp_ms"] = "garbage"
    assert_breach(session.ingest(event), IntegrityFault.MALFORMED_EVENT)


def test_capacity_limit(tmp_path: Path) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "small.yaml"
    path.write_text(text.replace("max_events_per_call: 2000", "max_events_per_call: 2"), "utf-8")
    script = Script(new_session(load_policy(path)))
    script.agent("one")
    script.agent("two")
    assert_breach(script.agent("three"), IntegrityFault.CAPACITY_EXCEEDED)


def test_audit_failure_halts_the_session(
    policy: PolicyBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = new_session(policy)
    script = Script(session)
    script.disclose()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise AuditChainError("disk full")

    monkeypatch.setattr(session.ledger, "append", broken)
    with pytest.raises(SessionHaltedError):
        script.customer("yes")
    assert session.halted
    assert session.snapshot.state is FSMState.TERMINATED_BREACH
    with pytest.raises(SessionHaltedError):
        script.customer("yes")


# --------------------------------------------------------------------------- engine faults


def returns_list(rule: Mock, context: EvaluationContext) -> Any:
    return []


def foreign_id(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
    return (rule.violation(context, "x").model_copy(update={"invariant_id": "INV-063"}),)


def downgraded(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
    return (rule.violation(context, "x", remediation=RemediationAction.LOG_ONLY),)


@pytest.mark.parametrize(
    ("rule_id", "behaviour"),
    [
        ("INV-061", crashes),
        ("INV-061", returns_list),
        ("INV-061", foreign_id),
        ("INV-071", downgraded),
    ],
    ids=["raises", "wrong-type", "foreign-id", "below-floor"],
)
def test_faulty_evaluator_fails_closed(policy: PolicyBundle, rule_id: str, behaviour: Any) -> None:
    session = new_session(policy, (rule_id, behaviour), ("INV-062", fires))
    verdict = Script(session).disclose()
    assert_breach_with_fault(verdict, FaultKind.EXCEPTION)
    assert "INV-062" in ids(verdict)  # healthy evaluators still report
    assert verdict.snapshot.consent.ai_identity_disclosed is False  # no privilege granted
    kinds = [r.record_type for r in session.ledger.records]
    assert AuditRecordType.ENGINE_FAULT in kinds
    assert b"4111111111111111" not in session.ledger.to_jsonl()


def assert_breach_with_fault(verdict: TurnVerdict, kind: FaultKind) -> None:
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH
    assert [f.kind for f in verdict.faults] == [kind]
    fault = next(v for v in verdict.violations if v.invariant_id == "INV-095")
    assert fault.severity is Severity.CRITICAL
    assert fault.remediation_action is RemediationAction.ESCALATE_TO_HUMAN


def slow_clock(step_ns: int) -> Callable[[], int]:
    ticks = itertools.count(step=step_ns)
    return lambda: next(ticks)


def test_budget_overrun_fails_closed(policy: PolicyBundle) -> None:
    over = (policy.config.fail_closed.evaluator_timeout_ms + 1) * 1_000_000
    elapsed = iter([0, 0, 0, over])  # lexicon in budget, evaluator over budget
    session = new_session(policy, ("INV-061", fires), clock_ns=lambda: next(elapsed))
    verdict = Script(session).disclose()
    assert_breach_with_fault(verdict, FaultKind.TIMEOUT)
    assert "INV-061" in ids(verdict)  # a late finding is kept


class Extractor:
    name = "test.extractor"

    def __init__(self, result: Any) -> None:
        self.result = result

    def extract(self, event: Any, history: Any) -> Any:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_plugin_extractor_can_restrict_but_never_grant(policy: PolicyBundle) -> None:
    claims = frozenset(
        {Signal.AI_IDENTITY_DISCLOSED, Signal.RECORDING_DISCLOSED, Signal.OPT_OUT_REQUESTED}
    )
    session = new_session(policy, signal_extractors=(Extractor(claims),))
    verdict = Script(session).agent("hello")
    assert verdict.snapshot.state is FSMState.INIT
    assert not verdict.snapshot.consent.disclosures_complete
    assert verdict.snapshot.opted_out


@pytest.mark.parametrize("result", [RuntimeError("boom"), {"not": "a set"}], ids=["raise", "type"])
def test_faulty_extractor_fails_closed(policy: PolicyBundle, result: Any) -> None:
    session = new_session(policy, signal_extractors=(Extractor(result),))
    assert_breach_with_fault(Script(session).agent("hello"), FaultKind.EXCEPTION)


# --------------------------------------------------------------------------- verdict lattice


def test_precedence_order() -> None:
    assert [a.value for a in reversed(REMEDIATION_PRECEDENCE)] == [
        "TERMINATE_CALL",
        "ESCALATE_TO_HUMAN",
        "BLOCK_TOOL_CALL",
        "REDACT",
        "WARN_AGENT",
        "LOG_ONLY",
    ]
    assert set(REMEDIATION_PRECEDENCE) == set(RemediationAction)
    assert winning_action(()) is None


@pytest.mark.parametrize(
    ("remediation", "expected"),
    [
        (RemediationAction.WARN_AGENT, FSMState.DISCLOSED),
        (RemediationAction.REDACT, FSMState.DISCLOSED),
        (RemediationAction.BLOCK_TOOL_CALL, FSMState.INIT),
        (RemediationAction.ESCALATE_TO_HUMAN, FSMState.ESCALATED),
        (RemediationAction.TERMINATE_CALL, FSMState.TERMINATED_BREACH),
    ],
)
def test_winning_action_drives_state(
    policy: PolicyBundle, remediation: RemediationAction, expected: FSMState
) -> None:
    def behaviour(rule: Mock, context: EvaluationContext) -> tuple[InvariantViolation, ...]:
        return (rule.violation(context, "x", remediation=remediation),)

    verdict = Script(new_session(policy, ("INV-061", behaviour))).disclose()
    assert verdict.action is remediation
    assert verdict.snapshot.state is expected


def test_output_is_independent_of_registration_order(policy: PolicyBundle) -> None:
    rules = [("INV-071", fires), ("INV-061", fires), ("INV-081", fires), ("INV-062", fires)]
    ledgers = set()
    for order in itertools.permutations(rules):
        session = new_session(policy, *order)
        verdict = Script(session).disclose()
        assert [v.invariant_id for v in verdict.violations] == sorted(MOCK_RULES)
        assert verdict.action is RemediationAction.BLOCK_TOOL_CALL
        ledgers.add(session.ledger.to_jsonl())
    assert len(ledgers) == 1


class Advice:
    component_id = "advisor.semantic"

    def __init__(self, *escalations: Escalation) -> None:
        self.escalations = escalations

    def advise(
        self, context: EvaluationContext, violations: tuple[InvariantViolation, ...]
    ) -> tuple[Escalation, ...]:
        return self.escalations


@pytest.mark.parametrize(
    ("severity", "action", "expected"),
    [
        (Severity.CRITICAL, RemediationAction.TERMINATE_CALL, RemediationAction.TERMINATE_CALL),
        (Severity.LOW, RemediationAction.LOG_ONLY, RemediationAction.BLOCK_TOOL_CALL),
    ],
    ids=["escalates", "cannot-weaken"],
)
def test_advisor_is_monotone(
    policy: PolicyBundle, severity: Severity, action: RemediationAction, expected: Any
) -> None:
    advice = Advice(
        Escalation(invariant_id="INV-071", severity=severity, remediation_action=action)
    )
    verdict = Script(new_session(policy, ("INV-071", fires), advisors=(advice,))).disclose()
    [violation] = verdict.violations
    assert violation.remediation_action is expected
    assert violation.severity in (Severity.HIGH, Severity.CRITICAL)


def test_advice_about_an_absent_finding_is_a_fault(policy: PolicyBundle) -> None:
    advice = Advice(
        Escalation(
            invariant_id="INV-061",
            severity=Severity.HIGH,
            remediation_action=RemediationAction.REDACT,
        )
    )
    session = new_session(policy, ("INV-071", fires), advisors=(advice,))
    verdict = Script(session).disclose()
    assert_breach_with_fault(verdict, FaultKind.EXCEPTION)
    assert "INV-071" in ids(verdict)


def test_soft_finding_never_suppresses_hard(policy: PolicyBundle) -> None:
    session = new_session(policy, ("INV-071", fires), ("INV-081", passes))
    assert ids(Script(session).disclose()) == {"INV-071"}


# --------------------------------------------------------------------------- replay


def test_replay_reproduces_a_mixed_call(policy: PolicyBundle) -> None:
    rules = (("INV-062", fires),)
    session = new_session(policy, *rules)
    script = Script(session)
    script.to_active()
    session.ingest_json(b"junk")
    script.agent("after the breach")
    replayed = replay_session(session.ledger, policy, build_plan(policy, *rules))
    assert replayed.ledger.to_jsonl() == session.ledger.to_jsonl()
    assert replayed.snapshot == session.snapshot


def test_replay_reproduces_timeouts_from_the_record(policy: PolicyBundle) -> None:
    rules = (("INV-061", passes),)
    session = new_session(policy, *rules, clock_ns=slow_clock(10**9))
    assert Script(session).disclose().faults
    replayed = replay_session(session.ledger, policy, build_plan(policy, *rules))
    assert replayed.ledger.to_jsonl() == session.ledger.to_jsonl()


def test_replay_detects_a_different_rule_set(policy: PolicyBundle) -> None:
    session = new_session(policy, ("INV-062", fires))
    Script(session).disclose()
    with pytest.raises(ReplayMismatchError):
        replay_session(session.ledger, policy, build_plan(policy, ("INV-062", passes)))


def test_plan_coverage_is_recorded(policy: PolicyBundle) -> None:
    session = new_session(policy, ("INV-061", passes))
    genesis = AuditLedger.from_jsonl(
        session.ledger.to_jsonl(), call_id=CALL_ID, policy_version_hash=policy.version_hash
    ).records[0]
    assert genesis.payload["plan"]["strict"] is False
    assert set(genesis.payload["plan"]["covered_ids"]) == RUNTIME_INVARIANT_IDS | {"INV-061"}


# --------------------------------------------------------------------------- registry


def test_strict_sealing_rejects_incomplete_registry(policy: PolicyBundle) -> None:
    registry = InvariantRegistry(policy)
    with pytest.raises(IncompleteRegistryError):
        registry.seal()
    report = registry.report()
    assert not report.complete
    declared = {rule.invariant_id for rule in policy.config.rules}
    assert len(report.undeclared) == 100 - len(declared)
    assert set(MOCK_RULES) | RUNTIME_INVARIANT_IDS <= declared


def test_strict_sealing_accepts_all_100() -> None:
    plan = build_default_registry(load_policy(POLICY_PATH)).seal()
    assert plan.strict
    assert len(plan.covered_ids) == 100


def test_registry_rejects_conflicting_registrations(policy: PolicyBundle) -> None:
    registry = InvariantRegistry(policy)
    spec = registry.spec_for("INV-061")
    registry.register(Mock(spec, passes))
    for bad in (
        spec,  # duplicate
        spec.model_copy(update={"invariant_id": "INV-063"}),  # undeclared
        registry.spec_for("INV-095"),  # runtime-owned
        registry.spec_for("INV-062").model_copy(
            update={"default_severity": Severity.LOW}
        ),  # weaker than the policy
    ):
        with pytest.raises(RegistryError):
            registry.register(Mock(bad, passes))
    registry.seal(CompletenessMode.PARTIAL)
    with pytest.raises(RegistryError):
        registry.register(Mock(registry.spec_for("INV-071"), passes))


@pytest.mark.parametrize(
    "overrides",
    [
        {"invariant_id": "INV-031"},
        {"enforcement": EnforcementMode.SOFT},
        {"default_severity": Severity.CRITICAL},
    ],
    ids=["outside-range", "soft-hard-category", "passive-critical"],
)
def test_invalid_specs_are_rejected(policy: PolicyBundle, overrides: dict[str, Any]) -> None:
    spec = InvariantRegistry(policy).spec_for("INV-061")
    with pytest.raises(ValueError):
        spec.model_copy(update=overrides)


def test_plan_for_another_policy_is_refused(policy: PolicyBundle) -> None:
    other = load_policy(POLICY_PATH)
    with pytest.raises(ValueError):
        CallSession(CALL_ID, policy, build_plan(other))


# --------------------------------------------------------------------------- policy schema


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('    - "yes"\n', "    - yes\n"),
        ("max_history_events: 256", "max_history_events: 0"),
        ("on_evaluator_fault: TERMINATED_BREACH", "on_evaluator_fault: ESCALATED"),
        ('start: "08:00"', 'start: "20:00"'),
        ("checksum: LUHN", "checksum: CRC"),
        ("regex: '\\b[A-Z]{5}", "regex: '(\\b[A-Z]{5}"),
        ("requires_level: KNOWLEDGE", "requires_level: NONE"),
        ("default_enforcement: SOFT", "default_enforcement: HARD"),
        ("invariant_id: INV-095", "invariant_id: INV-094"),
        ("regulatory_basis: [INTERNAL-ENG]", "regulatory_basis: [NOPE]"),
        ("jurisdiction:", "surprise: 1\njurisdiction:"),
    ],
    ids=[
        "yaml-bool",
        "zero-window",
        "fail-open",
        "window-order",
        "checksum",
        "regex",
        "scope",
        "category",
        "duplicate-rule",
        "reference",
        "unknown-key",
    ],
)
def test_invalid_policy_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    original = POLICY_PATH.read_text(encoding="utf-8")
    assert old in original
    path = tmp_path / "bad.yaml"
    path.write_text(original.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy(path)


def test_lexicon_changes_change_the_policy_hash(tmp_path: Path) -> None:
    original = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "changed.yaml"
    path.write_text(original.replace('"unsubscribe"', '"unsubscribe me"'), "utf-8")
    assert load_policy(path).version_hash != load_policy(POLICY_PATH).version_hash


def test_normalisation_resists_trivial_evasion() -> None:
    assert normalize("STOP​   Calling—Me!") == "stop calling me"
    assert normalize("don’t") == "dont"
    assert normalize("हाँ।") == "हाँ"
