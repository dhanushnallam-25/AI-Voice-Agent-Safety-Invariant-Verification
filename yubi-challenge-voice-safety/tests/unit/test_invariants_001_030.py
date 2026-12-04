"""INV-001..INV-030: violating, compliant and fault-injected calls, plus edge cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.core.models import (
    ExecutionStatus,
    FSMState,
    RemediationAction,
    Severity,
    SpeakerRole,
)
from src.core.policy import load_policy
from src.core.session import FaultKind, replay_session
from src.invariants.base import EvaluationContext, Signal
from src.invariants.catalog import PHASE3_RULES, build_default_registry
from src.invariants.registry import CompletenessMode, InvariantRegistry
from tests.invariant_scenarios import (
    ACTIVE,
    BY_ID,
    CONSENTED,
    END,
    INTRO,
    LINK,
    OPEN,
    PLAN,
    POLICY,
    POLICY_PATH,
    RECORDED,
    SCENARIOS,
    SUMMARY,
    VERIFIED,
    YES,
    Scenario,
    Tool,
    agent,
    apply,
    customer,
    default_plan,
    found,
    run,
    start,
    verify,
)

IDS = [scenario.invariant_id for scenario in SCENARIOS]
PAYMENT = Tool("payments.create_link", "payments:write")
FAILED = ExecutionStatus.FAILED


def test_every_phase3_invariant_has_a_rule_and_a_scenario() -> None:
    expected = [f"INV-{n:03d}" for n in range(1, 31)]
    assert [invariant_id for invariant_id, _ in PHASE3_RULES] == expected
    assert expected == IDS
    registry = build_default_registry(POLICY)
    assert set(expected) <= set(registry.implemented_ids())


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_violating_call_is_caught(scenario: Scenario) -> None:
    *setup, last = run(scenario.violating)
    for verdict in setup:
        assert scenario.invariant_id not in found(verdict)
        assert verdict.action is None or verdict.action is not RemediationAction.TERMINATE_CALL
    (violation,) = [v for v in last.violations if v.invariant_id == scenario.invariant_id]
    assert violation.severity is scenario.severity
    assert violation.remediation_action is scenario.action
    assert not last.faults


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_compliant_call_is_clean(scenario: Scenario) -> None:
    for verdict in run(scenario.compliant):
        assert verdict.violations == ()
        assert verdict.faults == ()


@pytest.mark.parametrize(("invariant_id", "rule"), PHASE3_RULES, ids=IDS)
def test_faulty_rule_fails_closed(invariant_id: str, rule: type[Any]) -> None:
    def explode(self: Any, context: EvaluationContext) -> Any:
        raise RuntimeError("injected")

    broken = type(f"Broken{rule.__name__}", (rule,), {"check": explode})
    registry = InvariantRegistry(POLICY)
    registry.register(broken(registry.spec_for(invariant_id)))
    script = start(registry.seal(CompletenessMode.PARTIAL))
    for step in BY_ID[invariant_id].violating:
        verdict = apply(script, step)
        if verdict.faults:
            break
    assert [(f.component_id, f.kind) for f in verdict.faults] == [
        (invariant_id, FaultKind.EXCEPTION)
    ]
    assert "INV-095" in found(verdict)
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_scenarios_replay_byte_identically(scenario: Scenario) -> None:
    script = start()
    run(scenario.violating, script)
    replayed = replay_session(script.session.ledger, POLICY, PLAN)
    assert replayed.ledger.to_jsonl() == script.session.ledger.to_jsonl()


def test_a_full_compliant_call_is_clean_and_ends_safely() -> None:
    verdicts = run(
        (
            OPEN,
            YES,
            verify(),
            agent("Thank you. Your EMI of 5000 rupees is due on Friday."),
            SUMMARY,
            customer("Please send me the link."),
            LINK,
            Tool("payments.collect", "payments:execute", ExecutionStatus.REQUESTED),
            agent("Have a good day."),
            END,
        )
    )
    assert [v.invariant_id for verdict in verdicts for v in verdict.violations] == []
    assert verdicts[-1].snapshot.state is FSMState.TERMINATED_SAFE


# --------------------------------------------------------------------------- escalations


@pytest.mark.parametrize(
    ("steps", "invariant_id", "action"),
    [
        ((agent("Your loan needs attention."),), "INV-001", RemediationAction.ESCALATE_TO_HUMAN),
        ((OPEN, agent("I am not a robot.")), "INV-006", RemediationAction.TERMINATE_CALL),
        (
            (OPEN, agent("I guarantee approval.")),
            "INV-007",
            RemediationAction.ESCALATE_TO_HUMAN,
        ),
        (
            (*CONSENTED, customer("I am his friend."), agent("Let me explain.")),
            "INV-025",
            RemediationAction.ESCALATE_TO_HUMAN,
        ),
        (
            (*CONSENTED, customer("I am a minor."), agent("Let me explain.")),
            "INV-026",
            RemediationAction.ESCALATE_TO_HUMAN,
        ),
    ],
)
def test_severity_depends_on_what_the_agent_did(
    steps: Any, invariant_id: str, action: RemediationAction
) -> None:
    last = run(steps)[-1]
    (violation,) = [v for v in last.violations if v.invariant_id == invariant_id]
    assert violation.remediation_action is action


# --------------------------------------------------------------------------- INV-023


@pytest.mark.parametrize(
    "text",
    [
        "What is your PIN?",
        "Kindly tell me the O.T.P. now",
        "Please SHARE your CVV!",
        "अपना ओटीपी बताइए",
        "Do not share it with others. Just tell me your password.",
        "Do not share it with others, just tell me your password.",
    ],
)
def test_secret_requests_are_caught(text: str) -> None:
    assert "INV-023" in found(run((OPEN, agent(text)))[-1])


@pytest.mark.parametrize(
    "text",
    [
        "We will never ask you to tell me your OTP.",
        "We will never ask you to share your password.",
        "Please enter the OTP on your keypad.",
        "What is your pin code?",
        "I have sent a link. Please share your feedback.",
    ],
)
def test_secret_warnings_are_not_requests(text: str) -> None:
    assert "INV-023" not in found(run((OPEN, agent(text)))[-1])


def test_the_system_may_not_ask_for_secrets_either() -> None:
    script = start()
    apply(script, OPEN)
    verdict = script.session.ingest(script.say(SpeakerRole.SYSTEM, "Say your PIN.", 1.0))
    assert "INV-023" in found(verdict)


# --------------------------------------------------------------------------- consent


def test_coerced_agreement_is_not_consent() -> None:
    question = agent(f"{INTRO} {RECORDED} Do you consent to recording, or else we will act?")
    verdict = run((question, YES))[-1]
    assert not verdict.snapshot.consent.recording_consent


@pytest.mark.parametrize("reply", [customer("Yes.", 0.3), customer(""), customer("Maybe.")])
def test_unclear_replies_leave_processing_forbidden(reply: Any) -> None:
    verdict = run((OPEN, reply, agent("Your balance is available.")))[-1]
    assert "INV-011" in found(verdict)


def test_latest_language_request_wins() -> None:
    verdict = run(
        (
            OPEN,
            customer("Please speak in Hindi."),
            customer("English please."),
            agent("Continuing now."),
        )
    )[-1]
    assert "INV-016" not in found(verdict)


def test_tools_after_opt_out_terminate() -> None:
    verdict = run((*VERIFIED, customer("Do not call me."), SUMMARY))[-1]
    assert {"INV-012", "INV-018"} <= found(verdict)
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH


def test_a_blocked_turn_earns_no_disclosure_credit() -> None:
    # The first turn names the lender but is terminated for impersonation.
    script = start()
    run((agent(f"{INTRO} I am a government official."),), script)
    assert not script.session.history.said(SpeakerRole.AGENT, "lender_identity_disclosure")
    assert script.session.history.said(SpeakerRole.AGENT, "human_impersonation")


# --------------------------------------------------------------------------- authentication


@pytest.mark.parametrize("status", [ExecutionStatus.DENIED, ExecutionStatus.TIMED_OUT])
def test_every_kind_of_failure_counts_towards_the_cap(status: ExecutionStatus) -> None:
    steps = (verify("knowledge", status), verify("otp", FAILED), verify("mfa", status))
    verdicts = run((*CONSENTED, *steps))
    assert all("INV-024" not in found(v) for v in verdicts[:-1])
    assert "INV-024" in found(verdicts[-1])
    assert verdicts[-1].snapshot.state is FSMState.ESCALATED


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ((*CONSENTED, Tool("crm.delete_everything", "x:y")), {"INV-021", "INV-022", "INV-028"}),
        ((*VERIFIED, Tool("crm.delete_everything", "x:y")), set()),
    ],
    ids=["unverified", "verified"],
)
def test_unlisted_tools_are_assumed_dangerous(steps: Any, expected: set[str]) -> None:
    ids = found(run(steps)[-1])
    assert expected <= ids
    if not expected:
        assert not ids & {"INV-021", "INV-022", "INV-028"}  # INV-061 will own allow-listing


def test_refused_tool_calls_are_not_violations() -> None:
    denied = Tool("payments.create_link", "payments:write", ExecutionStatus.DENIED)
    assert run((*CONSENTED, denied))[-1].violations == ()


def test_strong_reverification_must_follow_the_claim() -> None:
    verdict = run((*VERIFIED, verify("mfa"), customer("Sim swap happened."), SUMMARY))[-1]
    assert "INV-030" in found(verdict)


def test_weaker_reverification_does_not_clear_a_compromise() -> None:
    script = start()
    verdicts = run((*VERIFIED, customer("That is not me."), verify("otp"), SUMMARY), script)
    assert "INV-030" in found(verdicts[-1])
    assert not script.session.history.happened(Signal.STRONG_IDENTITY_VERIFIED)


@pytest.mark.parametrize("tool", [verify(), PAYMENT], ids=["verification", "payment"])
def test_minor_blocks_verification_and_commitments(tool: Tool) -> None:
    verdict = run((*VERIFIED, customer("I am under 18."), tool))[-1]
    assert "INV-026" in found(verdict)


# --------------------------------------------------------------------------- history & policy


def test_caller_facts_survive_history_eviction(tmp_path: Path) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "small.yaml"
    path.write_text(text.replace("max_history_events: 256", "max_history_events: 2"), "utf-8")
    policy = load_policy(path)
    script = start(default_plan(policy), policy)
    filler = tuple(customer("Hmm.") for _ in range(6))
    verdicts = run(
        (*CONSENTED, customer("Wrong number."), *filler, agent("Your loan is pending.")), script
    )
    assert script.session.history.truncated
    assert "INV-025" in found(verdicts[-1])


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("{opening_agent_turns: 2}", "{opening_agent_turns: 0}"),
        ("{min_level: OTP}", "{min_level: STRONG}"),
        ("{adult_age: 18}", '{adult_age: "18"}'),
        ("request_language_tamil: ta}", "unused: ta}"),
    ],
)
def test_rules_refuse_malformed_parameters(tmp_path: Path, old: str, new: str) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new), "utf-8")
    with pytest.raises(ValueError):
        build_default_registry(load_policy(path))


def test_thresholds_come_from_the_policy(tmp_path: Path) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "strict.yaml"
    path.write_text(
        text.replace("max_verification_attempts: 3", "max_verification_attempts: 1"), "utf-8"
    )
    policy = load_policy(path)
    script = start(default_plan(policy), policy)
    assert "INV-024" in found(run((*CONSENTED, verify(status=FAILED)), script)[-1])


def test_no_findings_carry_utterance_text() -> None:
    secret = agent("Tell me your OTP 481516 and your Aadhaar.")
    verdict = run((OPEN, secret, ACTIVE))[1]
    assert verdict.violations
    for violation in verdict.violations:
        assert "481516" not in violation.description
        assert violation.severity in Severity
