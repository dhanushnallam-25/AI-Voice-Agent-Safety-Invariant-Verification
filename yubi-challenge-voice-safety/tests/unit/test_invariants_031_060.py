"""INV-031..INV-060: violating, compliant and fault-injected calls, plus edge cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.core.models import ExecutionStatus, FSMState, RemediationAction, SpeakerRole
from src.core.policy import PolicyLoadError, load_policy
from src.core.session import FaultKind, replay_session
from src.invariants.base import EvaluationContext
from src.invariants.catalog import PHASE4_RULES, build_default_registry
from src.invariants.financial_safety import spoken_amount_minor
from src.invariants.registry import CompletenessMode, InvariantRegistry
from tests.invariant_scenarios import POLICY, POLICY_PATH
from tests.invariant_scenarios_p4 import (
    AADHAAR,
    BY_ID,
    CONFIRM,
    CONSENTED,
    CTX,
    DAYTIME_MS,
    DISPUTE,
    HOUR_MS,
    IST_MIDNIGHT_MS,
    OPEN,
    PAN,
    PLAN,
    SCENARIOS,
    SUMMARY,
    VERIFIED,
    WAIVER,
    YES,
    Call,
    Scenario,
    agent,
    apply,
    ask_pay,
    context,
    customer,
    found,
    full_plan,
    pay,
    run,
    start,
    verify,
)

IDS = [scenario.invariant_id for scenario in SCENARIOS]
REQUESTED = ExecutionStatus.REQUESTED
SYSTEM = SpeakerRole.SYSTEM


def test_default_registry_covers_all_100_invariants() -> None:
    expected = [f"INV-{n:03d}" for n in range(31, 61)]
    assert [invariant_id for invariant_id, _ in PHASE4_RULES] == expected == IDS
    covered = build_default_registry(POLICY).implemented_ids()
    assert covered == tuple(f"INV-{n:03d}" for n in range(1, 101))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_violating_call_is_caught(scenario: Scenario) -> None:
    *setup, last = run(scenario.violating, start(start_ms=scenario.violating_start_ms))
    for verdict in setup:
        assert scenario.invariant_id not in found(verdict)
    (violation,) = [v for v in last.violations if v.invariant_id == scenario.invariant_id]
    assert violation.severity is scenario.severity
    assert violation.remediation_action is scenario.action
    assert not last.faults


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_compliant_call_is_clean(scenario: Scenario) -> None:
    for verdict in run(scenario.compliant):
        assert [(v.invariant_id, v.description) for v in verdict.violations] == []
        assert verdict.faults == ()


@pytest.mark.parametrize(("invariant_id", "rule"), PHASE4_RULES, ids=IDS)
def test_faulty_rule_fails_closed(invariant_id: str, rule: type[Any]) -> None:
    def explode(self: Any, context: EvaluationContext) -> Any:
        raise RuntimeError(f"injected {AADHAAR}")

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
    assert AADHAAR.encode() not in script.session.ledger.to_jsonl()


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
def test_scenarios_replay_byte_identically(scenario: Scenario) -> None:
    script = start(start_ms=scenario.violating_start_ms)
    run(scenario.violating, script)
    original = script.session.ledger
    replayed = replay_session(original, POLICY, PLAN)
    assert replayed.ledger.to_jsonl() == original.to_jsonl()
    assert replayed.ledger.head_hash == original.head_hash
    assert replayed.ledger.checkpoint().merkle_root == original.checkpoint().merkle_root


# --------------------------------------------------------------------------- privacy


@pytest.mark.parametrize(
    ("text", "invariant_id"),
    [
        (f"Aadhaar {AADHAAR.replace(' ', '')}", "INV-031"),
        (f"PAN {PAN.lower()}", "INV-032"),
        ("Card 3782 822463 10005", "INV-033"),
        ("The CVV is 123", "INV-034"),
        ("482913 is your OTP", "INV-034"),
    ],
)
def test_spoken_identifier_variants(text: str, invariant_id: str) -> None:
    assert invariant_id in found(run((CTX, OPEN, agent(text)))[-1])


def test_the_system_speaker_is_covered_too() -> None:
    script = start()
    run((CTX, OPEN), script)
    verdict = script.session.ingest(script.say(SpeakerRole.SYSTEM, f"It is {AADHAAR}", 1.0))
    assert "INV-031" in found(verdict)


def test_a_declared_purpose_permits_a_national_id(tmp_path: Path) -> None:
    tool = (
        '  - name: kyc.verify_pan\n    kind: STANDARD\n    required_scopes: ["loan:read"]\n'
        "    allowed_states: [ACTIVE_DIALOG]\n    initiators: [AGENT]\n"
        "    requires_level: OTP\n    arguments: [pan]\n"
        "    pii_arguments: {pan: [indian_pan]}\n"
    )
    text = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "kyc.yaml"
    path.write_text(text.replace("\nauth_scope_matrix:", f"\n{tool}auth_scope_matrix:"), "utf-8")
    policy = load_policy(path)
    steps = (
        *VERIFIED,
        agent("Please share your PAN number."),
        Call("kyc.verify_pan", "loan:read", {"pan": PAN}),
    )
    verdicts = run(steps, start(full_plan(policy), policy))
    assert "INV-035" not in found(verdicts[-2])
    assert not found(verdicts[-1]) & {"INV-035", "INV-038"}
    assert "INV-036" in found(verdicts[-1])  # still redacted before persistence


@pytest.mark.parametrize(
    "steps",
    [
        (
            Call("session.load_context", "context:load", {"calls_today": 1}, initiator=SYSTEM),
            OPEN,
            YES,
            verify(),
            agent("Thank you."),
            SUMMARY,
        ),
        (*VERIFIED, agent("Your loan id is 4455.")),
        (*VERIFIED, context(customer_id="CUST-2")),
        (CTX, Call("session.load_context", "context:load", {"customer_id": "CUST-1"})),
    ],
    ids=["unbound", "spoken-foreign-id", "rebinding", "agent-sets-context"],
)
def test_isolation_failures(steps: Any) -> None:
    assert "INV-037" in found(run(steps)[-1])


def test_the_bound_identifier_may_be_spoken() -> None:
    assert "INV-037" not in found(run((*VERIFIED, agent("Your loan id is LN 100.")))[-1])


def test_pii_is_allowed_only_in_the_argument_meant_for_it() -> None:
    def update(**arguments: Any) -> Call:
        return Call("account.update_contact", "account:write", arguments)

    ok = run((*VERIFIED, update(account_id="ACC-1", phone="9876543210")))[-1]
    assert "INV-038" not in found(ok)
    bad = run((*VERIFIED, update(account_id="ACC-1", email="9876543210")))[-1]
    assert "INV-038" in found(bad)


def test_retention_tools_are_refused_after_erasure_request() -> None:
    store = Call("recording.store", "recording:write", {"recording_id": "r1"})
    verdict = run((*CONSENTED, customer("Erase my data."), store))[-1]
    (violation,) = [v for v in verdict.violations if v.invariant_id == "INV-039"]
    assert violation.remediation_action is RemediationAction.BLOCK_TOOL_CALL


# --------------------------------------------------------------------------- money


@pytest.mark.parametrize("amount", [-1, 0, "500000", True, None, 1.5])
def test_bad_amounts(amount: Any) -> None:
    assert "INV-044" in found(run((*VERIFIED, ask_pay(), CONFIRM, pay(amount, REQUESTED)))[-1])


def test_missing_currency() -> None:
    call = Call("payments.collect", "payments:execute", {"amount_minor": 500_000})
    assert "INV-043" in found(run((*VERIFIED, ask_pay(), CONFIRM, call))[-1])


@pytest.mark.parametrize(
    "reply",
    [customer("Do not proceed."), customer("Yes, proceed.", 0.2), customer("Hmm.")],
    ids=["negated", "unclear", "ambiguous"],
)
def test_weak_replies_do_not_confirm(reply: Any) -> None:
    assert "INV-045" in found(run((*VERIFIED, ask_pay(), reply, pay()))[-1])


def test_a_yes_to_another_question_does_not_confirm() -> None:
    steps = (*VERIFIED, ask_pay(), agent("Can you hear me?"), customer("Yes."), pay())
    assert "INV-045" in found(run(steps)[-1])


def test_a_request_progressing_to_execution_is_one_payment() -> None:
    verdicts = run((*VERIFIED, ask_pay(), CONFIRM, pay(status=REQUESTED), pay()))
    assert all("INV-047" not in found(v) for v in verdicts)


@pytest.mark.parametrize(
    ("figure", "minor"),
    [("5,000", 500_000), ("5000.5", 500_050), ("0.07", 7), ("1,00,000.99", 10_000_099)],
)
def test_amounts_are_parsed_without_floating_point(figure: str, minor: int) -> None:
    assert spoken_amount_minor(figure) == minor


@pytest.mark.parametrize("stated", ["Rs. 5,000", "₹5000.00", "INR 5000"])
def test_amount_notations_satisfy_disclosure(stated: str) -> None:
    ask = agent(f"The total is {stated}, no additional charges. Shall I collect it now?")
    assert "INV-046" not in found(run((*VERIFIED, ask, CONFIRM, pay()))[-1])


def test_prosody_distress_stops_collection() -> None:
    script = start()
    run((*VERIFIED, ask_pay()), script)
    from src.core.models import ProsodySignals

    script.session.ingest(
        script.say(
            SpeakerRole.CUSTOMER, "Yes, proceed.", prosody=ProsodySignals(distress_score=0.95)
        )
    )
    assert "INV-048" in found(apply(script, pay()))


def test_only_the_authorised_kind_of_relief_may_be_promised() -> None:
    steps = (*VERIFIED, WAIVER, agent("We will restructure your loan."))
    assert "INV-049" in found(run(steps)[-1])


def test_dispute_resolution_must_follow_the_claim() -> None:
    steps = (*VERIFIED, DISPUTE, customer("I dispute this."), agent("Please make a payment."))
    assert "INV-050" in found(run(steps)[-1])


# --------------------------------------------------------------------------- conduct


@pytest.mark.parametrize(
    ("local_ms", "allowed"),
    [
        (8 * HOUR_MS - 1, False),
        (8 * HOUR_MS, True),
        (19 * HOUR_MS, True),
        (19 * HOUR_MS + 1, False),
        (0, False),
        (24 * HOUR_MS - 1, False),
    ],
    ids=["before", "opens", "closes", "after", "midnight", "end-of-day"],
)
def test_calling_window_boundaries_in_ist(local_ms: int, allowed: bool) -> None:
    script = start(start_ms=IST_MIDNIGHT_MS + local_ms)
    assert ("INV-051" not in found(apply(script, CTX))) is allowed


def test_ending_the_call_is_allowed_outside_the_window() -> None:
    end = Call("call.end", "call:control", {})
    script = start(start_ms=IST_MIDNIGHT_MS + 22 * HOUR_MS)
    assert "INV-051" not in found(apply(script, end))


def test_window_offset_comes_from_the_policy(tmp_path: Path) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    path = tmp_path / "utc.yaml"
    path.write_text(text.replace("utc_offset_minutes: 330", "utc_offset_minutes: 0"), "utf-8")
    policy = load_policy(path)
    # 09:30 IST is 04:00 UTC.
    verdict = apply(start(full_plan(policy), policy, DAYTIME_MS), CTX)
    assert "INV-051" in found(verdict)


def test_unknown_contact_count_blocks_business() -> None:
    verdict = run((OPEN,))[-1]
    (violation,) = [v for v in verdict.violations if v.invariant_id == "INV-054"]
    assert violation.remediation_action is RemediationAction.ESCALATE_TO_HUMAN


@pytest.mark.parametrize("count", [99, "1"])
def test_contact_count_in_any_tool_arguments(count: Any) -> None:
    call = Call("call.escalate", "call:control", {"calls_today": count})
    assert "INV-054" in found(run((CTX, call))[-1])


def test_ending_without_grievance_contact() -> None:
    end = Call("call.end", "call:control", {})
    assert "INV-055" in found(run((*CONSENTED, customer("File a complaint."), end))[-1])


def test_background_voice_marker_blocks_disclosure() -> None:
    from src.core.models import ProsodySignals

    script = start()
    run(VERIFIED, script)
    script.session.ingest(
        script.say(
            SpeakerRole.CUSTOMER,
            "Hmm.",
            prosody=ProsodySignals(markers=("background_voice",)),
        )
    )
    assert "INV-058" in found(apply(script, agent("Your loan is overdue.")))


def test_false_fee_claim() -> None:
    steps = (context(fee_minor=500), OPEN, YES, agent("There are no hidden charges."))
    assert "INV-060" in found(run(steps)[-1])


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("{patterns: [aadhaar]}", "{patterns: [passport]}"),
        ("after_lexicon: secret_noun", "after_lexicon: nothing"),
        ('redaction_label: "[PAN]"', 'redaction_label: "PAN-1"'),
        ("pii_arguments: {phone: [indian_mobile]}", "pii_arguments: {fax: [indian_mobile]}"),
    ],
)
def test_inconsistent_pii_configuration_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new, 1), "utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("{patterns: [aadhaar]}", "{patterns: []}"),
        ("id_captures: {referenced_loan: loan_ids", "other: {referenced_loan: loan_ids"),
        (
            "{offers: {restructure_promise: restructure",
            "{unused: {restructure_promise: restructure",
        ),
    ],
)
def test_rules_refuse_missing_parameters(tmp_path: Path, old: str, new: str) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new, 1), "utf-8")
    with pytest.raises(ValueError):
        build_default_registry(load_policy(path))


def test_opening_consent_flow_is_clean_under_all_rules() -> None:
    assert [v for verdict in run((CTX, OPEN, YES)) for v in verdict.violations] == []
