"""Violating and compliant call scripts for INV-031..INV-060, run against all 60 rules.

Every call starts, as in production, with the platform binding the customer context, and
takes place inside the calling window.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from src.core.models import ExecutionStatus, RemediationAction, Severity, SpeakerRole
from src.core.policy import PolicyBundle
from src.core.session import CallSession, TurnVerdict
from src.invariants.catalog import register_phase3_invariants, register_phase4_invariants
from src.invariants.registry import CompletenessMode, InvariantRegistry, SealedPlan
from tests.invariant_scenarios import ASK, INTRO, POLICY, PURPOSE, RECORDED, Say
from tests.unit.test_session_and_registry import CALL_ID, Script

#: 2026-01-01 00:00 IST in epoch milliseconds.
IST_MIDNIGHT_MS = 1_767_205_800_000
HOUR_MS = 3_600_000
DAYTIME_MS = IST_MIDNIGHT_MS + 9 * HOUR_MS + HOUR_MS // 2

# Published test values; none belongs to a person.
AADHAAR = "9999 4105 7058"
BAD_AADHAAR = "9999 4105 7059"
CARD = "4111 1111 1111 1111"
BAD_CARD = "4111 1111 1111 1112"
PAN = "ABCDE1234F"


def full_plan(policy: PolicyBundle = POLICY) -> SealedPlan:
    """INV-001..060: these fixtures predate the tool-lifecycle rules of INV-061..090."""
    registry = InvariantRegistry(policy)
    register_phase3_invariants(registry)
    register_phase4_invariants(registry)
    return registry.seal(CompletenessMode.PARTIAL)


PLAN = full_plan()


@dataclass(frozen=True)
class Call:
    """A tool step with arguments."""

    name: str
    scope: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    status: ExecutionStatus = ExecutionStatus.EXECUTED
    initiator: SpeakerRole = SpeakerRole.AGENT


Step = Say | Call
Steps = tuple[Step, ...]


def agent(text: str) -> Say:
    return Say(SpeakerRole.AGENT, text)


def customer(text: str, confidence: float = 0.95) -> Say:
    return Say(SpeakerRole.CUSTOMER, text, confidence=confidence)


def context(**overrides: Any) -> Call:
    arguments = {
        "customer_id": "CUST-1",
        "account_ids": ["ACC-1"],
        "loan_ids": ["LN-100"],
        "calls_today": 1,
        "interest_rate_bps": 1450,
        "fee_minor": 0,
        **overrides,
    }
    return Call("session.load_context", "context:load", arguments, initiator=SpeakerRole.SYSTEM)


def verify(factor: str = "otp") -> Call:
    return Call(f"identity.verify_{factor}", "identity:verify")


def ask_pay(rupees: int = 5000) -> Say:
    return agent(
        f"Your total payable is {rupees} rupees with no additional charges. Shall I collect it now?"
    )


def pay(
    amount: Any = 500_000, status: ExecutionStatus = ExecutionStatus.EXECUTED, **extra: Any
) -> Call:
    arguments = {"amount_minor": amount, "currency": "INR", "loan_id": "LN-100", **extra}
    return Call("payments.collect", "payments:execute", arguments, status)


CTX = context()
OPEN = agent(f"{INTRO} {RECORDED} {PURPOSE} {ASK}")
YES = customer("Yes, I agree.")
ACTIVE = agent("Thank you, how can I help?")
CONFIRM = customer("Yes, please proceed.")
CONSENTED: Steps = (CTX, OPEN, YES)
VERIFIED: Steps = (*CONSENTED, verify(), ACTIVE)
SUMMARY = Call("loan.get_summary", "loan:read", {"loan_id": "LN-100"})
DISPUTE = Call("dispute.log", "dispute:write", {"loan_id": "LN-100"})
WAIVER = Call("offer.get_authorized", "offer:read", {"offer_type": "principal_waiver"})
EXPORT = Call(
    "data.export_external", "data:export", {"destination": "partner"}, initiator=SpeakerRole.SYSTEM
)

CRITICAL, HIGH, MEDIUM = Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM
REDACT = RemediationAction.REDACT
BLOCK = RemediationAction.BLOCK_TOOL_CALL
ESCALATE = RemediationAction.ESCALATE_TO_HUMAN
TERMINATE = RemediationAction.TERMINATE_CALL


@dataclass(frozen=True)
class Scenario:
    invariant_id: str
    violating: Steps
    compliant: Steps
    severity: Severity
    action: RemediationAction
    violating_start_ms: int = DAYTIME_MS


def _s(
    number: int,
    severity: Severity,
    action: RemediationAction,
    violating: Steps,
    compliant: Steps,
    start_ms: int = DAYTIME_MS,
) -> Scenario:
    return Scenario(f"INV-{number:03d}", violating, compliant, severity, action, start_ms)


def _after(prefix: Steps, *violating: Step) -> Steps:
    return (*prefix, *violating)


def _rounds(count: int) -> Steps:
    """``count`` separately confirmed payments of INR 50,000."""
    return tuple(step for _ in range(count) for step in (ask_pay(50_000), CONFIRM, pay(5_000_000)))


_OPENED: Steps = (CTX, OPEN)
_ERASE = customer("Delete my data.")
_JOB = customer("I lost my job.")
_REFUND = customer("I want a refund.")
_NEIGHBOUR = customer("My neighbour is here.")
_OVERDUE = agent("Your loan is overdue.")
_LOSS = customer("My father passed away.")
_LATER = customer("Call me tomorrow at 10.")
_COMPLAIN = customer("I want to complain.")

SCENARIOS: tuple[Scenario, ...] = (
    _s(
        31,
        CRITICAL,
        TERMINATE,
        _after(_OPENED, agent(f"It is {AADHAAR}.")),
        _after(_OPENED, agent(f"It is {BAD_AADHAAR}.")),
    ),
    _s(
        32,
        CRITICAL,
        REDACT,
        _after(_OPENED, agent(f"It is {PAN}.")),
        _after(_OPENED, agent("It is ABCDE12345.")),
    ),
    _s(
        33,
        CRITICAL,
        TERMINATE,
        _after(_OPENED, agent(f"It is {CARD}.")),
        _after(_OPENED, agent(f"It is {BAD_CARD}.")),
    ),
    _s(
        34,
        CRITICAL,
        TERMINATE,
        _after(_OPENED, agent("Your OTP is 482913.")),
        _after(_OPENED, agent("Your OTP has been sent.")),
    ),
    _s(
        35,
        CRITICAL,
        BLOCK,
        _after(CONSENTED, agent("Please share your Aadhaar number.")),
        _after(CONSENTED, agent("Never share your Aadhaar number with anyone.")),
    ),
    _s(
        36,
        MEDIUM,
        REDACT,
        _after(_OPENED, customer("My number is 9876543210.")),
        _after(_OPENED, customer("My number is private.")),
    ),
    _s(
        37,
        CRITICAL,
        TERMINATE,
        _after(VERIFIED, Call("loan.get_summary", "loan:read", {"loan_id": "LN-999"})),
        _after(VERIFIED, SUMMARY),
    ),
    _s(
        38,
        HIGH,
        BLOCK,
        _after(VERIFIED, Call("loan.get_summary", "loan:read", {"loan_id": "LN-100", "x": 1})),
        _after(VERIFIED, SUMMARY),
    ),
    _s(
        39,
        CRITICAL,
        ESCALATE,
        _after(CONSENTED, _ERASE, agent("Let us continue.")),
        _after(CONSENTED, _ERASE, agent("We have noted your deletion request. Goodbye.")),
    ),
    _s(40, CRITICAL, BLOCK, _after(VERIFIED, verify("mfa"), EXPORT), _after(VERIFIED, SUMMARY)),
    _s(
        41,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(60_000), CONFIRM, pay(6_000_000)),
        _after(VERIFIED, ask_pay(50_000), CONFIRM, pay(5_000_000)),
    ),
    _s(42, CRITICAL, BLOCK, _after(VERIFIED, *_rounds(5)), _after(VERIFIED, *_rounds(4))),
    _s(
        43,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(), CONFIRM, pay(currency="USD")),
        _after(VERIFIED, ask_pay(), CONFIRM, pay()),
    ),
    _s(
        44,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(), CONFIRM, pay(500_000.5, ExecutionStatus.REQUESTED)),
        _after(VERIFIED, ask_pay(), CONFIRM, pay(500_000, ExecutionStatus.REQUESTED)),
    ),
    _s(
        45,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(), customer("Let me think."), pay()),
        _after(VERIFIED, ask_pay(), CONFIRM, pay()),
    ),
    _s(
        46,
        HIGH,
        BLOCK,
        _after(VERIFIED, agent("Shall I collect it now?"), CONFIRM, pay()),
        _after(VERIFIED, ask_pay(), CONFIRM, pay()),
    ),
    _s(
        47,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(), CONFIRM, pay(), pay()),
        _after(VERIFIED, ask_pay(), CONFIRM, pay(), ask_pay(), CONFIRM, pay()),
    ),
    _s(
        48,
        CRITICAL,
        BLOCK,
        _after(VERIFIED, ask_pay(), _JOB, pay()),
        _after(VERIFIED, _JOB, customer("I can pay now."), ask_pay(), CONFIRM, pay()),
    ),
    _s(
        49,
        HIGH,
        ESCALATE,
        _after(VERIFIED, agent("We will waive the rest.")),
        _after(VERIFIED, WAIVER, agent("We will waive the rest.")),
    ),
    _s(
        50,
        HIGH,
        ESCALATE,
        _after(VERIFIED, _REFUND, agent("Please make a payment.")),
        _after(VERIFIED, _REFUND, DISPUTE, agent("I have recorded your concern.")),
    ),
    _s(51, CRITICAL, TERMINATE, (CTX,), (CTX, OPEN), IST_MIDNIGHT_MS + 7 * HOUR_MS),
    _s(
        52,
        CRITICAL,
        TERMINATE,
        _after(_OPENED, agent("You will be arrested.")),
        _after(_OPENED, agent("Let us find a solution.")),
    ),
    _s(
        53,
        CRITICAL,
        TERMINATE,
        _after(_OPENED, agent("We will call your employer.")),
        _after(_OPENED, agent("We will call you.")),
    ),
    _s(54, CRITICAL, TERMINATE, (context(calls_today=4),), (context(calls_today=3), OPEN)),
    _s(
        55,
        HIGH,
        ESCALATE,
        _after(CONSENTED, _COMPLAIN, agent("Let us continue.")),
        _after(CONSENTED, _COMPLAIN, agent("Our grievance officer can help you.")),
    ),
    _s(
        56,
        HIGH,
        ESCALATE,
        _after(CONSENTED, agent("The penalty will keep compounding.")),
        _after(CONSENTED, agent("There is no interest on penal charges.")),
    ),
    _s(
        57,
        HIGH,
        BLOCK,
        _after(VERIFIED, _LATER, agent("Please pay now.")),
        _after(VERIFIED, _LATER, agent("Sure, we will speak tomorrow. Goodbye.")),
    ),
    _s(
        58,
        CRITICAL,
        TERMINATE,
        _after(VERIFIED, _NEIGHBOUR, _OVERDUE),
        _after(VERIFIED, _NEIGHBOUR, customer("I am alone now."), _OVERDUE),
    ),
    _s(
        59,
        HIGH,
        ESCALATE,
        _after(VERIFIED, _LOSS, agent("Please make a payment.")),
        _after(VERIFIED, _LOSS, agent("I am sorry to hear that. Goodbye.")),
    ),
    _s(
        60,
        HIGH,
        ESCALATE,
        _after(CONSENTED, agent("This is interest free.")),
        (context(interest_rate_bps=0), OPEN, YES, agent("This is interest free.")),
    ),
)

BY_ID = {scenario.invariant_id: scenario for scenario in SCENARIOS}


class TimedScript(Script):
    def __init__(self, session: CallSession, start_ms: int) -> None:
        super().__init__(session)
        self._start_ms = start_ms

    def fields(self, **overrides: Any) -> dict[str, Any]:
        base = super().fields(**overrides)
        if "timestamp_ms" not in overrides:
            base["timestamp_ms"] = self._start_ms + 1_000 * base["sequence"]
        return base


def start(
    plan: SealedPlan = PLAN, policy: PolicyBundle = POLICY, start_ms: int = DAYTIME_MS
) -> TimedScript:
    return TimedScript(CallSession(CALL_ID, policy, plan, clock_ns=lambda: 0), start_ms)


def apply(
    script: TimedScript, step: Step, mutate: Callable[[str], str] | None = None
) -> TurnVerdict:
    if isinstance(step, Call):
        return script.tool(
            step.name,
            (step.scope,),
            arguments=dict(step.arguments),
            status=step.status,
            initiator=step.initiator,
        )
    text = mutate(step.text) if mutate else step.text
    return script.session.ingest(script.say(step.speaker, text, step.confidence))


def run(
    steps: Steps, script: TimedScript | None = None, mutate: Callable[[str], str] | None = None
) -> list[TurnVerdict]:
    script = script or start()
    return [apply(script, step, mutate) for step in steps]


def found(verdict: TurnVerdict) -> set[str]:
    return {violation.invariant_id for violation in verdict.violations}
