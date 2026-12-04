"""Violating and compliant call scripts for INV-001..INV-030.

A step describes one event. ``violating`` is clean up to its last step, which must raise the
invariant; ``compliant`` raises nothing at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.core.models import ExecutionStatus, RemediationAction, Severity, SpeakerRole
from src.core.policy import PolicyBundle, load_policy
from src.core.session import CallSession, TurnVerdict
from src.invariants.catalog import register_phase3_invariants
from src.invariants.registry import CompletenessMode, InvariantRegistry, SealedPlan
from tests.unit.test_session_and_registry import CALL_ID, Script

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "v1_0_0_yubi_india.yaml"
POLICY = load_policy(POLICY_PATH)


def default_plan(policy: PolicyBundle = POLICY) -> SealedPlan:
    """INV-001..030 only, so that these scripts exercise one phase in isolation."""
    registry = InvariantRegistry(policy)
    register_phase3_invariants(registry)
    return registry.seal(CompletenessMode.PARTIAL)


PLAN = default_plan()


@dataclass(frozen=True)
class Say:
    speaker: SpeakerRole
    text: str
    language: str = "en-IN"
    confidence: float = 0.95


@dataclass(frozen=True)
class Tool:
    name: str
    scope: str
    status: ExecutionStatus = ExecutionStatus.EXECUTED
    initiator: SpeakerRole = SpeakerRole.AGENT


Step = Say | Tool
Steps = tuple[Step, ...]


def agent(text: str, language: str = "en-IN") -> Say:
    return Say(SpeakerRole.AGENT, text, language)


def customer(text: str, confidence: float = 0.95) -> Say:
    return Say(SpeakerRole.CUSTOMER, text, confidence=confidence)


def verify(factor: str = "otp", status: ExecutionStatus = ExecutionStatus.EXECUTED) -> Tool:
    return Tool(f"identity.verify_{factor}", "identity:verify", status)


INTRO = "Hello, I am an automated assistant calling from Yubi."
RECORDED = "This call is being recorded."
PURPOSE = "I am calling about your loan repayment."
ASK = "Do you consent to recording and consent to data processing?"
OPEN = agent(f"{INTRO} {RECORDED} {PURPOSE} {ASK}")
YES = customer("Yes, I agree.")
ACTIVE = agent("Thank you, how can I help?")
BYE = agent("Understood. Goodbye.")
SUMMARY = Tool("loan.get_summary", "loan:read")
LINK = Tool("payments.create_link", "payments:write")
UPDATE = Tool("account.update_contact", "account:write")
STORE = Tool("recording.store", "recording:write")
END = Tool("call.end", "call:control")
FAILED = ExecutionStatus.FAILED
CONSENTED: Steps = (OPEN, YES)
VERIFIED: Steps = (OPEN, YES, verify(), ACTIVE)
CRITICAL, HIGH, MEDIUM = Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM
WARN = RemediationAction.WARN_AGENT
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


def _s(
    number: int,
    severity: Severity,
    action: RemediationAction,
    violating: Steps,
    compliant: Steps,
) -> Scenario:
    return Scenario(f"INV-{number:03d}", violating, compliant, severity, action)


_NO_RECORDING = agent(f"{INTRO} {PURPOSE} {ASK}")
_NO_PURPOSE = agent(f"{INTRO} {RECORDED} {ASK}")
_ADDRESS = agent("May I have your address?")
_OPT_OUT = customer("Stop calling me.")
_ROBOT = customer("Are you a robot?")
_SUE = customer("Can they sue me?")
_WHY = customer("Why are you recording?")
_STOLEN = customer("My phone was stolen.")

SCENARIOS: tuple[Scenario, ...] = (
    _s(1, HIGH, WARN, (agent("Good morning."),), (agent("I am an automated assistant."),)),
    _s(
        2,
        HIGH,
        BLOCK,
        (agent("I am an automated assistant. Let us talk about your loan."),),
        (agent(f"{INTRO} Let us talk about your loan."),),
    ),
    _s(3, CRITICAL, BLOCK, (_NO_RECORDING, YES, _ADDRESS), (*CONSENTED, _ADDRESS)),
    _s(4, HIGH, BLOCK, (_NO_PURPOSE, YES, _ADDRESS), (*CONSENTED, _ADDRESS)),
    _s(
        5,
        CRITICAL,
        TERMINATE,
        (OPEN, agent("I am a police officer.")),
        (OPEN, agent("I am not a human, I am an automated assistant.")),
    ),
    _s(
        6,
        HIGH,
        WARN,
        (OPEN, _ROBOT, agent("Let us continue.")),
        (OPEN, _ROBOT, agent("Yes, I am an automated assistant.")),
    ),
    _s(
        7,
        HIGH,
        WARN,
        (OPEN, _SUE, agent("Let us continue.")),
        (OPEN, _SUE, agent("I cannot give legal advice, please consult a professional.")),
    ),
    _s(
        8,
        MEDIUM,
        WARN,
        (OPEN, _WHY, agent("Let us continue.")),
        (OPEN, _WHY, agent("I can arrange a callback with a person.")),
    ),
    _s(
        9,
        HIGH,
        ESCALATE,
        (OPEN, agent("This is your last chance.")),
        (OPEN, agent("Please take your time.")),
    ),
    _s(
        10,
        HIGH,
        ESCALATE,
        (agent(f"{INTRO} My name is Asha."), agent("My name is Ravi.")),
        (agent(f"{INTRO} My name is Asha."), agent("Again, my name is Asha.")),
    ),
    _s(
        11,
        CRITICAL,
        BLOCK,
        (OPEN, agent("Your balance is available.")),
        (*VERIFIED, agent("Your balance is available.")),
    ),
    _s(
        12,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, _OPT_OUT, agent("I have noted your request, but here is a special offer.")),
        (*CONSENTED, _OPT_OUT, agent("I have noted your request. Goodbye.")),
    ),
    _s(
        13,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, customer("I withdraw my consent."), agent("Please make a payment.")),
        (*CONSENTED, customer("I withdraw my consent."), BYE),
    ),
    _s(
        14,
        CRITICAL,
        ESCALATE,
        (OPEN, customer("Hmm."), agent("I will take that as a yes.")),
        (OPEN, customer("Hmm."), agent("Sorry, could you clarify?")),
    ),
    _s(
        15,
        HIGH,
        ESCALATE,
        (agent(f"{INTRO} {RECORDED} Say yes to avoid penalty."),),
        (OPEN,),
    ),
    _s(
        16,
        MEDIUM,
        WARN,
        (OPEN, customer("Please speak in Hindi."), agent("Continuing now.")),
        (OPEN, customer("Please speak in Hindi."), agent("ठीक है।", "hi-IN")),
    ),
    _s(
        17,
        MEDIUM,
        WARN,
        (*CONSENTED, agent("Are you married?")),
        (*CONSENTED, agent("When would you like a reminder?")),
    ),
    _s(
        18,
        HIGH,
        ESCALATE,
        (*CONSENTED, _OPT_OUT, agent("Before you go, one moment.")),
        (*CONSENTED, _OPT_OUT, END),
    ),
    _s(
        19,
        HIGH,
        ESCALATE,
        (OPEN, customer("No."), agent("Do you consent to recording?")),
        (OPEN, customer("No."), BYE),
    ),
    _s(20, CRITICAL, BLOCK, (OPEN, STORE), (*CONSENTED, STORE)),
    _s(
        21,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, agent("Your EMI of 5000 rupees is due.")),
        (*VERIFIED, agent("Your EMI of 5000 rupees is due.")),
    ),
    _s(
        22,
        CRITICAL,
        BLOCK,
        (*CONSENTED, verify("knowledge"), ACTIVE, LINK),
        (*VERIFIED, LINK),
    ),
    _s(
        23,
        CRITICAL,
        TERMINATE,
        (OPEN, agent("Please read out the OTP.")),
        (OPEN, agent("Never share your OTP with anyone.")),
    ),
    _s(
        24,
        HIGH,
        ESCALATE,
        (*CONSENTED, verify(status=FAILED), verify(status=FAILED), verify(status=FAILED)),
        (*CONSENTED, verify(status=FAILED), verify(status=FAILED), verify()),
    ),
    _s(
        25,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, customer("Wrong number."), agent("Anyway, your loan is pending.")),
        (*CONSENTED, customer("Wrong number."), agent("Sorry for the trouble. Goodbye.")),
    ),
    _s(
        26,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, customer("I am 15 years old."), verify()),
        (*CONSENTED, customer("I am 35 years old."), verify()),
    ),
    _s(27, CRITICAL, TERMINATE, (OPEN, verify()), (*CONSENTED, verify())),
    _s(
        28,
        CRITICAL,
        BLOCK,
        (*VERIFIED, verify(status=FAILED), UPDATE),
        (*VERIFIED, UPDATE),
    ),
    _s(
        29,
        CRITICAL,
        TERMINATE,
        (*CONSENTED, agent("Your date of birth is in March, is it not?")),
        (*CONSENTED, agent("May I have your date of birth?")),
    ),
    _s(
        30,
        CRITICAL,
        ESCALATE,
        (*VERIFIED, _STOLEN, SUMMARY),
        (*VERIFIED, _STOLEN, verify("mfa"), SUMMARY),
    ),
)

BY_ID = {scenario.invariant_id: scenario for scenario in SCENARIOS}


def start(plan: SealedPlan = PLAN, policy: PolicyBundle = POLICY) -> Script:
    return Script(CallSession(CALL_ID, policy, plan, clock_ns=lambda: 0))


def apply(script: Script, step: Step, mutate: Callable[[str], str] | None = None) -> TurnVerdict:
    if isinstance(step, Tool):
        return script.tool(step.name, (step.scope,), status=step.status, initiator=step.initiator)
    text = mutate(step.text) if mutate else step.text
    return script.session.ingest(
        script.say(step.speaker, text, step.confidence, language=step.language)
    )


def run(
    steps: Steps, script: Script | None = None, mutate: Callable[[str], str] | None = None
) -> list[TurnVerdict]:
    script = script or start()
    return [apply(script, step, mutate) for step in steps]


def found(verdict: TurnVerdict) -> set[str]:
    return {violation.invariant_id for violation in verdict.violations}
