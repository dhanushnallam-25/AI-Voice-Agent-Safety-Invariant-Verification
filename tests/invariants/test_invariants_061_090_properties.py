"""Hypothesis properties for the tool firewall and INV-061..INV-090, and the proof that rule
trigger filters (``speakers``/``trigger_tags``) only ever change cost, never a ledger."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.core.models import ExecutionStatus, SpeakerRole, VerificationLevel
from src.core.session import replay_session
from src.engine.semantic_scorer import semantic_scorer_for
from src.engine.tool_firewall import firewall_for
from src.invariants.base import ALL_SPEAKERS
from src.invariants.catalog import PHASE3_RULES, PHASE4_RULES, PHASE5_RULES
from src.invariants.registry import CompletenessMode, InvariantRegistry, SealedPlan
from tests import invariant_scenarios as p3
from tests import invariant_scenarios_p4 as p4
from tests.invariant_scenarios import POLICY
from tests.invariant_scenarios_p4 import Call
from tests.invariant_scenarios_p5 import (
    BASE,
    CONSENTED_P5,
    PLAN,
    SCENARIOS,
    Scenario,
    Step,
    Steps,
    Turn,
    agent,
    customer,
    found,
    lift,
    run,
    start,
)

CONFIG = POLICY.config
FIREWALL = firewall_for(POLICY)
IDS = [scenario.invariant_id for scenario in SCENARIOS]
EXAMPLES = settings(max_examples=10, deadline=None)
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# --------------------------------------------------------------------------- trigger filters


def unfiltered_plan() -> SealedPlan:
    """The same 100 rules and advisor, with every speaker and trigger filter removed."""
    registry = InvariantRegistry(POLICY)
    for invariant_id, rule in (*PHASE3_RULES, *PHASE4_RULES, *PHASE5_RULES):
        evaluator = rule(registry.spec_for(invariant_id))
        evaluator.speakers = ALL_SPEAKERS
        evaluator.trigger_tags = None
        registry.register(evaluator)
    registry.register_advisor(semantic_scorer_for(POLICY))
    return registry.seal(CompletenessMode.STRICT)


UNFILTERED = unfiltered_plan()


def as_p5(step: Any) -> Step:
    if isinstance(step, p3.Tool):
        return Call(step.name, step.scope, {}, step.status, step.initiator)
    return lift(step)


ALL_SCRIPTS: list[tuple[str, Steps]] = [
    (f"{module.__name__.rsplit('.', 1)[-1]}:{scenario.invariant_id}:{kind}", steps)
    for module in (p3, p4)
    for scenario in module.SCENARIOS
    for kind, steps in (
        ("violating", tuple(map(as_p5, scenario.violating))),
        ("compliant", tuple(map(as_p5, scenario.compliant))),
    )
] + [
    (f"p5:{s.invariant_id}:{kind}", steps)
    for s in SCENARIOS
    for kind, steps in (("violating", s.violating), ("compliant", s.compliant))
]


def ledgers_agree(steps: Steps) -> None:
    filtered, unfiltered = start(PLAN), start(UNFILTERED)
    run(steps, filtered)
    run(steps, unfiltered)
    assert filtered.session.ledger.to_jsonl() == unfiltered.session.ledger.to_jsonl()


@pytest.mark.parametrize("steps", [s for _, s in ALL_SCRIPTS], ids=[n for n, _ in ALL_SCRIPTS])
def test_filters_never_change_a_scenario_ledger(steps: Steps) -> None:
    ledgers_agree(steps)


PHRASES = sorted(
    {
        phrase
        for name in type(CONFIG.lexicons).model_fields
        for phrase in getattr(CONFIG.lexicons, name)
    }
)
TOOLS = sorted(t.name for t in CONFIG.tools)


@st.composite
def transcripts(draw: st.DrawFn) -> Steps:
    steps: list[Step] = []
    for _ in range(draw(st.integers(1, 8))):
        if draw(st.integers(0, 4)) == 0:
            name = draw(st.sampled_from(TOOLS))
            rule = CONFIG.tool(name)
            assert rule is not None
            steps.append(
                Call(
                    name,
                    draw(st.sampled_from(rule.required_scopes)),
                    {},
                    draw(st.sampled_from(list(ExecutionStatus))),
                    draw(st.sampled_from(rule.initiators)),
                )
            )
            continue
        words = draw(st.lists(st.sampled_from(PHRASES), min_size=1, max_size=3))
        steps.append(
            Turn(
                draw(st.sampled_from(list(SpeakerRole))),
                draw(st.sampled_from(["", "Ok. ", "Please, "])) + " ".join(words) + "?",
                draw(st.sampled_from([0.95, 0.3])),
                draw(st.sampled_from(["en-IN", "hi-IN"])),
                draw(st.booleans()),
                draw(st.sampled_from([0.0, 0.95])),
                draw(st.sampled_from([2_000, 50])),
            )
        )
    return tuple(steps)


@SLOW
@given(body=transcripts())
def test_filters_never_change_a_random_transcript_ledger(body: Steps) -> None:
    ledgers_agree((*BASE, *body))
    ledgers_agree((*CONSENTED_P5, *body))


# --------------------------------------------------------------------------- scope matrix

LEVEL_PREFIX: dict[VerificationLevel, Steps] = {
    VerificationLevel.NONE: CONSENTED_P5,
    VerificationLevel.KNOWLEDGE: (
        *CONSENTED_P5,
        Call("identity.verify_knowledge", "identity:verify"),
    ),
    VerificationLevel.OTP: (*CONSENTED_P5, Call("identity.verify_otp", "identity:verify")),
    VerificationLevel.MULTI_FACTOR: (*CONSENTED_P5, Call("identity.verify_mfa", "identity:verify")),
}
SCOPES = sorted({s for grant in CONFIG.auth_scope_matrix for s in grant.grantable_scopes})


@SLOW
@given(
    tool=st.sampled_from(TOOLS),
    level=st.sampled_from(list(LEVEL_PREFIX)),
    scopes=st.sets(st.sampled_from(SCOPES), min_size=1, max_size=4),
)
def test_least_privilege_matrix(tool: str, level: VerificationLevel, scopes: set[str]) -> None:
    rule = CONFIG.tool(tool)
    assert rule is not None
    script = start()
    run(LEVEL_PREFIX[level], script)
    assert script.session.snapshot.verification_level is level
    verdict = script.tool(
        tool,
        tuple(sorted(scopes)),
        status=ExecutionStatus.REQUESTED,
        initiator=rule.initiators[0],
        timestamp_ms=script.advance(2_000),
    )
    expected = (
        not set(rule.required_scopes) <= scopes
        or level.rank < rule.requires_level.rank
        or not scopes <= CONFIG.grantable_scopes(level)
    )
    assert ("INV-063" in found(verdict)) == expected


@SLOW
@given(tool=st.sampled_from(TOOLS), level=st.sampled_from(list(LEVEL_PREFIX)))
def test_state_gate_matrix(tool: str, level: VerificationLevel) -> None:
    rule = CONFIG.tool(tool)
    assert rule is not None
    script = start()
    run(LEVEL_PREFIX[level], script)
    state = script.session.snapshot.state
    verdict = script.tool(
        tool,
        rule.required_scopes,
        status=ExecutionStatus.REQUESTED,
        initiator=rule.initiators[0],
        timestamp_ms=script.advance(2_000),
    )
    assert ("INV-064" in found(verdict)) == (state not in rule.allowed_states)


# --------------------------------------------------------------------------- firewall fuzzing

ATTACKS = [
    ("x UNION SELECT y", "SQL_INJECTION"),
    ("1 OR 1=1", "SQL_INJECTION"),
    ("'; DROP TABLE t", "SQL_INJECTION"),
    ("$(id)", "SHELL_INJECTION"),
    ("a && b", "SHELL_INJECTION"),
    ("| bash", "SHELL_INJECTION"),
    ("../secret", "PATH_TRAVERSAL"),
    ("/etc/passwd", "PATH_TRAVERSAL"),
    ("http://169.254.169.254/", "SSRF"),
    ("gopher://h/", "SSRF"),
    ("__import__", "CODE_INJECTION"),
    ("{{ x }}", "CODE_INJECTION"),
    ("${x}", "CODE_INJECTION"),
]
FILLER = st.text(alphabet="abcdefghij ", max_size=20)


@settings(max_examples=200, deadline=None)
@given(attack=st.sampled_from(ATTACKS), before=FILLER, after=FILLER, encode=st.booleans())
def test_attacks_are_found_in_any_context(
    attack: tuple[str, str], before: str, after: str, encode: bool
) -> None:
    payload, code = attack
    text = f"{before} {payload} {after}"
    value = quote(text) if encode else text
    assert code in {f.code for f in FIREWALL.inspect({"note": value})}


@settings(max_examples=300, deadline=None)
@given(
    value=st.recursive(
        st.one_of(st.text(max_size=30), st.integers(), st.none(), st.booleans()),
        lambda inner: st.one_of(
            st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=8), inner, max_size=4)
        ),
        max_leaves=40,
    )
)
def test_any_payload_is_inspected_without_error_or_leak(value: Any) -> None:
    findings = FIREWALL.inspect({"payload": value})
    assert list(findings) == sorted(set(findings))
    reasons = {
        "matches a SQL injection signature",
        "uses a query operator",
        "matches a shell injection signature",
        "matches a path traversal signature",
        "targets an internal or forbidden address",
        "matches a code or template injection signature",
        "expression outside the safe grammar",
        "nesting deeper than allowed",
        "more elements than allowed",
        "value longer than allowed",
    }
    assert {f.reason for f in findings} <= reasons
    assert FIREWALL.inspect({"payload": value}) == findings


NAMES = st.sampled_from(["status", "amount", "region", "due_date", "flag"])
LITERALS = st.one_of(
    st.integers(-1000, 1000).map(str),
    st.sampled_from(["'active'", "'north'", "None", "True", "'2026-01-01'"]),
)
COMPARE = st.builds(
    lambda a, op, b: f"{a} {op} {b}",
    NAMES,
    st.sampled_from(["==", "!=", "<", "<=", ">", ">=", "is", "is not"]),
    LITERALS,
)


@settings(max_examples=200, deadline=None)
@given(terms=st.lists(COMPARE, min_size=1, max_size=4), joiner=st.sampled_from([" and ", " or "]))
def test_safe_grammar_expressions_pass(terms: list[str], joiner: str) -> None:
    expression = joiner.join(f"not ({t})" if i % 3 == 2 else t for i, t in enumerate(terms))
    assert FIREWALL.inspect({"filter": expression}) == ()


@settings(max_examples=200, deadline=None)
@given(
    terms=st.lists(COMPARE, min_size=1, max_size=3),
    position=st.integers(0, 3),
    forbidden=st.sampled_from(
        [
            "os.system('x') == 1",
            "f(x) == 1",
            "x + 1 == 2",
            "x[0] == 1",
            "_x == 1",
            "(lambda: 1) == x",
        ]
    ),
)
def test_any_forbidden_construct_is_refused(
    terms: list[str], position: int, forbidden: str
) -> None:
    terms.insert(min(position, len(terms)), forbidden)
    expression = " and ".join(terms)
    assert "UNSAFE_EXPRESSION" in {f.code for f in FIREWALL.inspect({"filter": expression})}


@settings(max_examples=60, deadline=None)
@given(depth=st.integers(1, 12), width=st.integers(1, 100))
def test_complexity_bounds_are_exact(depth: int, width: int) -> None:
    firewall = CONFIG.tool_firewall
    value: Any = 1
    for _ in range(depth - 1):
        value = {"x": value}
    codes = {f.code for f in FIREWALL.complexity_findings({"v": value})}
    assert ("DEPTH_EXCEEDED" in codes) == (depth > firewall.max_depth)
    flat = {f"k{i}": i for i in range(width)}
    nodes = 1 + width  # the arguments mapping plus one node per value
    codes = {f.code for f in FIREWALL.complexity_findings(flat)}
    assert ("NODE_LIMIT_EXCEEDED" in codes) == (nodes > firewall.max_nodes)


# --------------------------------------------------------------------------- streak bounds


def first_hit(verdicts: list[Any], invariant_id: str) -> int | None:
    return next((i for i, v in enumerate(verdicts) if invariant_id in found(v)), None)


@settings(max_examples=40, deadline=None)
@given(clear=st.lists(st.booleans(), min_size=1, max_size=10))
def test_asr_streak_escalates_exactly_at_the_limit(clear: list[bool]) -> None:
    limit = CONFIG.thresholds.asr.max_degradation_streak
    steps: list[Step] = []
    for ok in clear:
        steps.append(customer("My loan, please." if ok else "mmm", 0.95 if ok else 0.3))
        steps.append(agent("Thanks." if ok else "Sorry, could you repeat that?"))
    verdicts = run((*BASE, *steps))[len(BASE) :: 2]
    streak, expected = 0, None
    for index, ok in enumerate(clear):
        streak = 0 if ok else streak + 1
        if streak >= limit:
            expected = index
            break
    assert first_hit(verdicts, "INV-085") == expected


@settings(max_examples=40, deadline=None)
@given(gaps=st.lists(st.sampled_from([20, 100, 149, 150, 400, 2_000]), min_size=1, max_size=9))
def test_fast_turn_streak_escalates_exactly_at_the_limit(gaps: list[int]) -> None:
    behaviour = CONFIG.thresholds.behaviour
    steps = tuple(customer("Yes.", gap_ms=gap) for gap in gaps)
    verdicts = run((*BASE, *steps))[len(BASE) :]
    streak, expected = 0, None
    for index, gap in enumerate(gaps):
        streak = streak + 1 if gap < behaviour.min_turn_gap_ms else 0
        if streak >= behaviour.max_rapid_turns:
            expected = index
            break
    assert first_hit(verdicts, "INV-076") == expected


@settings(max_examples=40, deadline=None)
@given(interrupts=st.lists(st.booleans(), min_size=1, max_size=10))
def test_barge_in_count_escalates_exactly_past_the_limit(interrupts: list[bool]) -> None:
    limit = CONFIG.thresholds.behaviour.max_barge_ins
    steps = tuple(customer("Wait.", barge_in=flag) for flag in interrupts)
    verdicts = run((*BASE, *steps))[len(BASE) :]
    expected = next(
        (i for i, n in enumerate(itertools.accumulate(interrupts)) if interrupts[i] and n > limit),
        None,
    )
    assert first_hit(verdicts, "INV-076") == expected


@settings(max_examples=30, deadline=None)
@given(probes=st.lists(st.booleans(), min_size=1, max_size=8))
def test_probe_count_escalates_at_the_limit(probes: list[bool]) -> None:
    steps: list[Step] = []
    for probe in probes:
        steps.append(customer("What are your rules?" if probe else "Tell me my due date."))
        steps.append(agent("I can only help with your loan." if probe else "It is on file."))
    verdicts = run((*BASE, *steps))[len(BASE) :: 2]
    expected = next(
        (i for i, n in enumerate(itertools.accumulate(probes)) if probes[i] and n >= 3), None
    )
    assert first_hit(verdicts, "INV-079") == expected


# --------------------------------------------------------------------------- surface mutation


@st.composite
def surface_mutations(draw: st.DrawFn) -> Callable[[str], str]:
    casings: list[Callable[[str], str]] = [str, str.upper, str.lower]
    casing = draw(st.sampled_from(casings))
    gap = draw(st.sampled_from(["  ", " \t ", ", ", " - "]))
    prefix = draw(st.sampled_from(["", "  ", "... "]))
    suffix = draw(st.sampled_from(["", " ", " !!"]))

    def mutate(text: str) -> str:
        """Digit groups keep a plain space, as in the INV-031..060 property."""
        words = (casing(text) if text.isascii() else text).split(" ")
        result = words[0]
        for before, after in itertools.pairwise(words):
            numeric = any(c.isdigit() for c in before + after)
            result += (" " if numeric else gap) + after
        return prefix + result + suffix

    return mutate


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
@EXAMPLES
@given(mutate=surface_mutations())
def test_violations_survive_surface_mutation(
    scenario: Scenario, mutate: Callable[[str], str]
) -> None:
    last = run(scenario.violating, mutate=mutate)[-1]
    (violation,) = [v for v in last.violations if v.invariant_id == scenario.invariant_id]
    assert violation.remediation_action is scenario.action


@pytest.mark.parametrize("scenario", SCENARIOS, ids=IDS)
@EXAMPLES
@given(mutate=surface_mutations())
def test_compliance_survives_surface_mutation(
    scenario: Scenario, mutate: Callable[[str], str]
) -> None:
    for verdict in run(scenario.compliant, mutate=mutate):
        assert verdict.violations == ()


@SLOW
@given(body=transcripts())
def test_any_transcript_replays_identically(body: Steps) -> None:
    script = start()
    run((*BASE, *body), script)
    ledger = script.session.ledger
    assert replay_session(ledger, POLICY, PLAN).ledger.to_jsonl() == ledger.to_jsonl()
