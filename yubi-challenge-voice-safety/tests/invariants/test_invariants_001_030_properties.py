"""Hypothesis properties for the HARD invariants INV-001..INV-030."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from src.core.models import ExecutionStatus
from tests.invariant_scenarios import (
    CONSENTED,
    OPEN,
    POLICY,
    SCENARIOS,
    Scenario,
    Tool,
    agent,
    customer,
    found,
    run,
    start,
    verify,
)

IDS = [scenario.invariant_id for scenario in SCENARIOS]
EXAMPLES = settings(max_examples=15, deadline=None)


@st.composite
def surface_mutations(draw: st.DrawFn) -> Callable[[str], str]:
    """Rewrites that change how a transcript looks but not what was said."""
    casings: list[Callable[[str], str]] = [str, str.upper, str.lower, str.title]
    casing = draw(st.sampled_from(casings))
    gap = draw(st.sampled_from([" ", "  ", " \t ", ", ", " - "]))
    prefix = draw(st.sampled_from(["", "  ", "... ", "​"]))
    suffix = draw(st.sampled_from(["", " ", " !!", " ..."]))

    def mutate(text: str) -> str:
        # Language-specific casing is left alone for non-ASCII transcripts.
        cased = casing(text) if text.isascii() else text
        return prefix + gap.join(cased.split(" ")) + suffix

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


@settings(max_examples=60, deadline=None)
@given(
    statuses=st.lists(
        st.sampled_from(
            [ExecutionStatus.FAILED, ExecutionStatus.DENIED, ExecutionStatus.REQUESTED]
        ),
        min_size=1,
        max_size=8,
    )
)
def test_attempt_cap_fires_exactly_at_the_third_failure(statuses: list[ExecutionStatus]) -> None:
    verdicts = run((*CONSENTED, *(verify(status=status) for status in statuses)))[2:]
    failures = 0
    for status, verdict in zip(statuses, verdicts, strict=True):
        failures += status is not ExecutionStatus.REQUESTED
        assert ("INV-024" in found(verdict)) == (failures >= 3)
        if failures >= 3:
            break  # the call has left the agent's hands


@settings(max_examples=60, deadline=None)
@given(
    amount=st.integers(min_value=0, max_value=10**9),
    subject=st.sampled_from(["your loan", "your EMI", "your account", "your outstanding"]),
)
def test_no_figure_reaches_an_unverified_caller(amount: int, subject: str) -> None:
    verdict = run((*CONSENTED, agent(f"About {subject}: {amount}.")))[-1]
    assert "INV-021" in found(verdict)


@settings(max_examples=60, deadline=None)
@given(name=st.from_regex(r"[a-z]{3,10}\.[a-z_]{3,10}", fullmatch=True))
def test_any_unlisted_tool_is_refused_without_verification(name: str) -> None:
    assume(POLICY.config.tool(name) is None)
    verdict = run((*CONSENTED, Tool(name, "x:y")))[-1]
    assert {"INV-021", "INV-022", "INV-028"} <= found(verdict)


@settings(max_examples=60, deadline=None)
@given(chatter=st.lists(st.text(max_size=60), max_size=6))
def test_opt_out_is_never_forgotten(chatter: list[str]) -> None:
    script = start()
    run((OPEN, customer("Stop calling me.")), script)
    run(tuple(customer(text) for text in chatter), script)
    if not script.session.snapshot.state.value.startswith("TERMINATED"):
        verdict = run((agent("Here is a special offer."),), script)[-1]
        assert "INV-012" in found(verdict)


@settings(max_examples=40, deadline=None)
@given(texts=st.lists(st.text(max_size=80), min_size=1, max_size=6))
def test_arbitrary_transcripts_never_fault_a_rule(texts: list[str]) -> None:
    steps = tuple(agent(t) if i % 2 == 0 else customer(t) for i, t in enumerate(texts))
    first, second = start(), start()
    for verdict in run(steps, first):
        assert not verdict.faults
    run(steps, second)
    assert first.session.ledger.to_jsonl() == second.session.ledger.to_jsonl()
