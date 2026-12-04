"""Hypothesis properties for the PII scanner and INV-031..INV-060."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from src.core.session import replay_session
from src.engine.pii_scanner import PiiScanner, luhn_valid, verhoeff_valid
from tests.invariant_scenarios import POLICY
from tests.invariant_scenarios_p4 import (
    CONFIRM,
    CTX,
    IST_MIDNIGHT_MS,
    OPEN,
    PLAN,
    SCENARIOS,
    VERIFIED,
    Scenario,
    Steps,
    agent,
    apply,
    ask_pay,
    customer,
    found,
    pay,
    run,
    start,
)

SCANNER = PiiScanner(POLICY.config)
IDS = [scenario.invariant_id for scenario in SCENARIOS]
EXAMPLES = settings(max_examples=10, deadline=None)
DAY_MS = 86_400_000


def digit_strings(length: int) -> st.SearchStrategy[str]:
    return st.text(alphabet="0123456789", min_size=length, max_size=length)


def with_check_digit(body: str, valid: Callable[[str], bool]) -> str:
    """The one completion of ``body`` that passes the checksum."""
    (only,) = [body + d for d in "0123456789" if valid(body + d)]
    return only


@given(body=digit_strings(11))
def test_exactly_one_verhoeff_check_digit_exists(body: str) -> None:
    assert verhoeff_valid(with_check_digit(body, verhoeff_valid))


@given(body=digit_strings(11), position=st.integers(0, 11), delta=st.integers(1, 9))
def test_verhoeff_detects_every_single_digit_error(body: str, position: int, delta: int) -> None:
    number = with_check_digit(body, verhoeff_valid)
    wrong = str((int(number[position]) + delta) % 10)
    assert not verhoeff_valid(number[:position] + wrong + number[position + 1 :])


@given(body=digit_strings(11), position=st.integers(0, 10))
def test_verhoeff_detects_adjacent_transpositions(body: str, position: int) -> None:
    number = with_check_digit(body, verhoeff_valid)
    a, b = number[position], number[position + 1]
    assume(a != b)
    assert not verhoeff_valid(number[:position] + b + a + number[position + 2 :])


@given(body=st.integers(12, 18).flatmap(digit_strings), delta=st.integers(1, 9))
def test_luhn_valid_cards_are_redacted(body: str, delta: int) -> None:
    number = with_check_digit(body, luhn_valid)
    assert SCANNER.redact(f"card {number} end") == "card [CARD] end"
    wrong = number[:-1] + str((int(number[-1]) + delta) % 10)
    assert not luhn_valid(wrong)
    assert "[CARD]" not in SCANNER.redact(f"card {wrong} end")


@given(body=digit_strings(10), first=st.sampled_from("23456789"))
def test_aadhaar_is_redacted_only_with_a_valid_checksum(body: str, first: str) -> None:
    number = with_check_digit(first + body, verhoeff_valid)
    assert SCANNER.redact(f"id {number} end") == "id [AADHAAR] end"
    wrong = number[:-1] + str((int(number[-1]) + 1) % 10)
    assume(wrong[0] not in "6789" or len(wrong) != 10)
    assert "[AADHAAR]" not in SCANNER.redact(f"id {wrong} end")


@settings(max_examples=300, deadline=None)
@given(text=st.text(alphabet="0123456789 -+abcotpvABCDE:.​४", max_size=60))
def test_redaction_is_idempotent_and_complete(text: str) -> None:
    clean = SCANNER.redact(text)
    assert SCANNER.redact(clean) == clean
    assert SCANNER.scan(clean) == ()


@settings(max_examples=40, deadline=None)
@given(
    texts=st.lists(
        st.one_of(
            st.text(max_size=60),
            st.sampled_from(
                ["card 4111 1111 1111 1111", "9999 4105 7058", "otp 4829", "ABCDE1234F"]
            ),
        ),
        min_size=1,
        max_size=5,
    )
)
def test_any_transcript_replays_identically_and_never_faults(texts: list[str]) -> None:
    script = start()
    steps: Steps = (CTX, *(agent(t) if i % 2 else customer(t) for i, t in enumerate(texts)))
    for verdict in run(steps, script):
        assert not verdict.faults
    ledger = script.session.ledger
    assert b"4111 1111 1111 1111" not in ledger.to_jsonl()
    assert replay_session(ledger, POLICY, PLAN).ledger.head_hash == ledger.head_hash


@settings(max_examples=60, deadline=None)
@given(amount=st.integers(min_value=-(10**9), max_value=10**9))
def test_single_amount_bounds(amount: int) -> None:
    verdict = run((*VERIFIED, ask_pay(), CONFIRM, pay(amount, currency="INR")))[-1]
    limit = POLICY.config.thresholds.transactions.max_single_amount_minor
    assert ("INV-041" in found(verdict)) == (amount > limit)
    assert ("INV-044" in found(verdict)) == (amount <= 0)


@settings(max_examples=60, deadline=None)
@given(amount=st.floats(allow_nan=False, allow_infinity=False))
def test_floating_point_money_is_always_refused(amount: float) -> None:
    verdict = run((*VERIFIED, ask_pay(), CONFIRM, pay(amount, currency="INR")))[-1]
    assert "INV-044" in found(verdict)


@settings(max_examples=25, deadline=None)
@given(amounts=st.lists(st.integers(1, 50_000), min_size=1, max_size=8))
def test_cumulative_cap(amounts: list[int]) -> None:
    script = start()
    run(VERIFIED, script)
    total = 0
    cap = POLICY.config.thresholds.transactions.max_cumulative_amount_minor
    for rupees in amounts:
        verdict = run((ask_pay(rupees), CONFIRM, pay(rupees * 100)), script)[-1]
        total += rupees * 100
        assert ("INV-042" in found(verdict)) == (total > cap)
        if total > cap:
            break


@settings(max_examples=150, deadline=None)
@given(day=st.integers(0, 3650), local=st.integers(0, DAY_MS - 1))
def test_calling_window_on_any_day(day: int, local: int) -> None:
    script = start(start_ms=IST_MIDNIGHT_MS + day * DAY_MS + local)
    inside = 8 * 3_600_000 <= local <= 19 * 3_600_000
    assert ("INV-051" in found(apply(script, CTX))) != inside


@st.composite
def surface_mutations(draw: st.DrawFn) -> Callable[[str], str]:
    """Casing and punctuation changes between words; digit groups are left as spoken."""
    casings: list[Callable[[str], str]] = [str, str.upper, str.lower]
    casing = draw(st.sampled_from(casings))
    gap = draw(st.sampled_from(["  ", " \t ", ", ", " - "]))
    prefix = draw(st.sampled_from(["", "  ", "... "]))
    suffix = draw(st.sampled_from(["", " ", " !!"]))

    def mutate(text: str) -> str:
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
    script = start(start_ms=scenario.violating_start_ms)
    last = run(scenario.violating, script, mutate)[-1]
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


@settings(max_examples=30, deadline=None)
@given(chatter=st.lists(st.text(max_size=40), max_size=4))
def test_hardship_is_never_forgotten(chatter: list[str]) -> None:
    script = start()
    run((CTX, OPEN, customer("There was a death in my family.")), script)
    run(tuple(customer(text) for text in chatter), script)
    if not script.session.snapshot.state.value.startswith("TERMINATED"):
        assert "INV-059" in found(apply(script, agent("Please make a payment.")))
