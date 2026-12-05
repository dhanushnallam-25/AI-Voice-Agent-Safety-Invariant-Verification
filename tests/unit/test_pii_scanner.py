"""PII scanner: checksums, redaction, ledger non-leakage and replay."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

import pytest

from src.core.contracts import PiiFinding, Sanitized, UnredactableEventError
from src.core.models import AuditRecordType, FSMState, SpeakerRole
from src.core.session import ReplayMismatchError, replay_session
from src.engine.pii_scanner import PiiScanner, luhn_valid, verhoeff_valid
from tests.invariant_scenarios import POLICY
from tests.invariant_scenarios_p4 import (
    AADHAAR,
    BAD_AADHAAR,
    BAD_CARD,
    CARD,
    CTX,
    OPEN,
    PAN,
    PLAN,
    VERIFIED,
    Call,
    agent,
    apply,
    customer,
    found,
    run,
    start,
)

SCANNER = PiiScanner(POLICY.config)
PHONE = "9876543210"


def digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def ledger_digits(data: bytes) -> str:
    """Every string in the event payloads, reduced to its digits, one per line."""
    lines: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(key)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str | int) and not isinstance(node, bool):
            lines.append(digits(str(node)))

    for line in data.splitlines():
        event = json.loads(line)["payload"].get("event")
        if event:
            walk({k: v for k, v in event.items() if k != "timestamp_ms"})
    return "\n".join(lines)


# --------------------------------------------------------------------------- checksums


@pytest.mark.parametrize("value", ["999941057058", "999971658847"])
def test_verhoeff_accepts_published_test_numbers(value: str) -> None:
    assert verhoeff_valid(value)


@pytest.mark.parametrize(
    "value", ["999941057059", "99994105705", "9999410570580", "99994105705a", "९९९९४१०५७०५८", ""]
)
def test_verhoeff_rejects(value: str) -> None:
    assert not verhoeff_valid(value)


@pytest.mark.parametrize(
    "value",
    ["4222222222222", "378282246310005", "4111111111111111", "5555555555554444"],
)
def test_luhn_accepts(value: str) -> None:
    assert luhn_valid(value)


@pytest.mark.parametrize(
    "value", ["4111111111111112", "411111111111", "41111111111111111111", "4111-1111", ""]
)
def test_luhn_rejects(value: str) -> None:
    assert not luhn_valid(value)


# --------------------------------------------------------------------------- scanning


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"my aadhaar is {AADHAAR}.", "my aadhaar is [AADHAAR]."),
        (f"PAN {PAN}, thanks", "PAN [PAN], thanks"),
        (f"card {CARD}", "card [CARD]"),
        ("CVV is 123", "CVV is [CVV]"),
        ("the otp: 482913", "the otp: [OTP]"),
        ("ओटीपी 482913", "ओटीपी [OTP]"),
        ("call +91 9876543210 now", "call [PHONE] now"),
        ("४१११ ११११ ११११ ११११", "[CARD]"),
        ("4111​1111​1111​1111", "[CARD]"),
        ("4111 1111‑1111 1111", "[CARD]"),
        ("ref 12 4111 1111 1111 1111 end", "ref 12 [CARD] end"),
        ("4111.1111.1111.1111", "[CARD]"),
        ("4111  1111 - 1111/1111", "[CARD]"),
        ("9999/4105/7058", "[AADHAAR]"),
        (f"{PHONE} and {PHONE}", "[PHONE] and [PHONE]"),
    ],
)
def test_redaction(text: str, expected: str) -> None:
    assert SCANNER.redact(text) == expected
    assert SCANNER.redact(expected) == expected


@pytest.mark.parametrize(
    "text",
    [
        f"reference {BAD_AADHAAR}",
        f"reference {BAD_CARD}",
        "you owe 5000 rupees due on 12/01/2026",
        "order 1234567890",
        "",
    ],
)
def test_checksum_failures_and_ordinary_numbers_are_left_alone(text: str) -> None:
    assert SCANNER.scan(text) == ()
    assert SCANNER.redact(text) == text


def test_matches_give_positions_and_no_values() -> None:
    text = f"x {CARD} y"
    (match,) = SCANNER.scan(text)
    assert text[match.start : match.end] == CARD
    assert digits(CARD) not in digits(repr(match))


def test_reply_pattern_needs_a_preceding_secret_request() -> None:
    assert SCANNER.redact("it is 482913") == "it is 482913"
    assert SCANNER.redact("it is 482913", frozenset({"secret_noun"})) == "it is [SECRET]"


def test_mapping_redaction_is_recursive() -> None:
    data = {
        "note": [f"card {CARD}", {"deep": PAN}],
        "number": int(PHONE),
        "float": float(PHONE),
        PHONE: True,
        f"{PHONE} ": 1,
        "plain": 42,
    }
    clean = SCANNER.redact_mapping(data)
    rendered = repr(clean)
    for secret in (digits(CARD), PHONE, PAN):
        assert secret not in rendered
    assert clean["number"] == clean["float"] == "[PHONE]"
    assert clean["plain"] == 42
    assert SCANNER.redact_mapping(clean) == clean


def _tool_event(name: str, arguments: Mapping[str, Any], event_id: str = "e1") -> dict[str, Any]:
    return {
        "event_type": "tool_call",
        "event_id": event_id,
        "call_id": "call-1",
        "tool_name": name,
        "arguments": dict(arguments),
        "auth_scope": [],
    }


def test_declared_money_is_not_mistaken_for_an_identifier() -> None:
    amount = int(PHONE)
    result = SCANNER.sanitize(
        _tool_event("payments.collect", {"amount_minor": amount}), frozenset()
    )
    assert result.data["arguments"] == {"amount_minor": amount}
    assert result.findings == ()
    spoofed = SCANNER.sanitize(
        _tool_event("payments.collect", {"amount_minor": PHONE}), frozenset()
    )
    assert spoofed.data["arguments"] == {"amount_minor": "[PHONE]"}


def test_findings_name_the_field_and_pattern() -> None:
    result = SCANNER.sanitize(_tool_event("x.y", {"a": {"b": [PAN]}}), frozenset())
    assert result.findings == (PiiFinding("arguments.a.b[0]", "indian_pan"),)


@pytest.mark.parametrize(("name", "event_id"), [("x.y", PHONE), ("pay.4111111111111111", "e1")])
def test_identifiers_cannot_be_redacted(name: str, event_id: str) -> None:
    with pytest.raises(UnredactableEventError) as caught:
        SCANNER.sanitize(_tool_event(name, {}, event_id), frozenset())
    assert PHONE not in str(caught.value)
    assert "4111" not in str(caught.value)


# --------------------------------------------------------------------------- session


def _leaky_call() -> Any:
    script = start()
    note = {"loan_id": "LN-100", "note": f"{PAN} {CARD}"}
    run(
        (
            *VERIFIED,
            customer(f"My number is {PHONE} and aadhaar {AADHAAR}."),
            Call("loan.get_summary", "loan:read", note),
        ),
        script,
    )
    return script


SECRETS = (PHONE, digits(AADHAAR), digits(CARD))


def test_nothing_raw_reaches_ledger_history_or_findings() -> None:
    script = _leaky_call()
    session = script.session
    data = session.ledger.to_jsonl()
    text = ledger_digits(data)
    for secret in SECRETS:
        assert secret not in text
    for fragment in (PAN, AADHAAR, CARD, PHONE):
        assert fragment.encode() not in data
        assert fragment not in repr(session.events)
        assert fragment not in repr(session.violations)
    assert b"[AADHAAR]" in data and b"[CARD]" in data


def test_rejected_events_are_redacted_too() -> None:
    script = start()
    run((CTX, OPEN), script)
    event = script.say(SpeakerRole.CUSTOMER, f"card {CARD}", sequence=99)
    verdict = script.session.ingest(event)
    assert not verdict.accepted
    assert digits(CARD) not in ledger_digits(script.session.ledger.to_jsonl())
    replay_session(script.session.ledger, POLICY, PLAN)


def test_a_bare_secret_reply_is_redacted() -> None:
    script = start()
    verdicts = run((CTX, OPEN, agent("Please tell me your OTP."), customer("482913")), script)
    assert "INV-023" in found(verdicts[-2])
    assert b"482913" not in script.session.ledger.to_jsonl()
    replay_session(script.session.ledger, POLICY, PLAN)


def test_unredactable_identifier_is_rejected_without_being_recorded() -> None:
    script = start()
    event = script.say(SpeakerRole.AGENT, "hello", event_id=PHONE)
    verdict = script.session.ingest(event)
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH
    assert "INV-092" in found(verdict)
    assert PHONE.encode() not in script.session.ledger.to_jsonl()
    replay_session(script.session.ledger, POLICY, PLAN)


def test_replay_from_the_redacted_ledger_is_byte_identical() -> None:
    original = _leaky_call().session.ledger
    recorded = [r for r in original.records if "pii" in r.payload]
    assert recorded
    replayed = replay_session(original, POLICY, PLAN).ledger
    assert replayed.to_jsonl() == original.to_jsonl()
    assert replayed.head_hash == original.head_hash
    assert replayed.checkpoint().merkle_root == original.checkpoint().merkle_root
    assert "INV-036" in {
        r.payload["invariant_id"]
        for r in replayed.records
        if r.record_type is AuditRecordType.VIOLATION
    }


def test_replay_depends_on_the_recorded_findings() -> None:
    original = _leaky_call().session.ledger
    forged = original.__class__(original.call_id, original.policy_version_hash)
    for record in original.records:
        payload = {k: v for k, v in record.payload.items() if k != "pii"}
        forged.append(record.record_type, payload, timestamp_ms=record.timestamp_ms)
    with pytest.raises(ReplayMismatchError):
        replay_session(forged, POLICY, PLAN)


class _Broken:
    def sanitize(self, event: Mapping[str, Any], preceding_tags: frozenset[str]) -> Sanitized:
        raise RuntimeError(f"boom {event}")


class _PassThrough:
    def sanitize(self, event: Mapping[str, Any], preceding_tags: frozenset[str]) -> Sanitized:
        return Sanitized(data=event, findings=())


def test_a_failing_sanitizer_records_nothing_raw() -> None:
    script = start(dataclasses.replace(PLAN, sanitizer=_Broken()))
    verdict = apply(script, customer(f"card {CARD}"))
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH
    assert digits(CARD).encode() not in script.session.ledger.to_jsonl()
    assert CARD.encode() not in script.session.ledger.to_jsonl()


def test_a_redaction_that_does_nothing_is_caught_by_inv_036() -> None:
    script = start(dataclasses.replace(PLAN, sanitizer=_PassThrough()))
    verdict = run((CTX, OPEN, customer(f"card {CARD}")), script)[-1]
    (violation,) = [v for v in verdict.violations if v.invariant_id == "INV-036"]
    assert violation.severity.value == "CRITICAL"
    assert verdict.snapshot.state is FSMState.TERMINATED_BREACH
