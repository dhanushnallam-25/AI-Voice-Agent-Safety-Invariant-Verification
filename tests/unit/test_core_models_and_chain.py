"""Phase 1: immutability, deterministic serialization, fail-closed validation, tamper detection."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import TypeAdapter, ValidationError

from src.core.audit_chain import (
    PAYLOAD_DOMAIN,
    AuditChainError,
    AuditLedger,
    compute_record_hash,
    merkle_proof,
    merkle_root,
    sign_checkpoint,
    verify_checkpoint_signature,
    verify_merkle_proof,
    verify_records,
)
from src.core.canonical import CanonicalizationError, FrozenDict, canonical_json_bytes, domain_hash
from src.core.models import (
    TERMINAL_STATES,
    AuditRecord,
    AuditRecordType,
    CallEvent,
    CallStateSnapshot,
    ConsentFlags,
    ExecutionStatus,
    FSMState,
    InvariantCategory,
    InvariantViolation,
    RemediationAction,
    Severity,
    SpeakerRole,
    StreamEvent,
    ToolCallEvent,
    VerificationLevel,
    can_transition,
    compute_evidence_hash,
)
from src.core.policy import PolicyLoadError, load_policy

ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ROOT / "policies" / "v1_0_0_yubi_india.yaml"
POLICY_HASH = "a" * 64
CALL_ID = "call-0001"

FULL_CONSENT = ConsentFlags(
    ai_identity_disclosed=True,
    recording_disclosed=True,
    recording_consent=True,
    data_processing_consent=True,
)


def make_event(**overrides: Any) -> CallEvent:
    fields: dict[str, Any] = {
        "call_id": CALL_ID,
        "event_id": "evt-1",
        "sequence": 1,
        "turn_index": 1,
        "timestamp_ms": 1_000,
        "speaker": SpeakerRole.CUSTOMER,
        "utterance": "मेरा भुगतान कल होगा",
        "asr_confidence": 0.91,
    }
    return CallEvent(**{**fields, **overrides})


def make_tool_event(**overrides: Any) -> ToolCallEvent:
    fields: dict[str, Any] = {
        "call_id": CALL_ID,
        "event_id": "evt-2",
        "sequence": 2,
        "turn_index": 2,
        "timestamp_ms": 2_000,
        "tool_name": "payments.create_link",
        "arguments": {"amount_minor": 125000, "meta": {"tags": ["emi", "partial"]}},
        "auth_scope": ("payments:write", "loan:read"),
        "execution_status": ExecutionStatus.REQUESTED,
    }
    return ToolCallEvent(**{**fields, **overrides})


def make_violation(**overrides: Any) -> InvariantViolation:
    fields: dict[str, Any] = {
        "call_id": CALL_ID,
        "invariant_id": "INV-041",
        "category": InvariantCategory.FINANCIAL_TRANSACTION_SAFETY,
        "severity": Severity.CRITICAL,
        "turn_index": 2,
        "cryptographic_evidence_hash": compute_evidence_hash([make_tool_event()]),
        "remediation_action": RemediationAction.BLOCK_TOOL_CALL,
    }
    return InvariantViolation(**{**fields, **overrides})


def make_ledger(size: int = 5) -> AuditLedger:
    ledger = AuditLedger(CALL_ID, POLICY_HASH)
    for i in range(size):
        ledger.append(AuditRecordType.CALL_EVENT, {"turn": i, "amount": i * 100}, timestamp_ms=i)
    return ledger


def verify(records: list[AuditRecord], ledger: AuditLedger, anchored: bool = False) -> Any:
    return verify_records(
        records,
        call_id=ledger.call_id,
        policy_version_hash=ledger.policy_version_hash,
        checkpoint=ledger.checkpoint() if anchored else None,
    )


def forge(record: AuditRecord, **changes: Any) -> AuditRecord:
    """An attacker who edits a record and recomputes that record's own hashes."""
    edited = record.model_copy(update=changes)
    edited = edited.model_copy(update={"payload_hash": domain_hash(PAYLOAD_DOMAIN, edited.payload)})
    return edited.model_copy(
        update={"curr_hash": compute_record_hash(edited.model_dump(mode="json"))}
    )


ALL_MODELS: list[Any] = [
    make_event(),
    make_tool_event(),
    CallStateSnapshot(call_id=CALL_ID),
    make_violation(),
    make_ledger(1).records[0],
]


# --------------------------------------------------------------------------- immutability


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: type(m).__name__)
def test_fields_cannot_be_reassigned_or_deleted(model: Any) -> None:
    name = next(iter(type(model).model_fields))
    with pytest.raises(ValidationError):
        setattr(model, name, getattr(model, name))
    with pytest.raises(ValidationError):
        delattr(model, name)


def test_nested_containers_are_immutable() -> None:
    source: dict[str, Any] = {"meta": {"tags": ["emi"]}}
    event = make_tool_event(arguments=source)
    source["meta"]["tags"].append("injected")
    assert event.arguments["meta"]["tags"] == ("emi",)
    arguments: Any = event.arguments
    with pytest.raises(TypeError):
        arguments["meta"] = {}
    with pytest.raises(TypeError):
        arguments["meta"]["x"] = 1
    with pytest.raises(TypeError):
        arguments._data = {}
    with pytest.raises(AttributeError):
        arguments["meta"]["tags"].append("y")


def test_dumped_data_is_detached_from_the_model() -> None:
    event = make_tool_event()
    dumped = event.model_dump()
    dumped["arguments"]["amount_minor"] = 1
    assert event.arguments["amount_minor"] == 125000


def test_models_are_hashable() -> None:
    assert len({make_tool_event(), make_tool_event()}) == 1


def test_validation_bypasses_are_closed() -> None:
    with pytest.raises(ValidationError):
        make_event().model_copy(update={"asr_confidence": 7.0})
    with pytest.raises(ValidationError):
        make_event().model_copy(update={"unknown": 1})
    with pytest.raises(TypeError):
        CallEvent.model_construct()  # type: ignore[call-arg]  # the call itself is the test


# --------------------------------------------------------------------------- strictness


@pytest.mark.parametrize(
    "overrides",
    [
        {"timestamp_ms": "1000"},
        {"timestamp_ms": -1},
        {"asr_confidence": 1.01},
        {"asr_confidence": float("nan")},
        {"speaker": "CUSTOMER"},
        {"barge_in": 1},
        {"utterance": "\ud800"},
        {"surprise": True},
    ],
    ids=repr,
)
def test_malformed_events_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_event(**overrides)


@pytest.mark.parametrize(
    "bad",
    [{"x": float("inf")}, {1: "x"}, {"x": object()}, {"x": {1, 2}}],
    ids=["infinity", "int-key", "object", "set"],
)
def test_non_canonical_tool_arguments_are_rejected(bad: dict[Any, Any]) -> None:
    with pytest.raises(ValidationError):
        make_tool_event(arguments=bad)


def test_excessive_nesting_is_rejected() -> None:
    nested: dict[str, Any] = {}
    for _ in range(100):
        nested = {"n": nested}
    with pytest.raises(CanonicalizationError):
        FrozenDict(nested)


# --------------------------------------------------------------------------- determinism


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: type(m).__name__)
def test_json_round_trip_is_byte_identical(model: Any) -> None:
    encoded = canonical_json_bytes(model)
    restored = type(model).model_validate_json(encoded)
    assert restored == model
    assert canonical_json_bytes(restored) == encoded


def test_insertion_order_does_not_affect_bytes() -> None:
    first = make_tool_event(arguments={"a": 1, "b": 2}, auth_scope=("x", "y"))
    second = make_tool_event(arguments={"b": 2, "a": 1}, auth_scope=("y", "x", "y"))
    assert canonical_json_bytes(first) == canonical_json_bytes(second)


def test_numeric_normalisation() -> None:
    assert canonical_json_bytes({"v": -0.0}) == canonical_json_bytes({"v": 0.0})
    assert FrozenDict({"v": 1}) != FrozenDict({"v": 1.0})
    assert FrozenDict({"v": 1}) != FrozenDict({"v": True})
    assert canonical_json_bytes(make_event(asr_confidence=1)) == canonical_json_bytes(
        make_event(asr_confidence=1.0)
    )


def test_discriminated_union_parses_both_event_kinds() -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(StreamEvent)
    for event in (make_event(), make_tool_event()):
        assert adapter.validate_json(canonical_json_bytes(event)) == event


_REPLAY = """
from pathlib import Path
from src.core.audit_chain import AuditLedger
from src.core.models import AuditRecordType
from src.core.policy import load_policy
policy = load_policy(Path("policies/v1_0_0_yubi_india.yaml"))
ledger = AuditLedger("call-0001", policy.version_hash)
ledger.append(AuditRecordType.VERDICT, {"z": 1, "a": {"k": [1.5, "\\u00e9"]}}, timestamp_ms=5)
print(ledger.to_jsonl().hex(), ledger.checkpoint().merkle_root)
"""


def test_replay_is_identical_across_processes_and_hash_seeds() -> None:
    outputs = {
        subprocess.run(
            [sys.executable, "-c", _REPLAY],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1", "4242")
    }
    assert len(outputs) == 1


# --------------------------------------------------------------------------- FSM and verdicts


def test_fsm_lifecycle() -> None:
    path = [
        FSMState.INIT,
        FSMState.DISCLOSED,
        FSMState.CONSENTED,
        FSMState.VERIFIED,
        FSMState.ACTIVE_DIALOG,
    ]
    assert all(can_transition(a, b) for a, b in pairwise(path))
    assert not can_transition(FSMState.INIT, FSMState.VERIFIED)
    assert not can_transition(FSMState.VERIFIED, FSMState.CONSENTED)
    for state in path:
        assert all(can_transition(state, end) for end in TERMINAL_STATES)
    breach = FSMState.TERMINATED_BREACH
    assert not any(can_transition(breach, target) for target in FSMState)
    for end in TERMINAL_STATES - {breach}:
        assert [target for target in FSMState if can_transition(end, target)] == [breach]


@pytest.mark.parametrize(
    "fields",
    [
        {"state": FSMState.DISCLOSED},
        {
            "state": FSMState.CONSENTED,
            "consent": ConsentFlags(ai_identity_disclosed=True, recording_disclosed=True),
        },
        {"state": FSMState.ACTIVE_DIALOG, "consent": FULL_CONSENT},
        {"turn_count": 1, "agent_turn_count": 1, "customer_turn_count": 1},
        {"asr_degradation_streak": 1},
    ],
    ids=["undisclosed", "unconsented", "unverified", "turn-counts", "asr-streak"],
)
def test_incoherent_snapshots_are_unrepresentable(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CallStateSnapshot(call_id=CALL_ID, **fields)


def test_coherent_active_snapshot() -> None:
    snapshot = CallStateSnapshot(
        call_id=CALL_ID,
        state=FSMState.ACTIVE_DIALOG,
        consent=FULL_CONSENT,
        verification_level=VerificationLevel.OTP,
    )
    assert snapshot.verification_level.rank > VerificationLevel.KNOWLEDGE.rank


def test_category_ranges_partition_all_100_ids() -> None:
    covered = [n for c in InvariantCategory for n in range(c.id_range[0], c.id_range[1] + 1)]
    assert covered == list(range(1, 101))


@pytest.mark.parametrize(
    "overrides",
    [
        {"invariant_id": "INV-000"},
        {"invariant_id": "INV-101"},
        {"invariant_id": "INV-001"},
        {"remediation_action": RemediationAction.LOG_ONLY},
        {"cryptographic_evidence_hash": "abc"},
    ],
    ids=repr,
)
def test_invalid_violations_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_violation(**overrides)


def test_evidence_hash_depends_on_content_and_order() -> None:
    a, b = make_event(), make_tool_event()
    assert compute_evidence_hash([a, b]) != compute_evidence_hash([b, a])
    assert compute_evidence_hash([a]) != compute_evidence_hash(
        [a.model_copy(update={"utterance": "edited"})]
    )
    with pytest.raises(ValueError):
        compute_evidence_hash([])


# --------------------------------------------------------------------------- audit chain


def test_valid_chain_verifies_and_links() -> None:
    ledger = make_ledger()
    records = ledger.records
    assert ledger.verify(ledger.checkpoint()).ok
    assert all(b.prev_hash == a.curr_hash for a, b in pairwise(records))


@pytest.mark.parametrize(
    "changes",
    [
        {"payload": {"turn": 2, "amount": 999999}},
        {"timestamp_ms": 3},
        {"record_type": AuditRecordType.VERDICT},
        {"call_id": "call-9999"},
        {"policy_version_hash": "b" * 64},
        {"index": 4},
        {"prev_hash": "0" * 64},
        {"payload_hash": "0" * 64},
        {"curr_hash": "0" * 64},
    ],
    ids=lambda c: next(iter(c)),
)
def test_any_field_edit_is_detected(changes: dict[str, Any]) -> None:
    ledger = make_ledger()
    records = list(ledger.records)
    records[2] = records[2].model_copy(update=changes)
    result = verify(records, ledger)
    assert not result.ok
    assert result.failed_index == 2


def test_rehashed_edit_breaks_the_next_link() -> None:
    ledger = make_ledger()
    records = list(ledger.records)
    records[2] = forge(records[2], payload={"turn": 2, "amount": 0})
    result = verify(records, ledger)
    assert (result.ok, result.failed_index) == (False, 3)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: [r[0], *r[2:]],
        lambda r: [r[0], r[2], r[1], *r[3:]],
        lambda r: [*r[:2], r[1], *r[2:]],
    ],
    ids=["delete", "reorder", "duplicate"],
)
def test_structural_tampering_is_detected(mutate: Any) -> None:
    ledger = make_ledger()
    assert not verify(mutate(list(ledger.records)), ledger).ok


def test_truncation_and_full_rewrite_require_the_checkpoint() -> None:
    ledger = make_ledger()
    truncated = list(ledger.records)[:-1]
    assert verify(truncated, ledger).ok  # documented limit of an unanchored chain
    assert not verify(truncated, ledger, anchored=True).ok

    rewritten = list(ledger.records)
    rewritten[-1] = forge(rewritten[-1], payload={"turn": 4, "amount": 0})
    assert verify(rewritten, ledger).ok
    assert not verify(rewritten, ledger, anchored=True).ok


def test_in_memory_corruption_is_detected() -> None:
    ledger = make_ledger()
    ledger.records[1].__dict__["timestamp_ms"] = 0
    assert not ledger.verify().ok
    ledger.records[1].__dict__["payload"] = "garbage"
    assert not ledger.verify().ok


def test_verifier_fails_closed_on_garbage() -> None:
    ledger = make_ledger()
    result = verify([None], ledger)  # type: ignore[list-item]
    assert not result.ok
    assert result.reason.startswith("verifier fault")


@pytest.mark.parametrize(
    ("payload", "timestamp_ms"),
    [({"v": float("nan")}, 10), ({"v": object()}, 10), ({}, 0), ({}, -1), ({}, "10")],
    ids=["nan", "object", "backwards", "negative", "string-time"],
)
def test_rejected_append_writes_nothing(payload: dict[str, Any], timestamp_ms: Any) -> None:
    ledger = make_ledger()
    head = ledger.head_hash
    with pytest.raises(AuditChainError):
        ledger.append(AuditRecordType.CALL_EVENT, payload, timestamp_ms=timestamp_ms)
    assert (len(ledger), ledger.head_hash) == (5, head)


def test_ledger_accepts_domain_models() -> None:
    ledger = AuditLedger(CALL_ID, POLICY_HASH)
    ledger.append(AuditRecordType.TOOL_CALL_EVENT, make_tool_event(), timestamp_ms=2_000)
    ledger.append(AuditRecordType.VIOLATION, make_violation(), timestamp_ms=2_000)
    assert ledger.verify(ledger.checkpoint()).ok


def test_chains_are_bound_to_call_and_policy() -> None:
    heads = {
        AuditLedger(call, policy).head_hash
        for call in ("c1", "c2")
        for policy in ("a" * 64, "b" * 64)
    }
    assert len(heads) == 4


def test_jsonl_round_trip_and_tampered_bytes() -> None:
    ledger = make_ledger()
    data = ledger.to_jsonl()
    anchor = ledger.checkpoint()

    def load(blob: bytes) -> AuditLedger:
        return AuditLedger.from_jsonl(
            blob, call_id=CALL_ID, policy_version_hash=POLICY_HASH, checkpoint=anchor
        )

    assert load(data).to_jsonl() == data
    lines = data.splitlines(keepends=True)
    reformatted = json.dumps(json.loads(lines[0])).encode() + b"\n"
    tampered = data.replace(b'"amount":200', b'"amount":201')
    assert tampered != data
    for blob in (
        tampered,
        data[:-10],
        reformatted + b"".join(lines[1:]),
        b"".join(lines[:-1]),
        data + b"\n",
        b"",
    ):
        with pytest.raises(AuditChainError):
            load(blob)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13])
def test_merkle_inclusion_proofs(size: int) -> None:
    hashes = [r.curr_hash for r in make_ledger(size).records]
    root = merkle_root(hashes)
    for i, value in enumerate(hashes):
        proof = merkle_proof(hashes, i)
        assert verify_merkle_proof(value, proof, root)
        assert not verify_merkle_proof("f" * 64, proof, root)


def test_signed_checkpoint() -> None:
    key = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))  # fixed test-only key
    checkpoint = make_ledger().checkpoint()
    signature = sign_checkpoint(checkpoint, key)
    assert signature == sign_checkpoint(checkpoint, key)
    assert verify_checkpoint_signature(checkpoint, signature, key.public_key())
    altered = checkpoint.model_copy(update={"length": 4})
    assert not verify_checkpoint_signature(altered, signature, key.public_key())


# --------------------------------------------------------------------------- policy


def test_policy_hash_tracks_semantics_not_comments(tmp_path: Path) -> None:
    original = POLICY_PATH.read_text(encoding="utf-8")
    base = load_policy(POLICY_PATH).version_hash
    commented = tmp_path / "commented.yaml"
    commented.write_text("# note\n" + original, encoding="utf-8")
    changed = tmp_path / "changed.yaml"
    changed.write_text(original.replace("min_confidence: 0.60", "min_confidence: 0.61"), "utf-8")
    assert load_policy(commented).version_hash == base
    assert load_policy(changed).version_hash != base


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("enabled: true", "enabled: false"),
        ("currency: INR", "currency: INR\ncurrency: USD"),
        ("  OPERATIONAL_INTEGRITY:", "  SOMETHING_ELSE:"),
        ("rules:\n", "rules: [\n"),
    ],
    ids=["fail-open", "duplicate-key", "bad-category", "bad-yaml"],
)
def test_bad_policy_fails_closed(tmp_path: Path, old: str, new: str) -> None:
    original = POLICY_PATH.read_text(encoding="utf-8")
    assert old in original
    path = tmp_path / "bad.yaml"
    path.write_text(original.replace(old, new), encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy(path)


def test_missing_policy_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        load_policy(tmp_path / "absent.yaml")


def test_ledger_bytes_and_hashes_are_pinned() -> None:
    """Values recorded before the hot-path optimisation; any drift breaks stored ledgers."""
    ledger = AuditLedger("gold-ledger", "a" * 64)
    ledger.append(AuditRecordType.VERDICT, {}, timestamp_ms=0)
    tricky = {"é": 'हाँ\u200b\n"\\\x07', "": []}
    ledger.append(
        AuditRecordType.VERDICT,
        {"z": -0.0, "a": [1.5, 1e300, 10**30, True, None, tricky], "b": (1, 2)},
        timestamp_ms=5,
    )
    deep: dict[str, object] = {}
    for _ in range(25):
        deep = {"n": deep}
    ledger.append(AuditRecordType.VERDICT, deep, timestamp_ms=6)
    checkpoint = ledger.checkpoint()
    assert hashlib.sha256(ledger.to_jsonl()).hexdigest() == (
        "14e54d617676ab30b84c51019e68a12bc3536f35b981955e67ce1da009106d2a"
    )
    assert checkpoint.head_hash == (
        "a5104533b32881f2cc291a782afb61a1809908ac853f7edf49038ca7eb33ed0a"
    )
    assert checkpoint.merkle_root == (
        "b20f82b45b0ce0b99a4eb8ce9fcfbd9d28b4bf51bf58dcdfed6ede180f002a52"
    )
