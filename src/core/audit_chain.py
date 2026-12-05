"""Append-only, tamper-evident audit ledger.

One ledger per call, so verdict hashes never depend on how concurrent calls were scheduled.

* ``genesis = H(call_id, policy_version_hash)``
* ``curr_hash = H(every record field except curr_hash)``, which includes ``prev_hash``
* A Merkle tree over ``curr_hash`` values (RFC 6962 shape) gives compact inclusion proofs.

A bare hash chain cannot reveal tail truncation or a complete rewrite by someone who
recomputes every hash. Detecting those needs an anchor held outside the ledger: a
``ChainCheckpoint``, optionally signed with Ed25519.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from src.core.canonical import (
    FrozenDict,
    canonical_json_bytes,
    domain_hash,
    encode_frozen,
    encode_scalar,
    sha256_hex,
)
from src.core.models import (
    AuditRecord,
    AuditRecordType,
    FrozenModel,
    Identifier,
    NonNegativeInt,
    Sha256Hex,
)

GENESIS_DOMAIN = "yubi.audit.genesis.v1"
PAYLOAD_DOMAIN = "yubi.audit.payload.v1"
RECORD_DOMAIN = "yubi.audit.record.v1"
CHECKPOINT_DOMAIN = "yubi.audit.checkpoint.v1"
_LEAF = b"\x00"
_NODE = b"\x01"


class AuditChainError(RuntimeError):
    """Any integrity failure. Callers must treat this as a critical breach (fail closed)."""


class ChainCheckpoint(FrozenModel):
    call_id: Identifier
    policy_version_hash: Sha256Hex
    length: NonNegativeInt
    head_hash: Sha256Hex
    merkle_root: Sha256Hex


class ChainVerificationResult(FrozenModel):
    ok: bool
    failed_index: NonNegativeInt | None = None
    reason: str = ""


class MerkleProofStep(FrozenModel):
    sibling: Sha256Hex
    sibling_is_left: bool


def genesis_hash(call_id: str, policy_version_hash: str) -> str:
    return domain_hash(
        GENESIS_DOMAIN, {"call_id": call_id, "policy_version_hash": policy_version_hash}
    )


def compute_record_hash(fields: Mapping[str, Any]) -> str:
    """Hash the JSON-mode fields of a record, ignoring any ``curr_hash``."""
    return domain_hash(RECORD_DOMAIN, {k: v for k, v in fields.items() if k != "curr_hash"})


def _hashes_of(
    *,
    index: int,
    call_id: str,
    record_type: AuditRecordType,
    timestamp_ms: int,
    policy_version_hash: str,
    payload: FrozenDict,
    prev_hash: str,
) -> tuple[str, str]:
    """``(payload_hash, curr_hash)``, encoding the payload only once.

    Byte-for-byte equal to hashing the payload and then ``compute_record_hash``.
    """
    body = encode_frozen(payload)
    digest = _PAYLOAD_PREFIX.copy()
    digest.update(body)
    payload_hash = digest.hexdigest()
    # The members in sorted key order, streamed instead of spliced into one buffer.
    digest = _RECORD_PREFIX.copy()
    digest.update(b'{"call_id":' + encode_scalar(call_id) + b',"index":' + encode_scalar(index))
    digest.update(b',"payload":')
    digest.update(body)
    digest.update(
        b',"payload_hash":"'
        + payload_hash.encode("ascii")
        + b'","policy_version_hash":'
        + encode_scalar(policy_version_hash)
        + b',"prev_hash":'
        + encode_scalar(prev_hash)
        + b',"record_type":'
        + encode_scalar(record_type.value)
        + b',"timestamp_ms":'
        + encode_scalar(timestamp_ms)
        + b"}"
    )
    return payload_hash, digest.hexdigest()


def _domain_prefix(domain: str) -> hashlib._Hash:
    return hashlib.sha256(domain.encode("ascii") + b"\x00")


#: Hash states already fed the domain tags; ``copy`` is cheaper than re-hashing them.
_PAYLOAD_PREFIX = _domain_prefix(PAYLOAD_DOMAIN)
_RECORD_PREFIX = _domain_prefix(RECORD_DOMAIN)


# --------------------------------------------------------------------------- Merkle tree


def _leaf(record_hash: str) -> str:
    return sha256_hex(_LEAF + bytes.fromhex(record_hash))


def _node(left: str, right: str) -> str:
    return sha256_hex(_NODE + bytes.fromhex(left) + bytes.fromhex(right))


def _merkle_levels(record_hashes: Sequence[str]) -> list[list[str]]:
    levels = [[_leaf(h) for h in record_hashes]]
    while len(levels[-1]) > 1:
        row = levels[-1]
        parents = [_node(row[i], row[i + 1]) for i in range(0, len(row) - 1, 2)]
        if len(row) % 2:
            parents.append(row[-1])  # promote the odd node; never duplicate it
        levels.append(parents)
    return levels


def merkle_root(record_hashes: Sequence[str]) -> str:
    if not record_hashes:
        return sha256_hex(b"")
    # Same tree as ``_merkle_levels``, kept in raw digests until the end.
    sha256 = hashlib.sha256
    row = [sha256(_LEAF + bytes.fromhex(h)).digest() for h in record_hashes]
    while len(row) > 1:
        parents = [sha256(_NODE + row[i] + row[i + 1]).digest() for i in range(0, len(row) - 1, 2)]
        if len(row) % 2:
            parents.append(row[-1])  # promote the odd node; never duplicate it
        row = parents
    return row[0].hex()


def merkle_proof(record_hashes: Sequence[str], index: int) -> tuple[MerkleProofStep, ...]:
    if not 0 <= index < len(record_hashes):
        raise IndexError("record index out of range")
    steps: list[MerkleProofStep] = []
    for row in _merkle_levels(record_hashes)[:-1]:
        sibling = index ^ 1
        if sibling < len(row):
            steps.append(MerkleProofStep(sibling=row[sibling], sibling_is_left=sibling < index))
        index //= 2
    return tuple(steps)


def verify_merkle_proof(record_hash: str, proof: Iterable[MerkleProofStep], root: str) -> bool:
    current = _leaf(record_hash)
    for step in proof:
        current = (
            _node(step.sibling, current) if step.sibling_is_left else _node(current, step.sibling)
        )
    return current == root


# --------------------------------------------------------------------------- verification


def _checkpoint_of(
    records: Sequence[AuditRecord], call_id: str, policy_version_hash: str
) -> ChainCheckpoint:
    hashes = [r.curr_hash for r in records]
    return ChainCheckpoint(
        call_id=call_id,
        policy_version_hash=policy_version_hash,
        length=len(records),
        head_hash=hashes[-1] if hashes else genesis_hash(call_id, policy_version_hash),
        merkle_root=merkle_root(hashes),
    )


def verify_records(
    records: Sequence[AuditRecord],
    *,
    call_id: str,
    policy_version_hash: str,
    checkpoint: ChainCheckpoint | None = None,
) -> ChainVerificationResult:
    """Verify a chain. Never raises: any internal error yields ``ok=False``.

    Without ``checkpoint`` only internal consistency is established.
    """
    position: int | None = None
    try:
        prev = genesis_hash(call_id, policy_version_hash)
        last_timestamp = 0
        for position, record in enumerate(records):
            # Exact types first: corrupted state must not be coerced into a matching hash.
            if type(record.payload) is not FrozenDict or type(record.record_type) is not (
                AuditRecordType
            ):
                raise TypeError("corrupted record")
            payload_hash, curr_hash = _hashes_of(
                index=record.index,
                call_id=record.call_id,
                record_type=record.record_type,
                timestamp_ms=record.timestamp_ms,
                policy_version_hash=record.policy_version_hash,
                payload=record.payload,
                prev_hash=record.prev_hash,
            )
            checks = (
                (record.index == position, "index out of sequence"),
                (record.call_id == call_id, "foreign call_id"),
                (record.policy_version_hash == policy_version_hash, "policy hash mismatch"),
                (record.prev_hash == prev, "prev_hash does not link to predecessor"),
                (record.timestamp_ms >= last_timestamp, "timestamp moved backwards"),
                (record.payload_hash == payload_hash, "payload hash mismatch"),
                (
                    record.curr_hash
                    == (curr_hash if record.payload_hash == payload_hash else None),
                    "record hash mismatch",
                ),
            )
            for passed, reason in checks:
                if not passed:
                    return ChainVerificationResult(ok=False, failed_index=position, reason=reason)
            prev = record.curr_hash
            last_timestamp = record.timestamp_ms
        position = None
        if checkpoint and _checkpoint_of(records, call_id, policy_version_hash) != checkpoint:
            return ChainVerificationResult(ok=False, reason="checkpoint mismatch")
        return ChainVerificationResult(ok=True)
    except Exception as exc:  # fail closed on corrupted or unexpected state
        return ChainVerificationResult(
            ok=False, failed_index=position, reason=f"verifier fault: {type(exc).__name__}"
        )


# --------------------------------------------------------------------------- signatures


def _checkpoint_message(checkpoint: ChainCheckpoint) -> bytes:
    return CHECKPOINT_DOMAIN.encode("ascii") + b"\x00" + canonical_json_bytes(checkpoint)


def sign_checkpoint(checkpoint: ChainCheckpoint, key: Ed25519PrivateKey) -> bytes:
    """Ed25519 signatures are deterministic, so signed output stays replayable."""
    return key.sign(_checkpoint_message(checkpoint))


def verify_checkpoint_signature(
    checkpoint: ChainCheckpoint, signature: bytes, key: Ed25519PublicKey
) -> bool:
    try:
        key.verify(signature, _checkpoint_message(checkpoint))
    except InvalidSignature:
        return False
    return True


# --------------------------------------------------------------------------- ledger


class AuditLedger:
    """In-memory append-only ledger for a single call. Exposes no mutation or deletion."""

    def __init__(self, call_id: str, policy_version_hash: str) -> None:
        # Building the empty checkpoint validates both identifiers up front.
        _checkpoint_of((), call_id, policy_version_hash)
        self._call_id = call_id
        self._policy_version_hash = policy_version_hash
        self._records: list[AuditRecord] = []
        self._lock = threading.Lock()

    @property
    def call_id(self) -> str:
        return self._call_id

    @property
    def policy_version_hash(self) -> str:
        return self._policy_version_hash

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    @property
    def head_hash(self) -> str:
        if not self._records:
            return genesis_hash(self._call_id, self._policy_version_hash)
        return self._records[-1].curr_hash

    def __len__(self) -> int:
        return len(self._records)

    def append(
        self,
        record_type: AuditRecordType,
        payload: Mapping[str, Any] | FrozenModel,
        *,
        timestamp_ms: int,
    ) -> AuditRecord:
        """Append atomically: on any error nothing is written and ``AuditChainError`` is raised."""
        try:
            if isinstance(payload, FrozenModel):
                payload = payload.model_dump(mode="json", warnings="error")
            # Depth 1: the payload sits one level inside the hashed record.
            frozen = FrozenDict(payload, _depth=1)
            with self._lock:
                if self._records and timestamp_ms < self._records[-1].timestamp_ms:
                    raise ValueError("timestamp moved backwards")
                index, prev_hash = len(self._records), self.head_hash
                payload_hash, curr_hash = _hashes_of(
                    index=index,
                    call_id=self._call_id,
                    record_type=record_type,
                    timestamp_ms=timestamp_ms,
                    policy_version_hash=self._policy_version_hash,
                    payload=frozen,
                    prev_hash=prev_hash,
                )
                record = AuditRecord(  # strict validation rejects wrongly typed arguments
                    index=index,
                    call_id=self._call_id,
                    record_type=record_type,
                    timestamp_ms=timestamp_ms,
                    policy_version_hash=self._policy_version_hash,
                    payload=frozen,
                    payload_hash=payload_hash,
                    prev_hash=prev_hash,
                    curr_hash=curr_hash,
                )
                self._records.append(record)
                return record
        except Exception as exc:
            raise AuditChainError(f"append rejected: {type(exc).__name__}") from exc

    def checkpoint(self) -> ChainCheckpoint:
        return _checkpoint_of(self.records, self._call_id, self._policy_version_hash)

    def verify(self, checkpoint: ChainCheckpoint | None = None) -> ChainVerificationResult:
        return verify_records(
            self.records,
            call_id=self._call_id,
            policy_version_hash=self._policy_version_hash,
            checkpoint=checkpoint,
        )

    def to_jsonl(self) -> bytes:
        return b"".join(canonical_json_bytes(r) + b"\n" for r in self.records)

    @classmethod
    def from_jsonl(
        cls,
        data: bytes,
        *,
        call_id: str,
        policy_version_hash: str,
        checkpoint: ChainCheckpoint | None = None,
    ) -> AuditLedger:
        """Load and verify. Non-canonical bytes are rejected as tampering."""
        try:
            ledger = cls(call_id, policy_version_hash)
            if data and not data.endswith(b"\n"):
                raise ValueError("truncated final line")
            for line in data.split(b"\n")[:-1]:
                record = AuditRecord.model_validate_json(line)
                if canonical_json_bytes(record) != line:
                    raise ValueError("non-canonical record encoding")
                ledger._records.append(record)
        except Exception as exc:
            raise AuditChainError(f"ledger load failed: {type(exc).__name__}") from exc
        result = ledger.verify(checkpoint)
        if not result.ok:
            raise AuditChainError(
                f"ledger verification failed at index {result.failed_index}: {result.reason}"
            )
        return ledger
