"""Property-based tests over arbitrary JSON payloads."""

from __future__ import annotations

from typing import Any, Literal

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from src.core.audit_chain import AuditLedger, verify_records
from src.core.canonical import FrozenDict, canonical_json_bytes
from src.core.models import AuditRecordType

_SURROGATES: tuple[Literal["Cs"]] = ("Cs",)
text = st.text(st.characters(exclude_categories=_SURROGATES), max_size=20)
scalars = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | text
)
values = st.recursive(
    scalars,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(text, inner, max_size=4),
    max_leaves=12,
)
payloads = st.dictionaries(text, values, max_size=5)
SETTINGS = settings(derandomize=True, deadline=None, max_examples=75)


def _ledger(items: list[dict[str, Any]]) -> AuditLedger:
    ledger = AuditLedger("call-prop", "c" * 64)
    for i, item in enumerate(items):
        ledger.append(AuditRecordType.CALL_EVENT, item, timestamp_ms=i)
    return ledger


@SETTINGS
@given(payloads)
def test_canonical_bytes_ignore_insertion_order(payload: dict[str, Any]) -> None:
    reordered = dict(reversed(list(payload.items())))
    assert canonical_json_bytes(FrozenDict(payload)) == canonical_json_bytes(reordered)


@SETTINGS
@given(st.lists(payloads, min_size=1, max_size=5))
def test_replay_is_byte_identical_and_reloadable(items: list[dict[str, Any]]) -> None:
    first, second = _ledger(items), _ledger(items)
    assert first.to_jsonl() == second.to_jsonl()
    reloaded = AuditLedger.from_jsonl(
        first.to_jsonl(),
        call_id="call-prop",
        policy_version_hash="c" * 64,
        checkpoint=second.checkpoint(),
    )
    assert reloaded.head_hash == first.head_hash


@SETTINGS
@given(st.lists(payloads, min_size=1, max_size=5), payloads, st.data())
def test_any_payload_substitution_is_detected(
    items: list[dict[str, Any]], replacement: dict[str, Any], data: st.DataObject
) -> None:
    ledger = _ledger(items)
    index = data.draw(st.integers(0, len(items) - 1))
    assume(FrozenDict(replacement) != FrozenDict(items[index]))
    records = list(ledger.records)
    records[index] = records[index].model_copy(update={"payload": FrozenDict(replacement)})
    result = verify_records(records, call_id="call-prop", policy_version_hash="c" * 64)
    assert (result.ok, result.failed_index) == (False, index)
