"""Hot-path optimisations agree with their straightforward reference implementations.

The lexicon trie walk must find exactly the lexicons a plain substring search over every phrase
finds; the capture prefilters (``requires_text`` / ``requires_any``) must never drop
a match the unfiltered regex scan would make; the streamed record hash and the
digest-level Merkle root equal the spliced and hex-level constructions.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from src.core.audit_chain import (
    PAYLOAD_DOMAIN,
    _hashes_of,
    _merkle_levels,
    compute_record_hash,
    merkle_root,
)
from src.core.canonical import FrozenDict, canonical_json_bytes, domain_hash, encode_frozen
from src.core.lexicon import Lexicon
from src.core.models import AuditRecordType
from src.core.policy_schema import PolicyConfig
from src.core.text import normalize
from tests.invariant_scenarios import POLICY

CONFIG = POLICY.config
FAST = Lexicon(CONFIG)
UNFILTERED = Lexicon(CONFIG, prefilters=False)


def _reference_tags(config: PolicyConfig, normalized: str) -> frozenset[str]:
    haystack = f" {normalized} "
    return frozenset(
        tag
        for tag in type(config.lexicons).model_fields
        for phrase in getattr(config.lexicons, tag)
        if f" {normalize(phrase)} " in haystack
    )


def _reference_captures(config: PolicyConfig, text: str, normalized: str) -> tuple[object, ...]:
    return tuple(
        (capture.name, match.group(1))
        for capture in config.captures
        for match in re.finditer(capture.regex, text if capture.raw else normalized)
    )


def _corpus() -> list[str]:
    """Every string literal in the test suite, plus every lexicon phrase."""
    texts: set[str] = set()
    for path in Path(__file__).resolve().parents[1].rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                texts.add(node.value)
    for tag in type(CONFIG.lexicons).model_fields:
        texts.update(getattr(CONFIG.lexicons, tag))
    return sorted(texts)


def _assert_equivalent(text: str) -> None:
    view = FAST.analyze(text)
    assert view == UNFILTERED.analyze(text)
    lexicon_tags = frozenset(t for t in view.tags if t in type(CONFIG.lexicons).model_fields)
    masked = normalize(FAST._mask(text))
    assert lexicon_tags == _reference_tags(CONFIG, masked)
    assert view.captures == _reference_captures(CONFIG, text, masked)


def test_matches_reference_on_the_test_corpus() -> None:
    corpus = _corpus()
    assert len(corpus) > 500
    for text in corpus:
        _assert_equivalent(text)


_VOCABULARY = sorted(
    {
        word
        for tag in type(CONFIG.lexicons).model_fields
        for phrase in getattr(CONFIG.lexicons, tag)
        for word in normalize(phrase).split()
    }
    | {"rs", "₹", "rupees", "रुपये", "loan", "id", "number", "is", "old", "12", "4,500.50"}
    | {"​", "⁠", "Αlpha", "[REDACTED_PAN]", "my", "name", "years"}
)


@settings(max_examples=400, deadline=None)
@given(
    st.lists(st.sampled_from(_VOCABULARY), max_size=24),
    st.lists(st.sampled_from([" ", "  ", ", ", ". ", "? ", "\n", ""]), min_size=24, max_size=24),
)
def test_matches_reference_on_phrase_soup(words: list[str], gaps: list[str]) -> None:
    _assert_equivalent("".join(w + g for w, g in zip(words, gaps, strict=False)))


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=1, max_value=70), st.binary(min_size=1, max_size=8))
def test_merkle_root_matches_the_level_construction(size: int, seed: bytes) -> None:
    hashes = [hashlib.sha256(seed + i.to_bytes(4, "big")).hexdigest() for i in range(size)]
    assert merkle_root(hashes) == _merkle_levels(hashes)[-1][0]


@settings(max_examples=60, deadline=None)
@given(
    st.dictionaries(
        st.text(max_size=8),
        st.one_of(st.integers(), st.text(max_size=20), st.lists(st.booleans(), max_size=3)),
        max_size=5,
    ),
    st.integers(min_value=0, max_value=10**6),
)
def test_streamed_record_hash_matches_the_reference(payload: dict[str, object], index: int) -> None:
    frozen = FrozenDict(payload)
    fields = {
        "index": index,
        "call_id": "call-ü-1",
        "record_type": AuditRecordType.VIOLATION.value,
        "timestamp_ms": index * 7,
        "policy_version_hash": "a" * 64,
        "payload": payload,
        "prev_hash": "b" * 64,
    }
    payload_hash, curr_hash = _hashes_of(
        index=index,
        call_id="call-ü-1",
        record_type=AuditRecordType.VIOLATION,
        timestamp_ms=index * 7,
        policy_version_hash="a" * 64,
        payload=frozen,
        prev_hash="b" * 64,
    )
    assert payload_hash == domain_hash(PAYLOAD_DOMAIN, payload)
    assert curr_hash == compute_record_hash({**fields, "payload_hash": payload_hash})


_JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=6),
    lambda children: (
        st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=4), children, max_size=4)
    ),
    max_leaves=20,
)


@settings(max_examples=200, deadline=None)
@given(st.dictionaries(st.text(max_size=5), _JSON, max_size=6))
def test_presorted_encoding_matches_canonical_bytes(value: dict[str, object]) -> None:
    assert encode_frozen(FrozenDict(value)) == canonical_json_bytes(value)
