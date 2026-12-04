"""Canonical serialization and hashing.

Every hash in the system is computed over the bytes produced here. The encoding is:
UTF-8 JSON, keys sorted, no insignificant whitespace, NaN/Infinity rejected, ``-0.0``
normalised to ``0.0``. Anything that cannot be encoded unambiguously raises, so the
caller fails closed instead of hashing an approximation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping
from functools import lru_cache
from json.encoder import encode_basestring
from operator import itemgetter
from typing import Any

from pydantic import BaseModel, GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

MAX_DEPTH = 32


class CanonicalizationError(ValueError):
    """Raised when a value has no unambiguous canonical encoding."""


def _check_text(value: str) -> str:
    if value.isascii():
        return value
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalizationError("string is not valid UTF-8") from exc
    return value


def _freeze(value: object, depth: int) -> Any:
    if depth > MAX_DEPTH:
        raise CanonicalizationError(f"structure nested deeper than {MAX_DEPTH} levels")
    # Exact type checks: subclasses may override equality or serialization behaviour.
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is str:
        return _check_text(value)
    if type(value) is float:
        if not math.isfinite(value):
            raise CanonicalizationError("NaN and Infinity are not permitted")
        return 0.0 if value == 0.0 else value
    if type(value) is list or type(value) is tuple:
        return tuple(_freeze(item, depth + 1) for item in value)
    if type(value) is FrozenDict:
        # Already validated and immutable: only the depth limit depends on the position.
        if depth + value._height > MAX_DEPTH:
            raise CanonicalizationError(f"structure nested deeper than {MAX_DEPTH} levels")
        return value
    if type(value) is dict:
        return FrozenDict(value, _depth=depth)
    raise CanonicalizationError(f"unsupported type: {type(value).__name__}")


_key_of = itemgetter(0)


class FrozenDict(Mapping[str, Any]):
    """Deeply immutable, hashable, JSON-compatible mapping usable as a Pydantic field."""

    __slots__ = ("_data", "_height")
    _data: dict[str, Any]
    """Members in sorted key order (``encode_frozen`` relies on it)."""
    _height: int
    """Levels of nesting below this mapping."""

    def __init__(self, source: Mapping[str, Any] | None = None, *, _depth: int = 0) -> None:
        # Snapshot the items once; a plain dict is read in place (it is never mutated here).
        items: dict[Any, Any] = source if type(source) is dict else dict(source or {})
        if _depth > MAX_DEPTH:
            raise CanonicalizationError(f"structure nested deeper than {MAX_DEPTH} levels")
        child = _depth + 1
        if items and child > MAX_DEPTH:
            raise CanonicalizationError(f"structure nested deeper than {MAX_DEPTH} levels")
        frozen: dict[str, Any] = {}
        height = 0
        try:
            ordered = sorted(items.items(), key=_key_of)
        except TypeError:  # keys of mixed types do not compare
            raise CanonicalizationError("mapping keys must be strings") from None
        for key, value in ordered:
            if type(key) is not str:
                raise CanonicalizationError("mapping keys must be strings")
            if not key.isascii():
                _check_text(key)
            kind = type(value)
            # Inline the common scalars; this runs for every field of every audit record.
            if kind is int or kind is bool or value is None or (kind is str and value.isascii()):
                frozen[key] = value
                if not height:
                    height = 1
                continue
            if kind is float and value != 0.0 and math.isfinite(value):
                frozen[key] = value
                if not height:
                    height = 1
                continue
            frozen[key] = result = _freeze(value, child)
            if type(result) is FrozenDict or type(result) is tuple:
                height = max(height, 1 + _height_of(result))
            elif not height:
                height = 1
        object.__setattr__(self, "_data", frozen)
        object.__setattr__(self, "_height", height)

    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError("FrozenDict is immutable")

    def __delattr__(self, name: str) -> None:
        raise TypeError("FrozenDict is immutable")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self))

    def __eq__(self, other: object) -> bool:
        # Compare canonical bytes so that 1, 1.0 and True remain distinct.
        if not isinstance(other, FrozenDict):
            return NotImplemented
        return canonical_json_bytes(self) == canonical_json_bytes(other)

    def __repr__(self) -> str:
        return f"FrozenDict({thaw(self)!r})"

    def __reduce__(self) -> tuple[type[FrozenDict], tuple[dict[str, Any]]]:
        return (FrozenDict, (thaw(self),))

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: type[Any], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        def validate(value: object) -> FrozenDict:
            if isinstance(value, FrozenDict):
                return value
            if type(value) is dict:
                return FrozenDict(value)
            raise ValueError("expected a mapping with string keys")

        return core_schema.no_info_plain_validator_function(
            validate,
            serialization=core_schema.plain_serializer_function_ser_schema(thaw),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return {"type": "object"}


def _plain(value: object, depth: int) -> Any:
    """Validate and convert to plain containers in one pass (the hashing hot path).

    Applies the same rules as ``_freeze``; invalid UTF-8 is caught at encoding time.
    """
    if depth > MAX_DEPTH:
        raise CanonicalizationError(f"structure nested deeper than {MAX_DEPTH} levels")
    kind = type(value)
    if kind is str or kind is int or kind is bool or value is None:
        return value
    if kind is dict or kind is FrozenDict:
        out = {}
        for key, item in value.items():  # type: ignore[attr-defined]
            if type(key) is not str:
                raise CanonicalizationError("mapping keys must be strings")
            out[key] = _plain(item, depth + 1)
        return out
    if kind is list or kind is tuple:
        return [_plain(item, depth + 1) for item in value]  # type: ignore[attr-defined]
    return _freeze(value, depth)  # floats are normalised; anything else is rejected


def _height_of(value: Any) -> int:
    if type(value) is FrozenDict:
        return value._height
    if type(value) is tuple:
        return max((1 + _height_of(item) for item in value), default=0)
    return 0


def _unwrap(value: object) -> dict[str, Any]:
    if type(value) is FrozenDict:
        return value._data
    raise CanonicalizationError(f"unsupported type: {type(value).__name__}")


_ENCODER = json.JSONEncoder(
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
    default=_unwrap,
)


def _utf8(text: str) -> bytes:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalizationError("string is not valid UTF-8") from exc


#: For trees made only of ``FrozenDict``, whose members are stored in sorted key order
#: already, so the encoder need not sort them again.
_PRESORTED_ENCODER = json.JSONEncoder(
    sort_keys=False,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
    default=_unwrap,
)


def encode_frozen(value: FrozenDict) -> bytes:
    """Canonical bytes of a ``FrozenDict``, relying on the validation done at construction."""
    return _utf8(_PRESORTED_ENCODER.encode(value))


def encode_scalar(value: str | int) -> bytes:
    """Same bytes as ``canonical_json_bytes`` for a lone string or integer, without overhead."""
    if type(value) is str:
        return _utf8(encode_basestring(value))  # the encoder used for ``ensure_ascii=False``
    if type(value) is int:
        return b"%d" % value
    raise CanonicalizationError(f"unsupported type: {type(value).__name__}")


@lru_cache(maxsize=64)
def _member_prefix(key: str) -> bytes:
    return encode_scalar(key) + b":"


def splice_object(members: Mapping[str, bytes]) -> bytes:
    """Canonical bytes of an object whose member values are already canonically encoded."""
    return b"{" + b",".join([_member_prefix(k) + members[k] for k in sorted(members)]) + b"}"


def thaw(value: Any) -> Any:
    """Convert frozen containers back to plain ``dict``/``list`` for JSON encoding."""
    if isinstance(value, FrozenDict):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw(item) for item in value]
    return value


def canonical_json_bytes(value: object) -> bytes:
    """Return the canonical byte encoding of a model, mapping, sequence or scalar."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", warnings="error")
    return _utf8(_ENCODER.encode(_plain(value, 0)))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def domain_hash_bytes(domain: str, encoded: bytes) -> str:
    """``domain_hash`` for a value that is already canonically encoded."""
    return sha256_hex(domain.encode("ascii") + b"\x00" + encoded)


def domain_hash(domain: str, value: object) -> str:
    """SHA-256 over a domain tag and the canonical encoding, preventing cross-type collisions."""
    return domain_hash_bytes(domain, canonical_json_bytes(value))
