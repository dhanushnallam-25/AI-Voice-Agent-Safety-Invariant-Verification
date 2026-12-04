"""Deterministic PII detection and redaction, driven entirely by the policy ``pii_patterns``.

Matching runs on a folded copy of the text in which every Unicode decimal digit is ASCII,
every space separator is a space, every dash is a hyphen and invisible format characters
are removed, so those substitutions cannot hide a value. Offsets are mapped back to the
original text.

Nothing here keeps, returns in a finding, logs or puts into an exception message the
matched characters. Numbers spoken as words ("four one one one") are not detected.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.core.canonical import FrozenDict
from src.core.contracts import PiiFinding, Sanitized, UnredactableEventError
from src.core.policy_schema import Checksum, PiiPattern, PolicyConfig

_ASCII_DIGIT = re.compile(r"[0-9]")
_ANY_DIGIT = re.compile(r"\d")  # any Unicode decimal digit

# Verhoeff: multiplication in the dihedral group D5 and the position permutation.
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

AADHAAR_LENGTH = 12
CARD_LENGTHS = range(13, 20)


def verhoeff_valid(digits: str) -> bool:
    """True for a 12-digit string whose Verhoeff check digit is correct."""
    if len(digits) != AADHAAR_LENGTH or not (digits.isascii() and digits.isdigit()):
        return False
    check = 0
    for position, char in enumerate(reversed(digits)):
        check = _D[check][_P[position % 8][int(char)]]
    return check == 0


def luhn_valid(digits: str) -> bool:
    """True for a 13 to 19 digit string whose Luhn check digit is correct."""
    if len(digits) not in CARD_LENGTHS or not (digits.isascii() and digits.isdigit()):
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char) * (2 if position % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


_VALIDATORS = {Checksum.VERHOEFF: verhoeff_valid, Checksum.LUHN: luhn_valid}


@dataclass(frozen=True, slots=True)
class PiiMatch:
    """Where a value is, and which pattern found it. The value itself is never held."""

    pattern: str
    label: str
    start: int
    end: int


def _fold(text: str) -> tuple[str, Sequence[int]]:
    """``text`` folded for matching, with the original index of every folded character."""
    if text.isascii():
        return text, range(len(text))
    chars: list[str] = []
    origin: list[int] = []
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        if category == "Cf":
            continue
        if category == "Nd":
            char = str(unicodedata.decimal(char))
        elif category == "Zs":
            char = " "
        elif category == "Pd":
            char = "-"
        chars.append(char)
        origin.append(index)
    return "".join(chars), origin


def _value_span(match: re.Match[str]) -> tuple[int, int]:
    """The ``value`` group when the pattern has one, so that keywords stay readable."""
    return match.span("value") if "value" in match.re.groupindex else match.span()


def _candidates(
    pattern: PiiPattern, regex: re.Pattern[str], text: str
) -> Iterator[tuple[int, int]]:
    validator = _VALIDATORS.get(pattern.checksum)
    position = 0
    while (match := regex.search(text, position)) is not None:
        if validator is None:
            yield _value_span(match)
            position = max(match.end(), match.start() + 1)
            continue
        # A greedy match may swallow neighbouring digits, so try its shorter prefixes too,
        # and restart just after its first character.
        for end in range(match.end(), match.start(), -1):
            if end < len(text) and text[end].isdigit():
                continue
            shorter = regex.fullmatch(text, match.start(), end)
            if shorter is None:
                continue
            first, last = _value_span(shorter)
            if validator("".join(_ASCII_DIGIT.findall(text, first, last))):
                yield first, last
                break
        position = match.start() + 1


_CLEAN_IDENTIFIER_LIMIT = 4096


class PiiScanner:
    """Compiled scanner for one policy. Holds no per-call state."""

    def __init__(self, config: PolicyConfig) -> None:
        self._patterns = tuple(
            (p, re.compile(p.regex, re.IGNORECASE if p.ignore_case else 0))
            for p in config.pii_patterns
        )
        self._all_need_digits = all(p.requires_digit for p in config.pii_patterns)
        self._amount_arguments = {
            t.name: t.amount_argument for t in config.tools if t.amount_argument
        }
        # Every event repeats its call_id. Only identifiers found clean are remembered, so
        # no personal value is ever retained here.
        self._clean_identifiers: set[str] = set()

    def scan(self, text: str, active: frozenset[str] = frozenset()) -> tuple[PiiMatch, ...]:
        """Matches in ``text``, ordered by position.

        ``active`` names the lexicons matched by the preceding utterance, which switches on
        patterns that only make sense as a reply (a bare number after "what is your OTP").
        A match lying inside a longer one is dropped.
        """
        folded, origin = _fold(text)
        has_digit = _ASCII_DIGIT.search(folded) is not None
        found: list[tuple[int, int, int, PiiPattern]] = []
        for order, (pattern, regex) in enumerate(self._patterns):
            if pattern.requires_digit and not has_digit:
                continue
            if pattern.after_lexicon is not None and pattern.after_lexicon not in active:
                continue
            for start, end in _candidates(pattern, regex, folded):
                if end > start:
                    found.append((origin[start], origin[end - 1] + 1, order, pattern))
        found.sort(key=lambda item: (item[0], -item[1], item[2]))
        kept: list[PiiMatch] = []
        furthest = 0
        for start, end, _, pattern in found:
            if end > furthest:
                kept.append(PiiMatch(pattern.name, pattern.redaction_label, start, end))
                furthest = end
        return tuple(kept)

    def redact_with_patterns(
        self, text: str, active: frozenset[str] = frozenset()
    ) -> tuple[str, frozenset[str]]:
        """Redact until nothing matches; also return the names of the patterns that hit."""
        names: set[str] = set()
        while matches := self.scan(text, active):
            names.update(m.pattern for m in matches)
            spans: list[tuple[int, int, PiiMatch]] = []
            for match in matches:
                if spans and match.start < spans[-1][1]:  # overlap: redact the union
                    start, end, widest = spans[-1]
                    if match.end - match.start > widest.end - widest.start:
                        widest = match
                    spans[-1] = (start, max(end, match.end), widest)
                else:
                    spans.append((match.start, match.end, match))
            for start, end, widest in reversed(spans):
                text = text[:start] + widest.label + text[end:]
        return text, frozenset(names)

    def redact(self, text: str, active: frozenset[str] = frozenset()) -> str:
        return self.redact_with_patterns(text, active)[0]

    def redact_mapping(self, data: Mapping[str, Any]) -> FrozenDict:
        """Redact keys, strings and numbers throughout a nested mapping."""
        return FrozenDict(self._redact_value(data, "", frozenset(), set()))

    def _redact_value(
        self, value: Any, path: str, active: frozenset[str], findings: set[PiiFinding]
    ) -> Any:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key in sorted(value):
                clean_key, names = self.redact_with_patterns(key, active)
                findings.update(PiiFinding(f"{path}.<key>", name) for name in names)
                unique, number = clean_key, 1
                while unique in result:
                    number += 1
                    unique = f"{clean_key}#{number}"
                child = f"{path}.{unique}" if path else unique
                result[unique] = self._redact_value(value[key], child, active, findings)
            return result
        if isinstance(value, list | tuple):
            return [
                self._redact_value(item, f"{path}[{i}]", active, findings)
                for i, item in enumerate(value)
            ]
        if isinstance(value, str):
            clean, names = self.redact_with_patterns(value, active)
            findings.update(PiiFinding(path, name) for name in names)
            return clean
        if type(value) is int or (type(value) is float and math.isfinite(value) and value % 1 == 0):
            matches = self.scan(str(int(value)), active)
            if matches:  # a number that is PII is replaced whole
                findings.update(PiiFinding(path, m.pattern) for m in matches)
                return matches[0].label
        return value

    def _identifier_is_value(self, identifier: str) -> bool:
        if identifier in self._clean_identifiers:
            return False
        if self._is_value(identifier):
            return True
        if len(self._clean_identifiers) >= _CLEAN_IDENTIFIER_LIMIT:
            self._clean_identifiers.clear()
        self._clean_identifiers.add(identifier)
        return False

    def _is_value(self, identifier: str) -> bool:
        """The whole of ``identifier`` is one personal value."""
        for pattern, regex in self._patterns:
            if pattern.after_lexicon is None and (match := regex.fullmatch(identifier)):
                validator = _VALIDATORS.get(pattern.checksum)
                if validator is None or validator("".join(_ASCII_DIGIT.findall(match.group()))):
                    return True
        return False

    def _nothing_to_find(self, *texts: str) -> bool:
        """No pattern can match: they all need a digit and there is none."""
        return self._all_need_digits and not any(map(_ANY_DIGIT.search, texts))

    def sanitize(self, event: Mapping[str, Any], preceding_tags: frozenset[str]) -> Sanitized:
        """Redact one event in its JSON form.

        Identifiers cannot be rewritten without breaking ordering and duplicate detection,
        so an identifier that is itself PII makes the whole event unacceptable.
        """
        for name in ("event_id", "call_id"):
            if self._identifier_is_value(event[name]):
                raise UnredactableEventError(f"{name} is personal data")
        if event["event_type"] == "utterance" and self._nothing_to_find(
            event["utterance"], event["language"], *event["prosody"]["markers"]
        ):
            return Sanitized(data=event, findings=())
        clean = dict(event)
        findings: set[PiiFinding] = set()
        if event["event_type"] == "utterance":
            clean["utterance"] = self._redact_value(
                event["utterance"], "utterance", preceding_tags, findings
            )
            clean["language"] = self._redact_value(
                event["language"], "language", frozenset(), findings
            )
            prosody = dict(event["prosody"])
            prosody["markers"] = self._redact_value(
                prosody["markers"], "prosody.markers", frozenset(), findings
            )
            clean["prosody"] = prosody
        else:
            if self.scan(event["tool_name"]):
                raise UnredactableEventError("tool_name contains personal data")
            arguments = event["arguments"]
            amount_key = self._amount_arguments.get(event["tool_name"])
            amount = arguments.get(amount_key) if amount_key else None
            redacted = self._redact_value(
                {k: v for k, v in arguments.items() if k != amount_key or type(v) is not int},
                "arguments",
                frozenset(),
                findings,
            )
            if type(amount) is int:  # declared money is not scanned as an identifier
                redacted[amount_key] = amount
            clean["arguments"] = redacted
            clean["auth_scope"] = self._redact_value(
                event["auth_scope"], "auth_scope", frozenset(), findings
            )
        return Sanitized(data=clean, findings=tuple(sorted(findings)))


_CACHE: dict[int, PiiScanner] = {}


def scanner_for(version_hash: str, config: PolicyConfig) -> PiiScanner:
    """Compile once per policy version."""
    key = int(version_hash[:16], 16)
    scanner = _CACHE.get(key)
    if scanner is None:
        scanner = _CACHE.setdefault(key, PiiScanner(config))
    return scanner
