"""One analysis pass per utterance over every policy lexicon and capture pattern.

The signal extractor and all evaluators read the same cached ``UtteranceView``, so an
utterance is normalised and matched once however many rules look at it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from src.core.policy import PolicyBundle
from src.core.policy_schema import PolicyConfig
from src.core.text import normalize

#: Sentence boundaries. A full stop not followed by space ("O.T.P") does not split, and
#: neither does an ellipsis ("..."), which transcripts use for a pause inside a sentence.
_CLAUSE_END = re.compile(r"(?:[!?;।][.!?;।]*|(?<!\.)\.(?!\.))(?:\s+|$)|\n+")


_DIGIT = re.compile(r"\d")
_QUESTION = re.compile(r"[?？]+")
#: Stands in for a redacted value, which was a figure.
_REDACTED = "redactedvalue"


@dataclass(frozen=True, slots=True)
class UtteranceView:
    normalized: str
    tags: frozenset[str]
    """Names of the lexicons with at least one whole-word phrase in the utterance."""
    captures: tuple[tuple[str, str], ...]
    """(capture name, matched value) pairs from the policy capture patterns."""
    has_digits: bool
    words: int = 0
    questions: int = 0
    """Number of question marks (or runs of them) in the utterance."""

    def has(self, *tags: str) -> bool:
        """True if any of ``tags`` matched."""
        return not self.tags.isdisjoint(tags)

    def captured(self, name: str) -> tuple[str, ...]:
        return tuple(value for key, value in self.captures if key == name)


class _Node:
    """A word trie node: the lexicons whose phrase ends here, and the next words."""

    __slots__ = ("children", "tags")

    def __init__(self) -> None:
        self.tags: tuple[str, ...] = ()
        self.children: dict[str, _Node] = {}


class Lexicon:
    """Compiled matcher for one policy version. Holds no per-call state."""

    def __init__(self, config: PolicyConfig, *, prefilters: bool = True) -> None:
        needles: dict[str, list[str]] = {}
        root = _Node()
        for tag in type(config.lexicons).model_fields:
            for phrase in getattr(config.lexicons, tag):
                words = normalize(phrase)
                if not words:
                    raise ValueError(f"lexicon {tag}: a phrase is empty after normalisation")
                needles.setdefault(tag, []).append(f" {words} ")
                node = root
                for word in words.split(" "):
                    node = node.children.setdefault(word, _Node())
                if tag not in node.tags:
                    node.tags = (*node.tags, tag)
        # Longest first, so removing a short phrase cannot break up a longer one.
        self._needles = {t: tuple(sorted(f, key=len, reverse=True)) for t, f in needles.items()}
        self._root = root.children
        self._captures = tuple((c, re.compile(c.regex)) for c in config.captures)
        self._prefilters = prefilters
        self._groups = tuple((g.name, frozenset(g.members)) for g in config.tag_groups)
        self._labels = tuple(p.redaction_label for p in config.pii_patterns)
        self.analyze = lru_cache(maxsize=8192)(self._analyze)
        self.clauses = lru_cache(maxsize=1024)(self._clauses)

    def _mask(self, text: str) -> str:
        """Replace redaction labels, whose words must not match any phrase."""
        if "[" in text:
            for label in self._labels:
                text = text.replace(label, f" {_REDACTED} ")
        return text

    def _analyze(self, text: str) -> UtteranceView:
        normalized = normalize(self._mask(text))
        tags: set[str] = set()
        # A phrase matches where its words occur contiguously: walk the trie from each word.
        words = normalized.split(" ") if normalized else []
        root, count = self._root, len(words)
        for start, word in enumerate(words):
            node = root.get(word)
            position = start
            while node is not None:
                if node.tags:
                    tags.update(node.tags)
                position += 1
                if position == count:
                    break
                node = node.children.get(words[position])
        has_digit = _DIGIT.search(text) is not None
        ascii_only = text.isascii()
        prefilters = self._prefilters
        captures = tuple(
            (capture.name, match.group(1))
            for capture, pattern in self._captures
            if (has_digit or not capture.requires_digit)
            and not (ascii_only and capture.non_ascii_only)
            and (not capture.requires_any or any(c in text for c in capture.requires_any))
            and (
                not (prefilters and capture.requires_text)
                or any(needle in normalized for needle in capture.requires_text)
            )
            for match in pattern.finditer(text if capture.raw else normalized)
        )
        tags.update(f"@{name}" for name, _ in captures)
        for group, members in self._groups:
            if not members.isdisjoint(tags):
                tags.add(group)
        return UtteranceView(
            normalized=normalized,
            tags=frozenset(tags),
            captures=captures,
            has_digits=_DIGIT.search(normalized) is not None or _REDACTED in normalized,
            words=normalized.count(" ") + 1 if normalized else 0,
            questions=len(_QUESTION.findall(text)),
        )

    def _clauses(self, text: str) -> tuple[str, ...]:
        """The utterance split into normalised sentences."""
        return tuple(c for c in map(normalize, _CLAUSE_END.split(self._mask(text))) if c)

    def without(self, tag: str, normalized: str) -> str:
        """``normalized`` with every phrase of lexicon ``tag`` removed."""
        haystack = f" {normalized} "
        for needle in self._needles.get(tag, ()):
            haystack = haystack.replace(needle, " ")
        return haystack.strip()


_CACHE: dict[str, Lexicon] = {}


def lexicon_for(policy: PolicyBundle) -> Lexicon:
    """Compile once per policy version."""
    lexicon = _CACHE.get(policy.version_hash)
    if lexicon is None:
        lexicon = _CACHE.setdefault(policy.version_hash, Lexicon(policy.config))
    return lexicon
