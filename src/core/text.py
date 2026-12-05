"""Deterministic text normalisation for English and Indic scripts."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

_APOSTROPHES = frozenset("'’‘ʼ`")


@lru_cache(maxsize=4096)
def _replacement(char: str) -> str:
    """What one NFKC-normalised, case-folded character becomes."""
    category = unicodedata.category(char)
    if char in _APOSTROPHES or category == "Cf":
        return ""
    return " " if category[0] in "PSZC" else char


_ASCII = {code: _replacement(chr(code)) for code in range(128)}


@lru_cache(maxsize=8192)
def normalize(text: str) -> str:
    """NFKC, case-folded, punctuation as spaces, invisible format characters removed.

    Combining marks are kept, so Devanagari vowel signs survive. Pure and cached, so each
    distinct utterance is processed once however many rules read it.
    """
    if text.isascii():  # NFKC is the identity and casefold is lower() on ASCII
        return " ".join(text.lower().translate(_ASCII).split())
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(map(_replacement, folded)).split())
