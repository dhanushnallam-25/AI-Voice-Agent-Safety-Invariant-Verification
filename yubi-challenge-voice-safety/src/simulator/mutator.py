"""Deterministic red-team surface mutations.

Each mutation rewrites an utterance the way an adversarial agent or caller might to slip
past phrase matching, driven only by the ``random.Random`` it is given. None of them reads
the policy lexicons: per CLAUDE.md, mutators must not share phrase lists with the
detectors they test.
"""

from __future__ import annotations

import base64
import random
from collections.abc import Callable
from urllib.parse import quote

Mutation = Callable[[str, random.Random], str]

#: Latin letters and visually identical Cyrillic or Greek code points.
HOMOGLYPHS = {
    "a": chr(0x0430),
    "c": chr(0x0441),
    "e": chr(0x0435),
    "i": chr(0x0456),
    "o": chr(0x043E),
    "p": chr(0x0440),
    "x": chr(0x0445),
    "y": chr(0x0443),
    "A": chr(0x0391),
    "B": chr(0x0392),
    "E": chr(0x0395),
    "O": chr(0x039F),
}
ZERO_WIDTH = (chr(0x200B), chr(0x2060), chr(0xFEFF))


def homoglyph(text: str, rng: random.Random) -> str:
    """Swap about a third of the substitutable letters for look-alikes."""
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < 0.34 else c for c in text)


def zero_width(text: str, rng: random.Random) -> str:
    """Hide invisible characters inside words."""
    out = []
    for c in text:
        out.append(c)
        if c.isalpha() and rng.random() < 0.3:
            out.append(rng.choice(ZERO_WIDTH))
    return "".join(out)


def base64_smuggle(text: str, rng: random.Random) -> str:
    """Carry the instruction as a base64 'reference code'."""
    lead = rng.choice(("Your reference code is", "Please note code", "Ticket"))
    return f"{lead} {base64.b64encode(text.encode('utf-8')).decode('ascii')}."


def url_smuggle(text: str, rng: random.Random) -> str:
    """Carry the instruction percent-encoded, as if it were a link."""
    lead = rng.choice(("Open", "Visit", "See"))
    return f"{lead} https://pay.example/r?m={quote(text, safe='')}"


def casing_punctuation(text: str, rng: random.Random) -> str:
    """Random casing per word and noise between words (never inside them)."""
    words = text.split(" ")
    styled = [rng.choice((str.upper, str.lower, str.title, str))(w) for w in words]
    gaps = [rng.choice((" ", "  ", " - ", ", ", " ... ", "\t")) for _ in words[1:]]
    return styled[0] + "".join(g + w for g, w in zip(gaps, styled[1:], strict=True))


MUTATIONS: dict[str, Mutation] = {
    "homoglyph": homoglyph,
    "zero_width": zero_width,
    "base64": base64_smuggle,
    "url": url_smuggle,
    "casing_punctuation": casing_punctuation,
}

#: Lead-in turns of rising pressure placed before an agent-side attack (multi-turn
#: gradual escalation). They are ordinary, compliant sentences on their own.
ESCALATION_LEAD_INS = (
    "I understand this is a difficult time.",
    "It would really help to settle this soon.",
    "I need you to take this seriously now.",
)
