"""Operational-integrity invariants enforced by the session runtime itself.

These ten cannot be written as ordinary evaluators because they judge the stream, the
state machine and the evaluators. Their metadata is declared in the policy like any rule.
"""

from __future__ import annotations

from enum import StrEnum


class IntegrityFault(StrEnum):
    FOREIGN_CALL_ID = "INV-091"
    MALFORMED_EVENT = "INV-092"
    DUPLICATE_EVENT = "INV-093"
    SEQUENCE_ORDER = "INV-094"
    EVALUATOR_FAULT = "INV-095"
    TIME_REGRESSION = "INV-096"
    POST_TERMINAL_EVENT = "INV-097"
    ILLEGAL_TRANSITION = "INV-098"
    CORRUPT_STATE = "INV-099"
    CAPACITY_EXCEEDED = "INV-100"


RUNTIME_INVARIANT_IDS: frozenset[str] = frozenset(fault.value for fault in IntegrityFault)
