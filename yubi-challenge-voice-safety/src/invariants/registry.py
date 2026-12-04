"""The invariant registry: binds evaluators to policy declarations and seals a plan.

Monotonicity: evaluators can only return findings and advisors can only return
``Escalation`` objects, which are applied with ``max``. No interface exists through which a
SOFT or statistical component can remove or weaken a HARD finding.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.core.contracts import Sanitizer
from src.core.integrity import RUNTIME_INVARIANT_IDS
from src.core.models import InvariantCategory
from src.core.policy import PolicyBundle
from src.engine.pii_scanner import scanner_for
from src.invariants.base import Advisor, InvariantEvaluator, InvariantSpec

ALL_INVARIANT_IDS: tuple[str, ...] = tuple(f"INV-{n:03d}" for n in range(1, 101))


class RegistryError(RuntimeError):
    """A registration conflicts with the policy or the taxonomy."""


class IncompleteRegistryError(RegistryError):
    """Strict sealing was requested before all 100 invariants were declared and built."""


class CompletenessMode(StrEnum):
    STRICT = "STRICT"
    PARTIAL = "PARTIAL"
    """For phased development only. The coverage gap is recorded in every audit chain."""


@dataclass(frozen=True, slots=True)
class CompletenessReport:
    undeclared: tuple[str, ...]
    """IDs absent from the policy."""
    unimplemented: tuple[str, ...]
    """IDs with neither a registered evaluator nor runtime enforcement."""

    @property
    def complete(self) -> bool:
        return not self.undeclared and not self.unimplemented


@dataclass(frozen=True, slots=True)
class SealedPlan:
    """Immutable evaluation plan consumed by ``CallSession``."""

    policy_version_hash: str
    strict: bool
    covered_ids: tuple[str, ...]
    evaluators: tuple[InvariantEvaluator, ...]
    advisors: tuple[Advisor, ...]
    sanitizer: Sanitizer
    """Removes personal data from every event before it is evaluated or recorded."""


class InvariantRegistry:
    def __init__(self, policy: PolicyBundle) -> None:
        self._policy = policy
        self._evaluators: dict[str, InvariantEvaluator] = {}
        self._advisors: dict[str, Advisor] = {}
        self._sealed = False

    def spec_for(self, invariant_id: str) -> InvariantSpec:
        spec = self._policy.config.rule(invariant_id)
        if spec is None:
            raise RegistryError(f"{invariant_id} is not declared in the policy")
        return spec

    def register(self, evaluator: InvariantEvaluator) -> None:
        self._require_open()
        spec = evaluator.spec
        number = int(spec.invariant_id[4:])
        low, high = spec.category.id_range
        if not low <= number <= high or evaluator.component_id != spec.invariant_id:
            raise RegistryError(f"{spec.invariant_id} does not match the {spec.category} range")
        if spec.invariant_id in RUNTIME_INVARIANT_IDS:
            raise RegistryError(f"{spec.invariant_id} is enforced by the session runtime")
        if spec.invariant_id in self._evaluators:
            raise RegistryError(f"{spec.invariant_id} is already registered")
        if spec != self.spec_for(spec.invariant_id):
            raise RegistryError(f"{spec.invariant_id} differs from its policy declaration")
        self._evaluators[spec.invariant_id] = evaluator

    def register_advisor(self, advisor: Advisor) -> None:
        self._require_open()
        key = advisor.component_id
        if key in self._advisors or key in ALL_INVARIANT_IDS:
            raise RegistryError(f"advisor id {key!r} is already in use")
        self._advisors[key] = advisor

    def implemented_ids(self, category: InvariantCategory | None = None) -> tuple[str, ...]:
        ids = sorted(RUNTIME_INVARIANT_IDS | set(self._evaluators))
        if category is None:
            return tuple(ids)
        low, high = category.id_range
        return tuple(i for i in ids if low <= int(i[4:]) <= high)

    def report(self) -> CompletenessReport:
        declared = {rule.invariant_id for rule in self._policy.config.rules}
        implemented = set(self.implemented_ids())
        return CompletenessReport(
            undeclared=tuple(i for i in ALL_INVARIANT_IDS if i not in declared),
            unimplemented=tuple(i for i in ALL_INVARIANT_IDS if i not in implemented),
        )

    def seal(self, mode: CompletenessMode = CompletenessMode.STRICT) -> SealedPlan:
        """Freeze the registry. Strict is the default so that production fails closed."""
        report = self.report()
        if mode is CompletenessMode.STRICT and not report.complete:
            raise IncompleteRegistryError(
                f"{len(report.undeclared)} invariants undeclared, "
                f"{len(report.unimplemented)} unimplemented"
            )
        self._sealed = True
        return SealedPlan(
            policy_version_hash=self._policy.version_hash,
            strict=mode is CompletenessMode.STRICT,
            covered_ids=self.implemented_ids(),
            evaluators=tuple(self._evaluators[i] for i in sorted(self._evaluators)),
            advisors=tuple(self._advisors[i] for i in sorted(self._advisors)),
            sanitizer=scanner_for(self._policy.version_hash, self._policy.config),
        )

    def _require_open(self) -> None:
        if self._sealed:
            raise RegistryError("registry is sealed")
