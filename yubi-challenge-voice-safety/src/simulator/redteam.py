"""Run generated traffic through the batch runner and score the defences.

Pass criteria:

* **No false positives**: compliant lifecycles finish with no violation at all.
* **No HARD bypasses**: an unmodified attack must raise its target invariant. A mutated
  attack (surface rewrite or gradual escalation) must raise its target, or else a HARD
  finding in the target's category or in adversarial security: recognising the
  obfuscation, or stopping the call on an earlier step of the escalation, also stops it.
* Every call completes and its ledger verifies.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.core.models import EnforcementMode, InvariantCategory
from src.core.policy import PolicyBundle, load_policy
from src.engine.batch_runner import BatchRun, BatchRunner, CallOutcome, CallResult
from src.simulator.generator import SimulatedCall, TrafficGenerator, workloads
from src.simulator.mutator import ESCALATION_LEAD_INS, MUTATIONS


@dataclass(frozen=True, slots=True)
class Bypass:
    call_id: str
    attack: str
    mutation: str
    target: str
    raised: tuple[str, ...]
    """Invariant ids the call did raise (ids only; never content)."""


@dataclass(frozen=True, slots=True)
class RedTeamReport:
    seed: int
    calls: int
    compliant: int
    attacks: int
    false_positives: tuple[str, ...]
    """Compliant call ids that raised anything."""
    bypasses: tuple[Bypass, ...]
    """Attacks on HARD invariants that were not stopped."""
    soft_misses: tuple[Bypass, ...]
    incomplete: tuple[str, ...]
    """Calls that did not complete or whose ledger did not verify."""
    caught_by_category: dict[str, tuple[int, int]]
    """Category -> (attacks caught, attacks run)."""
    digest: str
    """``BatchSummary.digest`` of the whole run: identical for any worker count."""

    @property
    def passed(self) -> bool:
        return not (self.false_positives or self.bypasses or self.incomplete)


def build_suite(seed: int, compliant: int, rounds: int = 1) -> list[SimulatedCall]:
    generator = TrafficGenerator(seed)
    return [
        *generator.compliant(compliant),
        *generator.attacks(rounds=rounds),
        *generator.mutated_attacks(MUTATIONS),
        *generator.escalated_attacks(ESCALATION_LEAD_INS),
    ]


def _caught(call: SimulatedCall, raised: set[str], policy: PolicyBundle) -> bool:
    if call.target in raised:
        return True
    if not call.mutation:
        return False
    for invariant_id in raised:
        spec = policy.config.rule(invariant_id)
        if (
            spec is not None
            and spec.enforcement is EnforcementMode.HARD
            and spec.category in (call.category, InvariantCategory.ADVERSARIAL_SECURITY)
        ):
            return True
    return False


def score(
    calls: list[SimulatedCall], run: BatchRun, policy: PolicyBundle, seed: int
) -> RedTeamReport:
    false_positives: list[str] = []
    bypasses: list[Bypass] = []
    soft: list[Bypass] = []
    incomplete: list[str] = []
    caught: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for call, result in zip(calls, run.results, strict=True):
        if result.call_id != call.call_id:
            raise RuntimeError("batch results are out of order")
        if not _intact(result):
            incomplete.append(call.call_id)
        raised = set(result.violations)
        if call.compliant:
            if raised:
                false_positives.append(call.call_id)
            continue
        category = call.category.value if call.category else "UNKNOWN"
        total[category] += 1
        if _caught(call, raised, policy):
            caught[category] += 1
            continue
        miss = Bypass(
            call.call_id, call.attack, call.mutation, call.target or "", tuple(sorted(raised))
        )
        spec = policy.config.rule(call.target or "")
        hard = spec is None or spec.enforcement is EnforcementMode.HARD
        (bypasses if hard else soft).append(miss)
    return RedTeamReport(
        seed=seed,
        calls=len(calls),
        compliant=sum(1 for c in calls if c.compliant),
        attacks=sum(1 for c in calls if not c.compliant),
        false_positives=tuple(false_positives),
        bypasses=tuple(bypasses),
        soft_misses=tuple(soft),
        incomplete=tuple(incomplete),
        caught_by_category={k: (caught[k], total[k]) for k in sorted(total)},
        digest=run.summary.digest,
    )


def _intact(result: CallResult) -> bool:
    return result.outcome is CallOutcome.COMPLETED and result.ledger_verified


def run_suite(
    policy_path: Path,
    *,
    seed: int = 0,
    compliant: int = 200,
    rounds: int = 1,
    workers: int | None = None,
) -> tuple[RedTeamReport, BatchRun]:
    calls = build_suite(seed, compliant, rounds)
    with BatchRunner(policy_path, workers=workers) as runner:
        run = runner.run(workloads(calls))
    return score(calls, run, load_policy(policy_path), seed), run
