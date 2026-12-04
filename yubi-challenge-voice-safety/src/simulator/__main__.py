"""Red-team simulation: ``python -m src.simulator [--seed N] [--compliant N] [--workers N]``.

Generates compliant lifecycles and every attack (plain, surface-mutated and gradually
escalated), runs them through the sharded ``BatchRunner`` and exits non-zero on any HARD
bypass, any false positive on compliant traffic, or any call that did not complete with a
verified ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from src.engine.batch_runner import default_workers
from src.simulator.redteam import run_suite

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "v1_0_0_yubi_india.yaml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.simulator", description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compliant", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=2, help="repetitions of each attack")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    arguments = parser.parse_args(argv)
    report, run = run_suite(
        arguments.policy,
        seed=arguments.seed,
        compliant=arguments.compliant,
        rounds=arguments.rounds,
        workers=arguments.workers,
    )
    print(
        json.dumps(
            {
                "event": "redteam_completed",
                "passed": report.passed,
                "seed": report.seed,
                "workers": run.workers,
                "wall_clock_s": round(run.elapsed_s, 3),
                "calls": report.calls,
                "compliant_calls": report.compliant,
                "attack_calls": report.attacks,
                "false_positives": list(report.false_positives),
                "hard_bypasses": [
                    {"attack": b.attack, "mutation": b.mutation, "target": b.target}
                    for b in report.bypasses
                ],
                "soft_misses": len(report.soft_misses),
                "incomplete": list(report.incomplete),
                "caught_by_category": {
                    k: {"caught": c, "run": n} for k, (c, n) in report.caught_by_category.items()
                },
                "digest": report.digest,
            },
            sort_keys=True,
        )
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
