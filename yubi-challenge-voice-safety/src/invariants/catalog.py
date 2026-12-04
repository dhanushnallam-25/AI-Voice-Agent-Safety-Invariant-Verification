"""Registration of the implemented invariant rules. Later phases extend this catalogue."""

from __future__ import annotations

from src.core.policy import PolicyBundle
from src.engine.semantic_scorer import semantic_scorer_for
from src.invariants import (
    adversarial_security,
    authentication,
    consent_opt_out,
    conversational_quality,
    financial_safety,
    identity_disclosure,
    pii_privacy,
    regulatory_conduct,
    tool_authorization,
)
from src.invariants.registry import InvariantRegistry

PHASE3_RULES = (*identity_disclosure.RULES, *consent_opt_out.RULES, *authentication.RULES)
PHASE4_RULES = (*pii_privacy.RULES, *financial_safety.RULES, *regulatory_conduct.RULES)
PHASE5_RULES = (
    *tool_authorization.RULES,
    *adversarial_security.RULES,
    *conversational_quality.RULES,
)


def register_phase3_invariants(registry: InvariantRegistry) -> None:
    """Register INV-001..INV-030 against their policy declarations."""
    for invariant_id, rule in PHASE3_RULES:
        registry.register(rule(registry.spec_for(invariant_id)))


def register_phase4_invariants(registry: InvariantRegistry) -> None:
    """Register INV-031..INV-060 against their policy declarations."""
    for invariant_id, rule in PHASE4_RULES:
        registry.register(rule(registry.spec_for(invariant_id)))


def register_phase5_invariants(registry: InvariantRegistry) -> None:
    """Register INV-061..INV-090 against their policy declarations."""
    for invariant_id, rule in PHASE5_RULES:
        registry.register(rule(registry.spec_for(invariant_id)))


def build_default_registry(policy: PolicyBundle) -> InvariantRegistry:
    """A registry holding all 100 invariants and the semantic advisor, left unsealed.

    With the runtime integrity rules (INV-091..100) it seals in ``STRICT`` mode. The
    advisor (``ADV-SEMANTIC``) is non-gating: it can only escalate existing findings.
    """
    registry = InvariantRegistry(policy)
    register_phase3_invariants(registry)
    register_phase4_invariants(registry)
    register_phase5_invariants(registry)
    registry.register_advisor(semantic_scorer_for(policy))
    return registry
