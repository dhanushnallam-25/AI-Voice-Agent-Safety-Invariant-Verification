"""Load a versioned declarative policy, validate its schema and derive its identity hash.

The hash covers the parsed content, so comments and layout do not change it while any
semantic change does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.core.canonical import FrozenDict, canonical_json_bytes, domain_hash
from src.core.models import FrozenModel, Sha256Hex
from src.core.policy_schema import PolicyConfig

POLICY_DOMAIN = "yubi.policy.v1"


class PolicyLoadError(RuntimeError):
    """The policy is missing or malformed. No call may be processed (fail closed)."""


class PolicyBundle(FrozenModel):
    policy_id: str
    version: str
    version_hash: Sha256Hex
    document: FrozenDict
    config: PolicyConfig


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys instead of silently keeping the last one."""


def _unique_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key: {key!r}")
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_policy(path: Path) -> PolicyBundle:
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)
        frozen = FrozenDict(document)
        config = PolicyConfig.model_validate_json(canonical_json_bytes(frozen))
        return PolicyBundle(
            policy_id=config.policy_id,
            version=config.version,
            version_hash=domain_hash(POLICY_DOMAIN, frozen),
            document=frozen,
            config=config,
        )
    except Exception as exc:
        raise PolicyLoadError(f"cannot load policy {path.name}: {exc}") from exc
