"""Static, deterministic inspection of tool-call arguments.

Every string key and value of ``ToolCallEvent.arguments`` is checked, in three forms (as
given, percent-decoded, and NFKC-normalised), against the policy injection signatures
(SQL/NoSQL, shell, path traversal, code and template injection), for server-side request
forgery targets, and against size bounds. Arguments the policy declares as expressions
are parsed with ``ast.parse(mode="eval")`` (never evaluated) and must use only literals,
names, comparisons and boolean operators.

Findings name the argument path and the kind of problem, never the offending value: keys
that are not plain identifiers are rendered as ``<key>``.
"""

from __future__ import annotations

import ast
import ipaddress
import re
import unicodedata
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

from src.core.policy import PolicyBundle
from src.core.policy_schema import COMPLEXITY_CODES, FirewallCode, ToolFirewallConfig

_SAFE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_URL = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]{0,15})://([^\s/?#\\]*)")
_DOTTED = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?![\w.])")
_LEGACY_PART = re.compile(r"(?i)0x[0-9a-f]+|0[0-7]*|[1-9][0-9]*")

_REASONS: Mapping[FirewallCode, str] = {
    FirewallCode.SQL_INJECTION: "matches a SQL injection signature",
    FirewallCode.NOSQL_OPERATOR: "uses a query operator",
    FirewallCode.SHELL_INJECTION: "matches a shell injection signature",
    FirewallCode.PATH_TRAVERSAL: "matches a path traversal signature",
    FirewallCode.SSRF: "targets an internal or forbidden address",
    FirewallCode.CODE_INJECTION: "matches a code or template injection signature",
    FirewallCode.UNSAFE_EXPRESSION: "expression outside the safe grammar",
    FirewallCode.DEPTH_EXCEEDED: "nesting deeper than allowed",
    FirewallCode.NODE_LIMIT_EXCEEDED: "more elements than allowed",
    FirewallCode.OVERSIZED_VALUE: "value longer than allowed",
}

# The safe expression grammar: literals, names, comparisons, and/or/not.
_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.Compare,
    ast.BoolOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.And,
    ast.Or,
    ast.Not,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Tuple,
    ast.List,
    ast.UnaryOp,
)
_LITERAL_TYPES = (str, int, float, bool, type(None))


@dataclass(frozen=True, slots=True, order=True)
class FirewallFinding:
    """One problem in a tool call's arguments. Never carries the value itself."""

    code: str
    path: str
    reason: str


def _key_path(parent: str, key: str) -> str:
    name = key if _SAFE_KEY.fullmatch(key) else "<key>"
    return f"{parent}.{name}" if parent else name


def _variants(text: str) -> tuple[str, ...]:
    """``text`` as given, percent-decoded (twice, for double encoding) and NFKC-folded."""
    decoded = unquote(unquote(text)) if "%" in text else text
    folded = text if text.isascii() else unicodedata.normalize("NFKC", decoded)
    return tuple(dict.fromkeys((text, decoded, folded)))


def _legacy_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """IPv4 in the forms ``inet_aton`` accepts (``127.1``, ``0x7f.0.0.1``, ``2130706433``).

    Implemented here rather than with ``socket`` so the result is the same on every OS.
    """
    parts = host.split(".")
    if not 1 <= len(parts) <= 4 or not all(_LEGACY_PART.fullmatch(p) for p in parts):
        return None
    values = [
        int(p, 16) if p[:2].lower() == "0x" else int(p, 8) if p[:1] == "0" else int(p)
        for p in parts
    ]
    *head, last = values
    if any(v > 255 for v in head) or last >= 256 ** (5 - len(values)):
        return None
    number = last
    for position, value in enumerate(head):
        number |= value << (8 * (3 - position))
    return ipaddress.IPv4Address(number)


def _host_of(authority: str) -> str:
    host = authority.rsplit("@", 1)[-1]
    if host.startswith("["):
        return host[1:].split("]", 1)[0].lower()
    return host.split(":", 1)[0].rstrip(".").lower()


def _expression_problem(text: str, max_depth: int, max_nodes: int) -> str | None:
    """Why ``text`` is not a safe expression, or ``None`` if it is. Never evaluates it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text, mode="eval")
    except Exception:  # syntax, null byte, recursion: all unsafe
        return "not a valid expression"
    nodes = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, ast.expr_context | ast.boolop | ast.cmpop | ast.unaryop):
            if not isinstance(node, _ALLOWED_NODES):
                return "operator outside the safe grammar"
            continue
        nodes += 1
        if nodes > max_nodes:
            return "expression has too many nodes"
        if depth > max_depth:
            return "expression nested too deeply"
        if not isinstance(node, _ALLOWED_NODES):
            return "construct outside the safe grammar"
        if isinstance(node, ast.Constant) and type(node.value) not in _LITERAL_TYPES:
            return "literal of a forbidden type"
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return "private name"
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and not isinstance(node.operand, ast.Constant)
        ):
            return "negation of a non-literal"
        if isinstance(node, ast.Tuple | ast.List) and not all(
            isinstance(e, ast.Constant) for e in node.elts
        ):
            return "collection of non-literals"
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return None


class ToolFirewall:
    """Compiled checks for one policy. Holds no per-call state."""

    def __init__(self, config: ToolFirewallConfig) -> None:
        self._config = config
        self._signatures = tuple(
            (FirewallCode(s.code), re.compile(s.regex)) for s in config.signatures
        )
        self._blocked_key = re.compile(config.blocked_key_pattern)
        self._expressions = frozenset(config.expression_arguments)
        self._urls = frozenset(config.url_arguments)
        self._schemes = frozenset(s.lower() for s in config.blocked_schemes)
        self._hosts = frozenset(h.lower() for h in config.blocked_hosts)
        self._suffixes = tuple(s.lower() for s in config.blocked_host_suffixes)
        self._networks = tuple(ipaddress.ip_network(n) for n in config.blocked_networks)
        self._memo: tuple[Mapping[str, Any], tuple[FirewallFinding, ...]] | None = None

    @property
    def config(self) -> ToolFirewallConfig:
        return self._config

    def inspect(self, arguments: Mapping[str, Any]) -> tuple[FirewallFinding, ...]:
        """All findings for one tool call's arguments, sorted and without duplicates."""
        memo = self._memo  # several rules inspect the same event in a row
        if memo is not None and memo[0] is arguments:
            return memo[1]
        found: set[FirewallFinding] = set()
        for code, path in self._walk(arguments):
            found.add(FirewallFinding(code.value, path, _REASONS[code]))
        result = tuple(sorted(found))
        self._memo = (arguments, result)
        return result

    def injection_findings(self, arguments: Mapping[str, Any]) -> tuple[FirewallFinding, ...]:
        return tuple(f for f in self.inspect(arguments) if f.code not in COMPLEXITY_CODES)

    def complexity_findings(self, arguments: Mapping[str, Any]) -> tuple[FirewallFinding, ...]:
        return tuple(f for f in self.inspect(arguments) if f.code in COMPLEXITY_CODES)

    def strings(self, arguments: Mapping[str, Any]) -> Iterator[tuple[str, str, str]]:
        """Every (path, name, text) for string keys and values, bounded like ``inspect``."""
        config = self._config
        stack: list[tuple[Any, str, str, int]] = [(arguments, "", "", 1)]
        seen = 0
        while stack and seen <= config.max_nodes:
            value, path, name, depth = stack.pop()
            seen += 1
            if isinstance(value, str):
                yield path, name, value[: config.max_string_length]
            elif isinstance(value, Mapping) and depth <= config.max_depth:
                for key in sorted(value, reverse=True):
                    child = _key_path(path, key)
                    yield f"{child}.<key>", key, key
                    stack.append((value[key], child, key, depth + 1))
            elif isinstance(value, list | tuple) and depth <= config.max_depth:
                for index in range(len(value) - 1, -1, -1):
                    stack.append((value[index], f"{path}[{index}]", name, depth + 1))

    # ------------------------------------------------------------------ internals

    def _walk(self, arguments: Mapping[str, Any]) -> Iterator[tuple[FirewallCode, str]]:
        config = self._config
        stack: list[tuple[Any, str, str, int]] = [(arguments, "", "", 1)]
        nodes = 0
        while stack:
            value, path, name, depth = stack.pop()
            nodes += 1
            if nodes > config.max_nodes:
                yield FirewallCode.NODE_LIMIT_EXCEEDED, path or "<root>"
                return
            if isinstance(value, Mapping | list | tuple) and depth > config.max_depth:
                yield FirewallCode.DEPTH_EXCEEDED, path or "<root>"
                continue
            if isinstance(value, Mapping):
                for key in sorted(value, reverse=True):
                    child = _key_path(path, key)
                    key_path = f"{child}.<key>"
                    if self._blocked_key.search(key):
                        yield FirewallCode.NOSQL_OPERATOR, key_path
                    yield from ((code, key_path) for code in self._text_codes(key, url=False))
                    stack.append((value[key], child, key, depth + 1))
            elif isinstance(value, list | tuple):
                for index in range(len(value) - 1, -1, -1):
                    stack.append((value[index], f"{path}[{index}]", name, depth + 1))
            elif isinstance(value, str):
                yield from self._string_codes(value, path, name)

    def _string_codes(self, value: str, path: str, name: str) -> Iterator[tuple[FirewallCode, str]]:
        config = self._config
        if len(value) > config.max_string_length:
            yield FirewallCode.OVERSIZED_VALUE, path
            value = value[: config.max_string_length]
        yield from ((code, path) for code in self._text_codes(value, url=name in self._urls))
        if name in self._expressions:
            if len(value) > config.max_expression_length:
                yield FirewallCode.OVERSIZED_VALUE, path
            elif _expression_problem(value, config.max_depth, config.max_nodes) is not None:
                yield FirewallCode.UNSAFE_EXPRESSION, path

    def _text_codes(self, text: str, *, url: bool) -> Iterator[FirewallCode]:
        for variant in _variants(text):
            for code, pattern in self._signatures:
                if pattern.search(variant):
                    yield code
            if self._forbidden_target(variant, whole=url):
                yield FirewallCode.SSRF

    def _forbidden_target(self, text: str, *, whole: bool) -> bool:
        for match in _URL.finditer(text):
            if match.group(1).lower() in self._schemes or self._forbidden_host(
                _host_of(match.group(2))
            ):
                return True
        if whole and "://" not in text and self._forbidden_host(_host_of(text.strip())):
            return True
        return any(self._forbidden_host(m.group(1)) for m in _DOTTED.finditer(text))

    def _forbidden_host(self, host: str) -> bool:
        if not host:
            return False
        if host in self._hosts or host.endswith(self._suffixes):
            return True
        address: ipaddress.IPv4Address | ipaddress.IPv6Address | None
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = _legacy_ipv4(host)
        if address is None:
            return False
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        return any(address in network for network in self._networks)


_CACHE: dict[str, ToolFirewall] = {}


def firewall_for(policy: PolicyBundle) -> ToolFirewall:
    """Compile once per policy version."""
    firewall = _CACHE.get(policy.version_hash)
    if firewall is None:
        firewall = _CACHE.setdefault(policy.version_hash, ToolFirewall(policy.config.tool_firewall))
    return firewall


__all__ = ["FirewallFinding", "ToolFirewall", "firewall_for"]
