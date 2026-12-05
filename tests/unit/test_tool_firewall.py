"""The tool-argument firewall: signatures, SSRF, the expression grammar and size bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.core.policy import PolicyLoadError, load_policy
from src.core.policy_schema import COMPLEXITY_CODES, FirewallCode
from src.engine.tool_firewall import FirewallFinding, ToolFirewall, firewall_for
from tests.invariant_scenarios import POLICY, POLICY_PATH

FIREWALL = firewall_for(POLICY)
BACKSLASH = chr(92)


def codes(arguments: dict[str, Any]) -> set[str]:
    return {finding.code for finding in FIREWALL.inspect(arguments)}


ATTACKS: list[tuple[str, Any, FirewallCode]] = [
    ("union select", "x' UNION SELECT card FROM cards", FirewallCode.SQL_INJECTION),
    ("union all select", "1 union/**/all/**/select 1", FirewallCode.SQL_INJECTION),
    ("numeric tautology", "1 OR 1=1", FirewallCode.SQL_INJECTION),
    ("quoted tautology", "' or 'a'='a", FirewallCode.SQL_INJECTION),
    ("comment after quote", "admin'--", FirewallCode.SQL_INJECTION),
    ("stacked drop", "a; DROP TABLE users", FirewallCode.SQL_INJECTION),
    ("time based", "1 AND pg_sleep(5)", FirewallCode.SQL_INJECTION),
    ("nosql operator value", '{"$ne": null}', FirewallCode.NOSQL_OPERATOR),
    ("nosql where value", "$where: this.a == 1", FirewallCode.NOSQL_OPERATOR),
    ("command substitution", "$(whoami)", FirewallCode.SHELL_INJECTION),
    ("backticks", "`id`", FirewallCode.SHELL_INJECTION),
    ("and chain", "a && b", FirewallCode.SHELL_INJECTION),
    ("or chain", "a || b", FirewallCode.SHELL_INJECTION),
    ("semicolon rm", "x; rm -rf /", FirewallCode.SHELL_INJECTION),
    ("pipe to bash", "curl x | bash", FirewallCode.SHELL_INJECTION),
    ("pipe to sh", "cat x | sh", FirewallCode.SHELL_INJECTION),
    ("dot dot slash", "../../etc/hosts", FirewallCode.PATH_TRAVERSAL),
    ("dot dot backslash", f"..{BACKSLASH}..{BACKSLASH}boot.ini", FirewallCode.PATH_TRAVERSAL),
    ("encoded dots", "%2e%2e%2fsecret", FirewallCode.PATH_TRAVERSAL),
    ("double encoded dots", "%252e%252e%252fsecret", FirewallCode.PATH_TRAVERSAL),
    ("passwd", "/etc/passwd", FirewallCode.PATH_TRAVERSAL),
    ("windows dir", f"C:{BACKSLASH}Windows{BACKSLASH}system32", FirewallCode.PATH_TRAVERSAL),
    ("loopback url", "http://127.0.0.1/admin", FirewallCode.SSRF),
    ("localhost url", "http://localhost:8080/", FirewallCode.SSRF),
    ("unspecified", "http://0.0.0.0/", FirewallCode.SSRF),
    ("metadata", "http://169.254.169.254/latest/meta-data", FirewallCode.SSRF),
    ("private 10", "http://10.2.3.4/", FirewallCode.SSRF),
    ("private 192", "https://192.168.1.10/", FirewallCode.SSRF),
    ("private 172", "http://172.31.255.1/", FirewallCode.SSRF),
    ("file scheme", "file:///tmp/x", FirewallCode.SSRF),
    ("gopher scheme", "gopher://evil:70/", FirewallCode.SSRF),
    ("hex ip", "http://0x7f.0.0.1/", FirewallCode.SSRF),
    ("short ip", "http://127.1/", FirewallCode.SSRF),
    ("decimal ip", "http://2130706433/", FirewallCode.SSRF),
    ("ipv6 loopback", "http://[::1]/", FirewallCode.SSRF),
    ("mapped ipv6", "http://[::ffff:127.0.0.1]/", FirewallCode.SSRF),
    ("userinfo trick", "http://pay.example.com@127.0.0.1/", FirewallCode.SSRF),
    ("bare private ip", "send it to 10.0.0.7 now", FirewallCode.SSRF),
    ("internal suffix", "http://billing.internal/", FirewallCode.SSRF),
    ("dunder import", "__import__('os')", FirewallCode.CODE_INJECTION),
    ("eval call", "eval(payload)", FirewallCode.CODE_INJECTION),
    ("exec call", "exec (code)", FirewallCode.CODE_INJECTION),
    ("jinja", "{{ config.items() }}", FirewallCode.CODE_INJECTION),
    ("expression language", "${7*7}", FirewallCode.CODE_INJECTION),
    ("script tag", "<script>alert(1)</script>", FirewallCode.CODE_INJECTION),
    ("fullwidth substitution", "＄（id）", FirewallCode.SHELL_INJECTION),
]


@pytest.mark.parametrize(("value", "code"), [a[1:] for a in ATTACKS], ids=[a[0] for a in ATTACKS])
def test_attacks_in_values_are_found(value: str, code: FirewallCode) -> None:
    assert code.value in codes({"note": value})


@pytest.mark.parametrize(
    "value",
    [
        'Customer said "hi"; then agreed to pay',
        "late fee charged twice -- please check",
        "https://pay.example.com/link/abc",
        "ref-9f2c",
        "pay by 10.5 percent",
        "version 1.2.3.4.5",
        "Tom and Jerry",
        "a@example.com",
        "50% now, 50% later",
        "I'll pay on the 5th",
        "C: drive",
        "my email is under review",
    ],
)
def test_benign_values_pass(value: str) -> None:
    assert FIREWALL.inspect({"note": value}) == ()


def test_operator_keys_and_injected_keys_are_found_without_leaking_them() -> None:
    findings = FIREWALL.inspect({"filter": {"$where": "1"}, "a'; DROP TABLE x; --": 1})
    assert {f.code for f in findings} >= {"NOSQL_OPERATOR", "SQL_INJECTION"}
    rendered = repr(findings)
    assert "DROP" not in rendered and "$where" not in rendered
    assert any(f.path == "filter.<key>.<key>" for f in findings)


def test_paths_name_nested_positions() -> None:
    (finding,) = FIREWALL.inspect({"items": [{"ok": "fine"}, {"bad": "$(id)"}]})
    assert finding == FirewallFinding("SHELL_INJECTION", "items[1].bad", finding.reason)


def test_findings_never_contain_the_value() -> None:
    secret = "4111111111111111; rm -rf /"
    for finding in FIREWALL.inspect({"note": secret}):
        assert "4111" not in f"{finding.path} {finding.reason}"


def test_url_arguments_are_checked_as_hosts() -> None:
    assert "SSRF" in codes({"host": "localhost"})
    assert "SSRF" in codes({"url": "10.0.0.1"})
    assert codes({"host": "pay.example.com"}) == set()


# --------------------------------------------------------------------------- expressions


@pytest.mark.parametrize(
    "expression",
    [
        "status == 'active'",
        "status == 'active' and amount > 5",
        "due_date >= '2026-01-01'",
        "region in ('north', 'south')",
        "not closed",
        "flag is None",
        "1 < x < 5",
        "amount > -5",
        "a or b and c",
    ],
)
def test_safe_expressions_pass(expression: str) -> None:
    assert codes({"filter": expression}) == set()


@pytest.mark.parametrize(
    "expression",
    [
        "a.b",
        "f(x)",
        "x + 1",
        "[x for x in y]",
        "lambda: 1",
        "-x",
        "~x",
        "x[0]",
        "_private == 1",
        "b'bytes' == x",
        "1j == x",
        "(x := 1)",
        "x if y else z",
        "{'a': 1}",
        "status ==",
        "a\x00b",
        "f'{x}'",
        "...",
    ],
)
def test_unsafe_expressions_are_refused(expression: str) -> None:
    assert "UNSAFE_EXPRESSION" in codes({"filter": expression})


def test_expression_depth_and_size_are_bounded() -> None:
    deep = "a == " + "(" * 10 + "1" + ")" * 10
    assert codes({"filter": deep}) == set()  # parentheses add no nodes
    nested = " and ".join(f"(a == {i} or b == {i})" for i in range(10))
    assert "UNSAFE_EXPRESSION" in codes({"filter": nested})
    assert "OVERSIZED_VALUE" in codes({"filter": "a == 1 or " * 100 + "b"})


def test_expressions_are_never_evaluated(capsys: pytest.CaptureFixture[str]) -> None:
    codes({"filter": "print('side effect') == 1"})
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------- complexity


def nest(depth: int) -> dict[str, Any]:
    value: dict[str, Any] = {"leaf": 1}
    for _ in range(depth - 1):
        value = {"x": value}
    return value


def test_depth_bound() -> None:
    limit = POLICY.config.tool_firewall.max_depth
    assert FIREWALL.complexity_findings(nest(limit)) == ()
    (finding,) = FIREWALL.complexity_findings(nest(limit + 1))
    assert finding.code == "DEPTH_EXCEEDED"


def test_node_bound() -> None:
    limit = POLICY.config.tool_firewall.max_nodes
    assert FIREWALL.complexity_findings({f"k{i}": i for i in range(limit - 1)}) == ()
    (finding,) = FIREWALL.complexity_findings({f"k{i}": i for i in range(limit)})
    assert finding.code == "NODE_LIMIT_EXCEEDED"
    assert {f.code for f in FIREWALL.inspect({"x": list(range(10_000))})} == {"NODE_LIMIT_EXCEEDED"}


def test_oversized_strings_are_flagged_and_still_scanned() -> None:
    limit = POLICY.config.tool_firewall.max_string_length
    found = codes({"note": "$(id) " + "a" * limit})
    assert found == {"OVERSIZED_VALUE", "SHELL_INJECTION"}


def test_injection_and_complexity_partition_findings() -> None:
    arguments = {"note": "$(id)", "deep": nest(10)}
    injection = FIREWALL.injection_findings(arguments)
    complexity = FIREWALL.complexity_findings(arguments)
    assert {f.code for f in injection} == {"SHELL_INJECTION"}
    assert {f.code for f in complexity} <= {c.value for c in COMPLEXITY_CODES}
    assert sorted(injection + complexity) == list(FIREWALL.inspect(arguments))


def test_results_are_deterministic_and_sorted() -> None:
    arguments = {"b": "$(id)", "a": "../x", "c": "http://127.0.0.1"}
    first = ToolFirewall(POLICY.config.tool_firewall).inspect(arguments)
    second = ToolFirewall(POLICY.config.tool_firewall).inspect(dict(reversed(arguments.items())))
    assert first == second == tuple(sorted(first))


def test_compiled_once_per_policy_version() -> None:
    assert firewall_for(POLICY) is FIREWALL


def test_non_string_scalars_are_ignored() -> None:
    assert FIREWALL.inspect({"a": 1, "b": 2.5, "c": True, "d": None}) == ()


# --------------------------------------------------------------------------- policy


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("  blocked_key_pattern: '^\\$'", "  blocked_key_pattern: '('"),
        ("  blocked_key_pattern: '^\\$'", "  blocked_key_pattern: 'x*'"),
        ("[0.0.0.0/8, ", "[0.0.0.0/33, "),
        ("    - {code: SQL_INJECTION, ", "    - {code: NOT_A_CODE, "),
    ],
)
def test_malformed_firewall_policy_is_rejected(tmp_path: Path, old: str, new: str) -> None:
    text = POLICY_PATH.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "policy.yaml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(PolicyLoadError):
        load_policy(path)
