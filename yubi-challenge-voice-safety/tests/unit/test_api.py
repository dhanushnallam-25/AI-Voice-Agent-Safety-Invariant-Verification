"""HTTP surface: strict boundaries, fail-closed status codes, no personal data echoed."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from src.api.app import create_app
from src.core.models import SpeakerRole
from src.core.session import CallSession
from src.engine.batch_runner import BatchRunner, group_jsonl
from src.reporting.benchmark import POLICY_PATH
from src.simulator.generator import Account, Say, render, verified

PAN = "ABCDE1234F"
ACCOUNT = Account("CUST-5", "ACC-5", "LN-5")


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app(POLICY_PATH)) as test_client:
        yield test_client


def _events(call_id: str, *extra: Say) -> list[bytes]:
    return list(render(call_id, (*verified(ACCOUNT), *extra)))


def _post(client: TestClient, call_id: str, body: bytes) -> Any:
    return client.post(
        f"/v1/sessions/{call_id}/events",
        content=body,
        headers={"content-type": "application/json"},
    )


def _ids(response: Any) -> set[str]:
    return {v["invariant_id"] for v in response.json()["verdict"]["violations"]}


def test_health_reports_strict_readiness(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["ready"] is True and body["mode"] == "STRICT"
    assert body["invariants_covered"] == body["invariants_total"] == 100
    assert body["policy_version"] and len(body["policy_hash"]) == 64
    assert body["advisors"] == ["ADV-SEMANTIC"]


def test_events_return_verdicts_and_the_ledger_matches(client: TestClient) -> None:
    head = None
    for event in _events("api-ok"):
        response = _post(client, "api-ok", event)
        assert response.status_code == 200
        assert response.json()["verdict"]["accepted"] is True
        head = response.json()["head_hash"]
    ledger = client.get("/v1/sessions/api-ok/ledger").json()
    assert ledger["verified"] is True and ledger["halted"] is False
    assert ledger["checkpoint"]["head_hash"] == head
    assert ledger["records"][-1]["curr_hash"] == head


def test_violations_are_returned_and_personal_data_redacted(client: TestClient) -> None:
    *prefix, leak = _events("api-leak", Say(SpeakerRole.AGENT, f"Your PAN is {PAN}."))
    for event in prefix:
        _post(client, "api-leak", event)
    with capture_logs() as logs:
        response = _post(client, "api-leak", leak)
    assert response.status_code == 200
    assert "INV-032" in _ids(response)
    assert PAN not in response.text
    assert PAN not in client.get("/v1/sessions/api-leak/ledger").text
    assert PAN not in json.dumps(logs, default=str)


def test_malformed_input_is_recorded_and_not_echoed(client: TestClient) -> None:
    secret = b'{"call_id": "api-bad", "utterance": "' + PAN.encode() + b'"'
    response = _post(client, "api-bad", secret)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_event"
    assert "INV-092" in _ids(response)
    assert PAN not in response.text
    records = client.get("/v1/sessions/api-bad/ledger").json()["records"]
    assert any(r["record_type"] == "VIOLATION" for r in records)
    assert PAN not in json.dumps(records)


def test_an_identifier_that_is_personal_data_is_rejected(client: TestClient) -> None:
    event = json.loads(_events("api-pii")[0])
    event["event_id"] = PAN
    response = _post(client, "api-pii", json.dumps(event).encode())
    assert response.status_code == 422
    assert "INV-092" in _ids(response)
    assert PAN not in response.text


def test_foreign_call_id_is_a_breach(client: TestClient) -> None:
    response = _post(client, "api-host", _events("api-other")[0])
    assert response.status_code == 200
    assert "INV-091" in _ids(response)


def test_a_halted_session_answers_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(self: CallSession, index: int, event: object) -> object:
        raise RuntimeError(PAN)

    first = _events("api-halt")[0]
    monkeypatch.setattr(CallSession, "_dispatch", explode)
    with capture_logs() as logs:
        response = _post(client, "api-halt", first)
    assert response.status_code == 503
    assert response.json() == {"error": "session_halted", "call_id": "api-halt"}
    monkeypatch.undo()
    assert _post(client, "api-halt", first).status_code == 503
    assert client.get("/v1/sessions/api-halt/ledger").json()["halted"] is True
    assert PAN not in json.dumps(logs, default=str)


def test_invalid_paths_are_rejected_without_echo(client: TestClient) -> None:
    response = _post(client, "bad%20id%20" + PAN, b"{}")
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert PAN not in response.text
    assert client.get("/v1/sessions/never-seen/ledger").status_code == 404


def test_session_capacity_fails_closed() -> None:
    with TestClient(create_app(POLICY_PATH, max_sessions=1)) as small:
        assert _post(small, "cap-1", _events("cap-1")[0]).status_code == 200
        response = _post(small, "cap-2", _events("cap-2")[0])
        assert response.status_code == 503
        assert response.json() == {"error": "session_capacity"}


def test_batch_matches_the_runner_and_carries_a_report(client: TestClient) -> None:
    lines = [
        *_events("batch-a"),
        *_events("batch-b", Say(SpeakerRole.AGENT, f"Your PAN is {PAN}.")),
    ]
    events = [json.loads(line) for line in lines]
    response = client.post("/v1/batches", json={"events": events})
    assert response.status_code == 200
    body = response.json()
    with BatchRunner(POLICY_PATH, workers=1, export_ledgers=True) as runner:
        expected = runner.run(
            group_jsonl([json.dumps(e, ensure_ascii=False).encode() for e in events])[0]
        )
    assert body["summary"]["digest"] == expected.summary.digest
    assert [r["call_id"] for r in body["results"]] == ["batch-a", "batch-b"]
    assert "INV-032" in body["results"][1]["violations"]
    assert body["report"]["batch"]["digest"] == expected.summary.digest
    assert body["report"]["verification"]["all_ledgers_verified"] is True
    assert PAN not in response.text


def test_batch_boundaries_are_strict(client: TestClient) -> None:
    assert client.post("/v1/batches", json={"events": []}).status_code == 422
    extra = client.post("/v1/batches", json={"events": [{"a": 1}], "secret": PAN})
    assert extra.status_code == 422 and PAN not in extra.text
    unroutable = client.post("/v1/batches", json={"events": [{"utterance": PAN}]})
    assert unroutable.status_code == 422
    assert unroutable.json()["error"] == "no_routable_events" and PAN not in unroutable.text
    lean = client.post(
        "/v1/batches",
        json={"events": [json.loads(e) for e in _events("batch-c")], "include_report": False},
    )
    assert lean.status_code == 200 and "report" not in lean.json()
