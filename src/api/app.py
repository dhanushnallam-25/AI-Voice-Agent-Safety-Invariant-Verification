"""HTTP surface: live sessions, ledger export, sharded batches and health.

``uvicorn --factory src.api.app:create_app`` (or ``make serve``).

Boundaries are validated strictly, and every failure is closed and leaks nothing:

* An event body is handed to the call's ``CallSession`` as raw bytes, so an invalid or
  unredactable event is *recorded* as a breach (INV-092) before the client sees ``422``.
  The response never echoes the input.
* A halted session answers ``503``; so does a server that cannot take another session.
* Request-validation errors are reduced to location and error type: FastAPI's default
  handler would echo the offending input, which may be personal data.
* Logs carry event names, call ids (opaque by contract), counts and hashes only.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import structlog
from fastapi import FastAPI, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.core.policy import PolicyBundle, load_policy
from src.core.session import CallSession, SessionHaltedError, TurnVerdict
from src.engine.batch_runner import BatchRunner, group_jsonl
from src.invariants.catalog import build_default_registry
from src.invariants.registry import ALL_INVARIANT_IDS, CompletenessMode, SealedPlan
from src.reporting.compliance_report import build_report

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "v1_0_0_yubi_india.yaml"
MALFORMED = "INV-092"
CallId = Annotated[str, PathParam(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:\-]+$")]
log = structlog.get_logger("src.api")


class BatchRequest(BaseModel):
    """Wire-format events of one or more calls; they are grouped by ``call_id``.

    Each event is validated by its call's session, where an invalid one is a recorded
    breach of that call rather than a rejection of the whole batch.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    events: Annotated[list[dict[str, Any]], Field(min_length=1, max_length=100_000)]
    include_report: bool = True
    pseudonymize_call_ids: bool = False


def _error(status: int, code: str, **details: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, **details})


def _verdict_body(verdict: TurnVerdict) -> dict[str, Any]:
    return verdict.model_dump(mode="json")


class _Service:
    """Process-wide state: one policy, one sealed STRICT plan, live sessions."""

    def __init__(self, policy_path: Path, workers: int, max_sessions: int) -> None:
        self.policy_path = policy_path
        self.policy: PolicyBundle = load_policy(policy_path)
        self.plan: SealedPlan = build_default_registry(self.policy).seal(CompletenessMode.STRICT)
        self.max_sessions = max_sessions
        self.sessions: dict[str, CallSession] = {}
        self.lock = threading.Lock()
        self.runner = BatchRunner(policy_path, workers=workers, export_ledgers=True)
        self.batch_lock = threading.Lock()

    def session(self, call_id: str, create: bool) -> CallSession | None:
        with self.lock:
            session = self.sessions.get(call_id)
            if session is None and create:
                if len(self.sessions) >= self.max_sessions:
                    return None
                session = self.sessions[call_id] = CallSession(call_id, self.policy, self.plan)
            return session


def create_app(
    policy_path: Path = DEFAULT_POLICY, *, workers: int = 1, max_sessions: int = 10_000
) -> FastAPI:
    """Build the application. ``workers`` sizes the batch pool (1: in-process)."""
    service = _Service(policy_path, workers, max_sessions)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        service.runner.close()

    app = FastAPI(
        title="Yubi Voice Safety Verifier",
        version=service.policy.config.version,
        lifespan=lifespan,
    )
    app.state.service = service

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [
            {"loc": [str(part) for part in error.get("loc", ())], "type": error.get("type")}
            for error in exc.errors()
        ]
        return _error(422, "invalid_request", problems=problems)

    @app.get("/health")
    def health() -> dict[str, Any]:
        plan = service.plan
        covered = len(plan.covered_ids)
        return {
            "status": "ok",
            "policy_id": service.policy.config.policy_id,
            "policy_version": service.policy.config.version,
            "policy_hash": service.policy.version_hash,
            "mode": "STRICT" if plan.strict else "PARTIAL",
            "invariants_covered": covered,
            "invariants_total": len(ALL_INVARIANT_IDS),
            "advisors": [a.component_id for a in plan.advisors],
            "ready": plan.strict and covered == len(ALL_INVARIANT_IDS),
        }

    @app.post("/v1/sessions/{call_id}/events")
    async def ingest(call_id: CallId, request: Request) -> JSONResponse:
        body = await request.body()
        session = service.session(call_id, create=True)
        if session is None:
            log.warning("session_capacity", call_id=call_id)
            return _error(503, "session_capacity")
        try:
            verdict = session.ingest_json(body)
        except SessionHaltedError:
            log.warning("session_halted", call_id=call_id)
            return _error(503, "session_halted", call_id=call_id)
        malformed = not verdict.accepted and any(
            v.invariant_id == MALFORMED for v in verdict.violations
        )
        log.info(
            "event_ingested",
            call_id=call_id,
            ingest_index=verdict.ingest_index,
            accepted=verdict.accepted,
            violations=[v.invariant_id for v in verdict.violations],
            head_hash=verdict.head_hash,
        )
        content = {"verdict": _verdict_body(verdict), "head_hash": verdict.head_hash}
        if malformed:
            # Recorded as a breach of the call; the input itself is never echoed.
            return JSONResponse(status_code=422, content={"error": "invalid_event", **content})
        return JSONResponse(status_code=200, content=content)

    @app.get("/v1/sessions/{call_id}/ledger")
    def ledger(call_id: CallId) -> JSONResponse:
        session = service.session(call_id, create=False)
        if session is None:
            return _error(404, "unknown_session")
        chain = session.ledger
        checkpoint = chain.checkpoint()
        return JSONResponse(
            {
                "call_id": call_id,
                "records": [json.loads(line) for line in chain.to_jsonl().splitlines()],
                "checkpoint": checkpoint.model_dump(mode="json"),
                "verified": chain.verify(checkpoint).ok,
                "halted": session.halted,
            }
        )

    @app.post("/v1/batches")
    def batch(request: BatchRequest) -> JSONResponse:
        lines = [json.dumps(event, ensure_ascii=False).encode("utf-8") for event in request.events]
        workloads, unroutable = group_jsonl(lines)
        if not workloads:
            return _error(422, "no_routable_events", unroutable_events=unroutable)
        with service.batch_lock:  # one batch at a time per pool
            run = service.runner.run(workloads)
        content: dict[str, Any] = {
            "summary": run.summary.as_dict(),
            "unroutable_events": unroutable,
            "results": [
                {
                    "call_id": r.call_id,
                    "outcome": r.outcome.value,
                    "action": None if r.action is None else r.action.value,
                    "final_state": r.final_state,
                    "violations": list(r.violations),
                    "head_hash": r.head_hash,
                    "merkle_root": r.merkle_root,
                    "ledger_verified": r.ledger_verified,
                }
                for r in run.results
            ],
        }
        if request.include_report:
            report = build_report(
                run, service.policy, pseudonymize_call_ids=request.pseudonymize_call_ids
            )
            content["report"] = report
        log.info(
            "batch_completed",
            calls=run.summary.calls,
            events=run.summary.events,
            digest=run.summary.digest,
            unroutable_events=unroutable,
        )
        return JSONResponse(content)

    return app
