# Yubi Voice Agent Safety & Invariant Verification

A deterministic, offline, neuro-symbolic verifier for autonomous financial voice-agent
calls (Yubi Engineering Campus Challenge, Problem 4).

**Status: Phase 7.** All 100 invariants are implemented and tested: INV-001..090, plus the
runtime integrity invariants INV-091..100. The plan seals in `STRICT` mode. Also built:
- the audit chain;
- the `CallSession` stream driver, with replay;
- PII redaction ahead of the audit log;
- the tool-argument firewall;
- a deterministic multi-process batch runner. Its summaries and ledgers are identical
  for any number of workers;
- a bounded semantic scorer advisor (`ADV-SEMANTIC`). It scores coercive pressure,
  credential solicitation, policy evasion and distress escalation from policy-declared
  lexical features, and can only raise the severity or remediation of an existing
  finding;
- a seeded traffic simulator and red-team suite (`make simulate`);
- a compliance report mapped to the policy's regulatory citations (JSON and Markdown);
- a FastAPI service (`make serve`).

Detection of meaning is by policy phrase lists: paraphrases outside them are missed.
Redaction covers only the policy PII patterns; see CLAUDE.md for what it does not catch.

Every call is expected to begin with a trusted `session.load_context` event carrying the
customer's ids, today's contact count and the product's rate and fees.

## Architectural flow

```
events -> validation -> PII redaction -> CallSession FSM -> symbolic + local semantic evaluators
       -> fail-closed verdict merge -> per-call SHA-256 audit chain -> daily report
```

See [CLAUDE.md](CLAUDE.md) for the binding rules, FSM and invariant taxonomy.

## Setup

Requires Python 3.12+ and GNU Make. Docker is optional.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
make install
make run                         # offline self-check, then a sharded demo batch
```

| Command | Purpose |
|---|---|
| `make test` | Unit and property tests |
| `make check` | Lint, strict type check, tests |
| `make benchmark` | Single-process latency and throughput, then `batch_100k_sharded` |
| `make simulate` | Red-team suite; exits 1 on any HARD bypass or false positive |
| `make serve` | HTTP service on `127.0.0.1:8000` (`HOST`, `PORT` override) |
| `make build` | Multi-stage Docker image; tests run during the build |
| `make lock` | Regenerate hash-pinned lock files (needs `uv`) |

Without Make (for example plain Windows):

```powershell
python -m pip install --require-hashes -r requirements-dev.lock
python -m pip install --no-deps -e .
python -m src
python -m pytest
```

`python -m src` accepts the following options:
- `--workers N` (default: all CPUs);
- either `--input events.jsonl` (wire-format events, grouped by `call_id`) or
  `--calls N` synthetic calls;
- `--export-ledgers FILE`;
- `--report-json FILE` and `--report-md FILE` for the compliance report, with
  `--pseudonymize` to replace call ids by keyed hashes.

Unless you pass `--no-parity`, it re-runs the batch in one process and checks that the
summary digests match. The benchmark accepts `--workers N`, `--sharded-calls N` and
`--skip-single`.

`python -m src.simulator` accepts `--seed N`, `--compliant N` (default 200),
`--rounds N`, `--workers N` and `--policy FILE`. It prints a JSON report: calls, false
positives, HARD bypasses, SOFT misses and attacks caught per category.

## Compliance report

Built from a batch run. Contents:
- violations by invariant, category, severity, remediation and final FSM state;
- violations and calls per regulatory reference, from each rule's `regulatory_basis`;
- every call's `head_hash` and `merkle_root`, the number of verified ledgers and the
  batch digest;
- a cross-check of each exported ledger: it is reloaded, verified and its VIOLATION
  records compared with the call's findings (`verified`, `mismatch`, `broken`).

It holds identifiers, counts and hashes only, never utterances or tool arguments. The
same run gives the same bytes for any worker count.

## HTTP API

`uvicorn --factory src.api.app:create_app` (or `make serve`).

| Endpoint | Behaviour |
|---|---|
| `GET /health` | Policy id, version and hash; `STRICT` readiness over all 100 invariants |
| `POST /v1/sessions/{call_id}/events` | One wire-format event; returns the `TurnVerdict` and `head_hash` |
| `GET /v1/sessions/{call_id}/ledger` | The call's ledger records, a checkpoint and whether it verifies |
| `POST /v1/batches` | `{"events": [...], "include_report": true, "pseudonymize_call_ids": false}`; returns the batch summary, per-call results and the report |

Failures are closed and never echo input:
- an invalid or unredactable event is recorded as an INV-092 breach and answers `422`;
- a halted session, or a server at its session limit, answers `503`;
- request-validation errors list only the location and error type.

Logs carry event names, call ids, counts and hashes only. Sessions live in memory: a
restart loses them, so persist the ledgers and checkpoints for anything you keep.

Docker: `make build`, then `docker run --rm --network none yubi-voice-safety:0.1.0`.
The build needs network access to fetch dependencies; the container does not.

## Layout

| Path | Contents |
|---|---|
| `policies/` | Versioned declarative rulesets |
| `src/core/` | Models, audit chain, policy schema, state reducer, `session.py` |
| `src/invariants/` | Base class, registry, rule modules and `catalog.py` |
| `src/engine/` | PII scanner and redaction; tool-argument firewall; sharded `batch_runner.py`; `semantic_scorer.py` |
| `src/api/` | FastAPI service (`app.py`) |
| `src/simulator/` | Seeded traffic generator, mutators, red-team scoring |
| `src/reporting/` | Benchmarks; compliance report |
| `tests/` | `unit/` (including the simulator, report and API tests), `invariants/` (Hypothesis) |
