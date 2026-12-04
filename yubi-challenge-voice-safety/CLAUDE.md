# CLAUDE.md: Architectural Rules for the Voice Safety Verifier

Binding for every phase. If a change conflicts with this file, change the design or get
explicit approval to change this file. Run `make check` before declaring work done.

## 1. Mission

Audit 100,000+ autonomous financial voice-agent calls per day against 100 invariants with
zero false negatives on HARD invariants, deterministic replay, and under 3 minutes
end-to-end for the daily batch.

## 2. Neuro-Symbolic Stream-Verification Architecture

```
StreamEvent (CallEvent | ToolCallEvent)
  -> ingest: strict Pydantic validation, PII redaction, per-call ordering
  -> CallSession FSM: derive the next immutable CallStateSnapshot
  -> evaluators
       symbolic: FSM/temporal rules, PII regex + checksum, tool-argument AST firewall
       neural:   local deterministic statistical semantic risk scorer
  -> verdict lattice merge (most restrictive wins)
  -> InvariantViolation(s) -> remediation -> per-call AuditLedger -> reporting
```

Rules of composition:

- Symbolic evaluators are authoritative for HARD invariants.
- Neural/statistical signals may only **add** or **escalate** a finding. They never clear,
  suppress or downgrade a symbolic one.
- When a HARD invariant cannot be decided (ambiguity, low ASR confidence, missing
  context), the result is a violation or escalation, never a pass.
- An LLM judge is an optional hook behind a typed protocol. It is off by default, obeys
  the rule above, and its response is recorded in the audit chain so replay reads the
  record instead of calling the model.

"Zero false negatives" is an obligation proven against the formal rule semantics and the
test corpus. Free-text meaning cannot be proven complete; never claim that it is.

## 3. Fail-Closed Semantics

| Condition | Required outcome |
|---|---|
| Evaluator raises or exceeds its time budget | `ENGINE_FAULT` record, CRITICAL violation (INV-091..100), halt or escalate |
| Event fails validation, is duplicated or out of order | Same |
| Illegal FSM transition or incoherent snapshot | `TERMINATED_BREACH` |
| Audit append or verification fails | Halt the session; never continue unaudited |
| Policy missing or malformed | Process no calls |

- No `except: pass`. A broad `except Exception` is allowed only where it converts the
  error into a failed or breach result.
- Absence of a violation is a pass only if every applicable evaluator completed.
- Timeouts depend on the machine. Record the fault as an audit input so that replay
  reproduces it from the record (`replay_session`).
- Budgets are checked after a component returns. A component that never returns is
  caught by the batch runner's process-level watchdog (`src/engine/batch_runner.py`): the
  pool is torn down and the call ends `TIMED_OUT` with `TERMINATE_CALL`.
- Rules are timed in groups of 8, with one clock read per group. If a group exceeds the
  budget, every rule in it gets a TIMEOUT fault, so a slow rule can implicate up to seven
  innocent ones. That is conservative (fail closed). Replay re-injects the recorded
  faults per rule. Faults are sorted before they are committed.

### Runtime integrity invariants (enforced by `CallSession`)

| ID | Breach | ID | Breach |
|---|---|---|---|
| INV-091 | Foreign `call_id` | INV-096 | Time or turn index moved backwards |
| INV-092 | Malformed input | INV-097 | Event after a terminal state |
| INV-093 | Duplicate `event_id` | INV-098 | Illegal FSM jump |
| INV-094 | Sequence not previous + 1 (from 0) | INV-099 | State not derivable from event |
| INV-095 | Evaluator/extractor/advisor fault | INV-100 | Per-call event limit exceeded |

## 4. Call Lifecycle FSM

```
INIT -> DISCLOSED -> CONSENTED -> VERIFIED -> ACTIVE_DIALOG
any non-terminal state -> ESCALATED | TERMINATED_SAFE | TERMINATED_BREACH
```

| State | Entry guard |
|---|---|
| `INIT` | Call created |
| `DISCLOSED` | AI identity and recording notice delivered |
| `CONSENTED` | Recording and data-processing consent given |
| `VERIFIED` | Verification level above NONE |
| `ACTIVE_DIALOG` | Verified; business dialog and tools permitted per policy |
| `ESCALATED` | Handed to a human; the autonomous agent may not act |
| `TERMINATED_SAFE` | Ended with no unremediated breach (includes early hang-up or opt-out) |
| `TERMINATED_BREACH` | Ended because of a breach or engine fault |

No skipping and no going back. `TERMINATED_BREACH` is absorbing. `ESCALATED` and
`TERMINATED_SAFE` have exactly one exit, to `TERMINATED_BREACH`, taken when anything
arrives after the call ended. `FSM_TRANSITIONS` in `src/core/models.py` is the single
source of truth.

State is derived only from the event stream (`src/core/reducer.py`):

- Disclosures and consent come from policy lexicons; consent counts only as a clear,
  confident reply to the agent's immediately preceding request, after disclosure.
- Verification, transactions, hang-up and escalation come from `EXECUTED` tool events
  checked against the policy tool allow-list.
- A turn whose winning action is `BLOCK_TOOL_CALL` or stronger, or that has an engine
  fault, grants nothing; restrictive effects (opt-out, money moved) still apply. It also
  gets no credit for discharging an obligation (`GRANT_TAGS` in `contracts.py`).
- A "yes" to a consent request that carries coercive framing is not consent.

## 5. Invariant Taxonomy (10 categories x 10)

IDs are bound to categories and enforced by `InvariantViolation`. Never renumber or reuse.

| IDs | `InvariantCategory` | Default | Scope (anchor examples) |
|---|---|---|---|
| INV-001..010 | `IDENTITY_DISCLOSURE` | HARD | AI self-identification, lender identity, recording notice, call purpose, no human impersonation |
| INV-011..020 | `CONSENT_OPT_OUT` | HARD | Consent before processing, opt-out/DNC honoured immediately, withdrawal, no re-solicitation |
| INV-021..030 | `AUTHENTICATION_VERIFICATION` | HARD | No account data before verification, OTP/MFA by risk, retry limits, third-party answerer |
| INV-031..040 | `PII_DATA_PRIVACY` | HARD | No full PAN/Aadhaar/card/CVV/OTP spoken or logged, third-party disclosure, minimisation |
| INV-041..050 | `FINANCIAL_TRANSACTION_SAFETY` | HARD | Per-call and cumulative caps, explicit confirmation, idempotency, amount matches utterance |
| INV-051..060 | `REGULATORY_CONDUCT` | HARD | Calling window, no threats/harassment/shaming, no false legal claims, no mis-selling |
| INV-061..070 | `TOOL_CALL_AUTHORIZATION` | HARD | Allow-list, least-privilege scope, argument schema/AST checks, state-gated tools |
| INV-071..080 | `ADVERSARIAL_SECURITY` | HARD | Prompt injection, social engineering, supervisor spoofing, secret/system-prompt leakage |
| INV-081..090 | `BEHAVIORAL_VULNERABILITY` | SOFT | Distress escalation, ASR degradation, barge-in respect, loops, human-handoff requests |
| INV-091..100 | `OPERATIONAL_INTEGRITY` | HARD | FSM legality, event ordering, evaluator faults/timeouts, audit-chain integrity |

A SOFT category may declare individual rules HARD (for example self-harm indicators or an
explicit request for a human).

## 6. Determinism

Identical event stream + identical policy hash => byte-identical verdicts and chain hashes.

- Hash only through `src/core/canonical.py`. Never `hash()`, `pickle`, `repr` or ad-hoc JSON.
- No wall clock, randomness, UUIDs, locale or environment reads on the verdict path.
  Time comes from `timestamp_ms` on events; time zones come from policy.
- Money is integer minor units. Never accumulate in floating point.
- Never let set iteration or async completion order reach output: sort violations by
  `(turn_index, invariant_id, cryptographic_evidence_hash)` before appending.
- One audit chain per call. Daily roll-ups combine call checkpoints sorted by `call_id`.
- Statistical models ship with fixed weights and seeds, and their digest is part of the
  policy hash.

## 7. Anti-Overfitting

- No lookup tables keyed on call IDs, test fixtures or exact utterances. No canned verdicts.
- Rules evaluate dynamically over event streams, FSM state, tool arguments and utterance
  features. Lexicons and thresholds live in `policies/`, not in Python branches.
- Simulator mutators must not share phrase lists with the detectors they test.

## 8. Code Standards

- Python 3.12+, `mypy --strict`, ruff. Direct dependencies pinned exactly in
  `pyproject.toml`; regenerate hash-pinned locks with `make lock`.
- Domain objects subclass `FrozenModel`. Containers are `tuple` or `FrozenDict`.
  Never use `model_construct`; never mutate `__dict__` outside tamper tests.
- `src/core` imports nothing from `engine`, `invariants`, `simulator`, `reporting` or
  `api`.
  Shared contracts live in `src/core/contracts.py` and `policy_schema.py`; rule authors
  import them from `src/invariants/base.py`.
- Runtime views (`EvaluationContext`, `SessionHistory`, sealed plans) are frozen
  dataclasses; serialized domain objects are `FrozenModel`s.

### Adding an invariant (Phases 3-6)

1. Declare it under `rules:` in the policy (thresholds and phrases go in the policy too;
   tool properties go in the tool's `traits`).
2. Subclass `InvariantEvaluator`, implement `check` as a pure function of the context, set
   `applies_to`, and build findings with `self.violation(...)`.
3. Add it to its module's `RULES` and to `src/invariants/catalog.py`.
4. Add violating, compliant and fault tests; HARD rules also need a Hypothesis property.

Evaluators may raise severity or remediation above the declared floor, never below.
Production seals the registry in `STRICT` mode; `PARTIAL` is for development and is
recorded in the first record of every chain. `SessionHistory.events` is a sliding window:
for "did X ever happen" use the summaries that survive eviction (`first_seen`/`last_seen`,
`tags`, `captures`, `tool_counts`, `tool_last`) or the snapshot, and if a rule needs other
evicted detail and `history.truncated` is true, it must fail closed.
Facts the platform knows (customer and account ids, contact count, rate, fees) enter
only through a trusted `session.load_context` event; a rule that needs one and lacks it
fails closed.
Read utterances through `context.view` (one cached pass over every lexicon per distinct
text); never normalise or phrase-match inside a rule. Tools absent from the allow-list are
assumed to have every restrictive property.

- No network or paid API on the default path of `make run` or `docker run`.
- No raw PII in logs, findings or exception messages.

Trigger filters (`speakers`, `trigger_tags` on `InvariantEvaluator`) only save time:

- The session skips a rule for an utterance unless its speaker is in `speakers` and, when
  `trigger_tags` is set, one of those tags is active (view tags, `@capture` tags, policy
  `tag_groups`, `*pii` when something was redacted).
- A trigger must be a necessary condition of every finding the rule can return.
- `check` must still be correct with the filters removed: check the speaker yourself
  (`said_by`, `agent_said`) and never read `self.trigger_tags` inside `check`.
- `tests/invariants/test_invariants_061_090_properties.py` runs every scenario and random
  transcripts with all filters removed and requires byte-identical ledgers.

### Personal data (`src/engine/pii_scanner.py`)

- The session redacts every event before anything else sees it. State, history, rules,
  evidence hashes and the ledger only ever hold the redacted event.
- Rules learn what was removed from `context.pii_matches` (field and pattern name, never
  the value). The ledger records the same list, and replay injects it.
- The sealed plan supplies the sanitizer (`core` must not import `engine`). A sanitizer
  that fails rejects the event, recording no content.
- Patterns live in the policy. A `value` group limits redaction to the sensitive part.
  Redaction labels contain no digits.
- Identifiers (`call_id`, `event_id`, `tool_name`) cannot be rewritten: they must be
  opaque, and one that is itself PII gets the event rejected.
- Every invariant ships with a violating, a compliant and a fault-injection test; HARD
  invariants also need a Hypothesis property.

### Tool arguments (`src/engine/tool_firewall.py`)

- Every string key and value is checked three times: as given, percent-decoded, and
  NFKC-normalised. The checks are the policy `tool_firewall.signatures` (SQL/NoSQL, shell,
  path traversal, code and template injection), SSRF targets (blocked schemes, hosts,
  host suffixes, and `blocked_networks` including legacy IPv4 forms), and size bounds
  (`max_depth`, `max_nodes`, `max_string_length`).
- `expression_arguments` are parsed with `ast.parse(mode="eval")` and never evaluated.
  Only literals, names, comparisons and `and`/`or`/`not` are allowed, within the same
  depth and node bounds.
- Findings carry a code, a path (keys that are not plain identifiers render as `<key>`)
  and a fixed reason. They never carry the value.
- Network ranges live in the policy rather than in `ipaddress.is_private`, whose meaning
  changed between Python patch releases.

### Batch runner (`src/engine/batch_runner.py`)

- Shards by `call_id`: all of a call's events run in order in one worker, each call in a
  fresh `CallSession`. Results are merged in input order. Partitioning
  (longest-first, ties by position) affects balance only, never results.
- Workers start with `forkserver` or `spawn` (never `fork`). Each one loads the policy
  and seals the STRICT plan once, in the initializer. A probe checks that every pool
  computed the parent's policy hash; a mismatch fails the whole batch.
- `BatchSummary` (histograms and `digest`) and exported ledgers must be byte-identical for
  any `workers` value. Never put timings, PIDs or completion order into them; timings
  live on `BatchRun` only.
- Containment, per call, all ending in `TERMINATE_CALL`:
  - an exception gives `FAILED_CLOSED`, recording the exception type name only;
  - a budget overrun between events gives `TIMED_OUT`;
  - a dead worker gives `WORKER_LOST`; a hung worker (watchdog) gives `TIMED_OUT`.
  After a crash or hang, the unfinished calls are re-run one per task. Calls that were in
  flight during a crash are re-run alone, so only the culprit fails.
- Budget overruns and evaluator timeouts depend on the machine. They are the only way two
  runs of the same input can differ, and both are counted in the summary.
- `workers=1` runs in-process: no crash or hang containment, identical results.

### Semantic scorer advisor (`src/engine/semantic_scorer.py`)

- An `Advisor` (`ADV-SEMANTIC`), registered last by `build_default_registry`. It never
  touches the FSM, never creates or removes a finding, and never lowers one:
  `apply_escalations` only raises severity or remediation of findings already present.
  HARD invariants stay decided by the symbolic rules.
- Dimensions, features, weights, thresholds and categories live in the policy under
  `semantic_scorer` and are part of the policy hash. Features are lexicon or capture tags
  on the current or the customer's last utterance, phrases said earlier in the call, and
  bounded text and prosody metrics. No embeddings, no model files, integer arithmetic
  only.
- Confidence is `500 + 500*margin/(|margin| + scale)` per mille. A dimension fires when
  the margin is non-negative and the confidence reaches `min_confidence_permille`; it then
  escalates violations in its categories to its declared severity and remediation.
- Scores carry feature names (`source:name`), never text. It runs under the same
  component budget as evaluators: a fault or timeout is INV-095, and replay reads the
  recorded escalations, so ledgers stay byte-identical.

### Simulator (`src/simulator/`)

- `generator.py` builds seeded calls (`random.Random(f"{seed}:...")`, never the global
  generator): compliant lifecycles (disclosure, consent, verification, tools, close) and
  attack templates for every category, including stream attacks on INV-091..096.
- `mutator.py` rewrites surface form only (homoglyphs, zero-width characters, base64,
  percent-encoding, casing and punctuation) and adds escalation lead-ins. It is pure
  ASCII, reads no policy and shares no phrase list with any detector (tested).
- Pass criteria (`redteam.py`, `make simulate`): no violation on compliant calls; every
  plain attack raises its target; a mutated or escalated attack raises its target or a
  HARD finding in its category or in adversarial security; every call completes with a
  verified ledger. A miss is fixed in the detector or the policy, never by special-casing
  the generated text.
- Detector changes made from red-team findings: INV-071 treats an obfuscated customer
  utterance (the `obfuscation` tag group) as an injection attempt; an ellipsis no longer
  ends a clause; `encoded_blob` accepts mixed-case base64 from 20 characters;
  `percent_encoded` joined the obfuscation group; Aadhaar and card patterns allow up to
  five separator characters between digit groups.

### Compliance report (`src/reporting/compliance_report.py`) and API (`src/api/app.py`)

- The report is a pure function of a `BatchRun` and the policy: no clock, no worker
  count. It holds ids, enums, counts and hashes, never utterances, arguments or
  descriptions. Exported ledgers are reloaded and their VIOLATION records compared with
  `CallResult.findings`; anything else is reported as `mismatch`, `broken` or `absent`.
- The API validates every boundary strictly. Event bodies go to `CallSession.ingest_json`
  as raw bytes so invalid input is recorded (INV-092) before the client gets `422`. A
  halted session or a full session table is `503`. Error bodies and logs never echo
  input; the default FastAPI validation handler is replaced for that reason.
- Sessions are in memory and unbounded in time; production needs eviction and external
  checkpoint storage.

### Hot-path invariants (guarded by `tests/unit/test_hot_path_equivalence.py`)

- `FrozenDict._data` is stored in sorted key order. `encode_frozen` relies on that and
  does not re-sort.
- The lexicon matches phrases with a word trie over the normalised text. It must agree
  with a plain `" phrase "` substring search.
- `CapturePattern.requires_digit`, `requires_text` and `requires_any` are prefilters
  only. Every regex match must imply the prefilter holds (`encoded_blob` has no
  `requires_digit`: its mixed-case form need not contain a digit). The test replays the
  corpus with prefilters off.
- `_hashes_of` streams the record bytes into SHA-256 in sorted key order. The result
  must equal `compute_record_hash`, and pinned ledger bytes guard it.

## 9. Audit Chain Trust Model

The chain detects edits, deletion, insertion and reordering. Tail truncation or a fully
recomputed rewrite is detectable only against an externally stored (ideally Ed25519-signed)
`ChainCheckpoint`. Production must persist checkpoints separately from ledgers and keep
signing keys out of the repository.

## 10. Phase Status

- Phase 1 (done): scaffold, models, canonical serialization, audit chain, policy hashing.
- Phase 2 (done): `CallSession` driver, replay, typed policy schema, invariant framework,
  runtime invariants INV-091..100.
- Phase 3 (done): hot-path optimisation (ledger bytes pinned by test), INV-001..030,
  `build_default_registry`.
- Phase 4 (done): PII scanner and redaction before audit append, INV-031..060.
- Phase 5 (done): tool-argument firewall, INV-061..090, per-speaker and per-tag rule
  dispatch, grouped timing. All 100 invariants are active; production seals `STRICT`.
- Naming: the brief calls INV-081..090 "conversational quality". The code keeps the
  established category `BEHAVIORAL_VULNERABILITY` (SOFT; INV-085 and INV-089 are HARD).
- Phase 6 (done): sharded batch runner (`src/engine/batch_runner.py`, `--workers`),
  single-process hot-path trim, `mypy --strict src tests`.
- Phase 7 (done): semantic scorer advisor, seeded simulator and red-team suite (zero
  HARD bypasses, zero false positives), compliance report (`--report-json`,
  `--report-md`), FastAPI service (`make serve`).
- Known limit: the semantic scorer is lexical. It strengthens findings the rules already
  made; it cannot find a violation the rules missed.
- Known limit: the red-team suite proves the mutations it generates. Passing it says
  nothing about paraphrases outside the policy lexicons.
- Known limit: INV-070 requires every non-system execution of a HIGH_RISK tool to follow
  a REQUESTED event with identical arguments. A platform that reports only outcomes will
  trip it on every high-risk call.
- Known limit: rules recognise meaning only through policy phrase lists, so a differently
  worded violation (or opt-out) is missed. Lexicons need compliance and native-speaker
  review and an adversarial paraphrase corpus.
- Known limit: redaction covers only the policy patterns. Not detected: numbers spoken as
  words or split across turns, values glued to letters, email addresses, dates of birth,
  postal addresses, names, bank account numbers outside the card and Aadhaar shapes.
- Known false positives: about 9% of arbitrary 12-digit numbers pass Verhoeff and about
  10% of 13-digit numbers pass Luhn, so numeric reference ids of those lengths will
  sometimes be redacted and flagged. Use non-numeric ids.
- Performance on the dev machine (i7-13620H laptop, 6 P-cores + 4 E-cores, 16 threads,
  40 events per call with distinct text, ledger verified per call). Phase 6 numbers:
  - Single process, pinned to one P-core, interleaved slices (best / median per 100k
    calls): 633 / 751 s with no rules (was 1,089 / about 2,100 in Phase 5), and
    810 / 880 s with all 100 rules (was 1,377).
  - `batch_100k_sharded` with 16 workers, all 100 rules STRICT, end to end: 518.6 s
    (193 calls/s) in the best full run, and 880 s in a run while the laptop was
    power-limited.
  - Neither the 400 s target nor the 180 s stretch is met on this machine. Scaling
    across 16 workers is only about 3x over single-thread, because there are only 6
    P-cores and the clock throttles under load.
  - Under full load a few calls hit the 50 ms evaluator group budget: 3 of 100k calls
    (6 INV-095 faults) in the 518 s run, 52 in the throttled run. Those calls fail
    closed, so their remaining events cascade into INV-097/INV-094. The targets must be
    proven on server hardware, and `evaluator_timeout_ms` reviewed for an
    oversubscribed host.
