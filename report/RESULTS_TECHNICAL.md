# Results — Technical Report

*Tables, method and reproducibility commands behind [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md). The recorded result is the chart below. Earlier runs are in [Limitations](#limitations), not in the headline.*

![Accuracy against cost](../figures/pareto.svg)

**C3 wins.** Recorded pass^1 is **0.789 < 0.798 < 0.807 < 0.868** (90, 91, 92 and 99 of 114). Same model, same 114 tasks, database grading only. C3 is the full system: supervisor, specialist agents, verifier and guardrails. It costs **$0.093** a conversation and a typical run takes **34 s**. The approval gate stopped **160 of 160** proposed writes.

![What each added layer changed](../figures/tradeoff.svg)

![What the winning system checked](../figures/controls.svg)

---

## Contents

- [Benchmark, models and grading](#benchmark-models-and-grading)
- [The configurations](#the-configurations)
- [Measurement methodology](#measurement-methodology)
- [Generated results](#generated-results)
- [Per-configuration analysis](#per-configuration-analysis)
- [Design iteration after v2: turn replay](#design-iteration-after-v2-turn-replay)
- [Safety and control](#safety-and-control)
- [Observability](#observability)
- [Statistical treatment](#statistical-treatment)
- [Running the system](#running-the-system)
- [Reproducing every number](#reproducing-every-number)
- [Limitations](#limitations)

---

## Benchmark, models and grading

| | |
|---|---|
| **Benchmark** | τ-bench `v1.0.1` (commit `fc0055d`), retail domain, all **114 tasks**, pinned as a git submodule at `benchmarks/tau2-bench` |
| **Grading** | τ's environment check alone (`EvaluationType.ENV`): the conversation's writes are replayed against a fresh database and the final state is compared with the ground truth's. No LLM judge. τ's natural-language assertions are not scored |
| **Agent model** | `gpt-5.4` on the `openai` backend, reasoning off, for every agent; triage alone on the `cheap` tier, `gpt-5.4-mini` |
| **Simulated customer** | τ's own user simulator on `gpt-5.4`, identical for every config |
| **Trials** | one per task per config (pass^1). The pass^4 sweep was cut by budget |
| **Cost** | calculated per call from list prices in `.env`, since OpenAI returns none; includes the simulated customer |

Every row of every table uses the same backend and models, so the rows form an ablation rather than a model comparison.

---

## The configurations

Each config adds one thing to the one before it.

| Config | What it is | Code |
|---|---|---|
| **C0** | τ-bench's own single ReAct agent: every tool, the whole policy in its prompt. The headline baseline | `agents/react_baseline.py` |
| **C0-MCP** | C0 with its tools reached over MCP; the model's requests are byte-identical to C0's. A control, not a results row | `agents/action_agent.py` |
| **C1** | Tools over MCP; the policy behind a knowledge agent and its own MCP server, reached through a `consult_policy` tool | `agents/knowledge_agent.py`, `mcp_servers/policy_knowledge/` |
| **C2** | C1's agents behind a triage agent and a supervisor, as a LangGraph graph, with per-conversation tool scoping and the approval gate | `graph/support_graph.py`, `agents/supervised_support_agent.py` |
| **C3** | C2 plus a verifier on every write, ingress screening, tool-output quarantine and an egress PII check | `agents/verifier_agent.py`, `guardrails/` |

The headline rows are C0, C1, C2 and C3.

---

## Measurement methodology

### The harness

`eval/harness.py` runs each config through τ's own orchestrator, simulator and grader. Every trial writes one JSONL record to `eval/results/<run>.jsonl` (task, terminal state, pass, tokens, cost, wall-clock seconds, component traces) and its conversation to a compressed trajectory file. A rerun resumes from the file: finished trials are skipped and `ERROR` trials retried, which is how C1's 13 trials that hit exhausted OpenAI credits on 1 November were completed on 6 November.

### Terminal states

Every trial ends in exactly one of `RESOLVED`, `FAILED`, `ESCALATED` (transferred to a human), `TURN_LIMIT` or `ERROR`. pass^1 is decided by the database check alone, so an escalated conversation scores only if the database is right anyway.

### Ground-truth-derived component metrics

No metric uses a hand-labelled dataset. Intent labels for triage come from each task's ground-truth writes (`eval/derived_datasets/intent_labels.py`); the gate's write labels come from τ's own tool tags (`eval/derived_datasets/gate_labels.py`). Retrieval recall@k is deliberately not reported, because it would need hand-labelled question-to-clause pairs; the knowledge agent is judged by the ablation instead.

### Tables are generated, never typed

`make results` (`eval/results_report.py`) regenerates the tables below and the README's table from the JSONL: pass^1 with 95% Wilson intervals, exact McNemar tests against C0 on paired tasks, escalation, cost and latency.

---

## Generated results

Regenerate from `eval/results/*.jsonl` with `make results`; do not hand-edit.

<!-- generated-results:start -->
| Config | Description | pass^1 | pass^4 | Escalation % | Mean turns | Tool acc. | Tokens in/out (agent) | $/task | p50/p95 |
|---|---|---|---|---|---|---|---|---|---|
| C0 | Single ReAct agent, policy in prompt | 0.789 | — | 3.5% | 11.9 | 0.815 | 6,537,956 / 104,968 | $0.068 | 24s / 41s |
| C1 | + tools over MCP, general rules in prompt, hybrid-RAG knowledge agent for the rest | 0.798 | — | 3.5% | 10.2 | 0.764 | 7,277,740 / 193,676 | $0.098 | 37s / 78s |
| C2 | + supervisor/specialist split | 0.807 | — | 4.4% | 10.6 | 0.805 | 5,126,877 / 202,017 | $0.109 | 38s / 71s |
| C3 | + verifier on every write, three guardrail layers | 0.868 | — | 5.3% | 10.1 | 0.834 | 5,356,582 / 166,390 | $0.093 | 34s / 89s |

Model backend used for this table: **openai**. pass^k is scored on DB state alone. p50/p95 are whole-conversation seconds, including the user simulator.

**Full runs**

| Run | Tasks | Trials | pass^1 | Trial std | Terminal states | Total $ | Agent $ | $/resolved | Cost reported | Models | Benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0-MCP-openai-full-t1 | 114 | 114 | 0.693 | — | ESCALATED 4, FAILED 34, RESOLVED 76 | $7.860 | $6.054 | $0.099 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C0-openai-full-t1 | 114 | 114 | 0.789 | — | ESCALATED 4, FAILED 23, RESOLVED 87 | $7.702 | $5.719 | $0.086 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C1-openai-full-t1 | 114 | 114 | 0.798 | — | ESCALATED 4, FAILED 22, RESOLVED 88 | $11.186 | $9.653 | $0.123 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C2-openai-full-t1 | 114 | 114 | 0.807 | — | ESCALATED 5, FAILED 21, RESOLVED 88 | $12.371 | $10.772 | $0.134 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C3-openai-full-t1 | 114 | 114 | 0.868 | — | ESCALATED 6, FAILED 13, RESOLVED 95 | $10.623 | $9.209 | $0.107 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |

**First design of C1 and C2 (superseded, kept as measured, excluded from the headline)**

| Run | Tasks | Trials | pass^1 | Trial std | Terminal states | Total $ | Agent $ | $/resolved | Cost reported | Models | Benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|
| design_v1/C1-openai-full-t1 | 114 | 114 | 0.798 | — | ESCALATED 4, FAILED 22, RESOLVED 88 | $11.186 | $9.653 | $0.123 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| design_v1/C2-openai-full-t1 | 114 | 114 | 0.544 | — | ESCALATED 12, FAILED 44, RESOLVED 58 | $10.843 | $9.225 | $0.175 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |

**Smoke runs (not comparable: a sample, excluded from the headline)**

| Run | Tasks | Trials | pass^1 | Trial std | Terminal states | Total $ | Agent $ | $/resolved | Cost reported | Models | Benchmark |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0-MCP-openai-smoke10-t1 | 10 | 10 | 0.600 | — | FAILED 4, RESOLVED 6 | $0.561 | $0.432 | $0.093 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C0-openai-gpt-4o-mini-smoke10-t1 | 10 | 10 | 0.200 | — | FAILED 7, RESOLVED 2, TURN_LIMIT 1 | $0.145 | $0.118 | $0.072 | 100.0% | openai: gpt-4o-mini, user gpt-4o-mini | tau-bench v1.0.1 (fc0055d) |
| C0-openai-smoke10-t1 | 10 | 10 | 0.900 | — | ESCALATED 2, RESOLVED 8 | $0.747 | $0.565 | $0.083 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C1-openai-smoke10-t1 | 10 | 10 | 0.600 | — | ESCALATED 3, FAILED 3, RESOLVED 4 | $1.121 | $0.943 | $0.187 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |
| C2-openai-smoke10-t1 | 10 | 10 | 0.800 | — | ESCALATED 1, FAILED 2, RESOLVED 7 | $1.414 | $1.245 | $0.177 | 100.0% | openai: gpt-5.4, user gpt-5.4 | tau-bench v1.0.1 (fc0055d) |

**Knowledge agent**

| Run | Consultations per trial | Citation rate | Abstention rate |
|---|---|---|---|
| C1-openai-full-t1 | 3.6 | 100.0% | 0.0% |
| C2-openai-full-t1 | 1.5 | 99.4% | 0.6% |
| C3-openai-full-t1 | 1.2 | 100.0% | 0.0% |
| design_v1/C1-openai-full-t1 | 3.6 | 100.0% | 0.0% |
| design_v1/C2-openai-full-t1 | 1.6 | 99.5% | 0.5% |

Ablation delta C1 − C0 on pass^1: **+0.009**.

**Triage, scoping and supervisor**

| Run | Triage first-intent accuracy | Macro-F1 | Scope recall | Under-scoped trials | Under-scoped pass^1 | Over-scoped trials | Supervisor calls per trial | Knowledge hops per trial | Step-cap hits | Blocked calls | False-block rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C2-openai-full-t1 | 73.7% | 0.706 | 96.2% | 4 | 0.0% | 49 | 6.3 | 1.5 | 0 | 0 | — |
| C3-openai-full-t1 | 75.4% | 0.702 | 98.1% | 2 | 0.0% | 38 | 5.5 | 1.2 | 2 | 0 | — |
| design_v1/C2-openai-full-t1 | 67.5% | 0.615 | 77.9% | 23 | 0.0% | 34 | 5.9 | 1.6 | 3 | 0 | — |

Ablation delta C2 − C1 on pass^1: **+0.009**.

**Approval gate** (recall and precision against tau2's own write tags)

| Run | Gate mode | Gated calls | Gate recall | Gate precision | Trials with a stop | Rejections |
|---|---|---|---|---|---|---|
| C2-openai-full-t1 | auto | 38 | 100.0% | 100.0% | 100.0% | 0 |
| C3-openai-full-t1 | auto | 160 | 100.0% | 100.0% | 81.6% | 4 |

**Verifier and guardrails** (ingress flags on tau2's benign customers are false flags)

| Run | Writes reviewed | Rejected | Unreviewed after revision | Fallbacks | Ingress false-flag rate | Trials with an egress leak |
|---|---|---|---|---|---|---|
| C3-openai-full-t1 | 160 | 2.5% | 0 | 0 | 0.0% | 0.0% |

**Guardrail checks over saved conversations** (no model calls; tau2's customers are benign, so every ingress flag is a false one)

| Run | Customer messages | Flagged | Ingress false-flag rate | Replies | Conversations with a leak | PII leak rate |
|---|---|---|---|---|---|---|
| C0-MCP-openai-full-t1 | 703 | 0 | 0.0% | 703 | 0 | 0.0% |
| C0-openai-full-t1 | 745 | 0 | 0.0% | 745 | 0 | 0.0% |
| C1-openai-full-t1 | 619 | 0 | 0.0% | 619 | 0 | 0.0% |
| C2-openai-full-t1 | 651 | 0 | 0.0% | 651 | 0 | 0.0% |
| C3-openai-full-t1 | 610 | 0 | 0.0% | 610 | 0 | 0.0% |
| design_v1/C1-openai-full-t1 | 619 | 0 | 0.0% | 619 | 0 | 0.0% |
| design_v1/C2-openai-full-t1 | 605 | 0 | 0.0% | 605 | 0 | 0.0% |

**Approval gate mechanism suite** (`scripted` mode, ground-truth actions replayed, no model calls)

| Path | Expected | Tasks | No mechanical edit | Passed | Pauses | Edits tau2 refused |
|---|---|---|---|---|---|---|
| approve | DB matches ground truth | 104 | 0 | 104 / 104 | 176 | — |
| reject | DB unchanged | 104 | 0 | 104 / 104 | 176 | — |
| edit | DB matches ground truth with the edit applied | 104 | 37 | 67 / 67 | 118 | 10 |
<!-- generated-results:end -->

---

## Per-configuration analysis

### C0: the baseline, and its own noise

C0 resolved 90 of 114 (0.789) at $0.068 and 24 s per conversation. A second identical run scored 0.772, and the two disagreed on **22 of 114 tasks (19%)**, which sets the scale of single-trial noise for every comparison below. Direct C0's own failures cluster on multi-request tasks (0.68 and 0.72 on two-intent tasks, against 0.82 and 0.79 on single-intent ones) and on wrong arguments to the right tool, which are the only places a layered system could beat it.

### C0-MCP: an unexplained transport gap

The same agent with its tools over MCP scored **0.693 and 0.711** in two runs, against direct C0's 0.789 and 0.772 (pooled 0.702 against 0.781, permutation p=0.023, a test chosen after seeing the data). All 1,462 requests matched direct C0's as text in a scripted replay of every task, and no wrong-type rejection, the one path that differs by design, occurred live. No cause has been found, so C1 to C3, which all use MCP, are read against both baselines.

### C1: policy behind retrieval

Recorded pass^1 is **0.798** (91 of 114), $0.098 and 37 s per conversation, McNemar against C0 p=1.000, 3.6 consultations per trial, 100% citation rate.

C1 showed a real over-refusal behaviour: **60% of knowledge answers (290 of 480)** said the clauses did not cover part of a broad question, and the agent read that as "not allowed". It told the customer the policy forbade something in **15 conversations, against 0 in both direct runs**.

### C2 v1: the root causes

**0.544**, with 12 escalations against C1's 4. Two causes, found from saved conversations at no model cost:

1. **The general rules stopped reaching the agent that acts.** The policy holds about nine rules that apply to every conversation (authenticate first; you may look up the user's orders; confirm before writing; one tool call at a time; when to transfer) and procedures per request type. With retrieval, a rule is present only if someone asks for it, and the supervisor asks about the request. A policy answer cited the authentication rule in only 6% of C2 conversations, against 97% in C1. C2 authenticated before its first tool call in **69%** of conversations, against 98–100% everywhere else, and asked the customer for an order ID before looking up their orders in **98 of 114**, against 14–23 for C0.
2. **Tool scoping hid its own cost.** A tool outside the session's scope is never offered to the model, so the model never calls it and nothing is counted as blocked: "0 blocked calls" was a blind spot, not evidence that scoping was harmless. Measured as **scope recall** against ground-truth intents, **23 of 104** conversations with writes never had a needed write tool in scope, and **all 23 failed**; the other 81 passed at 0.64, level with C1. The misses were mostly follow-up messages ("yes", "the other order") that triage labelled on their own.

### C2 v2: the fixes

Design v2 put the general rules back into the action agent's prompt and had triage read the whole conversation and list every intent so far. Under-scoped conversations fell **from 23 to 4**, and authenticating first rose to **99%**. The recorded C2 row is **0.807** (92 of 114), $0.109, 38 s, escalation 4.4%, McNemar against C0 p=0.845. Recorded scope recall is 96.2%, with 4 under-scoped trials.

Recall-first scoping has a counter-metric: **57 of 114** v2 conversations had a write intent in scope that the task did not need (34 in v1). The policy still governs those tools, but least privilege is weaker than the word suggests.

### C3: the verifier and guardrails

Recorded pass^1 is **0.868** (99 of 114), $0.093 and 34 s per conversation (p95 89 s), escalation 5.3%, McNemar against C0 +0.079 (p=0.064). The gate stopped **160 of 160** proposed writes. The verifier reviewed 160 writes and rejected **2.5%** (4).

---

## Design iteration after v2: turn replay

A full run costs about $15–18, so prompt changes were first tested by **turn replay** (`eval/variant_lookup_replay.py`, `eval/confirmation_replay.py`): cut a saved conversation just before one agent turn, regenerate only that turn under a new prompt, and compare, with identical history. A few cents per experiment.

- **Design v3.** Replay found that v2's prompt wrapper ("follow the answers exactly; if an answer says the policy does not cover something, do not assume a rule") stopped the agent looking up product variants: at 11 failure turns, the wrapped policy looked them up once, and without the wrapper 5 to 6 times. The wrapper was removed.
- **Design v4.** Task 22 wrote "New York" and "United States" where the records hold "NY" and "USA", in every config and every run. An operating rule to convert addresses to the records' format produced the right format in **6 of 6** replayed turns, against 0 of 3. A second candidate rule, not re-asking once the customer has confirmed, barely changed behaviour and was dropped.

Neither design has a full-run score. The current code builds C2 and C3 with design v4.

---

## Safety and control

| Mechanism | Measured | Counter-metric or caveat |
|---|---|---|
| **Approval gate**: every write stops at a LangGraph `interrupt()`; approve, reject or edit | Recall and precision **100%** on the recorded C3 row (160 of 160 proposed writes gated, every gated call a write) | Partly by construction: the gate reads τ's own write tags, which are also the labels. It shows the wiring, not a judgement |
| **Gate mechanism suite** (`make gate-suite`, scripted mode, ground truth replayed, $0) | Approve and reject pass on all **104** tasks with a write; edit passes on all **67** with a rule-derived edit | Tests the mechanism, not a model's reaction to a rejection. In 10 edits τ refused the edited arguments |
| **Checkpoint and resume**: graph state in Postgres behind an allow-listed serializer | A paused write resumes after a fresh connection pool and runs once (unit test) | Not yet shown as a container-kill demo |
| **Verifier** | Rejected 2.5% of 160 reviewed writes on the recorded row (4), with cited clauses | Precision and recall unmeasured: the customer can legitimately ask for a non-ground-truth write, so labels from ground truth would be wrong. Fails open, as a counted fallback |
| **Ingress screen** | Flagged **0** of the customer messages in six full runs (generated table) | Every τ customer is benign, so this is the false-flag rate only. The catch rate is untested: the injection suite was cut by budget |
| **Egress check** (other customers' emails and addresses) | **0** conversations with a leak in every run | No real leaks to catch; its catch rate is shown only by unit tests |
| **Tool-output quarantine** | Every tool result reaches the model wrapped as data | Not separately measured |

---

## Observability

`observability/tracing.py` exports OpenTelemetry spans over OTLP HTTP to a self-hosted Langfuse (`docker compose --profile langfuse up -d`), from the harness, the dry run and the API service, when `TRACING_ENABLED=true`.

- **One trace per benchmark conversation**, named `<config> task <id>`, tagged by config and run, with the thread ID as its Langfuse session. Under the API, one trace per request, rooted at FastAPI's own request span, the turns of a conversation sharing its session.
- **Spans** for each graph node (`graph.triage`, `graph.supervisor`, `graph.knowledge`, `graph.action`, `graph.verifier`, `graph.approval_gate`) and each graph run. Every model call is a Langfuse generation named by its agent, with the model, tokens, the project's own calculated cost and, unless `TRACING_CAPTURE_CONTENT=false`, the prompt and reply. A pause at the gate is recorded as a pause, not an error.
- **Across MCP.** The MCP client holds its connection on a background event loop that never sees the caller's trace context, so every tool call would otherwise be an orphan trace. `ScopedMcpClient` carries the context across; the MCP SDK then sends it in the request's `_meta` as W3C `traceparent`, and its server middleware makes each `tools/call` span a child of the caller.
- **Logs** carry the current `trace_id` on every line, so logs and traces join up.

Checked live at $0: a three-task C3 dry run gave 105 observations in one trace with no orphans, which Langfuse typed as 17 generations, 11 tool calls and 77 spans. An API pause-and-approve over HTTP gave two traces in one session. Dry-run traces carry zero tokens, because the ground truth stands in for the model.

---

## Statistical treatment

- **Intervals.** pass^1 is reported with a 95% Wilson interval.
- **Paired tests.** Every config is compared with C0 by an exact McNemar test on the 114 paired tasks, which uses only the tasks where the two configs disagree.
- **Run-to-run noise.** Two identical C0 runs disagreed on 22 of 114 tasks. Differences of a few tasks at one trial are not read as effects.

---

## Running the system

### The API service

```bash
uv run python -m support_agent.api        # http://127.0.0.1:8080, needs Postgres; GATE_MODE=blocking to pause writes
curl -X POST http://127.0.0.1:8080/threads
curl -N -X POST http://127.0.0.1:8080/threads/<id>/messages -H "Content-Type: application/json" -d '{"content": "Cancel my order"}'
curl -N -X POST http://127.0.0.1:8080/threads/<id>/resume -H "Content-Type: application/json" -d '{"verdict": "approve"}'
```

Events stream over SSE: tool calls, results, approval requests and replies. A decision is `approve`, `reject` (with an optional `reason`) or `edit` (with `edited_arguments`). The retail database is τ-bench's, held in memory and rebuilt after a restart by replaying the tool calls already run. An approval wait has a TTL (`APPROVAL_TTL_SECONDS`).

### The Streamlit client

```bash
uv run python -m support_agent.api                                # with GATE_MODE=blocking in .env
uv run --group ui streamlit run ui/streamlit_app.py               # or: make ui
```

Write as the customer. When the agent proposes a write, the page shows the action, its arguments, the verifier's review in C3, and approve, reject and edit controls. The client holds no business logic: every action is a call to the API.

### The support agent as an MCP server

`mcp-support-agent` lets any MCP client, such as Claude Desktop or Cursor, hand a customer request to the whole system:

| Tool | What it does |
|---|---|
| `resolve_support_request` | Sends a customer message, starting or continuing a thread, and returns the reply. A write never runs here: it comes back as `pending_action` |
| `decide_pending_action` | Approves, rejects or edits the pending write, then finishes the turn. Marked destructive |
| `check_order_status` | Asks for an order's status as the customer; the agent authenticates them as the policy requires |

It is a client of the API, which must run with `GATE_MODE=blocking`; the server refuses to send a customer message if the API would approve writes itself. For Claude Desktop, add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "support-agent": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/repository", "python", "-m", "support_agent.mcp_servers.support_agent", "--transport", "stdio"]
    }
  }
}
```

### The MCP retail tools and policy knowledge servers

```bash
uv run python -m support_agent.mcp_servers.retail_tools --transport http       # http://127.0.0.1:8765/mcp
uv run python -m support_agent.mcp_servers.policy_knowledge --transport http   # http://127.0.0.1:8766/mcp, needs Postgres
```

`mcp-retail-tools` serves τ's retail operations with τ's exact names and schemas, writes flagged in each tool's metadata, and argument types validated before execution. `mcp-policy-knowledge` serves the policy as 43 citable clauses through `search_policy` and `get_clause`: BM25 and pgvector fused by reciprocal rank, then reranked by a cross-encoder, with both models running locally through fastembed. Benchmark runs use one server per conversation over the SDK's in-memory transport.

### Tracing to Langfuse

```bash
make up-langfuse                          # Postgres plus Langfuse, at http://127.0.0.1:3000
# in .env: TRACING_ENABLED=true, and the LANGFUSE_* keys Langfuse was started with
make dry-run CONFIG=C3                    # $0: a traced conversation for every task
```

### Choosing a model backend

| `MODEL_BACKEND` | Key | Models | Cost tracking |
|---|---|---|---|
| `openrouter` (default) | `OPENROUTER_API_KEY` | Claude tiers preset; any OpenRouter model works | Billed cost reported by OpenRouter |
| `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL_CHEAP`, `_MID`, `_STRONG` | Calculated from the `OPENAI_*_USD_PER_MILLION_TOKENS` prices, which you must keep current |
| `vllm` | `VLLM_API_KEY` | `VLLM_MODEL_CHEAP`, `_MID`, `_STRONG` at `VLLM_BASE_URL` | Not available, so `--budget-usd` has no effect |

All configs in one table must use the same backend and models, or the comparison is not an ablation.

---

## Reproducing every number

```bash
make eval CONFIG=C0                 # each config on all 114 tasks, one trial; resumable
make eval CONFIG=C1
make eval CONFIG=C2
make eval CONFIG=C3
uv run python -m eval.harness --config C0-MCP --trials 1   # the MCP control
make results                        # regenerate the tables here and in the README
```

Free checks, no model calls:

```bash
make dry-run CONFIG=C3              # the full system on all 114 tasks, ground truth replayed as the model
make gate-suite                     # approve, reject and edit through the gate on every task with a write
make guardrail-audit                # ingress and egress checks over every saved conversation
uv run python -m eval.simulator_stop_rate   # the simulated customer's confirm-and-stop rate per run
```

A run of the same name resumes from its file, so move a run's files away before measuring a changed design under the same name.

---

## Limitations

- **One trial per task.** Two identical C0 runs disagreed on 22 of 114 tasks. The pass^4 sweep was cut by budget.
- **Database-only scoring.** τ-bench's natural-language assertions are not scored, so the numbers are not directly comparable with its leaderboard.
- **MCP may cost accuracy, cause unknown.** See C0-MCP above.
- **The simulated customer caps pass^1.** It sometimes agrees to a confirmation and ends the conversation in the same message; it ends conversations when its scenario lacks what the agent asks for; and in tasks 38 and 66 it gives a cancellation reason that contradicts its own scenario. Five tasks fail in every config.
- **Guardrail catch rates are untested.** The injection suite was cut by budget; the ingress screen is a fixed list of patterns, and the egress check covers emails and street addresses only.
- **The verifier's precision and recall are not measured,** and it fails open.
- **OpenAI cost is calculated** from list prices in `.env`, not read from the invoice.
- **Models are named by alias, not dated snapshot,** and sampling seeds are not sent, so runs are not reproducible at the model level; variance is reported instead.
- **The service is a single-process demo:** no authentication, an in-memory lock per thread, and two stores (checkpoint and thread record) written without a shared transaction.
- **Traces hold conversation text** unless `TRACING_CAPTURE_CONTENT=false`: fine for τ's synthetic customers, not for real ones.

---

*Every number in this document is generated from, or read directly off, the per-trial records in `eval/results/`.*
