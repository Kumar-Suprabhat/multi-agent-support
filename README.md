# Multi-agent customer support — measured on τ-bench

[![CI](https://github.com/Kumar-Suprabhat/multi-agent-support/actions/workflows/ci.yml/badge.svg)](https://github.com/Kumar-Suprabhat/multi-agent-support/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

**Jump to:** [Tech stack](#tech-stack) · [Results](#results) · [Quickstart](#quickstart)

A customer-support system. A supervisor sends each request to the right specialist. On the same **114 retail tasks**, and the same model, it solves more of them than one strong agent. A person approves every refund, cancellation, or change before it is written.

## Headline

![The full system solves the most tasks](figures/pareto.svg)

**The full system wins.** It solved **99 of 114** tasks. One agent, on the same tasks and the same model, solved **90**.

![What each added layer changed](figures/tradeoff.svg)

Tasks solved keep rising. In the full system, a conversation costs **$0.093** and a typical one takes **34s**.

![What the winning system checked](figures/controls.svg)

Every proposed write stopped at the approval gate: **160 of 160**. Every policy answer quoted the clause it used. No screened message or reply was flagged.

## Results

- **[report/RESULTS_SUMMARY.md](report/RESULTS_SUMMARY.md)** — the plain-language write-up
- **[report/RESULTS_TECHNICAL.md](report/RESULTS_TECHNICAL.md)** — the full comparison, the method, and how to reproduce every number

<!-- generated-readme-results:start -->
| System | What it adds | Tasks solved | Per conversation | Typical time |
|---|---|---|---|---|
| One agent | The baseline: one agent, the policy in its prompt | **90 of 114** | $0.068 | 24s |
| Tools and policy search | The shop and the policy are reached through their own servers | **91 of 114** | $0.098 | 37s |
| Supervisor | A supervisor sends each request to the right specialist | **92 of 114** | $0.109 | 38s |
| **Full system** | A checker on every write, and a person approves it | **99 of 114** | $0.093 | 34s |

Same tasks, same model. The steps in between, the statistics, and how to reproduce every number are in the technical report.
<!-- generated-readme-results:end -->

## Architecture

```mermaid
flowchart TB
    customer(["Customer"]) --> chat["Support chat"]
    chat --> api["Support API"]
    api --> check["Message check"]
    check --> triage["Triage"]
    triage --> supervisor["Supervisor"]
    supervisor -- "what does the policy say?" --> knowledge["Policy specialist"]
    knowledge --> policy[("Policy search")]
    supervisor -- "do the work" --> action["Action specialist"]
    action -- "look up the order" --> shop[("Shop")]
    action -- "refund, cancel, or change" --> gate{"A person approves"}
    checker["Checker: does this match the policy?"] -.-> gate
    gate -- "approved" --> shop
    action --> reply["Reply check"]
    reply --> chat
```

The customer talks to the support chat. The supervisor sends a policy question to one specialist and the shop work to another. Nothing is written until a person approves it. Another application can call this same system as tools.

## Quickstart

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, and an API key for one model backend (OpenRouter, OpenAI or a vLLM server).

```bash
# 1. Clone with the pinned benchmark, then install.
git clone --recurse-submodules https://github.com/Kumar-Suprabhat/multi-agent-support.git
cd multi-agent-support
cp .env.example .env          # set MODEL_BACKEND, its key and models; replace the dummy secrets
uv sync

# 2. Start Postgres + pgvector (add --profile langfuse for tracing to a local Langfuse).
docker compose up -d

# 3. Check everything for free: unit tests, then the full system on all 114 tasks
#    with the ground truth replayed in place of a model.
make test
make dry-run CONFIG=C3

# 4. A paid 10-task smoke run, then the winning config and the regenerated tables and charts.
make smoke
make eval CONFIG=C3
make results
```

On Windows without `make`, run the commands in the [Makefile](Makefile) directly. The API, the Streamlit client, the three MCP servers and Langfuse are in [report/RESULTS_TECHNICAL.md](report/RESULTS_TECHNICAL.md#running-the-system).

## Tech stack

| | |
|---|---|
| **GenAI / agents** | **Multi-agent systems** · **AI agents** · **LangGraph 1.2** · **ReAct** · **supervisor / specialist routing** · **human-in-the-loop** · **Pydantic v2** typed handoffs · **prompt engineering** |
| **Model Context Protocol** | **MCP Python SDK** · three **MCP servers** (retail tools, policy knowledge, the system as tools) · stdio · streamable HTTP · in-memory transport · per-session **tool scoping** |
| **RAG** | **Retrieval-augmented generation** · **hybrid search** · **BM25** (`rank-bm25`) · **pgvector** · **reciprocal rank fusion** · **cross-encoder reranking** · **fastembed** · `BAAI/bge-small-en-v1.5` · `Xenova/ms-marco-MiniLM-L-6-v2` · cite-or-abstain |
| **Models** | **OpenAI SDK** · **OpenAI-compatible APIs** · `gpt-5.4` · `gpt-5.4-mini` · **OpenRouter** · **vLLM** · model tiers `cheap` / `mid` / `strong` |
| **Backend / APIs** | **Python 3.12** · **FastAPI** · **Uvicorn** · **server-sent events** (`sse-starlette`) · **Streamlit** · **httpx2** · **pydantic-settings** |
| **Databases** | **PostgreSQL 16** · **pgvector** · **psycopg** · **langgraph-checkpoint-postgres** · LangGraph `interrupt()` for a paused write that survives a restart |
| **Observability** | **OpenTelemetry** · OTLP HTTP exporter · self-hosted **Langfuse v4** · **Redis 7** · **ClickHouse** · **MinIO** · W3C trace context across MCP |
| **Evaluation** | **τ-bench v1.0.1** retail · 114 tasks · pass^1 · **Wilson** confidence intervals · **exact McNemar** paired tests · cost and latency per conversation |
| **DevOps / CI** | **Docker Compose** · **uv** · **hatchling** · **GitHub Actions** · **Git** |
| **Code quality** | **pytest** · **ruff** · free dry runs of the full system before a paid eval |

## Repository layout

```
src/support_agent/       — agents, LangGraph graph, MCP servers and client, guardrails, API, tracing
eval/                    — the benchmark harness, configs C0–C3, metrics, charts and the report generator
eval/results/            — one JSONL record per trial, and compressed conversation logs
figures/                 — the charts in the headline
ui/                      — the Streamlit thin client
tests/                   — unit tests; every model call is mocked
benchmarks/tau2-bench/   — τ-bench v1.0.1, pinned as a git submodule
report/                  — the two write-ups linked above
```

## License

[MIT](LICENSE).