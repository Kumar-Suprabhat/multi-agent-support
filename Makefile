UV ?= uv
CONFIG ?= C0
SMOKE_LIMIT ?= 10
BUDGET_USD ?= 10

.PHONY: up up-langfuse down smoke eval eval-all gate-suite dry-run guardrail-audit api results test lint mcp-retail-tools mcp-policy-knowledge mcp-support-agent ui index-policy

# Postgres alone, which every run needs.
up:
	docker compose up -d

# Postgres plus self-hosted Langfuse and the services it requires.
up-langfuse:
	docker compose --profile langfuse up -d

# The profile is named so that `down` also stops the Langfuse services if they are running.
down:
	docker compose --profile langfuse down

# 10-task paid eval. Results are excluded from the headline table. CI runs the free dry run
# instead, because it has no model key.
smoke:
	$(UV) run python -m eval.harness --config C0 --trials 1 --limit $(SMOKE_LIMIT) --budget-usd $(BUDGET_USD)

# Single config, all 114 tasks, pass^1.
eval:
	$(UV) run python -m eval.harness --config $(CONFIG) --trials 1

# Full pass^4 sweep. Phase 8 only: this is the expensive one.
eval-all:
	$(UV) run python -m eval.harness --config all --trials 4
	$(UV) run python -m eval.harness --config C0-MCP --trials 4

# Approve, reject and edit on every task with a write, in scripted mode. No model calls, $0.
gate-suite:
	$(UV) run python -m eval.gate_suite

# A config on all 114 tasks with the ground truth replayed as the model: catches ERROR trials
# before a paid run. $0. Example: make dry-run CONFIG=C3
dry-run:
	$(UV) run python -m eval.dry_run --config $(CONFIG)

# C3's ingress and egress checks over every full run's saved conversations. $0.
guardrail-audit:
	$(UV) run python -m eval.guardrail_audit

# The API service with SSE and approval endpoints, on API_PORT. Needs Postgres.
api:
	$(UV) run python -m support_agent.api

results:
	$(UV) run python -m eval.results_report

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check src eval tests ui

# Standalone server over streamable HTTP, on MCP_RETAIL_TOOLS_PORT.
mcp-retail-tools:
	$(UV) run python -m support_agent.mcp_servers.retail_tools --transport http

# Standalone server over streamable HTTP, on MCP_POLICY_KNOWLEDGE_PORT. Needs Postgres.
mcp-policy-knowledge:
	$(UV) run python -m support_agent.mcp_servers.policy_knowledge --transport http

# The whole system as MCP tools, over stdio for Claude Desktop or Cursor. Needs `make api`.
mcp-support-agent:
	$(UV) run python -m support_agent.mcp_servers.support_agent --transport stdio

# The Streamlit thin client over the API. Needs `make api`.
ui:
	$(UV) run --group ui streamlit run ui/streamlit_app.py

# Runs build this by themselves when it is missing or out of date.
index-policy:
	$(UV) run python -m support_agent.retrieval.index
