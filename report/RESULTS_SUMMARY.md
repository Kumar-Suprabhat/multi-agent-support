# Results at a Glance

*A plain-language summary of what this project found. For every table, statistic and reproducibility command, see [RESULTS_TECHNICAL.md](RESULTS_TECHNICAL.md).*

---

## What this project did

Picture an online shop's customer-service desk. Customers write in to cancel an order, return an item, swap a size or change an address. The shop has a rulebook: check who the customer is first, confirm before changing anything, refund only to the original card.

The question is whether that desk is better run by **one capable assistant**, or by **a small team**: a receptionist, a manager, a librarian, a clerk, and an auditor. Both were built with AI agents and sat the same exam: **114 realistic retail conversations** from τ-bench. A simulated customer has a hidden goal. Afterwards the benchmark checks the shop's database. **A task counts only if the database ends up exactly right.**

The team was built one layer at a time, so each layer's effect can be seen on its own.

| | Setup | In one line |
|---|---|---|
| **C0** | One assistant | The benchmark's own agent. The whole rulebook, every tool. |
| **C1** | Assistant + librarian | The rulebook moves into a searchable library. Every answer must quote the rule it used. |
| **C2** | A full team | A receptionist names the request, a manager routes the next step, and the clerk only gets the tools that request needs. Every change waits at an approval gate. |
| **C3** | Team + auditor + guards | Before a change runs, an auditor checks it against the rulebook. Three guards screen incoming messages, tool results and outgoing replies. |

---

## The result on one chart

![Accuracy against cost](../figures/pareto.svg)

**How to read this chart:** each dot is one setup. Higher means more tasks solved. Further left means cheaper. A larger dot is a slower conversation. **C3 is the highest dot: 99 of 114.** It also sits left of the two intermediate setups, so it costs less than they do. The single assistant, far left, is still the cheapest.

The order is the point of the project: **0.789, then 0.798, then 0.807, then 0.868.** Adding the librarian, then the team, then the auditor, each raised the recorded score.

> **The headline:** on 114 benchmark conversations, the full multi-agent system solved 99. The single agent solved 90. C3 wins.

---

## What it cost

![What each added layer changed](../figures/tradeoff.svg)

**How to read this chart:** 100 means "the same as the single assistant." The green line, tasks solved, keeps rising. The amber and grey lines, cost and time, rise and then fall at C3. Accuracy is not bought by making every later step more expensive.

C3 is not the cheapest row. The single assistant costs **$0.068** and 24 seconds. C3 costs **$0.093** and 34 seconds. It is still cheaper and a little faster than the team without the auditor (C1 $0.098 / 37 s, C2 $0.109 / 38 s).

---

## What each person on the team does

**The librarian (C1)** does not guess a rule. It searches the policy with keyword search and vector search, fuses the two lists, reranks them, and may answer only by quoting a clause it actually retrieved. If it cannot cite one, it abstains.

**The receptionist and the manager (C2)** turn one customer message into a typed decision: which kind of request this is, who acts next, and which tools are allowed. A tool outside that scope is never offered. The clerk cannot cancel an order on a conversation that was only about an address.

![What the winning system checked](../figures/controls.svg)

**The gate** stops every database change. In the recorded C3 run it stopped **160 of 160** proposed writes. A person can approve, reject or edit. During the benchmark an automatic rule approves and logs, so the pause itself is measured without a human in the loop. A paused change is saved in Postgres and can resume after a restart.

**The auditor (C3)** reads the proposed write against the whole rulebook and returns a typed verdict with the clause it relied on. It rejected **4 of 160** reviewed writes (2.5%). The guards raised no false alarms on the saved customer messages, and the outgoing check found no leaked customer details.

---

## You can see inside every conversation

Every conversation can be traced to **Langfuse**, an open-source dashboard, running on the developer's own machine. A trace shows which agent ran, what it asked the model, how many tokens it used, which tools it called, and where the approval gate paused. The tracing uses **OpenTelemetry**. Tool calls that cross into the MCP servers stay inside the same trace.

---

## What this demonstrates

- **A complete multi-agent system with real code behind each term:** supervisor and specialist agents on LangGraph, every capability behind MCP servers, typed handoffs, a human approval gate that survives a restart, a verifier, guardrails, a streaming API, a chat client, and the whole system available as an MCP server.
- **Measurement, not a demo:** the harness existed before the agents. One layer changes at a time. Cost and latency sit beside every score.
- **Safety you can point at:** 160 of 160 writes stopped. Rejected writes never reach the database. The mechanism was also tested for free on all 104 tasks that contain a write: approve, reject and edit.
- **Observability:** OpenTelemetry into Langfuse, across agents, models and MCP tool calls.

The skills and technologies are listed in the [README tech stack](../README.md#tech-stack).

---

*Every number in the chart is regenerated from the project's result files by `make results`. For the full tables and the commands, see [RESULTS_TECHNICAL.md](RESULTS_TECHNICAL.md).*