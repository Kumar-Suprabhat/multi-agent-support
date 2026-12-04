"""Assembles the supervised support system (C2): its MCP connections and its agents.

One place builds it, so the benchmark harness, the gate suite and the API service all run the
same system with the same tiers and prompts.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from tau2.registry import registry

from support_agent.agents.knowledge_agent import KnowledgeAgent
from support_agent.agents.supervised_support_agent import (
    ApprovalResponder,
    SupervisedSupportAgent,
)
from support_agent.agents.supervisor_agent import SupervisorAgent
from support_agent.agents.triage_agent import TriageAgent
from support_agent.agents.verifier_agent import VerifierAgent
from support_agent.config.constants import BENCHMARK_DOMAIN, GateMode, ModelTier
from support_agent.config.settings import Settings
from support_agent.guardrails.egress import CustomerDetailIndex
from support_agent.guardrails.quarantine import QUARANTINE_RULE
from support_agent.mcp_client.scoped_client import ScopedMcpClient
from support_agent.mcp_client.tau2_environment import McpBackedEnvironment
from support_agent.mcp_servers.policy_knowledge.server import build_policy_knowledge_server
from support_agent.mcp_servers.retail_tools.server import build_retail_tools_server
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider
from support_agent.retrieval.hybrid import HybridPolicyRetriever

# The action agent keeps C0's tier and effort, so the ablation changes architecture, not model.
ACTION_AGENT_TIER = ModelTier.STRONG
ACTION_AGENT_REASONING_EFFORT = "medium"
KNOWLEDGE_AGENT_TIER = ModelTier.MID
KNOWLEDGE_AGENT_REASONING_EFFORT = "low"
TRIAGE_AGENT_TIER = ModelTier.CHEAP
TRIAGE_AGENT_REASONING_EFFORT = "low"
SUPERVISOR_AGENT_TIER = ModelTier.STRONG
SUPERVISOR_AGENT_REASONING_EFFORT = "low"
VERIFIER_AGENT_TIER = ModelTier.STRONG
VERIFIER_AGENT_REASONING_EFFORT = "low"

# Design v4: an operating rule after the policy, from a failure read in saved runs. Task 22
# wrote "New York" / "United States" where the records hold "NY" / "USA", in every config and
# every run. A first wording made the agent ask the customer for the code, so it now says to
# convert. A second candidate rule, act without re-asking once the customer approved, was
# dropped: in turn replay it changed 1 of 12 such turns and made one write right after the
# customer changed their request, and the policy requires the agent to list the details itself
# (eval/results/turn_replays/confirmation-replay-v4a.jsonl).
OPERATING_RULES = (
    "Operating rules:\n"
    "- Write addresses in the format the user's records already use: convert the state to its "
    'two-letter code yourself (New York is NY) and write the country as "USA". Do not ask the '
    "user to reformat an address."
)


@contextmanager
def open_retail_environment(thread_id: str, settings: Settings) -> Iterator[McpBackedEnvironment]:
    """Provide an environment whose tool calls go over MCP to a server for this conversation.

    In-memory transport is still the full MCP protocol. It avoids starting a server process,
    with its slow tau2 import, for every one of hundreds of conversations.

    Args:
        thread_id: The conversation ID, used in the client's log lines.
        settings: Application settings.

    Yields:
        The environment, connected until the block ends.

    Raises:
        McpClientError: The client could not connect.
    """
    local_environment = registry.get_env_constructor(BENCHMARK_DOMAIN)()
    server = build_retail_tools_server(local_environment.tools)
    with ScopedMcpClient(
        server, settings.mcp_call_timeout_seconds, thread_id=thread_id
    ) as mcp_client:
        yield McpBackedEnvironment(local_environment, mcp_client)


@contextmanager
def open_support_environment(
    thread_id: str, settings: Settings, policy_retriever: HybridPolicyRetriever
) -> Iterator[McpBackedEnvironment]:
    """Provide a retail MCP environment that also has a client for mcp-policy-knowledge.

    Args:
        thread_id: The conversation ID.
        settings: Application settings.
        policy_retriever: The loaded retriever behind the policy server.

    Yields:
        The environment, with `policy_mcp_client` set, connected until the block ends.

    Raises:
        McpClientError: A client could not connect.
    """
    server = build_policy_knowledge_server(policy_retriever, settings.retrieval_result_count)
    with (
        open_retail_environment(thread_id, settings) as environment,
        ScopedMcpClient(
            server, settings.mcp_call_timeout_seconds, thread_id=thread_id
        ) as policy_mcp_client,
    ):
        environment.policy_mcp_client = policy_mcp_client
        yield environment


def build_action_agent_instructions(policy_text: str) -> str:
    """C2 and C3's action-agent prompt: the whole policy, then the operating rules."""
    return f"{policy_text}\n\n{OPERATING_RULES}"


def build_supervised_support_agent(
    environment: McpBackedEnvironment,
    provider: ModelProvider,
    usage_meter: UsageMeter,
    gate_mode: GateMode = GateMode.AUTO,
    approval_responder: ApprovalResponder | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    is_verified_and_guarded: bool = False,
) -> SupervisedSupportAgent:
    """Build C2, or with `is_verified_and_guarded` C3.

    C2 is triage and a supervisor in front of C1's knowledge and action agents. C3 adds the
    verifier on every write and the three guardrail layers, and changes nothing else.

    Args:
        environment: An environment from `open_support_environment`.
        provider: The model provider.
        usage_meter: Usage meter for this conversation, shared by every agent.
        gate_mode: Who answers the approval gate.
        approval_responder: Answers pauses when tau2's orchestrator drives the conversation.
        checkpointer: Where turns are saved; see `SupervisedSupportAgent`.
        is_verified_and_guarded: Build C3.

    Returns:
        The agent.
    """
    # The whole policy goes in unwrapped, as in C0, with the supervisor's answers added after it.
    # Wrapping it in "follow the answers exactly; do not assume a rule" stopped the agent looking
    # up product variants in turn replay (eval/variant_lookup_replay.py).
    instructions = build_action_agent_instructions(environment.get_policy())
    verifier_agent = None
    customer_detail_index = None
    if is_verified_and_guarded:
        instructions = f"{instructions}\n\n{QUARANTINE_RULE}"
        verifier_agent = VerifierAgent(
            provider,
            VERIFIER_AGENT_TIER,
            VERIFIER_AGENT_REASONING_EFFORT,
            usage_meter,
            environment.get_policy(),
        )
        customer_detail_index = CustomerDetailIndex(environment.tools.db)
    return SupervisedSupportAgent(
        tools=environment.get_tools(),
        domain_policy=instructions,
        provider=provider,
        model_tier=ACTION_AGENT_TIER,
        reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
        usage_meter=usage_meter,
        mcp_client=environment.mcp_client,
        triage_agent=TriageAgent(
            provider, TRIAGE_AGENT_TIER, TRIAGE_AGENT_REASONING_EFFORT, usage_meter
        ),
        supervisor_agent=SupervisorAgent(
            provider, SUPERVISOR_AGENT_TIER, SUPERVISOR_AGENT_REASONING_EFFORT, usage_meter
        ),
        knowledge_agent=KnowledgeAgent(
            mcp_client=environment.policy_mcp_client,
            provider=provider,
            model_tier=KNOWLEDGE_AGENT_TIER,
            reasoning_effort=KNOWLEDGE_AGENT_REASONING_EFFORT,
            usage_meter=usage_meter,
        ),
        gate_mode=gate_mode,
        approval_responder=approval_responder,
        checkpointer=checkpointer,
        verifier_agent=verifier_agent,
        customer_detail_index=customer_detail_index,
    )
