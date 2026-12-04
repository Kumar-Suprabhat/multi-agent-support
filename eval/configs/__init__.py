"""Evaluation configurations: C0 to C3, and the C0-MCP diagnostic check."""

import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

from tau2.environment.environment import Environment
from tau2.registry import registry

from eval.user_simulator import ProviderUserSimulator
from support_agent.agents.action_agent import (
    POLICY_CONSULTATION_INSTRUCTIONS,
    ActionAgent,
    build_instructions_with_general_rules,
)
from support_agent.agents.knowledge_agent import KnowledgeAgent
from support_agent.agents.react_baseline import ReactBaselineAgent
from support_agent.agents.supervised_support_agent import SupervisedSupportAgent
from support_agent.agents.support_system import (
    ACTION_AGENT_REASONING_EFFORT,
    ACTION_AGENT_TIER,
    KNOWLEDGE_AGENT_REASONING_EFFORT,
    KNOWLEDGE_AGENT_TIER,
    SUPERVISOR_AGENT_TIER,
    TRIAGE_AGENT_TIER,
    VERIFIER_AGENT_TIER,
    build_supervised_support_agent,
    open_retail_environment,
    open_support_environment,
)
from support_agent.config.constants import BENCHMARK_DOMAIN, GateMode, ModelTier
from support_agent.config.settings import Settings
from support_agent.mcp_client.tau2_environment import McpBackedEnvironment
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider
from support_agent.retrieval.hybrid import HybridPolicyRetriever, build_policy_retriever
from support_agent.retrieval.policy_clauses import extract_always_applicable_rules

# The simulator is the same for every config and is not the system under test.
USER_SIMULATOR_TIER = ModelTier.MID
USER_SIMULATOR_REASONING_EFFORT = "low"

# Every config's main agent shares the support system's action-agent tier and effort.
C0_AGENT_TIER = ACTION_AGENT_TIER
C0_AGENT_REASONING_EFFORT = ACTION_AGENT_REASONING_EFFORT

AgentBuilder = Callable[[Environment, ModelProvider, UsageMeter], ReactBaselineAgent]
EnvironmentOpener = Callable[[str, Settings], AbstractContextManager[Environment]]
RunPreparer = Callable[[Settings], None]

_shared_policy_retriever: HybridPolicyRetriever | None = None
_policy_retriever_lock = threading.Lock()


def _load_shared_policy_retriever(settings: Settings) -> HybridPolicyRetriever:
    """Load the retriever once per process, because its models take seconds to load.

    Raises:
        RetrievalError: The index or a model could not be loaded.
    """
    global _shared_policy_retriever
    with _policy_retriever_lock:
        if _shared_policy_retriever is None:
            policy_text = registry.get_env_constructor(BENCHMARK_DOMAIN)().get_policy()
            _shared_policy_retriever = build_policy_retriever(policy_text, settings)
        return _shared_policy_retriever


def _prepare_nothing(_settings: Settings) -> None:
    """Do nothing, for configs that need no setup before a run."""


def _prepare_policy_retrieval(settings: Settings) -> None:
    """Fail before any model call is paid for if retrieval cannot work."""
    _load_shared_policy_retriever(settings)


@contextmanager
def _open_local_environment(_thread_id: str, _settings: Settings) -> Iterator[Environment]:
    """Provide tau2's environment, with tools called directly in process."""
    yield registry.get_env_constructor(BENCHMARK_DOMAIN)()


def _open_mcp_environment(
    thread_id: str, settings: Settings
) -> AbstractContextManager[McpBackedEnvironment]:
    """Provide an environment whose tool calls go over MCP to a server for this conversation."""
    return open_retail_environment(thread_id, settings)


def _open_mcp_environment_with_policy(
    thread_id: str, settings: Settings
) -> AbstractContextManager[McpBackedEnvironment]:
    """Provide an MCP environment that also has a client for mcp-policy-knowledge."""
    return open_support_environment(thread_id, settings, _load_shared_policy_retriever(settings))


@dataclass(frozen=True)
class EvalConfig:
    """One way of running the benchmark, usually one row of the results table."""

    config_id: str
    description: str
    agent_tier: ModelTier
    build_agent: AgentBuilder
    open_environment: EnvironmentOpener = _open_local_environment
    # Runs once before a run's first trial, so a setup failure costs nothing.
    prepare_run: RunPreparer = _prepare_nothing
    # Tiers used by agents other than the main one, checked before a run like the main tier.
    supporting_tiers: tuple[ModelTier, ...] = ()
    # False for checks that are not part of the ablation, which `--config all` then skips.
    is_results_row: bool = True


def _build_react_baseline_agent(
    environment: Environment, provider: ModelProvider, usage_meter: UsageMeter
) -> ReactBaselineAgent:
    """Build the single ReAct agent with all tools and the policy in the prompt."""
    return ReactBaselineAgent(
        tools=environment.get_tools(),
        domain_policy=environment.get_policy(),
        provider=provider,
        model_tier=C0_AGENT_TIER,
        reasoning_effort=C0_AGENT_REASONING_EFFORT,
        usage_meter=usage_meter,
    )


def _build_action_agent(
    environment: McpBackedEnvironment, provider: ModelProvider, usage_meter: UsageMeter
) -> ActionAgent:
    """Build the action agent, with the same prompt, model and effort as C0."""
    return ActionAgent(
        tools=environment.get_tools(),
        domain_policy=environment.get_policy(),
        provider=provider,
        model_tier=C0_AGENT_TIER,
        reasoning_effort=C0_AGENT_REASONING_EFFORT,
        usage_meter=usage_meter,
        mcp_client=environment.mcp_client,
    )


def _build_action_agent_with_knowledge(
    environment: McpBackedEnvironment, provider: ModelProvider, usage_meter: UsageMeter
) -> ActionAgent:
    """Build C1: general rules in the prompt, the rest of the policy from the knowledge agent."""
    return ActionAgent(
        tools=environment.get_tools(),
        domain_policy=build_instructions_with_general_rules(
            POLICY_CONSULTATION_INSTRUCTIONS,
            extract_always_applicable_rules(environment.get_policy()),
        ),
        provider=provider,
        model_tier=C0_AGENT_TIER,
        reasoning_effort=C0_AGENT_REASONING_EFFORT,
        usage_meter=usage_meter,
        mcp_client=environment.mcp_client,
        knowledge_agent=KnowledgeAgent(
            mcp_client=environment.policy_mcp_client,
            provider=provider,
            model_tier=KNOWLEDGE_AGENT_TIER,
            reasoning_effort=KNOWLEDGE_AGENT_REASONING_EFFORT,
            usage_meter=usage_meter,
        ),
    )


def _build_supervised_support_agent(
    environment: McpBackedEnvironment, provider: ModelProvider, usage_meter: UsageMeter
) -> SupervisedSupportAgent:
    """Build C2. Benchmark runs use the gate's `auto` mode, which never pauses (§7.2)."""
    return build_supervised_support_agent(
        environment, provider, usage_meter, gate_mode=GateMode.AUTO
    )


def _build_verified_support_agent(
    environment: McpBackedEnvironment, provider: ModelProvider, usage_meter: UsageMeter
) -> SupervisedSupportAgent:
    """Build C3: C2 plus the verifier on every write and the three guardrail layers."""
    return build_supervised_support_agent(
        environment,
        provider,
        usage_meter,
        gate_mode=GateMode.AUTO,
        is_verified_and_guarded=True,
    )


EVAL_CONFIGS: dict[str, EvalConfig] = {
    "C0": EvalConfig(
        "C0", "Single ReAct agent, policy in prompt", C0_AGENT_TIER, _build_react_baseline_agent
    ),
    "C1": EvalConfig(
        "C1",
        "Tools over MCP, general rules in prompt, hybrid-RAG knowledge agent for the rest",
        C0_AGENT_TIER,
        _build_action_agent_with_knowledge,
        open_environment=_open_mcp_environment_with_policy,
        prepare_run=_prepare_policy_retrieval,
        supporting_tiers=(KNOWLEDGE_AGENT_TIER,),
    ),
    "C2": EvalConfig(
        "C2",
        "C1's agents behind triage and a supervisor, with typed handoffs and scoped tools",
        C0_AGENT_TIER,
        _build_supervised_support_agent,
        open_environment=_open_mcp_environment_with_policy,
        prepare_run=_prepare_policy_retrieval,
        supporting_tiers=(KNOWLEDGE_AGENT_TIER, TRIAGE_AGENT_TIER, SUPERVISOR_AGENT_TIER),
    ),
    "C3": EvalConfig(
        "C3",
        "C2 plus a verifier on every write and three guardrail layers",
        C0_AGENT_TIER,
        _build_verified_support_agent,
        open_environment=_open_mcp_environment_with_policy,
        prepare_run=_prepare_policy_retrieval,
        supporting_tiers=(
            KNOWLEDGE_AGENT_TIER,
            TRIAGE_AGENT_TIER,
            SUPERVISOR_AGENT_TIER,
            VERIFIER_AGENT_TIER,
        ),
    ),
    # C0's prompt with tools over MCP, the comparison that isolates C1's knowledge agent.
    # Not an ablation row. Full runs so far score below direct C0: see report/RESULTS_TECHNICAL.md.
    "C0-MCP": EvalConfig(
        "C0-MCP",
        "C0 with its tools reached over MCP",
        C0_AGENT_TIER,
        _build_action_agent,
        open_environment=_open_mcp_environment,
        is_results_row=False,
    ),
}


def build_user_simulator(
    instructions: str, provider: ModelProvider, usage_meter: UsageMeter
) -> ProviderUserSimulator:
    """Build the user simulator shared by every config.

    Args:
        instructions: The task's user scenario.
        provider: The model provider.
        usage_meter: Usage meter for this conversation.

    Returns:
        The simulator.
    """
    return ProviderUserSimulator(
        instructions,
        provider,
        USER_SIMULATOR_TIER,
        USER_SIMULATOR_REASONING_EFFORT,
        usage_meter,
    )
