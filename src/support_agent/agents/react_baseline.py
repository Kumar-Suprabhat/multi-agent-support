"""C0: the single ReAct agent with every tool and the policy in the prompt.

Extends tau2's own LLMAgent so the prompt is the benchmark's baseline prompt; only the
model call changes. tau2's orchestrator owns the loop, calling this once per ReAct step
and executing the requested tools itself, so C0 needs no graph of its own.
"""

from typing import Any

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage
from tau2.environment.tool import Tool

from support_agent.agents.tau2_message_conversion import (
    completion_to_assistant_message,
    tau2_messages_to_openai_format,
)
from support_agent.config.constants import ModelTier
from support_agent.observability.cost import UsageMeter
from support_agent.observability.graph_trace import GraphTrace
from support_agent.observability.knowledge_trace import KnowledgeConsultation
from support_agent.providers import ModelProvider


class ReactBaselineAgent(LLMAgent[LLMAgentState]):
    """tau2's baseline agent, with model calls routed through the provider.

    Args:
        tools: Every tool in the environment.
        domain_policy: The full policy text, placed in the system prompt.
        provider: The model provider.
        model_tier: The tier serving this agent.
        reasoning_effort: Reasoning effort.
        usage_meter: Usage meter for this conversation.
    """

    # How this agent's model calls are named in traces; subclasses that play another role
    # override it.
    observation_name = "react_agent"

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        provider: ModelProvider,
        model_tier: ModelTier,
        reasoning_effort: str,
        usage_meter: UsageMeter,
    ) -> None:
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=provider.resolve_model_name(model_tier),
        )
        self._provider = provider
        self._model_tier = model_tier
        self._reasoning_effort = reasoning_effort
        self._usage_meter = usage_meter
        # These stay empty unless a subclass fills them; the harness records them per trial.
        self.knowledge_consultations: list[KnowledgeConsultation] = []
        self.blocked_tool_names: list[str] = []
        self.graph_trace: GraphTrace | None = None

    def _build_tool_schemas(self) -> list[dict]:
        """Return the schemas of the tools offered to the model."""
        return [tool.openai_schema for tool in self.tools]

    def _build_request_messages(self, state: LLMAgentState) -> list[dict[str, Any]]:
        """Return the messages sent to the model: the system prompt, then the conversation."""
        return tau2_messages_to_openai_format(state.system_messages + state.messages)

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> AssistantMessage:
        """Generate the next message; provider errors propagate to the harness."""
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        completion = self._provider.complete_chat(
            self._model_tier,
            self._build_request_messages(state),
            tools=self._build_tool_schemas(),
            reasoning_effort=self._reasoning_effort,
            observation_name=self.observation_name,
        )
        self._usage_meter.record_model_call(completion.usage)
        return completion_to_assistant_message(completion)
