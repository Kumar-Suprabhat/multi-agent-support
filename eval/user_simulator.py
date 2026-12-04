"""The tau2 user simulator, with its model calls routed through the provider."""

from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage
from tau2.user.user_simulator import UserSimulator, UserState
from tau2.user.user_simulator_base import ValidUserInputMessage

from support_agent.agents.tau2_message_conversion import tau2_messages_to_openai_format
from support_agent.config.constants import ModelTier
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider


class ProviderUserSimulator(UserSimulator[UserState]):
    """tau2's simulator and prompts unchanged; only the model call differs.

    Retail defines no user tools, so this never handles simulator tool calls.

    Args:
        instructions: The task's user scenario.
        provider: The model provider.
        model_tier: The tier serving the simulator.
        reasoning_effort: Reasoning effort.
        usage_meter: Usage meter for this conversation.
    """

    def __init__(
        self,
        instructions: str,
        provider: ModelProvider,
        model_tier: ModelTier,
        reasoning_effort: str,
        usage_meter: UsageMeter,
    ) -> None:
        super().__init__(llm=provider.resolve_model_name(model_tier), instructions=instructions)
        self._provider = provider
        self._model_tier = model_tier
        self._reasoning_effort = reasoning_effort
        self._usage_meter = usage_meter

    def _generate_next_message(
        self, message: ValidUserInputMessage, state: UserState
    ) -> UserMessage:
        """Generate the simulated user's reply; provider errors reach the harness."""
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        elif isinstance(message, ToolMessage) or message.has_content() or message.is_tool_call():
            state.messages.append(message)
        completion = self._provider.complete_chat(
            self._model_tier,
            tau2_messages_to_openai_format(state.system_messages + state.flip_roles()),
            reasoning_effort=self._reasoning_effort,
            observation_name="simulated_customer",
        )
        self._usage_meter.record_model_call(completion.usage)
        return UserMessage(
            role="user",
            content=completion.content,
            cost=completion.usage.cost_usd,
            usage={
                "completion_tokens": completion.usage.output_tokens,
                "prompt_tokens": completion.usage.input_tokens,
            },
            generation_time_seconds=completion.latency_seconds,
        )
