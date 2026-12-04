"""Conversion between tau2 messages and the OpenAI chat format."""

from typing import Any

from tau2.data_model.message import AssistantMessage, Message, ToolCall
from tau2.utils.llm_utils import to_litellm_messages

from support_agent.providers.model_provider import ChatCompletionResult

REASONING_DETAILS_KEY = "reasoning_details"


def tau2_messages_to_openai_format(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert tau2 messages to OpenAI format, replaying any thinking blocks.

    Args:
        messages: tau2 conversation messages.

    Returns:
        One OpenAI-format message per input message.
    """
    openai_messages = []
    for tau2_message in messages:
        for openai_message in to_litellm_messages([tau2_message]):
            if not openai_message.get("tool_calls"):
                openai_message.pop("tool_calls", None)
            for tool_call in openai_message.get("tool_calls", []):
                # tau2 adds a top-level name for LiteLLM; it is not in the OpenAI schema.
                tool_call.pop("name", None)
            if isinstance(tau2_message, AssistantMessage) and tau2_message.raw_data:
                reasoning_details = tau2_message.raw_data.get(REASONING_DETAILS_KEY)
                if reasoning_details:
                    openai_message[REASONING_DETAILS_KEY] = reasoning_details
            openai_messages.append(openai_message)
    return openai_messages


def completion_to_assistant_message(completion: ChatCompletionResult) -> AssistantMessage:
    """Convert a provider completion into a tau2 assistant message.

    Args:
        completion: The validated model response.

    Returns:
        The tau2 message, with thinking blocks kept in raw_data for replay.
    """
    tool_calls = [
        ToolCall(
            id=requested_call.id,
            name=requested_call.name,
            arguments=requested_call.arguments,
            requestor="assistant",
        )
        for requested_call in completion.tool_calls
    ]
    return AssistantMessage(
        role="assistant",
        content=completion.content,
        tool_calls=tool_calls or None,
        cost=completion.usage.cost_usd,
        usage={
            "completion_tokens": completion.usage.output_tokens,
            "prompt_tokens": completion.usage.input_tokens,
        },
        raw_data=(
            {REASONING_DETAILS_KEY: completion.reasoning_details}
            if completion.reasoning_details
            else None
        ),
        generation_time_seconds=completion.latency_seconds,
    )
