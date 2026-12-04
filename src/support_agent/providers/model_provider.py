"""One provider for every model call, over any OpenAI-compatible endpoint.

OpenRouter, OpenAI and vLLM all speak the OpenAI chat protocol, so a backend is only a
base URL, a key, a tier-to-model map and some request extras. Sync because the tau2
orchestrator that drives the evaluation is synchronous.
"""

import json
import logging
import time
from typing import Any

import openai
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind
from pydantic import BaseModel, Field

from support_agent.config.constants import ModelBackend, ModelTier
from support_agent.config.settings import Settings
from support_agent.observability.tracing import (
    CHAT_OPERATION_NAME,
    GEN_AI_OPERATION_NAME,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GENERATION_OBSERVATION_TYPE,
    LANGFUSE_OBSERVATION_COST_DETAILS,
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    LANGFUSE_OBSERVATION_TYPE,
    LANGFUSE_OBSERVATION_USAGE_DETAILS,
    serialize_span_content,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

MODEL_TIER_ATTRIBUTE = "support_agent.model_tier"
FINISH_REASON_TRUNCATED = "length"
FINISH_REASON_FILTERED = "content_filter"
TOKENS_PER_PRICE_UNIT = 1_000_000


class ProviderError(Exception):
    """A model call failed or returned something unusable."""


class TokenUsage(BaseModel):
    """Token counts and billed cost for one model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    # None when the backend reports no cost, e.g. a self-hosted vLLM server.
    cost_usd: float | None = None


class TokenPrices(BaseModel):
    """Prices for one model, for backends that do not report billed cost."""

    input_usd_per_million_tokens: float
    cached_input_usd_per_million_tokens: float
    output_usd_per_million_tokens: float


class RequestedToolCall(BaseModel):
    """A tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


class ChatCompletionResult(BaseModel):
    """A validated model response."""

    content: str | None
    tool_calls: list[RequestedToolCall] = Field(default_factory=list)
    # Thinking blocks must be replayed unchanged on later turns of a tool-calling loop.
    reasoning_details: list[dict[str, Any]] | None = None
    usage: TokenUsage
    served_model: str
    latency_seconds: float


class ModelProvider:
    """Resolves tiers to models on the configured backend and makes the calls.

    Args:
        settings: Application settings.
        client: Preconfigured OpenAI-compatible client. Built from settings when omitted.

    Raises:
        ProviderError: The selected backend is missing its API key.
    """

    def __init__(self, settings: Settings, client: openai.OpenAI | None = None) -> None:
        self._settings = settings
        self._backend = settings.model_backend
        api_key = getattr(settings, f"{self._backend.value}_api_key")
        if client is None and not api_key.get_secret_value():
            raise ProviderError(f"No API key set for model backend '{self._backend.value}'")
        self._client = client or openai.OpenAI(
            api_key=api_key.get_secret_value(),
            base_url=getattr(settings, f"{self._backend.value}_base_url"),
            timeout=settings.model_timeout_seconds,
            max_retries=settings.model_max_retries,
        )

    @property
    def backend(self) -> ModelBackend:
        """The backend serving every tier."""
        return self._backend

    def resolve_model_name(self, model_tier: ModelTier) -> str:
        """Resolve a tier to the configured model on the active backend.

        Args:
            model_tier: The capability tier.

        Returns:
            The backend's model identifier.

        Raises:
            ProviderError: No model is configured for this tier.
        """
        model_name = getattr(self._settings, f"{self._backend.value}_model_{model_tier.value}")
        if not model_name:
            raise ProviderError(
                f"No {model_tier.value} model set for backend {self._backend.value}"
            )
        return model_name

    def validate_tier_configuration(self, model_tier: ModelTier) -> None:
        """Check that a tier can be called and its spend measured, before any money is spent.

        Args:
            model_tier: The capability tier.

        Raises:
            ProviderError: The tier has no model, or its backend needs prices it lacks.
        """
        self.resolve_model_name(model_tier)
        if self._backend is ModelBackend.OPENAI:
            self._resolve_openai_token_prices(model_tier)

    def complete_chat(
        self,
        model_tier: ModelTier,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        observation_name: str | None = None,
    ) -> ChatCompletionResult:
        """Run one chat completion, traced as a generation with its tokens and cost.

        Args:
            model_tier: The capability tier to use.
            messages: OpenAI-format messages, including any system message.
            tools: OpenAI-format tool schemas.
            reasoning_effort: Reasoning effort, sent only to backends that accept it.
            observation_name: Who is calling, e.g. "triage_agent", as the trace shows it.

        Returns:
            The validated response with usage and billed cost.

        Raises:
            ProviderError: The call failed, or the response was refused, truncated,
                empty or malformed.
        """
        model_name = self.resolve_model_name(model_tier)
        with tracer.start_as_current_span(
            observation_name or f"{CHAT_OPERATION_NAME} {model_name}", kind=SpanKind.CLIENT
        ) as generation_span:
            generation_span.set_attributes(
                {
                    LANGFUSE_OBSERVATION_TYPE: GENERATION_OBSERVATION_TYPE,
                    GEN_AI_OPERATION_NAME: CHAT_OPERATION_NAME,
                    GEN_AI_PROVIDER_NAME: self._backend.value,
                    GEN_AI_REQUEST_MODEL: model_name,
                    MODEL_TIER_ATTRIBUTE: model_tier.value,
                }
            )
            if self._settings.tracing_capture_content:
                generation_span.set_attribute(
                    LANGFUSE_OBSERVATION_INPUT, serialize_span_content(messages)
                )
            completion = self._call_model(
                model_tier, model_name, messages, tools, reasoning_effort
            )
            _record_generation_result(
                generation_span, completion, self._settings.tracing_capture_content
            )
            return completion

    def _call_model(
        self,
        model_tier: ModelTier,
        model_name: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        reasoning_effort: str | None,
    ) -> ChatCompletionResult:
        """Make the request and price it. See `complete_chat`.

        Raises:
            ProviderError: The call failed or its response was unusable.
        """
        log_prefix = "ModelProvider.complete_chat"
        # Resolved before the call, so missing prices can never follow a paid request.
        openai_token_prices = (
            self._resolve_openai_token_prices(model_tier)
            if self._backend is ModelBackend.OPENAI
            else None
        )
        optional_request_fields: dict[str, Any] = {"tools": tools} if tools else {}

        call_started_at = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=model_name,
                messages=messages,
                **self._build_backend_request_fields(reasoning_effort),
                **optional_request_fields,
            )
        except openai.APIError as error:
            logger.error(
                "%s | call failed tier=%s model=%s: %s", log_prefix, model_tier, model_name, error
            )
            raise ProviderError(f"Model call failed for {model_name}: {error}") from error
        latency_seconds = time.perf_counter() - call_started_at

        completion = _parse_completion_response(response, model_name, latency_seconds)
        if openai_token_prices is not None:
            completion.usage.cost_usd = _calculate_cost_usd(completion.usage, openai_token_prices)
        logger.debug(
            "%s | tier=%s model=%s in=%d out=%d cost=%s latency=%.2fs",
            log_prefix,
            model_tier,
            completion.served_model,
            completion.usage.input_tokens,
            completion.usage.output_tokens,
            completion.usage.cost_usd,
            latency_seconds,
        )
        return completion

    def _build_backend_request_fields(self, reasoning_effort: str | None) -> dict[str, Any]:
        """Build backend-specific request fields, including the output token limit."""
        max_output_tokens = self._settings.model_max_tokens
        if self._backend is ModelBackend.VLLM:
            return {"max_tokens": max_output_tokens}
        if self._backend is ModelBackend.OPENAI:
            # OpenAI deprecated max_tokens, and its o-series models reject it.
            request_fields: dict[str, Any] = {"max_completion_tokens": max_output_tokens}
            if reasoning_effort and self._settings.openai_send_reasoning_effort:
                request_fields["reasoning_effort"] = reasoning_effort
            return request_fields
        openrouter_fields: dict[str, Any] = {
            "provider": {
                "only": [self._settings.openrouter_upstream_provider],
                "allow_fallbacks": False,
            },
            # Moves the cache breakpoint forward as the conversation grows.
            "cache_control": {"type": "ephemeral"},
        }
        if reasoning_effort:
            openrouter_fields["reasoning"] = {"effort": reasoning_effort}
        return {"max_tokens": max_output_tokens, "extra_body": openrouter_fields}

    def _resolve_openai_token_prices(self, model_tier: ModelTier) -> TokenPrices:
        """Read a tier's prices from settings, or raise ProviderError naming what is missing."""
        price_fields = {
            field_name: f"openai_{model_tier.value}_{field_name}"
            for field_name in TokenPrices.model_fields
        }
        prices = {
            field_name: getattr(self._settings, setting_name)
            for field_name, setting_name in price_fields.items()
        }
        missing_settings = [
            price_fields[field_name].upper()
            for field_name, price in prices.items()
            if price is None
        ]
        if missing_settings:
            raise ProviderError(
                f"Spend cannot be measured without these settings: {', '.join(missing_settings)}"
            )
        return TokenPrices(**prices)


def _record_generation_result(
    generation_span: Span, completion: ChatCompletionResult, is_content_captured: bool
) -> None:
    """Put a call's served model, tokens and cost on its span, and its reply if captured."""
    usage = completion.usage
    generation_span.set_attributes(
        {
            GEN_AI_RESPONSE_MODEL: completion.served_model,
            GEN_AI_USAGE_INPUT_TOKENS: usage.input_tokens,
            GEN_AI_USAGE_OUTPUT_TOKENS: usage.output_tokens,
            # Langfuse's own keys, so cached and reasoning tokens show apart from the rest.
            LANGFUSE_OBSERVATION_USAGE_DETAILS: serialize_span_content(
                {
                    "input": usage.input_tokens,
                    "output": usage.output_tokens,
                    "cache_read_input_tokens": usage.cache_read_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                }
            ),
        }
    )
    # The cost this project accounts, not Langfuse's own price table, so the two never differ.
    if usage.cost_usd is not None:
        generation_span.set_attribute(
            LANGFUSE_OBSERVATION_COST_DETAILS, serialize_span_content({"total": usage.cost_usd})
        )
    if is_content_captured:
        generation_span.set_attribute(
            LANGFUSE_OBSERVATION_OUTPUT,
            serialize_span_content(
                {
                    "content": completion.content,
                    "tool_calls": [tool_call.model_dump() for tool_call in completion.tool_calls],
                }
            ),
        )


def _calculate_cost_usd(usage: TokenUsage, token_prices: TokenPrices) -> float | None:
    """Price a call from its tokens; None if the response reported no token counts."""
    if not usage.input_tokens and not usage.output_tokens:
        return None
    # Reported input tokens include the cached ones, which are charged at their own rate.
    uncached_input_tokens = max(usage.input_tokens - usage.cache_read_tokens, 0)
    price_weighted_tokens = (
        uncached_input_tokens * token_prices.input_usd_per_million_tokens
        + usage.cache_read_tokens * token_prices.cached_input_usd_per_million_tokens
        # Reasoning tokens are already inside output tokens and billed at the output rate.
        + usage.output_tokens * token_prices.output_usd_per_million_tokens
    )
    return price_weighted_tokens / TOKENS_PER_PRICE_UNIT


def _parse_completion_response(
    response: Any, requested_model: str, latency_seconds: float
) -> ChatCompletionResult:
    """Validate a raw completion into a ChatCompletionResult, or raise ProviderError."""
    # OpenRouter can return HTTP 200 with an error body and no choices.
    if not getattr(response, "choices", None):
        error_body = getattr(response, "error", None)
        raise ProviderError(f"No choices returned by {requested_model}: {error_body}")

    first_choice = response.choices[0]
    response_message = first_choice.message
    if first_choice.finish_reason == FINISH_REASON_FILTERED or getattr(
        response_message, "refusal", None
    ):
        raise ProviderError(f"Response refused by {requested_model}: {response_message.refusal}")
    if first_choice.finish_reason == FINISH_REASON_TRUNCATED:
        raise ProviderError(f"Response truncated at max_tokens by {requested_model}")

    tool_calls = _parse_tool_calls(response_message.tool_calls or [], requested_model)
    if not response_message.content and not tool_calls:
        raise ProviderError(f"Empty response from {requested_model}")

    return ChatCompletionResult(
        content=response_message.content or None,
        tool_calls=tool_calls,
        reasoning_details=getattr(response_message, "reasoning_details", None) or None,
        usage=_parse_token_usage(getattr(response, "usage", None)),
        served_model=getattr(response, "model", None) or requested_model,
        latency_seconds=latency_seconds,
    )


def _parse_tool_calls(raw_tool_calls: list[Any], model_name: str) -> list[RequestedToolCall]:
    """Decode tool call arguments, which arrive as JSON strings."""
    parsed_tool_calls = []
    for raw_tool_call in raw_tool_calls:
        try:
            arguments = json.loads(raw_tool_call.function.arguments or "{}")
        except json.JSONDecodeError as error:
            raise ProviderError(f"Invalid tool arguments from {model_name}: {error}") from error
        parsed_tool_calls.append(
            RequestedToolCall(
                id=raw_tool_call.id, name=raw_tool_call.function.name, arguments=arguments
            )
        )
    return parsed_tool_calls


def _parse_token_usage(raw_usage: Any) -> TokenUsage:
    """Read token counts and billed cost; absent fields stay at their defaults."""
    if raw_usage is None:
        return TokenUsage()
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    completion_details = getattr(raw_usage, "completion_tokens_details", None)
    return TokenUsage(
        input_tokens=raw_usage.prompt_tokens or 0,
        output_tokens=raw_usage.completion_tokens or 0,
        cache_read_tokens=getattr(prompt_details, "cached_tokens", 0) or 0,
        cache_write_tokens=getattr(prompt_details, "cache_write_tokens", 0) or 0,
        reasoning_tokens=getattr(completion_details, "reasoning_tokens", 0) or 0,
        cost_usd=getattr(raw_usage, "cost", None),
    )
