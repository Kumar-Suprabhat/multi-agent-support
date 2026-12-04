"""Per-conversation usage accounting."""

from pydantic import BaseModel

from support_agent.providers.model_provider import TokenUsage


class UsageMeter(BaseModel):
    """Accumulates usage for one participant in one conversation.

    Lives outside the conversation messages so spend is still known when a
    conversation dies partway through.
    """

    model_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    # True once any call reported no cost, so cost_usd is a lower bound.
    is_cost_incomplete: bool = False

    def record_model_call(self, usage: TokenUsage) -> None:
        """Record the usage of one model call.

        Args:
            usage: Token counts and cost from the provider.
        """
        self.model_call_count += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_read_tokens += usage.cache_read_tokens
        self.cache_write_tokens += usage.cache_write_tokens
        self.reasoning_tokens += usage.reasoning_tokens
        if usage.cost_usd is None:
            self.is_cost_incomplete = True
        else:
            self.cost_usd += usage.cost_usd
