"""The triage agent: on each customer message, lists every intent in the conversation so far.

Its intents set the tool scope, so a missed intent removes a tool the model then never sees.
It reads the whole conversation, not the latest message alone, because a follow-up such as
"yes" or "and the other order" names no intent of its own (the scoping analysis in
report/RESULTS_TECHNICAL.md).
"""

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from support_agent.config.constants import ModelTier
from support_agent.mcp_client.tool_scoping import SupportIntent
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider

logger = logging.getLogger(__name__)

CHANGE_INTENTS = [intent for intent in SupportIntent if intent is not SupportIntent.LOOKUP]
TRIAGE_AGENT_SYSTEM_PROMPT = f"""
You read a retail customer service conversation and list every kind of change the customer wants.

Reply with one JSON object and nothing else, with these keys:
- "intents": every kind of change the customer has asked for, or said they may want, anywhere in
  the conversation so far, from {", ".join(intent.value for intent in CHANGE_INTENTS)}. Keep
  earlier requests in the list even after they are done. Use [] when the customer only wants
  information or has not yet said what they want. "modify_order" covers a pending order's
  address, payment or items; "modify_profile" covers the default address on the account. If you
  cannot tell two kinds apart, such as a return and an exchange, list both.
- "urgency": "low", "normal" or "high".
- "entities": order IDs, item names and product names the conversation mentions, as strings.
- "needs_human": true only if the customer explicitly asks for a human.
""".strip()


class Triage(BaseModel):
    """Triage's typed handoff to the supervisor."""

    # Every change asked for so far; lookup is always in scope, so it need not be listed.
    intents: list[SupportIntent] = Field(default_factory=list)
    # Requested by the prompt and validated, but nothing routes on these yet. They stay so the
    # prompt matches the one every recorded C2 and C3 run used; drop them before a fresh run, or
    # wire `needs_human` to escalation.
    urgency: Literal["low", "normal", "high"] = "normal"
    entities: list[str] = Field(default_factory=list)
    needs_human: bool = False
    # True when the model's reply was unusable and this is the safe default instead.
    is_fallback: bool = False


class TriageAgent:
    """Lists the intents of a conversation each time the customer speaks.

    Args:
        provider: The model provider.
        model_tier: The tier serving this agent, `cheap` in C2.
        reasoning_effort: Reasoning effort.
        usage_meter: Usage meter for this conversation.
    """

    def __init__(
        self,
        provider: ModelProvider,
        model_tier: ModelTier,
        reasoning_effort: str,
        usage_meter: UsageMeter,
    ) -> None:
        self._provider = provider
        self._model_tier = model_tier
        self._reasoning_effort = reasoning_effort
        self._usage_meter = usage_meter

    def classify(self, earlier_conversation: str, customer_message: str) -> Triage:
        """List the intents of the conversation up to and including a customer message.

        Args:
            earlier_conversation: The spoken messages before it, as text.
            customer_message: The latest customer message.

        Returns:
            The triage, or a fallback with no intents if the model's reply is unusable.

        Raises:
            ProviderError: The model call failed.
        """
        completion = self._provider.complete_chat(
            self._model_tier,
            [
                {"role": "system", "content": TRIAGE_AGENT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "earlier_conversation": earlier_conversation,
                            "latest_customer_message": customer_message,
                        }
                    ),
                },
            ],
            reasoning_effort=self._reasoning_effort,
            observation_name="triage_agent",
        )
        self._usage_meter.record_model_call(completion.usage)
        try:
            return Triage.model_validate_json(completion.content or "")
        except ValidationError:
            logger.warning("TriageAgent.classify | unusable model reply, adding no intents")
            # No intents adds no write tools, so a bad reply can never widen the scope.
            return Triage(is_fallback=True)
