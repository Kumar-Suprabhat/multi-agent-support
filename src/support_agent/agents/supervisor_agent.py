"""The supervisor: routes each customer message to the knowledge or action agent. Calls no tools."""

import json
import logging
from typing import Literal

from pydantic import BaseModel, ValidationError

from support_agent.agents.triage_agent import Triage
from support_agent.config.constants import ModelTier
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider

logger = logging.getLogger(__name__)

# Design v4 puts the whole policy in the action agent's prompt. The earlier wording said it knew
# only the general rules and could not see the rest unless asked, so the supervisor spent hops
# on questions the action agent already had, and a retrieved answer could override that policy.
SUPERVISOR_SYSTEM_PROMPT = """
You coordinate a retail customer service team. The action agent talks to the customer and uses
the store's tools, and already has the whole retail policy in its prompt, including what each
kind of request requires. The knowledge agent can retrieve one clause when citing it would
change the next step. It is not how the action agent learns a rule it already has.

Given the conversation, the latest customer message and its triage, choose the next step:
- "action": the usual next step. The action agent already has the policy, so send the turn
  here unless a retrieved clause would change what it should do.
- "knowledge": ask one narrow policy question only when that retrieved clause would change the
  next step, and the question has not already been answered. Do not ask a question the policy
  already answers.

Reply with one JSON object and nothing else, with the keys "next_agent" ("knowledge" or
"action"), "reason", and "policy_question" (required for "knowledge", otherwise null).
""".strip()


class Route(BaseModel):
    """The supervisor's typed routing decision."""

    next_agent: Literal["knowledge", "action"]
    reason: str
    policy_question: str | None = None


class SupervisorAgent:
    """Decides the next step for one customer message.

    Args:
        provider: The model provider.
        model_tier: The tier serving this agent, `strong` in C2.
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

    def decide_route(
        self,
        recent_conversation: str,
        customer_message: str,
        triage: Triage,
        answered_questions: list[str],
    ) -> Route:
        """Choose the next agent.

        Args:
            recent_conversation: The last few messages, as text.
            customer_message: The customer message being handled.
            triage: Its triage.
            answered_questions: Policy questions already answered in this conversation.

        Returns:
            The route. An unusable reply, or a knowledge route without a question, goes to action.

        Raises:
            ProviderError: The model call failed.
        """
        completion = self._provider.complete_chat(
            self._model_tier,
            [
                {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "recent_conversation": recent_conversation,
                            "customer_message": customer_message,
                            "triage": triage.model_dump(mode="json", exclude={"is_fallback"}),
                            "answered_policy_questions": answered_questions,
                        }
                    ),
                },
            ],
            reasoning_effort=self._reasoning_effort,
            observation_name="supervisor_agent",
        )
        self._usage_meter.record_model_call(completion.usage)
        try:
            route = Route.model_validate_json(completion.content or "")
        except ValidationError:
            logger.warning("SupervisorAgent.decide_route | unusable model reply, routing to action")
            return Route(next_agent="action", reason="The supervisor's reply was unusable.")
        if route.next_agent == "knowledge" and not (route.policy_question or "").strip():
            return Route(next_agent="action", reason="Knowledge was chosen without a question.")
        return route
