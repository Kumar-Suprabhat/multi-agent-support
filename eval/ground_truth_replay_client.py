"""A stand-in model client that replays a task's ground-truth actions, for mechanism tests.

It answers every agent in C2 and C3 by system prompt, as a real model would be asked: triage
names the task's ground-truth intents, the supervisor routes straight to action, the action
agent proposes the ground-truth actions in order, the verifier approves, and the simulated
customer asks once and then stops. No model
is called, so a run costs nothing and exercises the system's plumbing, not a model's judgement.
"""

import json
from types import SimpleNamespace
from typing import Any

from tau2.data_model.tasks import Action

from support_agent.agents.supervisor_agent import SUPERVISOR_SYSTEM_PROMPT
from support_agent.agents.triage_agent import TRIAGE_AGENT_SYSTEM_PROMPT
from support_agent.agents.verifier_agent import VERIFIER_INSTRUCTIONS

CUSTOMER_OPENING_MESSAGE = "I need help with my orders."
CUSTOMER_STOP_MESSAGE = "###STOP###"
FINAL_AGENT_MESSAGE = "Everything you asked for is done."
# The system prompt plus tau2's fixed greeting: the customer's first turn.
CUSTOMER_FIRST_TURN_MESSAGE_COUNT = 2


def build_tool_call_id(action: Action) -> str:
    """Return the tool-call ID the replay gives an action, so a test can find its request."""
    return f"call_{action.action_id}"


def _build_completion(message: SimpleNamespace, finish_reason: str) -> SimpleNamespace:
    """Wrap a message the way the OpenAI client returns a completion, with zero usage."""
    usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0, cost=0.0)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=usage,
        model="ground-truth-replay",
    )


def _build_text_completion(content: str) -> SimpleNamespace:
    """A completion carrying text."""
    return _build_completion(
        SimpleNamespace(content=content, tool_calls=None, refusal=None), "stop"
    )


def _build_tool_call_completion(action: Action) -> SimpleNamespace:
    """A completion asking for one tool call."""
    raw_tool_call = SimpleNamespace(
        id=build_tool_call_id(action),
        function=SimpleNamespace(name=action.name, arguments=json.dumps(action.arguments)),
    )
    message = SimpleNamespace(content=None, tool_calls=[raw_tool_call], refusal=None)
    return _build_completion(message, "tool_calls")


class GroundTruthReplayClient:
    """Answers C2's model calls from a task's ground truth instead of a model.

    Args:
        actions: The task's ground-truth actions, proposed in order, one per action request.
        triage_intents: The intent values triage should name, so every write is in scope.
    """

    def __init__(self, actions: list[Action], triage_intents: list[str]) -> None:
        self._remaining_actions = list(actions)
        self._triage_reply = json.dumps(
            {"intents": triage_intents, "urgency": "normal", "entities": [], "needs_human": False}
        )
        self._route_reply = json.dumps(
            {"next_agent": "action", "reason": "Ground-truth replay.", "policy_question": None}
        )
        # Ground truth is policy-compliant by construction, so the verifier approves it.
        self._verdict_reply = json.dumps({"is_approved": True, "violations": [], "revision": None})
        # The provider calls client.chat.completions.create, as on the OpenAI client.
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

    def _create_completion(self, **request_fields: Any) -> SimpleNamespace:
        """Answer one chat-completion request."""
        messages = request_fields["messages"]
        system_prompt = messages[0]["content"]
        if system_prompt == TRIAGE_AGENT_SYSTEM_PROMPT:
            return _build_text_completion(self._triage_reply)
        if system_prompt == SUPERVISOR_SYSTEM_PROMPT:
            return _build_text_completion(self._route_reply)
        if system_prompt.startswith(VERIFIER_INSTRUCTIONS):
            return _build_text_completion(self._verdict_reply)
        if not request_fields.get("tools"):
            if len(messages) <= CUSTOMER_FIRST_TURN_MESSAGE_COUNT:
                return _build_text_completion(CUSTOMER_OPENING_MESSAGE)
            return _build_text_completion(CUSTOMER_STOP_MESSAGE)
        if self._remaining_actions:
            return _build_tool_call_completion(self._remaining_actions.pop(0))
        return _build_text_completion(FINAL_AGENT_MESSAGE)
