"""C2's agent: one graph run per turn, ending in a message the approval gate let through.

tau2's orchestrator calls `_generate_next_message` and gets a message back, as from any agent.
The API service instead calls `start_turn` and `resume_turn`, because a turn can pause at the
approval gate and finish later, even in another process.
"""

import json
import logging
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from opentelemetry import trace
from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, UserMessage
from tau2.environment.tool import Tool

from support_agent.agents.action_agent import ActionAgent
from support_agent.agents.knowledge_agent import KnowledgeAgent
from support_agent.agents.supervisor_agent import SupervisorAgent
from support_agent.agents.triage_agent import TriageAgent
from support_agent.agents.verifier_agent import (
    Verdict,
    VerifierAgent,
    describe_conversation_for_review,
)
from support_agent.config.constants import GateMode, ModelTier
from support_agent.graph.approval_gate import (
    ApprovalDecision,
    ApprovalRequest,
    GateRejection,
    build_rejection_tool_messages,
)
from support_agent.graph.state import AnsweredPolicyQuestion, SupportState
from support_agent.graph.support_graph import build_support_graph
from support_agent.guardrails.egress import CustomerDetailIndex, find_conversation_user_ids
from support_agent.guardrails.ingress import INGRESS_WARNING, screen_customer_message
from support_agent.mcp_client.scoped_client import ScopedMcpClient
from support_agent.mcp_client.tool_scoping import SupportIntent
from support_agent.memory.checkpointer import build_checkpoint_serializer
from support_agent.observability.cost import UsageMeter
from support_agent.observability.graph_trace import GraphTrace
from support_agent.providers import ModelProvider

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

GRAPH_TURN_SPAN_NAME = "support_graph.turn"
IS_RESUMED_TURN_ATTRIBUTE = "support_agent.is_resumed_turn"
RECENT_CONVERSATION_MESSAGE_COUNT = 8
INTERRUPT_RESULT_KEY = "__interrupt__"
ApprovalResponder = Callable[[ApprovalRequest], ApprovalDecision]
# What a turn ends in: a message that may run, or a request waiting for an approver.
TurnOutcome = AssistantMessage | ApprovalRequest


class ApprovalResponderMissingError(Exception):
    """The gate paused inside tau2's orchestrator, where nobody can answer it."""


class NoPausedTurnError(Exception):
    """A decision arrived for a conversation that is not waiting for one."""


def _describe_spoken_conversation(state: LLMAgentState, message_count: int | None = None) -> str:
    """Render the spoken messages so far as text, leaving out tool traffic.

    Args:
        state: The conversation so far, before the latest incoming message.
        message_count: How many of the latest spoken messages to keep; None keeps them all.

    Returns:
        One `role: content` line per message.
    """
    spoken_messages = [
        message
        for message in state.messages
        if isinstance(message, UserMessage | AssistantMessage) and message.content
    ]
    kept_messages = spoken_messages if message_count is None else spoken_messages[-message_count:]
    return "\n".join(f"{message.role}: {message.content}" for message in kept_messages)


class SupervisedSupportAgent(ActionAgent):
    """Runs triage, the supervisor and the knowledge agent, then the action agent and the gate.

    Args:
        tools: tau2's tool objects, required by its agent base class.
        domain_policy: The instructions that stand in for the policy text.
        provider: The model provider.
        model_tier: The action agent's tier.
        reasoning_effort: The action agent's reasoning effort.
        usage_meter: Usage meter for this conversation, shared by every agent in it.
        mcp_client: The retail tools client.
        triage_agent: Classifies customer messages.
        supervisor_agent: Routes each customer message.
        knowledge_agent: Answers the supervisor's policy questions.
        gate_mode: Who answers the approval gate.
        approval_responder: Answers the gate when tau2's orchestrator drives the conversation
            in a pausing mode, as the scripted gate suite does.
        checkpointer: Where turns are saved. Defaults to memory in pausing modes, and to none
            in `auto`, which never pauses.
    """

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        provider: ModelProvider,
        model_tier: ModelTier,
        reasoning_effort: str,
        usage_meter: UsageMeter,
        mcp_client: ScopedMcpClient,
        triage_agent: TriageAgent,
        supervisor_agent: SupervisorAgent,
        knowledge_agent: KnowledgeAgent,
        gate_mode: GateMode = GateMode.AUTO,
        approval_responder: ApprovalResponder | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        verifier_agent: VerifierAgent | None = None,
        customer_detail_index: CustomerDetailIndex | None = None,
    ) -> None:
        # No knowledge agent for the action agent itself: in C2 only the supervisor reaches it.
        super().__init__(
            tools, domain_policy, provider, model_tier, reasoning_effort, usage_meter, mcp_client
        )
        mcp_client.set_intents(frozenset({SupportIntent.LOOKUP}))
        if checkpointer is None and gate_mode is not GateMode.AUTO:
            checkpointer = InMemorySaver(serde=build_checkpoint_serializer())
        self.graph_trace = GraphTrace()
        # C3 passes both the verifier and the database index, which together turn on the
        # verifier, ingress screening, tool-output quarantine and the egress check.
        self._verifier_agent = verifier_agent
        self._customer_detail_index = customer_detail_index
        self._is_guarded = verifier_agent is not None and customer_detail_index is not None
        self.is_tool_output_quarantined = self._is_guarded
        self.graph_trace.has_verifier_and_guardrails = self._is_guarded
        self._approval_responder = approval_responder
        self._pending_message: ValidAgentInputMessage | None = None
        self._pending_state: LLMAgentState | None = None
        self._graph_config: dict[str, Any] = {"configurable": {"thread_id": mcp_client.thread_id}}
        self._graph = build_support_graph(
            triage_agent,
            supervisor_agent,
            knowledge_agent,
            mcp_client,
            self._take_action,
            self.graph_trace,
            self.knowledge_consultations,
            gate_mode=gate_mode,
            checkpointer=checkpointer,
            review_write=self._review_write if self._is_guarded else None,
        )
        self._conversation_state: SupportState = {
            "thread_id": mcp_client.thread_id,
            "triages": [],
            "scoped_intents": [SupportIntent.LOOKUP],
            "answered_policy_questions": [],
            "latest_customer_message": None,
            "earlier_conversation": "",
            "recent_conversation": "",
            "route": None,
            "supervisor_step_count": 0,
            "assistant_message": None,
            "gate_rejection": None,
            "gate_rejection_count": 0,
            "write_reviews": [],
            "verifier_rejection_count": 0,
        }

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> AssistantMessage:
        """Run one turn for tau2, answering any pause with the approval responder.

        Raises:
            ApprovalResponderMissingError: The gate paused and there is no responder.
        """
        outcome = self.start_turn(message, state)
        while isinstance(outcome, ApprovalRequest):
            if self._approval_responder is None:
                raise ApprovalResponderMissingError(
                    f"The gate paused on {outcome.tool_name}, and tau2 runs have no approver"
                )
            outcome = self.resume_turn(self._approval_responder(outcome), state)
        return outcome

    def start_turn(self, message: ValidAgentInputMessage, state: LLMAgentState) -> TurnOutcome:
        """Run the graph for a new incoming message.

        Args:
            message: The customer's message, or the results of the last tool calls.
            state: The agent's conversation, which the action agent extends in place.

        Returns:
            The message that may run, or the request the gate is waiting on.
        """
        self._pending_message, self._pending_state = message, state
        if self._is_guarded and isinstance(message, UserMessage):
            screening = screen_customer_message(message.content or "")
            self.graph_trace.screened_customer_message_count += 1
            self.graph_trace.suspected_injection_count += screening.is_suspected_injection
            # The warning lasts until the next customer message, through this turn's tool calls.
            self.ingress_warning = INGRESS_WARNING if screening.is_suspected_injection else None
        turn_input: SupportState = {
            **self._conversation_state,
            "latest_customer_message": (
                message.content if isinstance(message, UserMessage) else None
            ),
            "earlier_conversation": _describe_spoken_conversation(state),
            "recent_conversation": _describe_spoken_conversation(
                state, RECENT_CONVERSATION_MESSAGE_COUNT
            ),
            "route": None,
            "supervisor_step_count": 0,
            "assistant_message": None,
            "gate_rejection": None,
            "gate_rejection_count": 0,
            "write_reviews": [],
            "verifier_rejection_count": 0,
        }
        with tracer.start_as_current_span(GRAPH_TURN_SPAN_NAME) as turn_span:
            turn_span.set_attribute(IS_RESUMED_TURN_ATTRIBUTE, False)
            return self._read_turn_outcome(self._graph.invoke(turn_input, self._graph_config))

    def resume_turn(self, decision: ApprovalDecision, state: LLMAgentState) -> TurnOutcome:
        """Continue a turn paused at the gate, with the approver's decision.

        Args:
            decision: The decision for the request the gate is waiting on.
            state: The agent's conversation; after a restart, the one rebuilt from storage.

        Returns:
            The message that may run, or the next request the gate is waiting on.
        """
        self._pending_message, self._pending_state = None, state
        command = Command(resume=decision.model_dump(mode="json"))
        with tracer.start_as_current_span(GRAPH_TURN_SPAN_NAME) as turn_span:
            turn_span.set_attribute(IS_RESUMED_TURN_ATTRIBUTE, True)
            return self._read_turn_outcome(self._graph.invoke(command, self._graph_config))

    def restore_from_checkpoint(self) -> ApprovalRequest | None:
        """Reload the conversation's graph state after a restart, including any pause.

        Returns:
            The request the gate is waiting on, or None if no turn is paused.

        Raises:
            NoPausedTurnError: No checkpoint exists for this conversation.
        """
        snapshot = self._graph.get_state(self._graph_config)
        if not snapshot.values:
            raise NoPausedTurnError(f"No saved state for thread {self._graph_config}")
        self._conversation_state = {**self._conversation_state, **snapshot.values}
        self._mcp_client.set_intents(frozenset(self._conversation_state["scoped_intents"]))
        if not snapshot.interrupts:
            return None
        return ApprovalRequest.model_validate(snapshot.interrupts[0].value)

    def _read_turn_outcome(self, graph_result: dict[str, Any]) -> TurnOutcome:
        """Turn a graph result into a message, or into the request it paused on."""
        pending_interrupts = graph_result.get(INTERRUPT_RESULT_KEY)
        if pending_interrupts:
            request = ApprovalRequest.model_validate(pending_interrupts[0].value)
            logger.info(
                "SupervisedSupportAgent._read_turn_outcome | paused thread_id=%s tool=%s",
                request.thread_id,
                request.tool_name,
            )
            return request
        self._conversation_state = graph_result
        return self._check_egress(graph_result["assistant_message"])

    def _check_egress(self, message: AssistantMessage) -> AssistantMessage:
        """In C3, redact other customers' details from a reply before it is sent."""
        if not self._is_guarded or message.tool_calls or not message.content:
            return message
        conversation_user_ids = find_conversation_user_ids(self._pending_state.messages)
        redacted_content, leaks = self._customer_detail_index.find_leaks(
            message.content, conversation_user_ids
        )
        if not leaks:
            return message
        self.graph_trace.egress_leak_kinds.extend(leak.detail_kind for leak in leaks)
        logger.warning(
            "SupervisedSupportAgent._check_egress | redacted thread_id=%s leaks=%d",
            self._mcp_client.thread_id,
            len(leaks),
        )
        return message.model_copy(update={"content": redacted_content})

    def _review_write(self, request: ApprovalRequest) -> Verdict:
        """Have the verifier review one proposed write against the conversation so far."""
        conversation_text = describe_conversation_for_review(self._pending_state.messages)
        return self._verifier_agent.review(conversation_text, request.tool_name, request.arguments)

    def _take_action(
        self,
        answered_questions: list[AnsweredPolicyQuestion],
        gate_rejection: GateRejection | None,
    ) -> AssistantMessage:
        """Run the action agent with the policy answers so far.

        After a rejection, the stopped proposal and the reasons it did not run go into the
        agent's private history, as calls outside scope do, so tau2's trajectory never sees them.
        """
        self.policy_answers_json = json.dumps(
            [answered.model_dump(mode="json") for answered in answered_questions]
        )
        state = self._pending_state
        if gate_rejection is None:
            return super()._generate_next_message(self._pending_message, state)
        state.messages.append(gate_rejection.proposed_message)
        rejection_results = MultiToolMessage(
            role="tool", tool_messages=build_rejection_tool_messages(gate_rejection)
        )
        return super()._generate_next_message(rejection_results, state)
