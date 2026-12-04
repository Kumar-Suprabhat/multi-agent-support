"""The support graph: triage, the supervisor, knowledge or action, then the approval gate.

C3 adds the verifier between the action agent and the gate. One run of the graph is one agent
turn. It ends at the gate, whose approved message goes back to tau2's orchestrator (or the API
service), which executes and records every tool call, so tau2's grading still works.
"""

import logging
from collections.abc import Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from tau2.data_model.message import AssistantMessage

from support_agent.agents.knowledge_agent import KnowledgeAgent
from support_agent.agents.supervisor_agent import Route, SupervisorAgent
from support_agent.agents.triage_agent import TriageAgent
from support_agent.agents.verifier_agent import Verdict
from support_agent.config.constants import (
    MAX_GATE_REJECTIONS_PER_TURN,
    MAX_SUPERVISOR_STEPS_PER_TURN,
    MAX_VERIFIER_REJECTIONS_PER_TURN,
    ApprovalVerdict,
    GateMode,
)
from support_agent.graph.approval_gate import (
    ApprovalDecision,
    ApprovalRequest,
    GatedToolCall,
    GateRejection,
    WriteReview,
    apply_approved_edits,
    build_approval_requests,
    decide_from_verdict,
    parse_approval_decision,
)
from support_agent.graph.state import AnsweredPolicyQuestion, SupportState
from support_agent.mcp_client.scoped_client import ScopedMcpClient
from support_agent.mcp_client.tool_scoping import SupportIntent
from support_agent.observability.graph_trace import (
    GateDecisionRecord,
    GraphTrace,
    VerifierRecord,
)
from support_agent.observability.knowledge_trace import KnowledgeConsultation
from support_agent.observability.tracing import THREAD_ID_ATTRIBUTE

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

NODE_SPAN_NAME_PREFIX = "graph."
PAUSED_FOR_APPROVAL_ATTRIBUTE = "support_agent.paused_for_approval"
TRIAGE_NODE = "triage"
SUPERVISOR_NODE = "supervisor"
KNOWLEDGE_NODE = "knowledge"
ACTION_NODE = "action"
VERIFIER_NODE = "verifier"
APPROVAL_GATE_NODE = "approval_gate"
ActionTaker = Callable[[list[AnsweredPolicyQuestion], GateRejection | None], AssistantMessage]
# Reviews one proposed write; in C3, the verifier agent with the conversation so far.
WriteReviewer = Callable[[ApprovalRequest], Verdict]


class GateRejectionLimitError(Exception):
    """The action agent kept proposing calls the approver rejected, within one turn."""


def trace_node(
    node_name: str, run_node: Callable[[SupportState], dict]
) -> Callable[[SupportState], dict]:
    """Wrap a graph node so each run of it is a span, named after the node.

    Args:
        node_name: The node's name in the graph.
        run_node: The node function.

    Returns:
        A node function with the same behaviour, traced.
    """

    def run_node_in_span(state: SupportState) -> dict:
        """Run the node in its span. A pause for approval is recorded, not marked an error."""
        with tracer.start_as_current_span(
            NODE_SPAN_NAME_PREFIX + node_name,
            record_exception=False,
            set_status_on_exception=False,
        ) as node_span:
            node_span.set_attribute(THREAD_ID_ATTRIBUTE, state["thread_id"])
            try:
                return run_node(state)
            except GraphInterrupt:
                # LangGraph pauses a graph by raising this; the node reruns on resume.
                node_span.set_attribute(PAUSED_FOR_APPROVAL_ATTRIBUTE, True)
                raise
            except Exception as error:  # noqa: BLE001 - recorded on the span, then re-raised
                node_span.record_exception(error)
                node_span.set_status(Status(StatusCode.ERROR, str(error)))
                raise

    return run_node_in_span


def build_support_graph(
    triage_agent: TriageAgent,
    supervisor_agent: SupervisorAgent,
    knowledge_agent: KnowledgeAgent,
    retail_mcp_client: ScopedMcpClient,
    take_action: ActionTaker,
    graph_trace: GraphTrace,
    knowledge_consultations: list[KnowledgeConsultation],
    gate_mode: GateMode = GateMode.AUTO,
    checkpointer: BaseCheckpointSaver | None = None,
    review_write: WriteReviewer | None = None,
) -> CompiledStateGraph:
    """Build the graph for one conversation.

    Args:
        triage_agent: Classifies customer messages.
        supervisor_agent: Routes each customer message.
        knowledge_agent: Answers the supervisor's policy questions.
        retail_mcp_client: The retail tools client, whose scope triage sets.
        take_action: Runs the action agent for this turn with the policy answers so far, and
            with the gate's rejection when the previous proposal was stopped.
        graph_trace: Where the graph's counts are recorded.
        knowledge_consultations: Where each policy question and answer is recorded.
        gate_mode: Who answers the approval gate. Every mode but `auto` pauses the graph.
        checkpointer: Where paused and finished turns are saved. Required unless `auto`.
        review_write: The verifier, in C3. Its verdict decides in `auto` and is shown to a
            person in the pausing modes. None leaves C2's graph unchanged.

    Returns:
        The compiled graph.

    Raises:
        ValueError: A pausing gate mode was given without a checkpointer.
    """
    if gate_mode is not GateMode.AUTO and checkpointer is None:
        raise ValueError(f"GATE_MODE={gate_mode} pauses the graph, which needs a checkpointer")
    write_tool_names = frozenset(
        tool.name for tool in retail_mcp_client.list_all_tools() if tool.is_write
    )
    graph_trace.has_approval_gate = True

    def run_triage(state: SupportState) -> dict:
        """Triage a new customer message and widen the scope to every intent seen so far."""
        customer_message = state["latest_customer_message"]
        if customer_message is None:
            return {}
        triage = triage_agent.classify(state["earlier_conversation"], customer_message)
        graph_trace.triage_intents.append([intent.value for intent in triage.intents])
        graph_trace.triage_fallback_count += triage.is_fallback
        scoped_intents = list(
            dict.fromkeys([SupportIntent.LOOKUP, *state["scoped_intents"], *triage.intents])
        )
        retail_mcp_client.set_intents(frozenset(scoped_intents))
        logger.info(
            "run_triage | thread_id=%s intents=%s scope=%s",
            state["thread_id"],
            [intent.value for intent in triage.intents],
            [intent.value for intent in scoped_intents],
        )
        return {"triages": [*state["triages"], triage], "scoped_intents": scoped_intents}

    def run_supervisor(state: SupportState) -> dict:
        """Route the turn. Tool results go straight back to the action agent, unrouted."""
        customer_message = state["latest_customer_message"]
        if customer_message is None:
            return {"route": Route(next_agent="action", reason="Continuing after a tool result.")}
        if state["supervisor_step_count"] >= MAX_SUPERVISOR_STEPS_PER_TURN:
            graph_trace.supervisor_step_cap_hit_count += 1
            logger.warning("run_supervisor | step cap reached thread_id=%s", state["thread_id"])
            return {"route": Route(next_agent="action", reason="Supervisor step cap reached.")}
        route = supervisor_agent.decide_route(
            state["recent_conversation"],
            customer_message,
            state["triages"][-1],
            [answered.question for answered in state["answered_policy_questions"]],
        )
        graph_trace.supervisor_call_count += 1
        return {"route": route, "supervisor_step_count": state["supervisor_step_count"] + 1}

    def run_knowledge(state: SupportState) -> dict:
        """Ask the knowledge agent the supervisor's question."""
        question = state["route"].policy_question
        answer = knowledge_agent.answer_question(question)
        graph_trace.knowledge_hop_count += 1
        knowledge_consultations.append(
            KnowledgeConsultation(
                question=question,
                answer=answer.answer,
                cited_clause_ids=[citation.clause_id for citation in answer.citations],
                confidence=answer.confidence,
                is_abstention=answer.is_abstention,
            )
        )
        answered = AnsweredPolicyQuestion(question=question, answer=answer)
        return {"answered_policy_questions": [*state["answered_policy_questions"], answered]}

    def run_action(state: SupportState) -> dict:
        """Let the action agent reply or propose tool calls, with every policy answer so far."""
        proposed_message = take_action(state["answered_policy_questions"], state["gate_rejection"])
        return {"assistant_message": proposed_message, "gate_rejection": None}

    def build_requests(state: SupportState) -> list[ApprovalRequest]:
        """One approval request per write in the current proposal, with any verifier verdict."""
        cited_clause_ids = list(
            dict.fromkeys(
                citation.clause_id
                for answered in state["answered_policy_questions"]
                for citation in answered.answer.citations
            )
        )
        verdicts_by_call_id = {
            review.tool_call_id: review.verdict for review in state["write_reviews"]
        }
        return [
            request.model_copy(
                update={"verifier_verdict": verdicts_by_call_id.get(request.tool_call_id)}
            )
            for request in build_approval_requests(
                state["assistant_message"], write_tool_names, cited_clause_ids, state["thread_id"]
            )
        ]

    def run_verifier(state: SupportState) -> dict:
        """Review every write in the proposal, unless this turn's one revision is used up.

        A node of its own, before the gate, because the gate's node reruns on resume and a
        review is a model call that must not repeat.
        """
        requests = build_requests(state)
        if not requests:
            return {"write_reviews": []}
        if state["verifier_rejection_count"] >= MAX_VERIFIER_REJECTIONS_PER_TURN:
            graph_trace.verifier_skipped_after_revision_count += len(requests)
            return {"write_reviews": []}
        reviews = [
            WriteReview(
                tool_call_id=request.tool_call_id,
                verdict=review_write(request),
            )
            for request in requests
        ]
        graph_trace.verifier_reviews.extend(
            VerifierRecord(
                tool_name=request.tool_name,
                is_approved=review.verdict.is_approved,
                is_fallback=review.verdict.is_fallback,
                violation_clause_ids=[
                    violation.clause_id
                    for violation in review.verdict.violations
                    if violation.clause_id
                ],
            )
            for request, review in zip(requests, reviews, strict=True)
        )
        has_rejection = any(not review.verdict.is_approved for review in reviews)
        return {
            "write_reviews": reviews,
            "verifier_rejection_count": state["verifier_rejection_count"] + has_rejection,
        }

    def decide_approval(request: ApprovalRequest) -> ApprovalDecision:
        """Get the approver's decision: the verifier's (or plain approval) in `auto`, otherwise
        a pause for an answer."""
        if gate_mode is GateMode.AUTO:
            return decide_from_verdict(request.verifier_verdict)
        # interrupt() returns the resume value when the graph is resumed; on resume, LangGraph
        # reruns this node from the top, so nothing above this call may have side effects.
        return parse_approval_decision(
            interrupt(request.model_dump(mode="json")), request.thread_id
        )

    def run_approval_gate(state: SupportState) -> dict:
        """Hold every irreversible call in the proposal until it is approved, edited or rejected.

        Decisions are collected before anything is recorded, because a resumed pause reruns
        this node and replays the decisions already given.
        """
        proposed_message = state["assistant_message"]
        requests = build_requests(state)
        gated_tool_calls = [
            GatedToolCall(request=request, decision=decide_approval(request))
            for request in requests
        ]
        graph_trace.proposed_tool_names.extend(
            tool_call.name for tool_call in proposed_message.tool_calls or []
        )
        graph_trace.gate_decisions.extend(
            GateDecisionRecord(
                tool_name=gated.request.tool_name,
                gate_mode=gate_mode,
                verdict=gated.decision.verdict,
            )
            for gated in gated_tool_calls
        )
        for gated in gated_tool_calls:
            logger.info(
                "run_approval_gate | thread_id=%s tool=%s mode=%s verdict=%s",
                state["thread_id"],
                gated.request.tool_name,
                gate_mode,
                gated.decision.verdict,
            )
        if any(gated.decision.verdict is ApprovalVerdict.REJECT for gated in gated_tool_calls):
            rejection_count = state["gate_rejection_count"] + 1
            if rejection_count > MAX_GATE_REJECTIONS_PER_TURN:
                raise GateRejectionLimitError(
                    f"More than {MAX_GATE_REJECTIONS_PER_TURN} rejected proposals in one turn"
                )
            rejection = GateRejection(
                proposed_message=proposed_message, gated_tool_calls=gated_tool_calls
            )
            return {"gate_rejection": rejection, "gate_rejection_count": rejection_count}
        return {"assistant_message": apply_approved_edits(proposed_message, gated_tool_calls)}

    def choose_after_supervisor(state: SupportState) -> str:
        """Follow the supervisor's route."""
        return KNOWLEDGE_NODE if state["route"].next_agent == "knowledge" else ACTION_NODE

    def choose_after_approval_gate(state: SupportState) -> str:
        """A rejected proposal goes back to the action agent; anything else ends the turn."""
        return ACTION_NODE if state["gate_rejection"] is not None else END

    graph_builder = StateGraph(SupportState)
    graph_builder.add_node(TRIAGE_NODE, trace_node(TRIAGE_NODE, run_triage))
    graph_builder.add_node(SUPERVISOR_NODE, trace_node(SUPERVISOR_NODE, run_supervisor))
    graph_builder.add_node(KNOWLEDGE_NODE, trace_node(KNOWLEDGE_NODE, run_knowledge))
    graph_builder.add_node(ACTION_NODE, trace_node(ACTION_NODE, run_action))
    graph_builder.add_node(APPROVAL_GATE_NODE, trace_node(APPROVAL_GATE_NODE, run_approval_gate))
    graph_builder.add_edge(START, TRIAGE_NODE)
    graph_builder.add_edge(TRIAGE_NODE, SUPERVISOR_NODE)
    graph_builder.add_conditional_edges(
        SUPERVISOR_NODE,
        choose_after_supervisor,
        {KNOWLEDGE_NODE: KNOWLEDGE_NODE, ACTION_NODE: ACTION_NODE},
    )
    graph_builder.add_edge(KNOWLEDGE_NODE, SUPERVISOR_NODE)
    if review_write is None:
        graph_builder.add_edge(ACTION_NODE, APPROVAL_GATE_NODE)
    else:
        graph_builder.add_node(VERIFIER_NODE, trace_node(VERIFIER_NODE, run_verifier))
        graph_builder.add_edge(ACTION_NODE, VERIFIER_NODE)
        graph_builder.add_edge(VERIFIER_NODE, APPROVAL_GATE_NODE)
    graph_builder.add_conditional_edges(
        APPROVAL_GATE_NODE,
        choose_after_approval_gate,
        {ACTION_NODE: ACTION_NODE, END: END},
    )
    return graph_builder.compile(checkpointer=checkpointer)
