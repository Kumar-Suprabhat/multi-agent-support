"""The typed state C2's graph carries across one conversation."""

from typing import TypedDict

from pydantic import BaseModel
from tau2.data_model.message import AssistantMessage

from support_agent.agents.knowledge_agent import KnowledgeAnswer
from support_agent.agents.supervisor_agent import Route
from support_agent.agents.triage_agent import Triage
from support_agent.graph.approval_gate import GateRejection, WriteReview
from support_agent.mcp_client.tool_scoping import SupportIntent


class AnsweredPolicyQuestion(BaseModel):
    """A question the supervisor asked and the knowledge agent's typed answer."""

    question: str
    answer: KnowledgeAnswer


class SupportState(TypedDict):
    """Graph state. Every value passed between nodes is a typed model, never free text.

    The first group lasts the whole conversation; the second is reset at the start of each turn.
    """

    thread_id: str
    triages: list[Triage]
    scoped_intents: list[SupportIntent]
    answered_policy_questions: list[AnsweredPolicyQuestion]

    # None when the turn starts from a tool result rather than a customer message.
    latest_customer_message: str | None
    # Every spoken message before the latest customer message, for triage.
    earlier_conversation: str
    # The last few of those, for the supervisor.
    recent_conversation: str
    route: Route | None
    supervisor_step_count: int
    # The action agent's proposal, and after the gate the message that may run.
    assistant_message: AssistantMessage | None
    # Set when the gate stopped the proposal, so the action agent must answer for it.
    gate_rejection: GateRejection | None
    gate_rejection_count: int
    # C3: the verifier's verdicts on the current proposal, and its rejections this turn.
    write_reviews: list[WriteReview]
    verifier_rejection_count: int
