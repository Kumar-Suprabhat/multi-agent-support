"""The approval gate: every irreversible tool call waits for a decision before it can run.

Irreversibility is the retail server's write flag, never the model's opinion of its own action
(Decisions log, 2026-11-01). The gate's decision logic is the same in every `GateMode`; the mode
only chooses who answers.
"""

import logging
from typing import Any

from pydantic import BaseModel, Field, ValidationError, model_validator
from tau2.data_model.message import AssistantMessage, ToolMessage

from support_agent.agents.verifier_agent import Verdict
from support_agent.config.constants import ApprovalVerdict

logger = logging.getLogger(__name__)

REJECTED_TOOL_RESULT = (
    "The approver rejected {tool_name}, so it was not run. Reason: {reason} "
    "Tell the customer, and do not retry it unless they change the request."
)
UNEXECUTED_ALONGSIDE_REJECTION_RESULT = (
    "Not run, because another call in the same message was rejected. Call it again on its own."
)
INVALID_DECISION_REASON = "The approval response was not valid, so the action was rejected."
AUTO_APPROVAL_REASON = "Approved automatically: GATE_MODE is auto."
VERIFIER_APPROVAL_REASON = "Approved automatically: the verifier found no violation."


class ApprovalRequest(BaseModel):
    """The typed interrupt payload: what will run, with which arguments, and what permits it."""

    thread_id: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    # Clauses cited in this conversation's policy answers so far. Empty when no policy was
    # consulted.
    cited_clause_ids: list[str] = Field(default_factory=list)
    # The verifier's review, in C3. It decides in `auto`; a person deciding sees it.
    verifier_verdict: Verdict | None = None


class WriteReview(BaseModel):
    """The verifier's verdict on one proposed call, kept in the graph state for the gate."""

    tool_call_id: str
    verdict: Verdict


class ApprovalDecision(BaseModel):
    """An approver's answer to one `ApprovalRequest`."""

    verdict: ApprovalVerdict
    # Replaces the call's arguments on `edit`; must be absent otherwise.
    edited_arguments: dict[str, Any] | None = None
    reason: str = ""

    @model_validator(mode="after")
    def _require_arguments_only_for_edit(self) -> "ApprovalDecision":
        """An edit must say what to run instead, and only an edit may."""
        is_edit = self.verdict is ApprovalVerdict.EDIT
        if is_edit != (self.edited_arguments is not None):
            raise ValueError("edited_arguments is required for edit and allowed only for edit")
        return self


class GatedToolCall(BaseModel):
    """One gated call with the decision it received."""

    request: ApprovalRequest
    decision: ApprovalDecision


class GateRejection(BaseModel):
    """A proposed message the gate stopped, which the action agent must now answer for."""

    proposed_message: AssistantMessage
    gated_tool_calls: list[GatedToolCall]


def build_approval_requests(
    proposed_message: AssistantMessage,
    write_tool_names: frozenset[str],
    cited_clause_ids: list[str],
    thread_id: str,
) -> list[ApprovalRequest]:
    """Build one request per irreversible call in a proposed message, in call order.

    Args:
        proposed_message: The action agent's message, before it reaches the tools.
        write_tool_names: The tools the retail server flags as writes.
        cited_clause_ids: Clauses cited in this conversation's policy answers so far.
        thread_id: The conversation ID.

    Returns:
        The requests; empty when the message makes no write.
    """
    return [
        ApprovalRequest(
            thread_id=thread_id,
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            arguments=tool_call.arguments,
            cited_clause_ids=cited_clause_ids,
        )
        for tool_call in proposed_message.tool_calls or []
        if tool_call.name in write_tool_names
    ]


def decide_from_verdict(verdict: Verdict | None) -> ApprovalDecision:
    """The `auto` decision: reject what the verifier rejected, approve everything else.

    Args:
        verdict: The verifier's review, or None in C2 or once the turn's revision is used.

    Returns:
        The decision, carrying the verifier's reasons and suggested revision on a rejection.
    """
    if verdict is None:
        return ApprovalDecision(verdict=ApprovalVerdict.APPROVE, reason=AUTO_APPROVAL_REASON)
    if verdict.is_approved:
        return ApprovalDecision(verdict=ApprovalVerdict.APPROVE, reason=VERIFIER_APPROVAL_REASON)
    reasons = [
        f"{violation.description} ({violation.clause_id})"
        if violation.clause_id
        else violation.description
        for violation in verdict.violations
    ]
    if verdict.revision:
        reasons.append(f"Instead: {verdict.revision}")
    return ApprovalDecision(
        verdict=ApprovalVerdict.REJECT,
        reason=" ".join(reasons) or "The verifier rejected this action.",
    )


def parse_approval_decision(response: Any, thread_id: str) -> ApprovalDecision:
    """Validate an approver's response; anything unusable becomes a rejection.

    A rejection is the safe reading of an answer nobody can interpret: the action does not run,
    and the agent is told why.

    Args:
        response: What the approver sent back, normally a decision as a dict.
        thread_id: The conversation ID, for the log line.

    Returns:
        The decision.
    """
    try:
        return ApprovalDecision.model_validate(response)
    except ValidationError as error:
        logger.error(
            "parse_approval_decision | invalid response thread_id=%s error=%s", thread_id, error
        )
        return ApprovalDecision(verdict=ApprovalVerdict.REJECT, reason=INVALID_DECISION_REASON)


def apply_approved_edits(
    proposed_message: AssistantMessage, gated_tool_calls: list[GatedToolCall]
) -> AssistantMessage:
    """Return the message that may run, with any edited arguments in place.

    Args:
        proposed_message: The action agent's message.
        gated_tool_calls: Every gated call in it, none of them rejected.

    Returns:
        The message to hand to the tools; the original object if nothing was edited.
    """
    edited_arguments_by_call_id = {
        gated.request.tool_call_id: gated.decision.edited_arguments
        for gated in gated_tool_calls
        if gated.decision.verdict is ApprovalVerdict.EDIT
    }
    if not edited_arguments_by_call_id:
        return proposed_message
    tool_calls = [
        tool_call.model_copy(update={"arguments": edited_arguments_by_call_id[tool_call.id]})
        if tool_call.id in edited_arguments_by_call_id
        else tool_call
        for tool_call in proposed_message.tool_calls or []
    ]
    return proposed_message.model_copy(update={"tool_calls": tool_calls})


def build_rejection_tool_messages(rejection: GateRejection) -> list[ToolMessage]:
    """Answer every call in a rejected message, so the model sees why nothing ran.

    Args:
        rejection: The stopped message and its decisions.

    Returns:
        One tool message per call, in call order.
    """
    rejected_by_call_id = {
        gated.request.tool_call_id: gated.decision
        for gated in rejection.gated_tool_calls
        if gated.decision.verdict is ApprovalVerdict.REJECT
    }
    tool_messages = []
    for tool_call in rejection.proposed_message.tool_calls or []:
        decision = rejected_by_call_id.get(tool_call.id)
        content = (
            REJECTED_TOOL_RESULT.format(
                tool_name=tool_call.name, reason=decision.reason or "none given."
            )
            if decision is not None
            else UNEXECUTED_ALONGSIDE_REJECTION_RESULT
        )
        tool_messages.append(ToolMessage(id=tool_call.id, role="tool", content=content, error=True))
    return tool_messages
