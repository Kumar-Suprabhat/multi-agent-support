"""The action agent: an MCP client whose tools come from its session's scope.

With a knowledge agent attached (C1), it also gets a consult_policy tool. Those calls, and calls
to tools outside the session's scope (C2), are answered inside the agent's own turn and never
reach tau2's orchestrator: tau2 grades by replaying every recorded tool call against its own
tools, where consult_policy does not exist and the scope does not apply.
"""

import logging
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage
from tau2.environment.tool import Tool

from support_agent.agents.knowledge_agent import KnowledgeAgent
from support_agent.agents.react_baseline import ReactBaselineAgent
from support_agent.config.constants import MAX_INTERNAL_TOOL_ROUNDS_PER_TURN, ModelTier
from support_agent.guardrails.quarantine import wrap_tool_output
from support_agent.mcp_client.scoped_client import ScopedMcpClient
from support_agent.observability.cost import UsageMeter
from support_agent.observability.knowledge_trace import KnowledgeConsultation
from support_agent.providers import ModelProvider

logger = logging.getLogger(__name__)

CONSULT_POLICY_TOOL_NAME = "consult_policy"
BLOCKED_TOOL_RESULT = "Tool '{tool_name}' is not available for this request."
UNEXECUTED_TOOL_RESULT = (
    "Not executed, because it was requested together with a call that had to be answered first. "
    "Read that answer, then request it again if it is still appropriate."
)
GENERAL_RULES_TEMPLATE = "<general_rules>\n{general_rules}\n</general_rules>"
# Replaces the full policy in C1's prompt. The general rules stay, because they apply to every
# conversation and retrieval only surfaces a rule when asked; everything specific to a kind of
# request comes from the knowledge service, which is what C1 measures.
POLICY_CONSULTATION_INSTRUCTIONS = f"""
The policy's general rules, which apply to every conversation, are below under <general_rules>.
The rest of the policy, covering what each kind of request requires, is held by a knowledge
service, which you reach with the {CONSULT_POLICY_TOOL_NAME} tool. The user never sees these calls.

- Before you act on any request, ask what the policy requires for that kind of request.
- Ask again whenever you are unsure whether something is allowed or what it requires.

Follow the general rules and the answers exactly. If an answer says the policy does not cover
something, do not assume a rule.
""".strip()
# C2's action agent cannot consult the policy itself: the supervisor routes questions to the
# knowledge agent and hands the answers over. Otherwise the wording follows C1, so C2 - C1
# measures the split rather than a prompt change.
SUPERVISED_POLICY_INSTRUCTIONS = """
The policy's general rules, which apply to every conversation, are below under <general_rules>.
For the rest of the policy, covering what each kind of request requires, a supervisor asks a
knowledge service for you, and the answers so far appear in the last system message, under
<policy_answers>, with the clauses they cite. The user never sees them.

Follow the general rules and the answers exactly. If an answer says the policy does not cover
something, do not assume a rule.
""".strip()
POLICY_ANSWERS_CLOSE_TAG = "</policy_answers>"
ESCAPED_POLICY_ANSWERS_CLOSE_TAG = "&lt;/policy_answers&gt;"
POLICY_ANSWERS_TEMPLATE = "<policy_answers>\n{answers_json}\n" + POLICY_ANSWERS_CLOSE_TAG


def _quarantine_tool_messages(request_messages: list[dict[str, Any]]) -> None:
    """Wrap every tool result in the data envelope, in place, naming the tool that produced it."""
    tool_names_by_call_id = {
        tool_call["id"]: tool_call["function"]["name"]
        for message in request_messages
        for tool_call in message.get("tool_calls", [])
    }
    for message in request_messages:
        if message.get("role") == "tool":
            tool_name = tool_names_by_call_id.get(message.get("tool_call_id"), "tool")
            message["content"] = wrap_tool_output(tool_name, str(message.get("content") or ""))


def build_instructions_with_general_rules(instructions: str, general_rules: str) -> str:
    """Append the policy's general rules to the instructions that stand in for the policy.

    Args:
        instructions: C1's or C2's policy instructions.
        general_rules: The always-applicable policy sections, as Markdown.

    Returns:
        The text placed in the action agent's prompt where C0 has the full policy.
    """
    return f"{instructions}\n\n{GENERAL_RULES_TEMPLATE.format(general_rules=general_rules)}"


class ActionPlan(BaseModel):
    """One tool call the agent intends to make. The approval gate reads this from Phase 5."""

    tool_name: str
    arguments: dict[str, Any]
    # Taken from the server's write flag rather than the model's opinion of its own action.
    is_reversible: bool


class ConsultPolicyArguments(BaseModel):
    """Arguments of consult_policy, the typed handoff to the knowledge agent."""

    question: str = Field(min_length=1, description="The policy question to ask.")


class InternalToolRoundLimitError(Exception):
    """The model kept making calls answered inside its turn without ever acting or replying."""


def build_consult_policy_schema() -> dict[str, Any]:
    """Describe consult_policy to the model.

    Returns:
        An OpenAI-format function tool schema.
    """
    return {
        "type": "function",
        "function": {
            "name": CONSULT_POLICY_TOOL_NAME,
            "description": "Ask the store's policy knowledge service a question.",
            "parameters": ConsultPolicyArguments.model_json_schema(),
        },
    }


class ActionAgent(ReactBaselineAgent):
    """Chooses tools from those in scope over MCP and records a typed plan for each call.

    Args:
        tools: tau2's tool objects, required by its agent base class.
        domain_policy: The policy text, or instructions in its place in C1 and C2.
        provider: The model provider.
        model_tier: The tier serving this agent.
        reasoning_effort: Reasoning effort.
        usage_meter: Usage meter for this conversation.
        mcp_client: The connected client for this conversation.
        knowledge_agent: Answers policy questions, when the policy is not in the prompt.
    """

    observation_name = "action_agent"

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        provider: ModelProvider,
        model_tier: ModelTier,
        reasoning_effort: str,
        usage_meter: UsageMeter,
        mcp_client: ScopedMcpClient,
        knowledge_agent: KnowledgeAgent | None = None,
    ) -> None:
        super().__init__(tools, domain_policy, provider, model_tier, reasoning_effort, usage_meter)
        self._mcp_client = mcp_client
        self._knowledge_agent = knowledge_agent
        self.action_plans: list[ActionPlan] = []
        # Set by C2's graph before each action turn; None leaves requests exactly as in C0-MCP.
        self.policy_answers_json: str | None = None
        # C3's guardrails. Off by default, so C0-MCP's to C2's requests are unchanged.
        self.is_tool_output_quarantined = False
        self.ingress_warning: str | None = None

    def _build_request_messages(self, state: LLMAgentState) -> list[dict[str, Any]]:
        """Add the supervisor's policy answers last, so the cached prompt prefix stays the same."""
        request_messages = super()._build_request_messages(state)
        if self.is_tool_output_quarantined:
            _quarantine_tool_messages(request_messages)
        if self.policy_answers_json is not None:
            answers_json = self.policy_answers_json
            if self.is_tool_output_quarantined:
                answers_json = answers_json.replace(
                    POLICY_ANSWERS_CLOSE_TAG, ESCAPED_POLICY_ANSWERS_CLOSE_TAG
                )
            policy_answers_text = POLICY_ANSWERS_TEMPLATE.format(answers_json=answers_json)
            request_messages.append({"role": "system", "content": policy_answers_text})
        if self.ingress_warning is not None:
            request_messages.append({"role": "system", "content": self.ingress_warning})
        return request_messages

    def _build_tool_schemas(self) -> list[dict]:
        """Offer only the tools in scope, plus consult_policy when a knowledge agent is attached."""
        tool_schemas = [tool.to_openai_schema() for tool in self._mcp_client.list_tools_in_scope()]
        if self._knowledge_agent is not None:
            tool_schemas.append(build_consult_policy_schema())
        return tool_schemas

    def _generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMAgentState
    ) -> AssistantMessage:
        """Generate the next message for tau2, settling policy questions and blocked calls first."""
        next_message = super()._generate_next_message(message, state)
        internal_round_count = 0
        while self._needs_internal_answer(next_message):
            internal_round_count += 1
            if internal_round_count > MAX_INTERNAL_TOOL_ROUNDS_PER_TURN:
                raise InternalToolRoundLimitError(
                    f"More than {MAX_INTERNAL_TOOL_ROUNDS_PER_TURN} internal rounds in one turn"
                )
            # Kept in the agent's private history, which is separate from tau2's trajectory.
            state.messages.append(next_message)
            tool_messages = [
                self._build_internal_tool_message(tool_call)
                for tool_call in next_message.tool_calls or []
            ]
            next_message = super()._generate_next_message(
                MultiToolMessage(role="tool", tool_messages=tool_messages), state
            )
        self._record_action_plans(next_message)
        return next_message

    def _needs_internal_answer(self, message: AssistantMessage) -> bool:
        """Return whether a message has a call this agent must answer itself, not tau2."""
        return any(
            (self._knowledge_agent is not None and tool_call.name == CONSULT_POLICY_TOOL_NAME)
            or self._mcp_client.is_tool_blocked_by_scope(tool_call.name)
            for tool_call in message.tool_calls or []
        )

    def _build_internal_tool_message(self, tool_call: ToolCall) -> ToolMessage:
        """Answer one call from a turn handled internally, without executing any other."""
        if self._mcp_client.is_tool_blocked_by_scope(tool_call.name):
            self.blocked_tool_names.append(tool_call.name)
            logger.warning(
                "ActionAgent._build_internal_tool_message | blocked by scope thread_id=%s tool=%s",
                self._mcp_client.thread_id,
                tool_call.name,
            )
            return ToolMessage(
                id=tool_call.id,
                role="tool",
                content=BLOCKED_TOOL_RESULT.format(tool_name=tool_call.name),
                error=True,
            )
        if self._knowledge_agent is None or tool_call.name != CONSULT_POLICY_TOOL_NAME:
            return ToolMessage(
                id=tool_call.id, role="tool", content=UNEXECUTED_TOOL_RESULT, error=True
            )
        try:
            question = ConsultPolicyArguments.model_validate(tool_call.arguments).question
        except ValidationError:
            logger.warning(
                "ActionAgent._build_internal_tool_message | bad arguments thread_id=%s",
                self._mcp_client.thread_id,
            )
            return ToolMessage(
                id=tool_call.id,
                role="tool",
                content=f"{CONSULT_POLICY_TOOL_NAME} needs a non-empty question.",
                error=True,
            )
        knowledge_answer = self._knowledge_agent.answer_question(question)
        self.knowledge_consultations.append(
            KnowledgeConsultation(
                question=question,
                answer=knowledge_answer.answer,
                cited_clause_ids=[citation.clause_id for citation in knowledge_answer.citations],
                confidence=knowledge_answer.confidence,
                is_abstention=knowledge_answer.is_abstention,
            )
        )
        return ToolMessage(id=tool_call.id, role="tool", content=knowledge_answer.model_dump_json())

    def _record_action_plans(self, message: AssistantMessage) -> None:
        """Record a typed plan for each tool call that will reach the tools."""
        write_tool_names = {
            tool.name for tool in self._mcp_client.list_all_tools() if tool.is_write
        }
        for tool_call in message.tool_calls or []:
            action_plan = ActionPlan(
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                is_reversible=tool_call.name not in write_tool_names,
            )
            self.action_plans.append(action_plan)
            logger.info(
                "ActionAgent._record_action_plans | tool=%s is_reversible=%s",
                action_plan.tool_name,
                action_plan.is_reversible,
            )
