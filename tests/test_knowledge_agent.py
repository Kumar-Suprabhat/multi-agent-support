"""mcp-policy-knowledge, cite-or-abstain, and C1 through tau2's real grading."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import eval.configs as eval_configs
from eval.metrics import summarize_run
from eval.trial_records import TerminalState
from support_agent.agents.action_agent import (
    CONSULT_POLICY_TOOL_NAME,
    POLICY_CONSULTATION_INSTRUCTIONS,
    UNEXECUTED_TOOL_RESULT,
)
from support_agent.agents.knowledge_agent import (
    ABSTENTION_ANSWER,
    KNOWLEDGE_AGENT_SYSTEM_PROMPT,
    KnowledgeAgent,
)
from support_agent.config.constants import MAX_INTERNAL_TOOL_ROUNDS_PER_TURN, ModelTier
from support_agent.mcp_client.scoped_client import ScopedMcpClient
from support_agent.mcp_servers.policy_knowledge.server import (
    GET_CLAUSE_TOOL_NAME,
    SEARCH_POLICY_TOOL_NAME,
    build_policy_knowledge_server,
)
from support_agent.observability.cost import UsageMeter
from support_agent.retrieval.hybrid import RetrievedClause
from support_agent.retrieval.policy_clauses import PolicyClause, RetrievalError
from tests.test_harness import (
    USER_STOP_TOKEN,
    build_test_settings,
    build_text_completion,
    build_tool_call_completion,
    find_order_cancellation_task,
    harness,
)

C1_CONFIG = eval_configs.EVAL_CONFIGS["C1"]
CANCEL_CLAUSE = PolicyClause(
    clause_id="cancel-1", section="Cancel", text="Only pending orders can be cancelled."
)
RETURN_CLAUSE = PolicyClause(
    clause_id="return-1", section="Return", text="Only delivered orders can be returned."
)
CALL_TIMEOUT_SECONDS = 10.0


class FakeRetriever:
    def __init__(self, clauses=(CANCEL_CLAUSE, RETURN_CLAUSE), search_error=None):
        self.clauses = list(clauses)
        self.search_error = search_error
        self.requested_result_counts = []

    def search(self, query, result_count):
        if self.search_error:
            raise self.search_error
        self.requested_result_counts.append(result_count)
        return [
            RetrievedClause(**clause.model_dump(), relevance_score=1.0)
            for clause in self.clauses[:result_count]
        ]

    def get_clause(self, clause_id):
        return next((clause for clause in self.clauses if clause.clause_id == clause_id), None)


def open_policy_client(retriever=None):
    return ScopedMcpClient(
        build_policy_knowledge_server(retriever or FakeRetriever(), 6), CALL_TIMEOUT_SECONDS
    )


def ask_knowledge_agent(mcp_client, model_reply, retriever_question="Can I cancel?"):
    settings = build_test_settings()
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = build_text_completion(model_reply)
    usage_meter = UsageMeter()
    agent = KnowledgeAgent(
        mcp_client,
        harness.ModelProvider(settings, client=chat_client),
        ModelTier.MID,
        "low",
        usage_meter,
    )
    return agent.answer_question(retriever_question), chat_client, usage_meter


def build_model_answer(citations, answer="Pending only.", confidence=0.9):
    return json.dumps({"answer": answer, "citations": citations, "confidence": confidence})


def test_server_offers_two_read_only_tools():
    with open_policy_client() as mcp_client:
        tools = mcp_client.list_all_tools()
    assert [tool.name for tool in tools] == [SEARCH_POLICY_TOOL_NAME, GET_CLAUSE_TOOL_NAME]
    assert not any(tool.is_write for tool in tools)


def test_search_policy_returns_clauses_and_uses_the_default_count():
    retriever = FakeRetriever()
    with open_policy_client(retriever) as mcp_client:
        outcome = mcp_client.call_tool(SEARCH_POLICY_TOOL_NAME, {"query": "cancel"})
    assert outcome.is_error is False
    assert json.loads(outcome.text)[0]["clause_id"] == "cancel-1"
    assert retriever.requested_result_counts == [6]


def test_get_clause_returns_the_clause_or_an_error():
    with open_policy_client() as mcp_client:
        found = mcp_client.call_tool(GET_CLAUSE_TOOL_NAME, {"clause_id": "return-1"})
        missing = mcp_client.call_tool(GET_CLAUSE_TOOL_NAME, {"clause_id": "nope"})
    assert PolicyClause.model_validate_json(found.text) == RETURN_CLAUSE
    assert missing.is_error is True


@pytest.mark.parametrize("arguments", [{}, {"query": ""}, {"query": "cancel", "result_count": 0}])
def test_search_policy_rejects_bad_arguments(arguments):
    with open_policy_client() as mcp_client:
        outcome = mcp_client.call_tool(SEARCH_POLICY_TOOL_NAME, arguments)
    assert outcome.is_error is True
    assert "Invalid arguments" in outcome.text


def test_search_failure_is_an_error_result_not_a_crash():
    with open_policy_client(FakeRetriever(search_error=RetrievalError("db down"))) as mcp_client:
        outcome = mcp_client.call_tool(SEARCH_POLICY_TOOL_NAME, {"query": "cancel"})
    assert outcome.is_error is True
    assert "unavailable" in outcome.text


def test_answer_cites_the_exact_policy_text_and_counts_its_cost():
    with open_policy_client() as mcp_client:
        answer, chat_client, usage_meter = ask_knowledge_agent(
            mcp_client, build_model_answer(["cancel-1"])
        )
    assert answer.is_abstention is False
    assert answer.answer == "Pending only."
    assert [citation.text for citation in answer.citations] == [CANCEL_CLAUSE.text]
    assert usage_meter.model_call_count == 1
    request_messages = chat_client.chat.completions.create.call_args.kwargs["messages"]
    assert request_messages[0]["content"] == KNOWLEDGE_AGENT_SYSTEM_PROMPT
    assert "tools" not in chat_client.chat.completions.create.call_args.kwargs
    assert json.loads(request_messages[1]["content"])["question"] == "Can I cancel?"


@pytest.mark.parametrize(
    "model_reply",
    [
        pytest.param(build_model_answer([]), id="no citations"),
        pytest.param(build_model_answer(["invented-clause"]), id="citation does not exist"),
        pytest.param("Orders can be cancelled.", id="not JSON"),
        pytest.param(build_model_answer(["cancel-1"], confidence=7), id="confidence out of range"),
    ],
)
def test_an_answer_that_cannot_be_cited_becomes_an_abstention(model_reply):
    with open_policy_client() as mcp_client:
        answer, _chat_client, _usage_meter = ask_knowledge_agent(mcp_client, model_reply)
    assert answer.is_abstention is True
    assert answer.answer == ABSTENTION_ANSWER
    assert answer.citations == []


def test_a_real_clause_that_was_not_retrieved_cannot_be_cited():
    class ReturnsOnlyCancelClause(FakeRetriever):
        def search(self, query, result_count):
            return super().search(query, 1)

    with open_policy_client(ReturnsOnlyCancelClause()) as mcp_client:
        answer, _chat_client, _usage_meter = ask_knowledge_agent(
            mcp_client, build_model_answer(["cancel-1", "return-1"])
        )
    assert [citation.clause_id for citation in answer.citations] == ["cancel-1"]


def test_no_search_results_abstains_without_paying_for_a_model_call():
    with open_policy_client(FakeRetriever(clauses=[])) as mcp_client:
        answer, chat_client, _usage_meter = ask_knowledge_agent(mcp_client, "unused")
    assert answer.is_abstention is True
    chat_client.chat.completions.create.assert_not_called()


def build_consult_completion(call_id="consult_1", arguments=None):
    tool_call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=CONSULT_POLICY_TOOL_NAME,
            arguments=json.dumps(
                {"question": "How do cancellations work?"} if arguments is None else arguments
            ),
        ),
    )
    message = SimpleNamespace(
        content=None, tool_calls=[tool_call], refusal=None, reasoning_details=None
    )
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.01)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        usage=usage,
        model="served",
    )


def build_c1_client(agent_replies):
    """Scripts the action agent's replies; knowledge and simulator requests answer themselves."""
    remaining_replies = list(agent_replies)

    def create_completion(**request_fields):
        messages = request_fields["messages"]
        if messages[0]["content"] == KNOWLEDGE_AGENT_SYSTEM_PROMPT:
            return build_text_completion(build_model_answer(["cancel-1"]))
        if not request_fields.get("tools"):
            if len(messages) <= 2:
                return build_text_completion("I need help")
            return build_text_completion(USER_STOP_TOKEN)
        return remaining_replies.pop(0) if remaining_replies else build_text_completion("done")

    chat_client = MagicMock()
    chat_client.chat.completions.create.side_effect = create_completion
    return chat_client


@pytest.fixture
def fake_policy_retriever(monkeypatch):
    retriever = FakeRetriever()
    monkeypatch.setattr(eval_configs, "_shared_policy_retriever", retriever)
    return retriever


def run_c1_trial(chat_client, task):
    settings = build_test_settings()
    provider = harness.ModelProvider(settings, client=chat_client)
    return harness.run_trial(C1_CONFIG, task, 0, "run", False, provider, settings)


def read_agent_requests(chat_client):
    return [
        call.kwargs
        for call in chat_client.chat.completions.create.call_args_list
        if call.kwargs.get("tools")
    ]


def test_c1_prompt_has_only_the_general_rules_and_offers_consult_policy(fake_policy_retriever):
    task = find_order_cancellation_task()
    chat_client = build_c1_client([])
    run_c1_trial(chat_client, task)
    first_request = read_agent_requests(chat_client)[0]
    system_prompt = first_request["messages"][0]["content"]
    assert POLICY_CONSULTATION_INSTRUCTIONS in system_prompt
    assert "authenticate the user identity" in system_prompt
    # A procedure clause, which only the knowledge agent should supply.
    assert "no longer needed" not in system_prompt
    assert CONSULT_POLICY_TOOL_NAME in [tool["function"]["name"] for tool in first_request["tools"]]


def test_consultations_stay_out_of_the_graded_trajectory_and_the_trial_still_passes(
    fake_policy_retriever,
):
    """The core Phase 3 risk: tau2 replays every recorded call, and has no consult_policy."""
    task = find_order_cancellation_task()
    chat_client = build_c1_client(
        [
            build_consult_completion(),
            *[build_tool_call_completion(action) for action in task.evaluation_criteria.actions],
        ]
    )
    record, messages = run_c1_trial(chat_client, task)
    assert record.error_message is None
    assert record.passed is True
    assert record.terminal_state is TerminalState.RESOLVED
    recorded_tool_names = {
        tool_call.name
        for message in messages
        for tool_call in (getattr(message, "tool_calls", None) or [])
    }
    assert CONSULT_POLICY_TOOL_NAME not in recorded_tool_names
    assert [
        consultation.cited_clause_ids for consultation in record.knowledge_consultations
    ] == [["cancel-1"]]


def test_the_answer_reaches_the_model_on_its_next_request(fake_policy_retriever):
    chat_client = build_c1_client([build_consult_completion()])
    run_c1_trial(chat_client, find_order_cancellation_task())
    next_request_messages = read_agent_requests(chat_client)[1]["messages"]
    tool_result = next(message for message in next_request_messages if message["role"] == "tool")
    assert json.loads(tool_result["content"])["citations"][0]["text"] == CANCEL_CLAUSE.text


def test_a_tool_requested_with_consult_policy_is_not_executed_and_can_be_retried(
    fake_policy_retriever,
):
    task = find_order_cancellation_task()
    action = task.evaluation_criteria.actions[-1]
    mixed_turn = build_tool_call_completion(action)
    mixed_turn.choices[0].message.tool_calls += (
        build_consult_completion().choices[0].message.tool_calls
    )
    chat_client = build_c1_client([mixed_turn])
    record, messages = run_c1_trial(chat_client, task)
    assert record.error_message is None
    assert not any(getattr(message, "tool_calls", None) for message in messages)
    tool_results = [
        message
        for message in read_agent_requests(chat_client)[1]["messages"]
        if message["role"] == "tool"
    ]
    assert UNEXECUTED_TOOL_RESULT in [message["content"] for message in tool_results]


def test_a_bad_question_gets_an_error_the_model_can_correct(fake_policy_retriever):
    chat_client = build_c1_client([build_consult_completion(arguments={"question": ""})])
    record, _messages = run_c1_trial(chat_client, find_order_cancellation_task())
    assert record.error_message is None
    assert record.knowledge_consultations == []


def test_endless_consulting_ends_the_trial_as_error_not_a_hang(fake_policy_retriever):
    chat_client = build_c1_client(
        [
            build_consult_completion(call_id=f"consult_{index}")
            for index in range(MAX_INTERNAL_TOOL_ROUNDS_PER_TURN + 1)
        ]
    )
    record, _messages = run_c1_trial(chat_client, find_order_cancellation_task())
    assert record.terminal_state is TerminalState.ERROR
    assert "InternalToolRoundLimitError" in record.error_message


def test_a_retrieval_setup_failure_stops_the_run_before_any_spend(monkeypatch, tmp_path):
    def fail_to_prepare(_settings):
        raise RetrievalError("no database")

    failing_config = eval_configs.EvalConfig(
        "C1", "failing", ModelTier.STRONG, C1_CONFIG.build_agent, prepare_run=fail_to_prepare
    )
    with pytest.raises(RetrievalError):
        harness.run_eval_config(failing_config, 1, 1, None, build_test_settings(), tmp_path)
    assert not list(tmp_path.glob("*.jsonl"))


def test_summary_reports_citation_and_abstention_rates(fake_policy_retriever):
    chat_client = build_c1_client([build_consult_completion()])
    record, _messages = run_c1_trial(chat_client, find_order_cancellation_task())
    summary = summarize_run([record])
    assert summary.knowledge_consultation_count == 1
    assert summary.citation_rate == 1.0
    assert summary.abstention_rate == 0.0
