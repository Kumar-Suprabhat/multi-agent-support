"""C2: triage, scoping, the supervisor graph, and C2 through tau2's real grading."""

import json
from unittest.mock import MagicMock

import pytest

import eval.configs as eval_configs
from eval.derived_datasets.intent_labels import derive_expected_intents
from eval.metrics import compute_macro_f1, summarize_run
from eval.trial_records import TerminalState
from support_agent.agents.action_agent import (
    BLOCKED_TOOL_RESULT,
    CONSULT_POLICY_TOOL_NAME,
    SUPERVISED_POLICY_INSTRUCTIONS,
)
from support_agent.agents.knowledge_agent import KNOWLEDGE_AGENT_SYSTEM_PROMPT
from support_agent.agents.supervisor_agent import SUPERVISOR_SYSTEM_PROMPT, SupervisorAgent
from support_agent.agents.support_system import OPERATING_RULES
from support_agent.agents.triage_agent import TRIAGE_AGENT_SYSTEM_PROMPT, Triage, TriageAgent
from support_agent.config.constants import MAX_SUPERVISOR_STEPS_PER_TURN, ModelTier
from support_agent.mcp_client.tool_scoping import (
    SupportIntent,
    find_intent_for_write_tool,
    select_tools_in_scope,
)
from support_agent.observability.cost import UsageMeter
from support_agent.observability.graph_trace import GraphTrace
from tests.test_harness import (
    USER_STOP_TOKEN,
    build_test_settings,
    build_text_completion,
    build_tool_call_completion,
    find_order_cancellation_task,
    harness,
)
from tests.test_knowledge_agent import CANCEL_CLAUSE, FakeRetriever, build_model_answer
from tests.test_mcp_retail_tools import open_mcp_environment


def test_supervisor_prompt_says_the_action_agent_already_has_the_policy():
    """The supervisor must not claim the action agent is blind to the policy."""
    assert "already has the whole retail policy" in SUPERVISOR_SYSTEM_PROMPT
    assert "cannot" not in SUPERVISOR_SYSTEM_PROMPT


C2_CONFIG = eval_configs.EVAL_CONFIGS["C2"]
# A phrase from the policy's general rules, which C1 and C2 keep in the action agent's prompt.
AUTHENTICATION_RULE_TEXT = "you have to authenticate the user identity"
POLICY_QUESTION = "What does the policy require before cancelling an order?"


def build_triage_reply(intents):
    return json.dumps(
        {"intents": list(intents), "urgency": "normal", "entities": [], "needs_human": False}
    )


def build_route_reply(next_agent, policy_question=None):
    return json.dumps(
        {"next_agent": next_agent, "reason": "test", "policy_question": policy_question}
    )


def build_c2_client(action_replies, triage_intents=("cancel_order",), route_replies=None):
    """Scripts every agent in C2, telling them apart by system prompt."""
    remaining_actions = list(action_replies)
    remaining_routes = list(
        route_replies
        if route_replies is not None
        else [build_route_reply("knowledge", POLICY_QUESTION), build_route_reply("action")]
    )

    def create_completion(**request_fields):
        messages = request_fields["messages"]
        system_prompt = messages[0]["content"]
        if system_prompt == TRIAGE_AGENT_SYSTEM_PROMPT:
            return build_text_completion(build_triage_reply(triage_intents))
        if system_prompt == SUPERVISOR_SYSTEM_PROMPT:
            reply = remaining_routes.pop(0) if remaining_routes else build_route_reply("action")
            return build_text_completion(reply)
        if system_prompt == KNOWLEDGE_AGENT_SYSTEM_PROMPT:
            return build_text_completion(build_model_answer(["cancel-1"]))
        if not request_fields.get("tools"):
            if len(messages) <= 2:
                return build_text_completion("I need help")
            return build_text_completion(USER_STOP_TOKEN)
        return remaining_actions.pop(0) if remaining_actions else build_text_completion("done")

    chat_client = MagicMock()
    chat_client.chat.completions.create.side_effect = create_completion
    return chat_client


@pytest.fixture
def fake_policy_retriever(monkeypatch):
    retriever = FakeRetriever()
    monkeypatch.setattr(eval_configs, "_shared_policy_retriever", retriever)
    return retriever


def find_cancellation_only_task():
    """Find a task whose only writes are cancellations, so one triage intent covers it."""
    return next(
        task
        for task in harness.select_tasks(None, 300)
        if derive_expected_intents(task) == [SupportIntent.CANCEL_ORDER]
    )


def run_c2_trial(chat_client, task):
    settings = build_test_settings()
    provider = harness.ModelProvider(settings, client=chat_client)
    return harness.run_trial(C2_CONFIG, task, 0, "run", False, provider, settings)


def count_requests_with_system_prompt(chat_client, system_prompt):
    return sum(
        call.kwargs["messages"][0]["content"] == system_prompt
        for call in chat_client.chat.completions.create.call_args_list
    )


def read_action_requests(chat_client):
    return [
        call.kwargs
        for call in chat_client.chat.completions.create.call_args_list
        if call.kwargs.get("tools")
    ]


def build_provider_with_reply(reply):
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = build_text_completion(reply)
    return harness.ModelProvider(build_test_settings(), client=chat_client)


def test_intent_labels_come_from_the_ground_truth_writes():
    assert derive_expected_intents(find_order_cancellation_task()) == [
        SupportIntent.CANCEL_ORDER,
        SupportIntent.RETURN_ITEMS,
    ]
    assert derive_expected_intents(find_cancellation_only_task()) == [SupportIntent.CANCEL_ORDER]
    no_write_task = MagicMock()
    no_write_task.evaluation_criteria.actions = []
    assert derive_expected_intents(no_write_task) == [SupportIntent.LOOKUP]


def test_scope_for_two_intents_offers_both_sets_of_writes():
    with open_mcp_environment() as environment:
        all_tools = environment.mcp_client.list_all_tools()
    scoped_tools = select_tools_in_scope(
        all_tools, {SupportIntent.RETURN_ITEMS, SupportIntent.EXCHANGE_ITEMS}
    )
    assert {tool.name for tool in scoped_tools if tool.is_write} == {
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }
    assert find_intent_for_write_tool("cancel_pending_order") is SupportIntent.CANCEL_ORDER
    assert find_intent_for_write_tool("get_order_details") is None


def test_triage_parses_a_typed_result_and_falls_back_to_lookup():
    usage_meter = UsageMeter()
    triage_agent = TriageAgent(
        build_provider_with_reply(build_triage_reply(["return_items", "exchange_items"])),
        ModelTier.CHEAP,
        "low",
        usage_meter,
    )
    assert triage_agent.classify("", "I want to return or swap this").intents == [
        SupportIntent.RETURN_ITEMS,
        SupportIntent.EXCHANGE_ITEMS,
    ]
    assert usage_meter.model_call_count == 1
    fallback = TriageAgent(
        build_provider_with_reply("not json"), ModelTier.CHEAP, "low", UsageMeter()
    ).classify("", "hello")
    assert fallback == Triage(is_fallback=True)


@pytest.mark.parametrize(
    ("model_reply", "expected_next_agent"),
    [
        (build_route_reply("knowledge", POLICY_QUESTION), "knowledge"),
        (build_route_reply("knowledge", None), "action"),
        ("not json", "action"),
    ],
)
def test_supervisor_routes_to_knowledge_only_with_a_question(model_reply, expected_next_agent):
    supervisor = SupervisorAgent(
        build_provider_with_reply(model_reply), ModelTier.STRONG, "low", UsageMeter()
    )
    route = supervisor.decide_route("", "Cancel it", Triage(), [])
    assert route.next_agent == expected_next_agent


def test_c2_passes_the_real_db_check_with_policy_from_the_supervisor(fake_policy_retriever):
    task = find_cancellation_only_task()
    chat_client = build_c2_client(
        [build_tool_call_completion(action) for action in task.evaluation_criteria.actions]
    )
    record, messages = run_c2_trial(chat_client, task)
    assert record.error_message is None
    assert record.passed is True
    assert record.terminal_state is TerminalState.RESOLVED
    assert record.expected_intents == ["cancel_order"]
    assert record.graph_trace.triage_intents == [["cancel_order"]]
    assert record.graph_trace.knowledge_hop_count == 1
    assert [item.cited_clause_ids for item in record.knowledge_consultations] == [["cancel-1"]]
    first_action_request = read_action_requests(chat_client)[0]
    # Design v3: the whole policy, as C0 has it, and no longer design v2's wrapper; design v4
    # adds the operating rules after it.
    assert SUPERVISED_POLICY_INSTRUCTIONS not in first_action_request["messages"][0]["content"]
    assert "Exchange delivered order" in first_action_request["messages"][0]["content"]
    assert OPERATING_RULES in first_action_request["messages"][0]["content"]
    assert AUTHENTICATION_RULE_TEXT in first_action_request["messages"][0]["content"]
    assert CANCEL_CLAUSE.text in first_action_request["messages"][-1]["content"]
    offered_names = {tool["function"]["name"] for tool in first_action_request["tools"]}
    assert CONSULT_POLICY_TOOL_NAME not in offered_names
    assert "cancel_pending_order" in offered_names
    assert "return_delivered_order_items" not in offered_names


def test_tool_results_skip_triage_and_the_supervisor(fake_policy_retriever):
    task = find_cancellation_only_task()
    chat_client = build_c2_client(
        [build_tool_call_completion(action) for action in task.evaluation_criteria.actions]
    )
    record, _messages = run_c2_trial(chat_client, task)
    customer_message_count = len(record.graph_trace.triage_intents)
    assert count_requests_with_system_prompt(chat_client, TRIAGE_AGENT_SYSTEM_PROMPT) == (
        customer_message_count
    )
    assert record.graph_trace.supervisor_call_count == 2
    assert len(read_action_requests(chat_client)) > record.graph_trace.supervisor_call_count


def test_an_out_of_scope_write_is_stopped_before_tau2_and_counted(fake_policy_retriever):
    task = find_cancellation_only_task()
    cancel_action = next(
        action
        for action in task.evaluation_criteria.actions
        if action.name == "cancel_pending_order"
    )
    chat_client = build_c2_client([build_tool_call_completion(cancel_action)], triage_intents=())
    record, messages = run_c2_trial(chat_client, task)
    assert record.error_message is None
    assert record.blocked_tool_names == ["cancel_pending_order"]
    recorded_tool_names = {
        tool_call.name
        for message in messages
        for tool_call in (getattr(message, "tool_calls", None) or [])
    }
    assert "cancel_pending_order" not in recorded_tool_names
    blocked_results = [
        message["content"]
        for message in read_action_requests(chat_client)[1]["messages"]
        if message["role"] == "tool"
    ]
    assert BLOCKED_TOOL_RESULT.format(tool_name="cancel_pending_order") in blocked_results
    summary = summarize_run([record])
    assert summary.blocked_tool_call_count == 1
    assert summary.false_block_rate == 1.0


def test_the_supervisor_step_cap_ends_routing_and_is_counted(fake_policy_retriever):
    chat_client = build_c2_client(
        [],
        route_replies=[
            build_route_reply("knowledge", f"{POLICY_QUESTION} {index}") for index in range(10)
        ],
    )
    record, _messages = run_c2_trial(chat_client, find_cancellation_only_task())
    assert record.error_message is None
    assert record.graph_trace.supervisor_call_count == MAX_SUPERVISOR_STEPS_PER_TURN
    assert record.graph_trace.knowledge_hop_count == MAX_SUPERVISOR_STEPS_PER_TURN
    assert record.graph_trace.supervisor_step_cap_hit_count == 1


def test_graph_summary_reports_triage_accuracy_and_supervisor_counts(fake_policy_retriever):
    task = find_cancellation_only_task()
    right_client = build_c2_client([])
    wrong_client = build_c2_client([], triage_intents=("return_items",))
    right_record, _messages = run_c2_trial(right_client, task)
    wrong_record, _messages = run_c2_trial(wrong_client, task)
    graph_summary = summarize_run([right_record, wrong_record]).graph_summary
    assert graph_summary.triage_first_intent_accuracy == 0.5
    assert graph_summary.triage_intent_recall == 0.5
    assert graph_summary.under_scoped_trial_count == 1
    assert graph_summary.under_scoped_pass_1 == 0.0
    # The wrong triage scoped returns, which the cancellation-only task did not need.
    assert graph_summary.over_scoped_trial_count == 1
    assert graph_summary.mean_supervisor_calls_per_trial == 2.0
    assert summarize_run([right_record]).graph_summary.triage_first_intent_macro_f1 == 1.0


def test_macro_f1_averages_over_every_label():
    assert compute_macro_f1(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert compute_macro_f1([], []) == 0.0


def test_configs_without_the_graph_report_no_graph_summary():
    from tests.test_metrics import build_trial_record

    assert summarize_run([build_trial_record("1")]).graph_summary is None


def test_triage_reads_the_whole_earlier_conversation(fake_policy_retriever):
    chat_client = build_c2_client([])
    run_c2_trial(chat_client, find_cancellation_only_task())
    triage_inputs = [
        json.loads(call.kwargs["messages"][1]["content"])
        for call in chat_client.chat.completions.create.call_args_list
        if call.kwargs["messages"][0]["content"] == TRIAGE_AGENT_SYSTEM_PROMPT
    ]
    # Only tau2's greeting comes before the first customer message.
    assert triage_inputs[0]["earlier_conversation"].startswith("assistant: ")
    assert "user:" not in triage_inputs[0]["earlier_conversation"]
    assert triage_inputs[0]["latest_customer_message"] == "I need help"


def test_triage_sees_every_spoken_message_and_the_supervisor_the_last_few():
    from tau2.agent.llm_agent import LLMAgentState
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage

    from support_agent.agents.supervised_support_agent import _describe_spoken_conversation

    state = LLMAgentState(
        system_messages=[],
        messages=[
            UserMessage(role="user", content="Cancel order one"),
            ToolMessage(id="call-1", role="tool", content="{}"),
            AssistantMessage(role="assistant", content="Done. Anything else?"),
            UserMessage(role="user", content="yes"),
        ],
    )
    assert _describe_spoken_conversation(state) == (
        "user: Cancel order one\nassistant: Done. Anything else?\nuser: yes"
    )
    assert _describe_spoken_conversation(state, 1) == "user: yes"


def test_triage_with_two_intents_scopes_both_sets_of_writes(fake_policy_retriever):
    chat_client = build_c2_client([], triage_intents=("cancel_order", "return_items"))
    record, _messages = run_c2_trial(chat_client, find_order_cancellation_task())
    offered_names = {
        tool["function"]["name"] for tool in read_action_requests(chat_client)[0]["tools"]
    }
    assert {"cancel_pending_order", "return_delivered_order_items"} <= offered_names
    assert summarize_run([record]).graph_summary.under_scoped_trial_count == 0


def test_graph_traces_from_the_first_design_still_load():
    trace = GraphTrace.model_validate({"triage_intents": ["lookup", "cancel_order", "lookup"]})
    assert trace.triage_intents == [["lookup"], ["cancel_order"], ["lookup"]]
    assert trace.triaged_intents_in_order == ["lookup", "cancel_order"]
