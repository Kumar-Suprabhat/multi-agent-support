"""Tool scoping, the action agent, and the C0-MCP config through tau2's real grading."""

import json
import sys
from unittest.mock import MagicMock

import pytest
from tau2.data_model.message import UserMessage

from eval.configs import EVAL_CONFIGS, _build_action_agent, _open_mcp_environment
from eval.trial_records import TerminalState
from support_agent.config.constants import ModelTier
from support_agent.config.settings import Settings
from support_agent.mcp_client.tool_scoping import SupportIntent, select_tools_in_scope
from support_agent.observability.cost import UsageMeter
from tests.test_harness import (
    build_action_replay_client,
    build_test_settings,
    build_tool_call_completion,
    find_order_cancellation_task,
    harness,
)
from tests.test_mcp_retail_tools import NO_ORDER_ID, build_tool_call, open_mcp_environment

C0_MCP_CONFIG = EVAL_CONFIGS["C0-MCP"]


def run_c0_mcp_trial(chat_client, task):
    settings = build_test_settings()
    provider = harness.ModelProvider(settings, client=chat_client)
    return harness.run_trial(C0_MCP_CONFIG, task, 0, "run", False, provider, settings)


def test_no_intent_means_every_tool():
    with open_mcp_environment() as environment:
        client = environment.mcp_client
        assert client.list_tools_in_scope() == client.list_all_tools()


@pytest.mark.parametrize(
    ("intent", "expected_writes"),
    [
        (SupportIntent.LOOKUP, set()),
        (SupportIntent.CANCEL_ORDER, {"cancel_pending_order"}),
        (SupportIntent.RETURN_ITEMS, {"return_delivered_order_items"}),
        (SupportIntent.EXCHANGE_ITEMS, {"exchange_delivered_order_items"}),
        (SupportIntent.MODIFY_PROFILE, {"modify_user_address"}),
    ],
)
def test_scope_keeps_reads_and_only_the_intents_writes(intent, expected_writes):
    with open_mcp_environment() as environment:
        all_tools = environment.mcp_client.list_all_tools()
    scoped_tools = select_tools_in_scope(all_tools, {intent})
    assert {tool.name for tool in scoped_tools if tool.is_write} == expected_writes
    assert [tool for tool in all_tools if not tool.is_write] == [
        tool for tool in scoped_tools if not tool.is_write
    ]


def test_out_of_scope_write_is_blocked_before_reaching_the_server():
    with open_mcp_environment() as environment:
        environment.mcp_client.set_intents(frozenset({SupportIntent.LOOKUP}))
        hash_before_call = environment.get_db_hash()
        response = environment.get_response(
            build_tool_call(
                "cancel_pending_order", {"order_id": NO_ORDER_ID, "reason": "no longer needed"}
            )
        )
        assert response.error is True
        assert "not available for this request" in response.content
        assert environment.get_db_hash() == hash_before_call


def test_unknown_tool_is_not_reported_as_out_of_scope():
    with open_mcp_environment() as environment:
        environment.mcp_client.set_intents(frozenset({SupportIntent.LOOKUP}))
        response = environment.get_response(build_tool_call("tool_that_does_not_exist", {}))
    assert "not found" in response.content


def test_agent_offers_only_tools_in_scope_and_records_typed_plans():
    action = MagicMock(action_id="1", arguments={"order_id": NO_ORDER_ID, "reason": "x"})
    action.name = "cancel_pending_order"
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = build_tool_call_completion(action)
    settings = build_test_settings()
    provider = harness.ModelProvider(settings, client=chat_client)
    with _open_mcp_environment("test-thread", Settings(_env_file=None)) as environment:
        environment.mcp_client.set_intents(frozenset({SupportIntent.CANCEL_ORDER}))
        agent = _build_action_agent(environment, provider, UsageMeter())
        agent.generate_next_message(
            UserMessage(role="user", content="Cancel it"), agent.get_init_state()
        )
    offered_tools = chat_client.chat.completions.create.call_args.kwargs["tools"]
    offered_names = {tool["function"]["name"] for tool in offered_tools}
    assert "cancel_pending_order" in offered_names
    assert "return_delivered_order_items" not in offered_names
    assert agent.action_plans[0].tool_name == "cancel_pending_order"
    assert agent.action_plans[0].is_reversible is False


def test_c0_mcp_uses_the_same_model_tier_and_offers_the_same_tools_as_c0():
    assert C0_MCP_CONFIG.agent_tier == EVAL_CONFIGS["C0"].agent_tier == ModelTier.STRONG
    task = find_order_cancellation_task()
    direct_client = build_action_replay_client([])
    mcp_client = build_action_replay_client([])
    settings = build_test_settings()
    harness.run_trial(
        EVAL_CONFIGS["C0"],
        task,
        0,
        "run",
        False,
        harness.ModelProvider(settings, client=direct_client),
        settings,
    )
    run_c0_mcp_trial(mcp_client, task)

    def first_agent_request(client):
        return next(
            call.kwargs
            for call in client.chat.completions.create.call_args_list
            if call.kwargs.get("tools")
        )

    direct_request = first_agent_request(direct_client)
    mcp_request = first_agent_request(mcp_client)
    # Compared as text because dict equality ignores key order, and the model reads the text.
    assert json.dumps(mcp_request["tools"]) == json.dumps(direct_request["tools"])
    assert json.dumps(mcp_request["messages"][0]) == json.dumps(direct_request["messages"][0])


def test_every_request_is_identical_to_c0_across_a_whole_conversation():
    task = find_order_cancellation_task()
    actions = task.evaluation_criteria.actions
    direct_client = build_action_replay_client(actions)
    mcp_client = build_action_replay_client(actions)
    settings = build_test_settings()
    harness.run_trial(
        EVAL_CONFIGS["C0"],
        task,
        0,
        "run",
        False,
        harness.ModelProvider(settings, client=direct_client),
        settings,
    )
    run_c0_mcp_trial(mcp_client, task)

    def read_requests_as_text(client):
        return [
            json.dumps(call.kwargs, default=str)
            for call in client.chat.completions.create.call_args_list
        ]

    assert read_requests_as_text(mcp_client) == read_requests_as_text(direct_client)


def test_ground_truth_actions_over_mcp_pass_the_real_db_check():
    """The core Phase 2 risk: MCP calls must stay visible to tau2's replay."""
    task = find_order_cancellation_task()
    record, messages = run_c0_mcp_trial(
        build_action_replay_client(task.evaluation_criteria.actions), task
    )
    assert record.error_message is None
    assert record.passed is True
    assert record.terminal_state is TerminalState.RESOLVED
    assert record.tool_accuracy == 1.0
    assert any(getattr(message, "tool_calls", None) for message in messages)


def test_doing_nothing_over_mcp_fails_the_real_db_check():
    record, _messages = run_c0_mcp_trial(
        build_action_replay_client([]), find_order_cancellation_task()
    )
    assert record.passed is False
    assert record.terminal_state is TerminalState.FAILED


def test_a_failed_write_over_mcp_survives_strict_replay():
    """A business-rule failure must replay to the same text, or grading raises."""
    task = find_order_cancellation_task()
    failing_write = MagicMock(
        action_id="1", arguments={"order_id": NO_ORDER_ID, "reason": "no longer needed"}
    )
    failing_write.name = "cancel_pending_order"
    record, _messages = run_c0_mcp_trial(
        build_action_replay_client([failing_write, *task.evaluation_criteria.actions]), task
    )
    assert record.error_message is None
    assert record.passed is True


def test_every_ground_truth_task_with_writes_passes_over_mcp_sample():
    tasks_with_writes = [
        task
        for task in harness.select_tasks(None, 300)
        if any(
            action.name.startswith(("cancel", "modify", "return", "exchange"))
            for action in task.evaluation_criteria.actions or []
        )
    ]
    for task in tasks_with_writes[:8]:
        record, _messages = run_c0_mcp_trial(
            build_action_replay_client(task.evaluation_criteria.actions), task
        )
        assert record.error_message is None, task.id
        assert record.passed is True, task.id


def test_config_all_skips_checks_that_are_not_results_rows(monkeypatch):
    run_config_ids = []

    def record_config_run(config, *_arguments, **_options):
        run_config_ids.append(config.config_id)
        return harness.EXIT_CODE_SUCCESS

    monkeypatch.setattr(harness, "run_eval_config", record_config_run)
    monkeypatch.setattr(sys, "argv", ["harness", "--config", "all"])
    assert harness.main() == harness.EXIT_CODE_SUCCESS
    assert run_config_ids == ["C0", "C1", "C2", "C3"]
