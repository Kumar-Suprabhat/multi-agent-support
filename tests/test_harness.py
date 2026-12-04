"""End-to-end harness behaviour against the real tau2 retail domain, with models mocked."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import eval.harness as harness
from eval.configs import EVAL_CONFIGS
from eval.trial_records import TerminalState, read_trial_records
from support_agent.config.constants import ModelBackend
from support_agent.config.settings import Settings

USER_STOP_TOKEN = "###STOP###"
C0_CONFIG = EVAL_CONFIGS["C0"]


def build_test_settings() -> Settings:
    return Settings(_env_file=None, openrouter_api_key="key", eval_max_concurrency=2)


def build_text_completion(content, cost_usd=0.01):
    message = SimpleNamespace(content=content, tool_calls=None, refusal=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=cost_usd)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=usage,
        model="served",
    )


@pytest.fixture
def scripted_chat_client(monkeypatch):
    """Agent says hello; the simulated user asks once, then stops. No tool calls are made."""

    def create_completion(**request_fields):
        if request_fields.get("tools"):
            return build_text_completion("hello")
        # System prompt + the agent's greeting means this is the user's first turn.
        if len(request_fields["messages"]) <= 2:
            return build_text_completion("I need help")
        return build_text_completion(USER_STOP_TOKEN)

    chat_client = MagicMock()
    chat_client.chat.completions.create.side_effect = create_completion
    real_provider_class = harness.ModelProvider
    monkeypatch.setattr(
        harness,
        "ModelProvider",
        lambda settings: real_provider_class(settings, client=chat_client),
    )
    return chat_client


def test_select_tasks_full_is_114():
    assert len(harness.select_tasks(None, 300)) == 114


def test_select_tasks_smoke_is_seeded_and_from_train():
    first_sample_ids = [task.id for task in harness.select_tasks(10, 300)]
    assert first_sample_ids == [task.id for task in harness.select_tasks(10, 300)]
    assert len(first_sample_ids) == 10


def test_smoke_run_records_every_trial(tmp_path, scripted_chat_client):
    exit_code = harness.run_eval_config(C0_CONFIG, 2, 3, None, build_test_settings(), tmp_path)
    records = read_trial_records(tmp_path / "C0-openrouter-smoke3-t2.jsonl")
    assert exit_code == harness.EXIT_CODE_SUCCESS
    assert len(records) == 6
    assert all(record.is_smoke_run for record in records)
    assert all(record.terminal_state is not TerminalState.ERROR for record in records)
    assert records[0].agent_usage.model_call_count >= 1
    assert records[0].user_simulator_usage.model_call_count >= 1
    assert (tmp_path / "trajectories" / "C0-openrouter-smoke3-t2.jsonl.gz").exists()


def test_resume_skips_finished_trials(tmp_path, scripted_chat_client):
    harness.run_eval_config(C0_CONFIG, 1, 2, None, build_test_settings(), tmp_path)
    call_count_after_first_run = scripted_chat_client.chat.completions.create.call_count
    harness.run_eval_config(C0_CONFIG, 1, 2, None, build_test_settings(), tmp_path)
    assert scripted_chat_client.chat.completions.create.call_count == call_count_after_first_run


def test_failed_model_call_is_recorded_as_error_and_retried_on_resume(
    tmp_path, scripted_chat_client
):
    working_completion = scripted_chat_client.chat.completions.create.side_effect
    scripted_chat_client.chat.completions.create.side_effect = harness.ProviderError("down")
    exit_code = harness.run_eval_config(C0_CONFIG, 1, 1, None, build_test_settings(), tmp_path)
    records_path = tmp_path / "C0-openrouter-smoke1-t1.jsonl"
    assert exit_code == harness.EXIT_CODE_TRIALS_ERRORED
    assert read_trial_records(records_path)[0].terminal_state is TerminalState.ERROR
    assert "down" in read_trial_records(records_path)[0].error_message

    scripted_chat_client.chat.completions.create.side_effect = working_completion
    exit_code = harness.run_eval_config(C0_CONFIG, 1, 1, None, build_test_settings(), tmp_path)
    assert exit_code == harness.EXIT_CODE_SUCCESS
    assert read_trial_records(records_path)[-1].terminal_state is not TerminalState.ERROR


def test_budget_stops_the_run_and_a_rerun_stays_stopped(tmp_path, scripted_chat_client):
    serial_settings = Settings(_env_file=None, openrouter_api_key="key", eval_max_concurrency=1)
    exit_code = harness.run_eval_config(C0_CONFIG, 1, 5, 0.0001, serial_settings, tmp_path)
    records = read_trial_records(tmp_path / "C0-openrouter-smoke5-t1.jsonl")
    assert exit_code == harness.EXIT_CODE_BUDGET_REACHED
    assert len(records) == 1

    call_count_after_first_run = scripted_chat_client.chat.completions.create.call_count
    harness.run_eval_config(C0_CONFIG, 1, 5, 0.0001, serial_settings, tmp_path)
    assert scripted_chat_client.chat.completions.create.call_count == call_count_after_first_run


def test_real_tool_accuracy_and_escalation_helpers():
    task = harness.select_tasks(None, 300)[0]
    assert harness.compute_tool_accuracy(task, []) in (0.0, None)
    assert harness.was_escalated_to_human([]) is False


def build_tool_call_completion(action, reasoning_details=None):
    raw_tool_call = SimpleNamespace(
        id=f"call_{action.action_id}",
        function=SimpleNamespace(name=action.name, arguments=json.dumps(action.arguments)),
    )
    message = SimpleNamespace(
        content=None, tool_calls=[raw_tool_call], refusal=None, reasoning_details=reasoning_details
    )
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.01)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        usage=usage,
        model="served",
    )


def build_action_replay_client(actions):
    """Agent performs the given actions in order; the user asks once, then stops."""
    remaining_actions = list(actions)
    reasoning_details = [{"type": "reasoning.encrypted", "data": "abc"}]

    def create_completion(**request_fields):
        if not request_fields.get("tools"):
            if len(request_fields["messages"]) <= 2:
                return build_text_completion("I need help")
            return build_text_completion(USER_STOP_TOKEN)
        if remaining_actions:
            return build_tool_call_completion(remaining_actions.pop(0), reasoning_details)
        return build_text_completion("done")

    chat_client = MagicMock()
    chat_client.chat.completions.create.side_effect = create_completion
    return chat_client


def find_order_cancellation_task():
    return next(
        task
        for task in harness.select_tasks(None, 300)
        if any(action.name == "cancel_pending_order" for action in task.evaluation_criteria.actions)
    )


def run_c0_trial_with_client(chat_client, task):
    settings = build_test_settings()
    provider = harness.ModelProvider(settings, client=chat_client)
    return harness.run_trial(C0_CONFIG, task, 0, "run", False, provider, settings)


def test_ground_truth_actions_pass_the_real_db_check():
    task = find_order_cancellation_task()
    record, messages = run_c0_trial_with_client(
        build_action_replay_client(task.evaluation_criteria.actions), task
    )
    assert record.passed is True
    assert record.terminal_state is TerminalState.RESOLVED
    assert record.tool_accuracy == 1.0
    assert record.agent_usage.model_call_count >= 2
    assert record.user_simulator_usage.model_call_count >= 1
    assert record.total_cost_usd > 0
    assert messages


def test_doing_nothing_fails_the_real_db_check():
    record, _messages = run_c0_trial_with_client(
        build_action_replay_client([]), find_order_cancellation_task()
    )
    assert record.passed is False
    assert record.terminal_state is TerminalState.FAILED
    assert record.tool_accuracy < 1.0


def test_thinking_blocks_are_replayed_on_the_next_turn():
    task = find_order_cancellation_task()
    chat_client = build_action_replay_client(task.evaluation_criteria.actions)
    run_c0_trial_with_client(chat_client, task)
    agent_requests = [
        recorded_call.kwargs
        for recorded_call in chat_client.chat.completions.create.call_args_list
        if recorded_call.kwargs.get("tools")
    ]
    assistant_message = next(
        message
        for message in agent_requests[-1]["messages"]
        if message["role"] == "assistant" and message.get("tool_calls")
    )
    assert assistant_message["reasoning_details"][0]["data"] == "abc"
    assert "name" not in assistant_message["tool_calls"][0]


def test_transfer_call_is_escalated_and_scored_only_on_the_db():
    task = find_order_cancellation_task()
    human_transfer_action = SimpleNamespace(
        action_id="t",
        name=harness.HUMAN_TRANSFER_TOOL_NAME,
        arguments={"summary": "needs a human"},
    )
    record, _messages = run_c0_trial_with_client(
        build_action_replay_client([human_transfer_action]), task
    )
    assert record.terminal_state is TerminalState.ESCALATED
    assert record.passed is False


def build_openai_test_settings(**setting_overrides) -> Settings:
    tier_prices = {
        f"openai_{tier}_{price_name}_usd_per_million_tokens": 1000.0
        for tier in ("mid", "strong")
        for price_name in ("input", "cached_input", "output")
    }
    return Settings(
        _env_file=None,
        model_backend=ModelBackend.OPENAI,
        openai_api_key="key",
        openai_model_mid="gpt-mid",
        openai_model_strong="gpt-strong",
        eval_max_concurrency=1,
        **{**tier_prices, **setting_overrides},
    )


def test_openai_run_records_its_backend_and_budget_cap_binds(tmp_path, scripted_chat_client):
    exit_code = harness.run_eval_config(
        C0_CONFIG, 1, 3, 0.0001, build_openai_test_settings(), tmp_path
    )
    records = read_trial_records(tmp_path / "C0-openai-smoke3-t1.jsonl")
    assert exit_code == harness.EXIT_CODE_BUDGET_REACHED
    assert len(records) == 1
    assert records[0].model_backend == "openai"
    assert records[0].agent_model == "gpt-strong"
    assert records[0].user_simulator_model == "gpt-mid"
    assert records[0].total_cost_usd > 0
    assert records[0].agent_usage.is_cost_incomplete is False


def test_openai_run_without_simulator_prices_stops_before_any_call(tmp_path, scripted_chat_client):
    settings = build_openai_test_settings(openai_mid_output_usd_per_million_tokens=None)
    with pytest.raises(harness.ProviderError):
        harness.run_eval_config(C0_CONFIG, 1, 1, None, settings, tmp_path)
    scripted_chat_client.chat.completions.create.assert_not_called()
