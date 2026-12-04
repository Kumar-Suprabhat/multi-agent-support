"""Terminal state mapping, pass^k and run summaries."""

import pytest

from eval.metrics import (
    compute_exact_mcnemar_p_value,
    compute_wilson_interval,
    count_discordant_tasks,
    nearest_rank_percentile,
    pass_at_k,
    summarize_run,
)
from eval.trial_records import TerminalState, TrialRecord, classify_terminal_state
from support_agent.observability.cost import UsageMeter


def build_trial_record(
    task_id="1",
    trial_index=0,
    passed=True,
    terminal_state=TerminalState.RESOLVED,
    agent_cost_usd=1.0,
    **extra_fields,
):
    return TrialRecord(
        run_name="run",
        config_id="C0",
        is_smoke_run=False,
        task_id=task_id,
        trial_index=trial_index,
        seed=300,
        thread_id="thread",
        terminal_state=terminal_state,
        passed=passed,
        agent_usage=UsageMeter(cost_usd=agent_cost_usd),
        user_simulator_usage=UsageMeter(),
        model_backend="openrouter",
        agent_model="agent-model",
        user_simulator_model="user-simulator-model",
        benchmark_version="benchmark-version",
        started_at="now",
        **extra_fields,
    )


@pytest.mark.parametrize(
    ("termination_reason", "was_escalated", "db_match", "expected_state"),
    [
        ("user_stop", False, True, TerminalState.RESOLVED),
        ("agent_stop", False, True, TerminalState.RESOLVED),
        ("user_stop", False, False, TerminalState.FAILED),
        ("user_stop", True, True, TerminalState.ESCALATED),
        ("user_stop", True, False, TerminalState.ESCALATED),
        ("max_steps", False, False, TerminalState.TURN_LIMIT),
        ("max_steps", True, False, TerminalState.TURN_LIMIT),
        ("too_many_errors", False, False, TerminalState.FAILED),
        ("agent_error", False, False, TerminalState.ERROR),
        ("user_error", False, False, TerminalState.ERROR),
        ("timeout", False, False, TerminalState.ERROR),
        ("infrastructure_error", False, False, TerminalState.ERROR),
        ("something_new", False, False, TerminalState.ERROR),
    ],
)
def test_classify_terminal_state(termination_reason, was_escalated, db_match, expected_state):
    assert classify_terminal_state(termination_reason, was_escalated, db_match) is expected_state


def test_pass_4_requires_all_four_trials():
    records = [build_trial_record("1", trial_index) for trial_index in range(4)]
    records += [
        build_trial_record("2", trial_index, passed=trial_index != 2) for trial_index in range(4)
    ]
    assert pass_at_k(records, 4) == 0.5


def test_pass_4_is_none_without_enough_trials():
    records = [build_trial_record("1", trial_index) for trial_index in range(3)]
    assert pass_at_k(records, 4) is None


def test_escalation_scores_only_when_db_matches():
    records = [
        build_trial_record("1", terminal_state=TerminalState.ESCALATED, passed=True),
        build_trial_record("2", terminal_state=TerminalState.ESCALATED, passed=False),
    ]
    summary = summarize_run(records)
    assert summary.pass_1 == 0.5
    assert summary.escalation_rate == 1.0


def test_errors_count_as_failures_and_are_reported():
    records = [
        build_trial_record("1"),
        build_trial_record("2", terminal_state=TerminalState.ERROR, passed=False),
    ]
    summary = summarize_run(records)
    assert summary.pass_1 == 0.5
    assert summary.terminal_state_counts["ERROR"] == 1


def test_cost_per_resolved_counts_failed_spend():
    summary = summarize_run([build_trial_record("1"), build_trial_record("2", passed=False)])
    assert summary.total_cost_usd == 2.0
    assert summary.cost_per_trial_usd == 1.0
    assert summary.cost_per_resolved_usd == 2.0


def test_cost_per_resolved_is_none_with_no_passes():
    assert summarize_run([build_trial_record(passed=False)]).cost_per_resolved_usd is None


def test_cost_reported_rate_flags_unreported_cost():
    record_missing_cost = build_trial_record("2")
    record_missing_cost.agent_usage.is_cost_incomplete = True
    summary = summarize_run([build_trial_record("1"), record_missing_cost])
    assert summary.cost_reported_rate == 0.5


def test_pass_rate_std_needs_several_trials():
    assert summarize_run([build_trial_record()]).pass_rate_std_across_trials is None
    records = [build_trial_record("1", 0), build_trial_record("1", 1, passed=False)]
    assert summarize_run(records).pass_rate_std_across_trials == pytest.approx(0.7071, abs=1e-3)


def test_tool_accuracy_ignores_tasks_without_actions():
    records = [
        build_trial_record("1", tool_accuracy=0.5),
        build_trial_record("2", tool_accuracy=None),
    ]
    assert summarize_run(records).mean_tool_accuracy == 0.5


def test_nearest_rank_percentile():
    samples = [float(sample) for sample in range(1, 101)]
    assert nearest_rank_percentile(samples, 0.5) == 50.0
    assert nearest_rank_percentile(samples, 0.95) == 95.0
    assert nearest_rank_percentile([7.0], 0.95) == 7.0
    assert nearest_rank_percentile([], 0.5) == 0.0


def test_summarize_run_rejects_empty():
    with pytest.raises(ValueError):
        summarize_run([])


def test_wilson_interval_matches_the_recorded_c0_interval():
    interval_low, interval_high = compute_wilson_interval(90, 114)
    assert interval_low == pytest.approx(0.706, abs=0.001)
    assert interval_high == pytest.approx(0.854, abs=0.001)
    assert compute_wilson_interval(0, 0) == (0.0, 0.0)


def test_exact_mcnemar_matches_the_recorded_c2_design_iteration():
    assert compute_exact_mcnemar_p_value(13, 25) == pytest.approx(0.073, abs=0.001)
    assert compute_exact_mcnemar_p_value(0, 0) == 1.0
    assert compute_exact_mcnemar_p_value(3, 3) == 1.0


def test_discordant_tasks_count_only_first_trials_of_shared_tasks():
    first_records = [
        build_trial_record("1", passed=True),
        build_trial_record("2", passed=False),
        build_trial_record("2", trial_index=1, passed=True),
        build_trial_record("3", passed=True),
    ]
    second_records = [build_trial_record("1", passed=False), build_trial_record("2", passed=True)]
    assert count_discordant_tasks(first_records, second_records) == (1, 1)
