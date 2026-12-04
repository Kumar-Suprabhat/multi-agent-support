"""Results table generation."""

import pytest

from eval.results_report import (
    GENERATED_RESULTS_END_MARKER,
    GENERATED_RESULTS_START_MARKER,
    README_RESULTS_END_MARKER,
    README_RESULTS_START_MARKER,
    render_readme_results,
    render_results,
    replace_generated_results,
)
from eval.trial_records import TerminalState, keep_latest_record_per_trial, read_trial_records
from support_agent.observability.knowledge_trace import KnowledgeConsultation
from tests.test_metrics import build_trial_record


def test_unmeasured_configs_stay_dashes():
    rendered_results = render_results({})
    assert "| C2 | + supervisor/specialist split | — | — |" in rendered_results
    assert "| C1 | + tools over MCP" in rendered_results


def test_a_run_with_error_trials_is_marked_not_final_and_gets_no_ablation_delta():
    consultation = KnowledgeConsultation(
        question="q", answer="a", cited_clause_ids=["c"], confidence=1.0, is_abstention=False
    )
    baseline_record = build_trial_record("1")
    finished_record = build_trial_record("1")
    finished_record.config_id = "C1"
    finished_record.knowledge_consultations = [consultation]
    errored_record = build_trial_record("2", passed=False, terminal_state=TerminalState.ERROR)
    errored_record.config_id = "C1"
    rendered_results = render_results(
        {"C0-run": [baseline_record], "C1-run": [finished_record, errored_record]}
    )
    assert "**C1 is not final:** 1 of 2 trials ended in `ERROR`" in rendered_results
    assert "not reported until `ERROR` trials are retried" in rendered_results
    assert "Ablation delta C1 − C0 on pass^1" not in rendered_results


def test_ablation_delta_and_knowledge_metrics_appear_once_c1_has_finished():
    consultation = KnowledgeConsultation(
        question="q", answer="a", cited_clause_ids=["c"], confidence=1.0, is_abstention=False
    )
    c1_record = build_trial_record("1", passed=False)
    c1_record.config_id = "C1"
    c1_record.knowledge_consultations = [consultation]
    rendered_results = render_results({"C0-run": [build_trial_record("1")], "C1-run": [c1_record]})
    assert "Ablation delta C1 − C0 on pass^1: **-1.000**" in rendered_results
    assert "| C1-run | 1.0 | 100.0% | 0.0% |" in rendered_results


def test_full_run_fills_headline_with_pass_4_dash_for_one_trial():
    rendered_results = render_results(
        {"run": [build_trial_record("1"), build_trial_record("2", passed=False)]}
    )
    assert "| C0 | Single ReAct agent, policy in prompt | 0.500 | — |" in rendered_results


def test_first_design_runs_get_their_own_table_and_never_reach_the_headline():
    first_design_record = build_trial_record("1")
    rendered_results = render_results({}, {"C0-old": [first_design_record]})
    assert "| C0 | Single ReAct agent, policy in prompt | — |" in rendered_results
    assert "First design of C1 and C2" in rendered_results
    assert "| design_v1/C0-old | 1 |" in rendered_results


def test_smoke_runs_never_reach_the_headline():
    smoke_record = build_trial_record("1")
    smoke_record.is_smoke_run = True
    rendered_results = render_results({"smoke": [smoke_record]})
    assert "| C0 | Single ReAct agent, policy in prompt | — |" in rendered_results
    assert "Smoke runs" in rendered_results


def test_replace_generated_results_replaces_only_the_generated_section():
    state_text = (
        f"before\n{GENERATED_RESULTS_START_MARKER}\nold\n{GENERATED_RESULTS_END_MARKER}\nafter"
    )
    expected_text = (
        f"before\n{GENERATED_RESULTS_START_MARKER}\nnew\n{GENERATED_RESULTS_END_MARKER}\nafter"
    )
    assert replace_generated_results(state_text, "new") == expected_text


def test_replace_generated_results_treats_rendered_text_literally():
    state_text = f"{GENERATED_RESULTS_START_MARKER}\n{GENERATED_RESULTS_END_MARKER}"
    assert r"\1 $5" in replace_generated_results(state_text, r"\1 $5")


def test_replace_generated_results_without_markers_raises():
    with pytest.raises(ValueError):
        replace_generated_results("no markers", "new")


def test_read_trial_records_skips_truncated_last_line(tmp_path):
    records_path = tmp_path / "run.jsonl"
    records_path.write_text(
        build_trial_record("1").model_dump_json() + '\n{"run_name": "tru', encoding="utf-8"
    )
    assert [record.task_id for record in read_trial_records(records_path)] == ["1"]


def test_read_trial_records_missing_file_is_empty(tmp_path):
    assert read_trial_records(tmp_path / "none.jsonl") == []


def test_keep_latest_record_per_trial_keeps_the_retry():
    failed_attempt = build_trial_record("1", terminal_state=TerminalState.ERROR, passed=False)
    retried_attempt = build_trial_record("1", passed=True)
    assert keep_latest_record_per_trial([failed_attempt, retried_attempt]) == [retried_attempt]


def test_readme_table_shows_the_baseline_and_the_full_system():
    """The front page compares the baseline with the full system, and hides the rest."""
    baseline_records = [build_trial_record(str(task_index)) for task_index in range(4)]
    full_system_records = [
        build_trial_record(str(task_index), passed=task_index < 3) for task_index in range(4)
    ]
    middle_records = [
        build_trial_record(str(task_index), passed=task_index < 1) for task_index in range(4)
    ]
    for record in full_system_records:
        record.config_id = "C3"
    for record in middle_records:
        record.config_id = "C1"
    rendered_readme = render_readme_results(
        {"C0-run": baseline_records, "C1-run": middle_records, "C3-run": full_system_records},
        {"C1-run": middle_records},
    )
    assert "| System | What it adds | Tasks solved | Per conversation | Typical time |" in (
        rendered_readme
    )
    assert "| One agent | The baseline: one agent, the policy in its prompt | **4 of 4** |" in (
        rendered_readme
    )
    assert "| **Full system** |" in rendered_readme
    assert "**3 of 4**" in rendered_readme
    assert "McNemar" not in rendered_readme
    assert "Escalated" not in rendered_readme
    assert "Design" not in rendered_readme
    assert "v1" not in rendered_readme


def test_readme_shows_one_row_when_only_a_middle_config_is_recorded():
    """A single recorded config is still a table row, not a missing result."""
    shared_records = [build_trial_record(str(task_index)) for task_index in range(2)]
    for record in shared_records:
        record.config_id = "C1"
    rendered_readme = render_readme_results(
        {"C1-run": shared_records},
        {"C1-run": shared_records},
    )
    assert rendered_readme.count("| Tools and policy search |") == 1
    assert "v1" not in rendered_readme
    assert "v2" not in rendered_readme


def test_readme_markers_are_replaced_without_touching_the_rest():
    readme_text = f"intro\n{README_RESULTS_START_MARKER}\nold\n{README_RESULTS_END_MARKER}\nrest"
    updated_text = replace_generated_results(
        readme_text, "new", README_RESULTS_START_MARKER, README_RESULTS_END_MARKER
    )
    assert updated_text == (
        f"intro\n{README_RESULTS_START_MARKER}\nnew\n{README_RESULTS_END_MARKER}\nrest"
    )
