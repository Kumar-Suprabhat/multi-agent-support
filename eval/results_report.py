"""Regenerates the results tables in the technical report and README from eval/results/*.jsonl.

Only the text between the generated-results markers is replaced. Unmeasured values stay
as a dash; nothing here is ever typed by hand.
"""

import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

from eval.gate_suite import (
    GATE_SUITE_EXPECTATIONS,
    GateSuitePath,
    GateSuiteResult,
    read_gate_suite_results,
)
from eval.guardrail_audit import GuardrailAuditResult, read_guardrail_audit_results
from eval.metrics import (
    RunSummary,
    summarize_run,
)
from eval.result_figures import write_result_figures
from eval.trial_records import (
    TerminalState,
    TrialRecord,
    keep_latest_record_per_trial,
    read_trial_records,
)
from support_agent.config.constants import REPO_ROOT

logger = logging.getLogger(__name__)

TECHNICAL_REPORT_PATH = REPO_ROOT / "report" / "RESULTS_TECHNICAL.md"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
# C1's and C2's first design, before the general rules returned to the prompt and triage read
# the whole conversation (report/RESULTS_TECHNICAL.md). Kept as data so the improvement stays
# checkable.
FIRST_DESIGN_RESULTS_DIR = RESULTS_DIR / "design_v1"
FIRST_DESIGN_RUN_PREFIX = "design_v1/"
GENERATED_RESULTS_START_MARKER = "<!-- generated-results:start -->"
GENERATED_RESULTS_END_MARKER = "<!-- generated-results:end -->"
README_PATH = REPO_ROOT / "README.md"
README_RESULTS_START_MARKER = "<!-- generated-readme-results:start -->"
README_RESULTS_END_MARKER = "<!-- generated-readme-results:end -->"
BASELINE_CONFIG_ID = "C0"
# Front-page rows, in plain language. Intervals, paired tests and escalation stay in the
# technical report.
README_FRONT_PAGE_CONFIG_IDS = ("C0", "C1", "C2", "C3")
README_FRONT_PAGE_LABELS = {
    "C0": "One agent",
    "C1": "Tools and policy search",
    "C2": "Supervisor",
    "C3": "**Full system**",
}
README_FRONT_PAGE_NOTES = {
    "C0": "The baseline: one agent, the policy in its prompt",
    "C1": "The shop and the policy are reached through their own servers",
    "C2": "A supervisor sends each request to the right specialist",
    "C3": "A checker on every write, and a person approves it",
}
UNMEASURED_PLACEHOLDER = "—"
HEADLINE_METRIC_COLUMN_COUNT = 8
CONFIG_DESCRIPTIONS = {
    "C0": "Single ReAct agent, policy in prompt",
    "C1": "+ tools over MCP, general rules in prompt, hybrid-RAG knowledge agent for the rest",
    "C2": "+ supervisor/specialist split",
    "C3": "+ verifier on every write, three guardrail layers",
}


def _format_rate(rate: float | None) -> str:
    """Format a 0-1 rate to three decimals."""
    return UNMEASURED_PLACEHOLDER if rate is None else f"{rate:.3f}"


def _format_percent(rate: float | None) -> str:
    """Format a 0-1 rate as a percentage."""
    return UNMEASURED_PLACEHOLDER if rate is None else f"{rate * 100:.1f}%"


def _format_usd(amount_usd: float | None) -> str:
    """Format a dollar amount."""
    return UNMEASURED_PLACEHOLDER if amount_usd is None else f"${amount_usd:.3f}"


def _render_headline_row(config_id: str, summary: RunSummary | None) -> str:
    """Render one row of the headline table."""
    description = CONFIG_DESCRIPTIONS[config_id]
    if summary is None:
        placeholder_cells = [UNMEASURED_PLACEHOLDER] * HEADLINE_METRIC_COLUMN_COUNT
        return f"| {config_id} | {description} | " + " | ".join(placeholder_cells) + " |"
    metric_cells = [
        _format_rate(summary.pass_1),
        _format_rate(summary.pass_4),
        _format_percent(summary.escalation_rate),
        f"{summary.mean_assistant_turns:.1f}",
        _format_rate(summary.mean_tool_accuracy),
        f"{summary.agent_input_tokens:,} / {summary.agent_output_tokens:,}",
        _format_usd(summary.cost_per_trial_usd),
        f"{summary.p50_seconds:.0f}s / {summary.p95_seconds:.0f}s",
    ]
    return f"| {config_id} | {description} | " + " | ".join(metric_cells) + " |"


def _render_detail_row(run_name: str, records: list[TrialRecord], summary: RunSummary) -> str:
    """Render one row of a per-run detail table."""
    first_record = records[0]
    terminal_state_breakdown = ", ".join(
        f"{state_name} {state_count}"
        for state_name, state_count in sorted(summary.terminal_state_counts.items())
    )
    row_cells = [
        run_name,
        str(summary.task_count),
        str(summary.trial_count),
        _format_rate(summary.pass_1),
        _format_rate(summary.pass_rate_std_across_trials),
        terminal_state_breakdown,
        _format_usd(summary.total_cost_usd),
        _format_usd(summary.agent_cost_usd),
        _format_usd(summary.cost_per_resolved_usd),
        _format_percent(summary.cost_reported_rate),
        (
            f"{first_record.model_backend}: {first_record.agent_model}, "
            f"user {first_record.user_simulator_model}"
        ),
        first_record.benchmark_version,
    ]
    return "| " + " | ".join(row_cells) + " |"


def _count_errored_trials(summary: RunSummary) -> int:
    """Count trials that never finished, which a run's score wrongly treats as failures."""
    return summary.terminal_state_counts.get(TerminalState.ERROR.value, 0)


def _render_incomplete_run_notices(headline_summaries: dict[str, RunSummary]) -> list[str]:
    """Warn about any headline row that still contains trials that never finished."""
    return [
        f"**{config_id} is not final:** {_count_errored_trials(summary)} of "
        f"{summary.trial_count} trials ended in `ERROR` and count as failures until retried."
        for config_id, summary in headline_summaries.items()
        if _count_errored_trials(summary)
    ]


def _render_knowledge_agent_section(
    full_runs: dict[str, list[TrialRecord]], headline_summaries: dict[str, RunSummary]
) -> list[str]:
    """Render the knowledge agent's ablation delta and trace metrics, if it has run."""
    knowledge_rows = []
    for run_name, records in sorted(full_runs.items()):
        summary = summarize_run(records)
        if summary.knowledge_consultation_count:
            knowledge_rows.append(
                f"| {run_name} | {summary.knowledge_consultation_count / summary.trial_count:.1f} "
                f"| {_format_percent(summary.citation_rate)} "
                f"| {_format_percent(summary.abstention_rate)} |"
            )
    if not knowledge_rows:
        return []
    section_lines = [
        "",
        "**Knowledge agent**",
        "",
        "| Run | Consultations per trial | Citation rate | Abstention rate |",
        "|---|---|---|---|",
        *knowledge_rows,
    ]
    if "C0" in headline_summaries and "C1" in headline_summaries:
        if _count_errored_trials(headline_summaries["C0"]) or _count_errored_trials(
            headline_summaries["C1"]
        ):
            section_lines += [
                "",
                "Ablation delta C1 − C0: not reported until `ERROR` trials are retried.",
            ]
        else:
            pass_1_delta = headline_summaries["C1"].pass_1 - headline_summaries["C0"].pass_1
            section_lines += ["", f"Ablation delta C1 − C0 on pass^1: **{pass_1_delta:+.3f}**."]
    return section_lines


def _render_supervisor_section(
    full_runs: dict[str, list[TrialRecord]], headline_summaries: dict[str, RunSummary]
) -> list[str]:
    """Render triage, scoping and supervisor metrics, and the C2 − C1 delta, if C2 has run."""
    supervisor_rows = []
    for run_name, records in sorted(full_runs.items()):
        summary = summarize_run(records)
        graph_summary = summary.graph_summary
        if graph_summary is None:
            continue
        supervisor_rows.append(
            f"| {run_name} | {_format_percent(graph_summary.triage_first_intent_accuracy)} "
            f"| {graph_summary.triage_first_intent_macro_f1:.3f} "
            f"| {_format_percent(graph_summary.triage_intent_recall)} "
            f"| {graph_summary.under_scoped_trial_count} "
            f"| {_format_percent(graph_summary.under_scoped_pass_1)} "
            f"| {graph_summary.over_scoped_trial_count} "
            f"| {graph_summary.mean_supervisor_calls_per_trial:.1f} "
            f"| {graph_summary.mean_knowledge_hops_per_trial:.1f} "
            f"| {graph_summary.supervisor_step_cap_hit_count} "
            f"| {summary.blocked_tool_call_count} | {_format_percent(summary.false_block_rate)} |"
        )
    if not supervisor_rows:
        return []
    section_lines = [
        "",
        "**Triage, scoping and supervisor**",
        "",
        "| Run | Triage first-intent accuracy | Macro-F1 | Scope recall | Under-scoped trials "
        "| Under-scoped pass^1 | Over-scoped trials | Supervisor calls per trial "
        "| Knowledge hops per trial | Step-cap hits | Blocked calls | False-block rate |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *supervisor_rows,
    ]
    if "C1" in headline_summaries and "C2" in headline_summaries:
        if _count_errored_trials(headline_summaries["C1"]) or _count_errored_trials(
            headline_summaries["C2"]
        ):
            section_lines += [
                "",
                "Ablation delta C2 − C1: not reported until `ERROR` trials are retried.",
            ]
        else:
            pass_1_delta = headline_summaries["C2"].pass_1 - headline_summaries["C1"].pass_1
            section_lines += ["", f"Ablation delta C2 − C1 on pass^1: **{pass_1_delta:+.3f}**."]
    return section_lines


def select_full_runs(records_by_run: dict[str, list[TrialRecord]]) -> dict[str, list[TrialRecord]]:
    """Keep the runs over every task, dropping smoke samples."""
    return {
        run_name: records
        for run_name, records in records_by_run.items()
        if records and not records[0].is_smoke_run
    }


def select_headline_records(
    full_runs: dict[str, list[TrialRecord]],
) -> dict[str, list[TrialRecord]]:
    """Pick each config's headline run: with several full runs, the one with most trials.

    Args:
        full_runs: Full runs keyed by run name.

    Returns:
        Records keyed by config ID.
    """
    headline_records: dict[str, list[TrialRecord]] = {}
    for records in sorted(full_runs.values(), key=len):
        headline_records[records[0].config_id] = records
    return headline_records


def _render_readme_row(config_id: str, records: list[TrialRecord]) -> str:
    """Render one front-page result row, in plain language."""
    summary = summarize_run(records)
    passed_count = sum(record.passed for record in records)
    solved = f"**{passed_count} of {summary.trial_count}**"
    row_cells = [
        README_FRONT_PAGE_LABELS[config_id],
        README_FRONT_PAGE_NOTES[config_id],
        solved,
        _format_usd(summary.cost_per_trial_usd),
        f"{summary.p50_seconds:.0f}s",
    ]
    return "| " + " | ".join(row_cells) + " |"


def render_readme_results(
    records_by_run: dict[str, list[TrialRecord]],
    first_design_records_by_run: dict[str, list[TrialRecord]],
) -> str:
    """Render the README results table: four systems, without the statistical columns.

    Args:
        records_by_run: Deduplicated records of the recorded rows, keyed by run name.
        first_design_records_by_run: Kept for the technical report. The README does not show it.

    Returns:
        Markdown for the table and its note.
    """
    del first_design_records_by_run
    headline_records = select_headline_records(select_full_runs(records_by_run))
    table_rows = [
        (config_id, headline_records[config_id])
        for config_id in README_FRONT_PAGE_CONFIG_IDS
        if config_id in headline_records
    ]
    if not table_rows:
        return "No full run has been recorded yet."

    markdown_lines = [
        "| System | What it adds | Tasks solved | Per conversation | Typical time |",
        "|---|---|---|---|---|",
        *(_render_readme_row(config_id, records) for config_id, records in table_rows),
        "",
        "Same tasks, same model. The steps in between, the statistics, and how to reproduce "
        "every number are in the technical report.",
    ]
    return "\n".join(markdown_lines)


def render_results(
    records_by_run: dict[str, list[TrialRecord]],
    first_design_records_by_run: dict[str, list[TrialRecord]] | None = None,
    gate_suite_results: list[GateSuiteResult] | None = None,
    guardrail_audit_results: list[GuardrailAuditResult] | None = None,
) -> str:
    """Render the generated section of the technical report.

    Args:
        records_by_run: Deduplicated records keyed by run name.
        first_design_records_by_run: Full runs of C1's and C2's first design, shown in their own
            table and in the component sections, never in the headline.
        gate_suite_results: Results of the scripted gate mechanism suite, if it has run.
        guardrail_audit_results: C3's guardrail checks over saved conversations, if run.

    Returns:
        Markdown for the headline table, the details, any first-design and smoke runs.
    """
    full_runs = select_full_runs(records_by_run)
    smoke_runs = {
        run_name: records
        for run_name, records in records_by_run.items()
        if records and records[0].is_smoke_run
    }

    headline_summaries = {
        config_id: summarize_run(records)
        for config_id, records in select_headline_records(full_runs).items()
    }

    model_backends = sorted({records[0].model_backend for records in full_runs.values()})
    markdown_lines = [
        "| Config | Description | pass^1 | pass^4 | Escalation % | Mean turns | Tool acc. "
        "| Tokens in/out (agent) | $/task | p50/p95 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    markdown_lines += [
        _render_headline_row(config_id, headline_summaries.get(config_id))
        for config_id in CONFIG_DESCRIPTIONS
    ]
    markdown_lines += [
        "",
        f"Model backend used for this table: "
        f"**{', '.join(model_backends) or UNMEASURED_PLACEHOLDER}**. "
        "pass^k is scored on DB state alone. p50/p95 are whole-conversation seconds, "
        "including the user simulator.",
    ]
    for notice in _render_incomplete_run_notices(headline_summaries):
        markdown_lines += ["", notice]

    detail_table_header = [
        "| Run | Tasks | Trials | pass^1 | Trial std | Terminal states | Total $ | Agent $ "
        "| $/resolved | Cost reported | Models | Benchmark |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    first_design_full_runs = {
        f"{FIRST_DESIGN_RUN_PREFIX}{run_name}": records
        for run_name, records in (first_design_records_by_run or {}).items()
        if records and not records[0].is_smoke_run
    }
    for section_title, section_runs in (
        ("Full runs", full_runs),
        (
            "First design of C1 and C2 (superseded, kept as measured, excluded from the headline)",
            first_design_full_runs,
        ),
        ("Smoke runs (not comparable: a sample, excluded from the headline)", smoke_runs),
    ):
        if section_runs:
            markdown_lines += ["", f"**{section_title}**", "", *detail_table_header]
            markdown_lines += [
                _render_detail_row(run_name, records, summarize_run(records))
                for run_name, records in sorted(section_runs.items())
            ]
    component_runs = {**full_runs, **first_design_full_runs}
    markdown_lines += _render_knowledge_agent_section(component_runs, headline_summaries)
    markdown_lines += _render_supervisor_section(component_runs, headline_summaries)
    markdown_lines += _render_approval_gate_section({**full_runs, **smoke_runs})
    markdown_lines += _render_verifier_section({**full_runs, **smoke_runs})
    markdown_lines += _render_guardrail_audit_section(guardrail_audit_results or [])
    markdown_lines += _render_gate_suite_section(gate_suite_results or [])
    return "\n".join(markdown_lines)


def _render_approval_gate_section(runs: dict[str, list[TrialRecord]]) -> list[str]:
    """Render gate recall and precision for every run, full or smoke, that ran with the gate."""
    gate_rows = []
    for run_name, records in sorted(runs.items()):
        graph_summary = summarize_run(records).graph_summary
        if graph_summary is None or graph_summary.gated_trial_rate is None:
            continue
        gate_modes = sorted(
            {
                decision.gate_mode.value
                for record in records
                for decision in record.graph_trace.gate_decisions
            }
        )
        gate_rows.append(
            f"| {run_name}{' (smoke)' if records[0].is_smoke_run else ''} "
            f"| {', '.join(gate_modes) or UNMEASURED_PLACEHOLDER} "
            f"| {graph_summary.gated_call_count} "
            f"| {_format_percent(graph_summary.gate_recall)} "
            f"| {_format_percent(graph_summary.gate_precision)} "
            f"| {_format_percent(graph_summary.gated_trial_rate)} "
            f"| {graph_summary.gate_rejection_count} |"
        )
    if not gate_rows:
        return []
    return [
        "",
        "**Approval gate** (recall and precision against tau2's own write tags)",
        "",
        "| Run | Gate mode | Gated calls | Gate recall | Gate precision | Trials with a stop "
        "| Rejections |",
        "|---|---|---|---|---|---|---|",
        *gate_rows,
    ]


def _render_verifier_section(runs: dict[str, list[TrialRecord]]) -> list[str]:
    """Render the verifier's reviews and the guardrails' counts for runs of C3."""
    verifier_rows = []
    for run_name, records in sorted(runs.items()):
        graph_summary = summarize_run(records).graph_summary
        if graph_summary is None or not any(
            record.graph_trace.has_verifier_and_guardrails for record in records
        ):
            continue
        verifier_rows.append(
            f"| {run_name}{' (smoke)' if records[0].is_smoke_run else ''} "
            f"| {graph_summary.verifier_review_count} "
            f"| {_format_percent(graph_summary.verifier_rejection_rate)} "
            f"| {graph_summary.verifier_skipped_after_revision_count} "
            f"| {graph_summary.verifier_fallback_count} "
            f"| {_format_percent(graph_summary.suspected_injection_rate)} "
            f"| {_format_percent(graph_summary.egress_leak_trial_rate)} |"
        )
    if not verifier_rows:
        return []
    return [
        "",
        "**Verifier and guardrails** (ingress flags on tau2's benign customers are false flags)",
        "",
        "| Run | Writes reviewed | Rejected | Unreviewed after revision | Fallbacks "
        "| Ingress false-flag rate | Trials with an egress leak |",
        "|---|---|---|---|---|---|---|",
        *verifier_rows,
    ]


def _render_guardrail_audit_section(audit_results: list[GuardrailAuditResult]) -> list[str]:
    """Render C3's ingress and egress checks run over every full run's saved conversations."""
    if not audit_results:
        return []
    audit_rows = []
    for result in sorted(audit_results, key=lambda result: result.run_name):
        false_flag_rate = _divide_or_none(
            result.flagged_customer_message_count, result.customer_message_count
        )
        leak_rate = _divide_or_none(result.conversations_with_leak_count, result.conversation_count)
        audit_rows.append(
            f"| {result.run_name} | {result.customer_message_count} "
            f"| {result.flagged_customer_message_count} | {_format_percent(false_flag_rate)} "
            f"| {result.reply_count} | {result.conversations_with_leak_count} "
            f"| {_format_percent(leak_rate)} |"
        )
    return [
        "",
        "**Guardrail checks over saved conversations** (no model calls; tau2's customers are "
        "benign, so every ingress flag is a false one)",
        "",
        "| Run | Customer messages | Flagged | Ingress false-flag rate | Replies "
        "| Conversations with a leak | PII leak rate |",
        "|---|---|---|---|---|---|---|",
        *audit_rows,
    ]


def _divide_or_none(numerator: int, denominator: int) -> float | None:
    """A rate, or None when there is nothing to divide by."""
    return numerator / denominator if denominator else None


def _render_gate_suite_section(gate_suite_results: list[GateSuiteResult]) -> list[str]:
    """Render the scripted gate mechanism suite: pause, decide and resume on every write task."""
    if not gate_suite_results:
        return []
    suite_rows = []
    for decision_path in GateSuitePath:
        path_results = [result for result in gate_suite_results if result.path is decision_path]
        checked_results = [result for result in path_results if result.is_applicable]
        passed_count = sum(result.passed for result in checked_results)
        refused_edit_count = sum(
            result.edited_write_error is not None for result in checked_results
        )
        suite_rows.append(
            f"| {decision_path.value} | {GATE_SUITE_EXPECTATIONS[decision_path]} "
            f"| {len(path_results)} | {len(path_results) - len(checked_results)} "
            f"| {passed_count} / {len(checked_results)} "
            f"| {sum(result.pause_count for result in path_results)} "
            f"| {refused_edit_count if decision_path is GateSuitePath.EDIT else '—'} |"
        )
    return [
        "",
        "**Approval gate mechanism suite** (`scripted` mode, ground-truth actions replayed, "
        "no model calls)",
        "",
        "| Path | Expected | Tasks | No mechanical edit | Passed | Pauses | Edits tau2 refused |",
        "|---|---|---|---|---|---|---|",
        *suite_rows,
    ]


def load_records_by_run(results_dir: Path) -> dict[str, list[TrialRecord]]:
    """Load every run file, keeping the newest record per trial.

    Args:
        results_dir: The directory of JSONL files.

    Returns:
        Records keyed by run name; empty files are omitted.

    Raises:
        OSError: A results file cannot be read.
    """
    records_by_run: dict[str, list[TrialRecord]] = defaultdict(list)
    for records_path in sorted(results_dir.glob("*.jsonl")):
        records = keep_latest_record_per_trial(read_trial_records(records_path))
        if records:
            records_by_run[records_path.stem] = records
    return dict(records_by_run)


def replace_generated_results(
    document_text: str,
    rendered_results: str,
    start_marker: str = GENERATED_RESULTS_START_MARKER,
    end_marker: str = GENERATED_RESULTS_END_MARKER,
) -> str:
    """Replace the generated section between two markers of a document.

    Args:
        document_text: Current file contents.
        rendered_results: The new generated section.
        start_marker: The line that opens the section; the technical report's by default.
        end_marker: The line that closes it.

    Returns:
        The updated contents.

    Raises:
        ValueError: The markers are missing.
    """
    generated_section_pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL
    )
    if not generated_section_pattern.search(document_text):
        raise ValueError(f"Markers {start_marker} / {end_marker} not found")
    generated_section = f"{start_marker}\n{rendered_results}\n{end_marker}"
    # A function, not a string, so backslashes in the rendered text stay literal.
    return generated_section_pattern.sub(lambda _match: generated_section, document_text)


def main() -> int:
    """Regenerate the tables in the technical report and the results table in README.md.

    Returns:
        A process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    log_prefix = "results_report.main"
    try:
        records_by_run = load_records_by_run(RESULTS_DIR)
        first_design_records_by_run = load_records_by_run(FIRST_DESIGN_RESULTS_DIR)
        write_result_figures(select_headline_records(select_full_runs(records_by_run)))
        rendered_results = render_results(
            records_by_run,
            first_design_records_by_run,
            read_gate_suite_results(),
            read_guardrail_audit_results(),
        )
        updated_report_text = replace_generated_results(
            TECHNICAL_REPORT_PATH.read_text(encoding="utf-8"), rendered_results
        )
        updated_readme_text = replace_generated_results(
            README_PATH.read_text(encoding="utf-8"),
            render_readme_results(records_by_run, first_design_records_by_run),
            README_RESULTS_START_MARKER,
            README_RESULTS_END_MARKER,
        )
        TECHNICAL_REPORT_PATH.write_text(updated_report_text, encoding="utf-8")
        README_PATH.write_text(updated_readme_text, encoding="utf-8")
    except (OSError, ValueError) as error:
        logger.error("%s | could not update the results tables: %s", log_prefix, error)
        return 1
    logger.info("%s | updated %s and %s", log_prefix, TECHNICAL_REPORT_PATH, README_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
