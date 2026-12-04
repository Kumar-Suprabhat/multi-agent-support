"""Aggregate metrics over trial records. Pure functions, apart from reading tau2's tool tags."""

import math
import statistics
from collections import Counter, defaultdict

from pydantic import BaseModel

from eval.derived_datasets.gate_labels import derive_write_tool_names
from eval.trial_records import TerminalState, TrialRecord
from support_agent.config.constants import ApprovalVerdict
from support_agent.mcp_client.tool_scoping import SupportIntent, find_intent_for_write_tool

LOOKUP_INTENT = SupportIntent.LOOKUP.value
# Rounds rank up to the next integer, with the tolerance keeping exact ranks where they are.
NEAREST_RANK_ROUNDING_OFFSET = 0.5 - 1e-9
# The standard normal quantile for a two-sided 95% interval.
WILSON_Z_SCORE_95 = 1.959963984540054


class GraphSummary(BaseModel):
    """Triage and supervisor metrics for runs of C2's graph."""

    trial_count: int
    # Triage's first intent other than lookup, against the first ground-truth write's intent.
    triage_first_intent_accuracy: float
    triage_first_intent_macro_f1: float
    # Scope recall: share of trials with writes in which triage named every ground-truth intent
    # at some point, so every write tool the task needed was offered.
    triage_intent_recall: float | None
    # The trials with writes where it did not, and how they scored. A missed intent hides the
    # tool from the model, so it is never called and never counted as blocked.
    under_scoped_trial_count: int
    under_scoped_pass_1: float | None
    # Scope recall's counter-metric: trials whose scope held a write intent that ground truth
    # did not need, so the model was offered write tools least privilege would have withheld.
    over_scoped_trial_count: int
    triage_fallback_count: int
    mean_supervisor_calls_per_trial: float
    mean_knowledge_hops_per_trial: float
    supervisor_step_cap_hit_count: int
    # Approval gate, measured against tau2's own write tags rather than the server's flag the
    # gate reads. All None for records from before the gate existed.
    gated_call_count: int
    # Of the proposed calls tau2 tags as writes, the share the gate stopped. Must be 1.0.
    gate_recall: float | None
    # Of the calls the gate stopped, the share tau2 tags as writes.
    gate_precision: float | None
    # Share of gated trials with at least one stop: how often a person would have been asked.
    gated_trial_rate: float | None
    gate_rejection_count: int
    # C3's verifier and guardrails; zero counts and None rates for C2.
    verifier_review_count: int
    verifier_rejection_rate: float | None
    verifier_fallback_count: int
    verifier_skipped_after_revision_count: int
    # Share of screened customer messages flagged as injections. tau2's customers are benign,
    # so on the benchmark every flag is a false one: this is the ingress false-flag rate.
    suspected_injection_rate: float | None
    # Share of trials whose replies leaked another customer's details, before redaction.
    egress_leak_trial_rate: float | None


class RunSummary(BaseModel):
    """Every number reported for one run."""

    task_count: int
    trial_count: int
    pass_1: float
    # None unless every task has at least four trials.
    pass_4: float | None
    # Standard deviation of the pass rate across trial indices; None with one trial.
    pass_rate_std_across_trials: float | None
    escalation_rate: float
    terminal_state_counts: dict[str, int]
    mean_assistant_turns: float
    mean_tool_accuracy: float | None
    agent_input_tokens: int
    agent_output_tokens: int
    total_cost_usd: float
    agent_cost_usd: float
    cost_per_trial_usd: float
    cost_per_resolved_usd: float | None
    # Share of trials with every model call billed; below 1.0 means cost is a lower bound.
    cost_reported_rate: float
    p50_seconds: float
    p95_seconds: float
    knowledge_consultation_count: int
    # Both None when the config never consulted a knowledge agent.
    citation_rate: float | None
    abstention_rate: float | None
    blocked_tool_call_count: int
    # Share of blocked calls whose intent the task's ground truth needed; None with no blocks.
    false_block_rate: float | None
    # None for configs without C2's graph.
    graph_summary: GraphSummary | None


def _find_first_change_intent(intents: list[str]) -> str:
    """Return the first intent other than lookup, or lookup if there is none."""
    return next((intent for intent in intents if intent != LOOKUP_INTENT), LOOKUP_INTENT)


def compute_macro_f1(expected_labels: list[str], predicted_labels: list[str]) -> float:
    """Average the F1 of every label that appears as expected or predicted.

    Args:
        expected_labels: The true label of each item.
        predicted_labels: The predicted label of each item, in the same order.

    Returns:
        The macro-F1, or 0.0 for no items.
    """
    f1_scores = []
    for label in sorted(set(expected_labels) | set(predicted_labels)):
        pairs = list(zip(expected_labels, predicted_labels, strict=True))
        true_positive_count = sum(expected == label == predicted for expected, predicted in pairs)
        predicted_count = sum(predicted == label for predicted in predicted_labels)
        expected_count = sum(expected == label for expected in expected_labels)
        precision = true_positive_count / predicted_count if predicted_count else 0.0
        recall = true_positive_count / expected_count if expected_count else 0.0
        f1_scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def _summarize_approval_gate(gated_records: list[TrialRecord]) -> dict:
    """Gate recall, precision and stop counts over the trials that ran with the gate.

    Args:
        gated_records: Trials whose graph had the approval gate.

    Returns:
        The `GraphSummary` fields for the gate, with rates None when undefined.
    """
    write_tool_names = derive_write_tool_names() if gated_records else frozenset()
    proposed_write_count = sum(
        tool_name in write_tool_names
        for record in gated_records
        for tool_name in record.graph_trace.proposed_tool_names
    )
    gate_decisions = [
        decision for record in gated_records for decision in record.graph_trace.gate_decisions
    ]
    gated_write_count = sum(decision.tool_name in write_tool_names for decision in gate_decisions)
    return {
        "gated_call_count": len(gate_decisions),
        "gate_recall": gated_write_count / proposed_write_count if proposed_write_count else None,
        "gate_precision": gated_write_count / len(gate_decisions) if gate_decisions else None,
        "gated_trial_rate": (
            sum(bool(record.graph_trace.gate_decisions) for record in gated_records)
            / len(gated_records)
            if gated_records
            else None
        ),
        "gate_rejection_count": sum(
            decision.verdict is ApprovalVerdict.REJECT for decision in gate_decisions
        ),
    }


def _summarize_verifier_and_guardrails(guarded_records: list[TrialRecord]) -> dict:
    """Verifier and guardrail counts over the trials that ran C3's checks.

    Args:
        guarded_records: Trials whose graph had the verifier and guardrails.

    Returns:
        The `GraphSummary` fields for them, with rates None when undefined.
    """
    reviews = [
        review for record in guarded_records for review in record.graph_trace.verifier_reviews
    ]
    screened_count = sum(
        record.graph_trace.screened_customer_message_count for record in guarded_records
    )
    return {
        "verifier_review_count": len(reviews),
        "verifier_rejection_rate": (
            sum(not review.is_approved for review in reviews) / len(reviews) if reviews else None
        ),
        "verifier_fallback_count": sum(review.is_fallback for review in reviews),
        "verifier_skipped_after_revision_count": sum(
            record.graph_trace.verifier_skipped_after_revision_count for record in guarded_records
        ),
        "suspected_injection_rate": (
            sum(record.graph_trace.suspected_injection_count for record in guarded_records)
            / screened_count
            if screened_count
            else None
        ),
        "egress_leak_trial_rate": (
            sum(bool(record.graph_trace.egress_leak_kinds) for record in guarded_records)
            / len(guarded_records)
            if guarded_records
            else None
        ),
    }


def summarize_graph_traces(records: list[TrialRecord]) -> GraphSummary | None:
    """Summarize triage and the supervisor over the trials that ran C2's graph.

    Args:
        records: One record per (task, trial).

    Returns:
        The summary, or None if no trial has a graph trace.
    """
    traced_records = [record for record in records if record.graph_trace is not None]
    if not traced_records:
        return None
    expected_first_intents = [
        _find_first_change_intent(record.expected_intents) for record in traced_records
    ]
    predicted_first_intents = [
        _find_first_change_intent(record.graph_trace.triaged_intents_in_order)
        for record in traced_records
    ]
    records_with_writes = [
        record
        for record in traced_records
        if any(intent != LOOKUP_INTENT for intent in record.expected_intents)
    ]
    under_scoped_records = [
        record
        for record in records_with_writes
        if not set(record.expected_intents) <= set(record.graph_trace.triaged_intents_in_order)
    ]
    gated_records = [record for record in traced_records if record.graph_trace.has_approval_gate]
    gate_metrics = _summarize_approval_gate(gated_records)
    guarded_records = [
        record for record in traced_records if record.graph_trace.has_verifier_and_guardrails
    ]
    trial_count = len(traced_records)
    return GraphSummary(
        **gate_metrics,
        **_summarize_verifier_and_guardrails(guarded_records),
        trial_count=trial_count,
        triage_first_intent_accuracy=sum(
            expected == predicted
            for expected, predicted in zip(
                expected_first_intents, predicted_first_intents, strict=True
            )
        )
        / trial_count,
        triage_first_intent_macro_f1=compute_macro_f1(
            expected_first_intents, predicted_first_intents
        ),
        triage_intent_recall=(
            1 - len(under_scoped_records) / len(records_with_writes)
            if records_with_writes
            else None
        ),
        under_scoped_trial_count=len(under_scoped_records),
        over_scoped_trial_count=sum(
            bool(
                set(record.graph_trace.triaged_intents_in_order)
                - set(record.expected_intents)
                - {LOOKUP_INTENT}
            )
            for record in traced_records
        ),
        under_scoped_pass_1=(
            sum(record.passed for record in under_scoped_records) / len(under_scoped_records)
            if under_scoped_records
            else None
        ),
        triage_fallback_count=sum(
            record.graph_trace.triage_fallback_count for record in traced_records
        ),
        mean_supervisor_calls_per_trial=sum(
            record.graph_trace.supervisor_call_count for record in traced_records
        )
        / trial_count,
        mean_knowledge_hops_per_trial=sum(
            record.graph_trace.knowledge_hop_count for record in traced_records
        )
        / trial_count,
        supervisor_step_cap_hit_count=sum(
            record.graph_trace.supervisor_step_cap_hit_count for record in traced_records
        ),
    )


def pass_at_k(records: list[TrialRecord], required_trial_count: int) -> float | None:
    """Compute the share of tasks that passed in all of their first k trials.

    Every task counts, whatever its terminal state: only the DB check scores.

    Args:
        records: One record per (task, trial).
        required_trial_count: The k in pass^k: how many trials must all pass.

    Returns:
        The rate, or None if any task has fewer than k trials or there are no records.
    """
    records_by_task: dict[str, list[TrialRecord]] = defaultdict(list)
    for record in records:
        records_by_task[record.task_id].append(record)
    if not records_by_task or any(
        len(task_records) < required_trial_count for task_records in records_by_task.values()
    ):
        return None
    passed_task_count = 0
    for task_records in records_by_task.values():
        scored_trials = sorted(task_records, key=lambda record: record.trial_index)[
            :required_trial_count
        ]
        passed_task_count += all(record.passed for record in scored_trials)
    return passed_task_count / len(records_by_task)


def compute_wilson_interval(success_count: int, trial_count: int) -> tuple[float, float]:
    """Compute the 95% Wilson score interval for a pass rate.

    Wilson rather than the normal approximation because it stays inside 0-1 and holds up at
    the rates near 0.8 that C0 scores.

    Args:
        success_count: Trials that passed.
        trial_count: All trials.

    Returns:
        The lower and upper bound, or (0.0, 0.0) for no trials.
    """
    if trial_count == 0:
        return 0.0, 0.0
    observed_rate = success_count / trial_count
    z_squared = WILSON_Z_SCORE_95 * WILSON_Z_SCORE_95
    denominator = 1 + z_squared / trial_count
    centre = (observed_rate + z_squared / (2 * trial_count)) / denominator
    half_width = (
        WILSON_Z_SCORE_95
        * math.sqrt(
            observed_rate * (1 - observed_rate) / trial_count
            + z_squared / (4 * trial_count * trial_count)
        )
        / denominator
    )
    return centre - half_width, centre + half_width


def compute_exact_mcnemar_p_value(
    only_first_passed_count: int, only_second_passed_count: int
) -> float:
    """Compute the two-sided exact McNemar p-value for two runs over the same tasks.

    Only discordant tasks carry information: under no difference, each is equally likely to
    favour either run, so their split is Binomial(n, 0.5).

    Args:
        only_first_passed_count: Tasks the first run passed and the second failed.
        only_second_passed_count: Tasks the second run passed and the first failed.

    Returns:
        The p-value, 1.0 when no task differs.
    """
    discordant_count = only_first_passed_count + only_second_passed_count
    if discordant_count == 0:
        return 1.0
    smaller_count = min(only_first_passed_count, only_second_passed_count)
    lower_tail = sum(math.comb(discordant_count, index) for index in range(smaller_count + 1))
    return min(1.0, 2 * lower_tail / 2**discordant_count)


def count_discordant_tasks(
    first_records: list[TrialRecord], second_records: list[TrialRecord]
) -> tuple[int, int]:
    """Count tasks that only one of two runs passed, on each run's first trial.

    Args:
        first_records: The first run's records.
        second_records: The second run's records.

    Returns:
        Tasks passed only by the first run, and tasks passed only by the second, over the
        tasks both runs scored.
    """
    first_passed = {
        record.task_id: record.passed for record in first_records if record.trial_index == 0
    }
    second_passed = {
        record.task_id: record.passed for record in second_records if record.trial_index == 0
    }
    shared_task_ids = first_passed.keys() & second_passed.keys()
    only_first_count = sum(
        first_passed[task_id] and not second_passed[task_id] for task_id in shared_task_ids
    )
    only_second_count = sum(
        second_passed[task_id] and not first_passed[task_id] for task_id in shared_task_ids
    )
    return only_first_count, only_second_count


def nearest_rank_percentile(samples: list[float], percentile_fraction: float) -> float:
    """Return the nearest-rank percentile, or 0.0 for no samples.

    Args:
        samples: The measurements.
        percentile_fraction: The percentile as a fraction, e.g. 0.95.

    Returns:
        The sample at that percentile.
    """
    if not samples:
        return 0.0
    sorted_samples = sorted(samples)
    rank = max(1, round(percentile_fraction * len(sorted_samples) + NEAREST_RANK_ROUNDING_OFFSET))
    return sorted_samples[min(rank, len(sorted_samples)) - 1]


def summarize_run(records: list[TrialRecord]) -> RunSummary:
    """Summarize one run.

    Args:
        records: One record per (task, trial). Must not be empty.

    Returns:
        The run's metrics. pass^1 is the pass rate over all trials.

    Raises:
        ValueError: There are no records.
    """
    if not records:
        raise ValueError("Cannot summarize a run with no records")

    trial_count = len(records)
    terminal_state_counts = Counter(record.terminal_state.value for record in records)
    tool_accuracies = [
        record.tool_accuracy for record in records if record.tool_accuracy is not None
    ]
    wall_clock_seconds = [record.wall_clock_seconds for record in records]
    total_cost_usd = sum(record.total_cost_usd for record in records)
    task_ids = {record.task_id for record in records}
    passed_trial_count = sum(record.passed for record in records)
    knowledge_consultations = [
        consultation for record in records for consultation in record.knowledge_consultations
    ]
    knowledge_consultation_count = len(knowledge_consultations)
    blocked_tool_call_count = sum(len(record.blocked_tool_names) for record in records)

    pass_outcomes_by_trial_index: dict[int, list[bool]] = defaultdict(list)
    for record in records:
        pass_outcomes_by_trial_index[record.trial_index].append(record.passed)
    pass_rates_by_trial_index = [
        sum(pass_outcomes) / len(pass_outcomes)
        for pass_outcomes in pass_outcomes_by_trial_index.values()
    ]

    return RunSummary(
        task_count=len(task_ids),
        trial_count=trial_count,
        pass_1=passed_trial_count / trial_count,
        pass_4=pass_at_k(records, 4),
        pass_rate_std_across_trials=(
            statistics.stdev(pass_rates_by_trial_index)
            if len(pass_rates_by_trial_index) > 1
            else None
        ),
        escalation_rate=terminal_state_counts[TerminalState.ESCALATED.value] / trial_count,
        terminal_state_counts=dict(terminal_state_counts),
        mean_assistant_turns=sum(record.assistant_turn_count for record in records) / trial_count,
        mean_tool_accuracy=sum(tool_accuracies) / len(tool_accuracies) if tool_accuracies else None,
        agent_input_tokens=sum(record.agent_usage.input_tokens for record in records),
        agent_output_tokens=sum(record.agent_usage.output_tokens for record in records),
        total_cost_usd=total_cost_usd,
        agent_cost_usd=sum(record.agent_usage.cost_usd for record in records),
        cost_per_trial_usd=total_cost_usd / trial_count,
        cost_per_resolved_usd=total_cost_usd / passed_trial_count if passed_trial_count else None,
        cost_reported_rate=sum(
            not (
                record.agent_usage.is_cost_incomplete
                or record.user_simulator_usage.is_cost_incomplete
            )
            for record in records
        )
        / trial_count,
        p50_seconds=nearest_rank_percentile(wall_clock_seconds, 0.50),
        p95_seconds=nearest_rank_percentile(wall_clock_seconds, 0.95),
        knowledge_consultation_count=knowledge_consultation_count,
        citation_rate=(
            sum(bool(consultation.cited_clause_ids) for consultation in knowledge_consultations)
            / knowledge_consultation_count
            if knowledge_consultation_count
            else None
        ),
        abstention_rate=(
            sum(consultation.is_abstention for consultation in knowledge_consultations)
            / knowledge_consultation_count
            if knowledge_consultation_count
            else None
        ),
        blocked_tool_call_count=blocked_tool_call_count,
        false_block_rate=(
            sum(
                str(find_intent_for_write_tool(tool_name)) in record.expected_intents
                for record in records
                for tool_name in record.blocked_tool_names
            )
            / blocked_tool_call_count
            if blocked_tool_call_count
            else None
        ),
        graph_summary=summarize_graph_traces(records),
    )
