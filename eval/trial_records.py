"""The trial record written to JSONL, and terminal state classification."""

import json
import logging
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from support_agent.observability.cost import UsageMeter
from support_agent.observability.graph_trace import GraphTrace
from support_agent.observability.knowledge_trace import KnowledgeConsultation

logger = logging.getLogger(__name__)

TERMINATION_REASON_TOO_MANY_ERRORS = "too_many_errors"
TERMINATION_REASON_MAX_STEPS = "max_steps"
NORMAL_TERMINATION_REASONS = frozenset({"user_stop", "agent_stop"})


class TerminalState(StrEnum):
    """How a conversation ended. Never affects pass^k."""

    RESOLVED = "RESOLVED"
    ESCALATED = "ESCALATED"
    FAILED = "FAILED"
    TURN_LIMIT = "TURN_LIMIT"
    ERROR = "ERROR"


class TrialRecord(BaseModel):
    """One conversation's outcome. The unit of data behind every results table."""

    run_name: str
    config_id: str
    is_smoke_run: bool
    task_id: str
    trial_index: int
    seed: int
    thread_id: str
    terminal_state: TerminalState
    termination_reason: str | None = None
    # The only scoring input: did the final database match ground truth (golden rule 9).
    passed: bool = False
    # Share of ground-truth actions found in the trajectory; None when the task has none.
    tool_accuracy: float | None = None
    assistant_turn_count: int = 0
    wall_clock_seconds: float = 0.0
    agent_usage: UsageMeter
    user_simulator_usage: UsageMeter
    model_backend: str
    agent_model: str
    user_simulator_model: str
    benchmark_version: str
    started_at: str
    error_message: str | None = None
    # Empty for configs with the policy in the prompt. Not in the trajectory: see ActionAgent.
    knowledge_consultations: list[KnowledgeConsultation] = Field(default_factory=list)
    # From the task's ground-truth writes (eval/derived_datasets), for triage and scoping metrics.
    expected_intents: list[str] = Field(default_factory=list)
    # Calls stopped by the session's tool scope before reaching tau2.
    blocked_tool_names: list[str] = Field(default_factory=list)
    # None for configs without C2's graph.
    graph_trace: GraphTrace | None = None

    @property
    def total_cost_usd(self) -> float:
        """Billed cost of the agent and the user simulator together."""
        return self.agent_usage.cost_usd + self.user_simulator_usage.cost_usd


def classify_terminal_state(
    termination_reason: str, was_escalated: bool, db_match: bool
) -> TerminalState:
    """Map a tau2 outcome to a terminal state.

    Args:
        termination_reason: tau2's termination reason value.
        was_escalated: Whether the agent called the human-transfer tool.
        db_match: Whether the final database matched ground truth.

    Returns:
        The terminal state. Reasons outside the known stops count as ERROR.
    """
    if termination_reason == TERMINATION_REASON_MAX_STEPS:
        return TerminalState.TURN_LIMIT
    if termination_reason == TERMINATION_REASON_TOO_MANY_ERRORS:
        return TerminalState.FAILED
    if termination_reason not in NORMAL_TERMINATION_REASONS:
        return TerminalState.ERROR
    if was_escalated:
        return TerminalState.ESCALATED
    return TerminalState.RESOLVED if db_match else TerminalState.FAILED


def read_trial_records(records_path: Path) -> list[TrialRecord]:
    """Load the records of one run file.

    A process killed mid-write can leave a truncated last line, so unparsable lines are
    logged and skipped: that trial is simply missing and runs again on resume.

    Args:
        records_path: The JSONL file. A missing file yields no records.

    Returns:
        Records in file order.

    Raises:
        OSError: The file exists but cannot be read.
    """
    log_prefix = "read_trial_records"
    if not records_path.exists():
        return []
    records = []
    with records_path.open(encoding="utf-8") as records_file:
        for line_number, json_line in enumerate(records_file, start=1):
            if not json_line.strip():
                continue
            try:
                records.append(TrialRecord.model_validate(json.loads(json_line)))
            except (json.JSONDecodeError, ValidationError) as error:
                logger.warning(
                    "%s | skipping bad line path=%s line=%d: %s",
                    log_prefix,
                    records_path,
                    line_number,
                    error,
                )
    return records


def keep_latest_record_per_trial(records: list[TrialRecord]) -> list[TrialRecord]:
    """Keep the newest record per (task, trial); a resumed run re-records retried trials.

    Args:
        records: Records in file order.

    Returns:
        One record for each (task, trial).
    """
    return list({(record.task_id, record.trial_index): record for record in records}.values())
