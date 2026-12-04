"""Resumable tau2-bench retail runner writing one JSONL record per trial.

Usage:
    python -m eval.harness --config C0 --trials 1 --limit 10 --budget-usd 10
    python -m eval.harness --config C0 --trials 4

Re-running the same command resumes: finished trials are skipped and ERROR trials retried.
"""

import argparse
import gzip
import json
import logging
import random
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger as tau2_logger
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from tau2.data_model.message import AssistantMessage, Message
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import Task
from tau2.evaluator.evaluator import EvaluationType
from tau2.evaluator.evaluator_action import ActionEvaluator
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner import get_tasks, run_simulation

from eval.configs import EVAL_CONFIGS, USER_SIMULATOR_TIER, EvalConfig, build_user_simulator
from eval.derived_datasets.intent_labels import derive_expected_intents
from eval.trial_records import (
    TerminalState,
    TrialRecord,
    classify_terminal_state,
    keep_latest_record_per_trial,
    read_trial_records,
)
from support_agent.config import Settings, get_settings
from support_agent.config.constants import BENCHMARK_DOMAIN, REPO_ROOT
from support_agent.observability.cost import UsageMeter
from support_agent.observability.tracing import (
    TracingConfigurationError,
    configure_logging,
    configure_tracing,
    set_trace_attributes,
    shutdown_tracing,
)
from support_agent.providers import ModelProvider, ProviderError
from support_agent.retrieval.policy_clauses import RetrievalError

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

EVAL_SERVICE_NAME = "support-agent-eval"
CONVERSATION_SPAN_NAME = "conversation"
TERMINAL_STATE_ATTRIBUTE = "support_agent.terminal_state"
PASSED_ATTRIBUTE = "support_agent.passed"
TOTAL_COST_ATTRIBUTE = "support_agent.total_cost_usd"

FULL_BENCHMARK_TASK_SPLIT = "base"
# Smoke tasks come from train so development runs never touch the 40 test-split tasks.
SMOKE_RUN_TASK_SPLIT = "train"
BENCHMARK_VERSION = "tau-bench v1.0.1 (fc0055d)"
HUMAN_TRANSFER_TOOL_NAME = "transfer_to_human_agents"
RESULTS_DIR = REPO_ROOT / "eval" / "results"
CHOSEN_TASKS_DIR_NAME = "chosen_tasks"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2
EXIT_CODE_BUDGET_REACHED = 3
EXIT_CODE_TRIALS_ERRORED = 4


class TrialResultWriter:
    """Appends records and trajectories, safely across worker threads.

    Args:
        run_name: Name of the run, used for the file names.
        results_dir: Directory holding results.
    """

    def __init__(self, run_name: str, results_dir: Path) -> None:
        self.records_path = results_dir / f"{run_name}.jsonl"
        self._trajectories_path = results_dir / "trajectories" / f"{run_name}.jsonl.gz"
        self._trajectories_path.parent.mkdir(parents=True, exist_ok=True)
        self._file_write_lock = threading.Lock()

    def write_trial(self, record: TrialRecord, messages: list[Message] | None) -> None:
        """Persist one finished trial.

        Args:
            record: The trial record.
            messages: The conversation, kept compressed for later regrading.

        Raises:
            OSError: The results directory cannot be written.
        """
        with self._file_write_lock:
            if messages is not None:
                # Each gzip append is a valid stream member, so resume needs no rewrite.
                with gzip.open(self._trajectories_path, "at", encoding="utf-8") as trajectory_file:
                    trajectory_file.write(_serialize_trajectory_line(record, messages) + "\n")
            with self.records_path.open("a", encoding="utf-8") as records_file:
                records_file.write(record.model_dump_json() + "\n")


class BudgetGuard:
    """Tracks a run's spend. In-flight trials may overshoot the cap slightly.

    Args:
        limit_usd: Spend cap, or None for no cap.
        spent_usd: Spend already recorded by earlier invocations of this run.
    """

    def __init__(self, limit_usd: float | None, spent_usd: float) -> None:
        self._limit_usd = limit_usd
        self.spent_usd = spent_usd
        self._spend_lock = threading.Lock()

    def record_spend(self, cost_usd: float) -> None:
        """Record the cost of a finished trial."""
        with self._spend_lock:
            self.spent_usd += cost_usd

    @property
    def is_exhausted(self) -> bool:
        """Whether the cap has been reached."""
        with self._spend_lock:
            return self._limit_usd is not None and self.spent_usd >= self._limit_usd


def select_tasks(smoke_task_limit: int | None, sampling_seed: int) -> list[Task]:
    """Choose the tasks for a run.

    Args:
        smoke_task_limit: Smoke run size, or None for the full benchmark.
        sampling_seed: Seed for the smoke sample, so the same tasks are used every time.

    Returns:
        A seeded sample of the train split with a limit, else the full base split.
    """
    if smoke_task_limit is None:
        return get_tasks(BENCHMARK_DOMAIN, task_split_name=FULL_BENCHMARK_TASK_SPLIT)
    smoke_tasks = get_tasks(BENCHMARK_DOMAIN, task_split_name=SMOKE_RUN_TASK_SPLIT)
    return random.Random(sampling_seed).sample(smoke_tasks, min(smoke_task_limit, len(smoke_tasks)))


def compute_tool_accuracy(task: Task, messages: list[Message]) -> float | None:
    """Compute the share of ground-truth actions found in a trajectory.

    Args:
        task: The task with its ground-truth actions.
        messages: The conversation.

    Returns:
        The share, or None when the task has no ground-truth actions.
    """
    action_checks = ActionEvaluator.calculate_reward(task, messages).action_checks
    if not action_checks:
        return None
    return sum(action_check.action_match for action_check in action_checks) / len(action_checks)


def was_escalated_to_human(messages: list[Message]) -> bool:
    """Return whether the agent called the human-transfer tool."""
    return any(
        tool_call.name == HUMAN_TRANSFER_TOOL_NAME
        for message in messages
        if isinstance(message, AssistantMessage)
        for tool_call in message.tool_calls or []
    )


def run_trial(
    config: EvalConfig,
    task: Task,
    trial_index: int,
    run_name: str,
    is_smoke_run: bool,
    provider: ModelProvider,
    settings: Settings,
) -> tuple[TrialRecord, list[Message] | None]:
    """Run and score one conversation. Never raises: this is the runner-loop boundary.

    Args:
        config: The configuration under test.
        task: The benchmark task.
        trial_index: Trial index.
        run_name: Name of the run.
        is_smoke_run: Whether this is a limited development run.
        provider: The model provider.
        settings: Application settings.

    Returns:
        The record, and the conversation if the simulation completed.
    """
    thread_id = str(uuid.uuid4())
    # One trace per conversation, named so Langfuse lists it by config and task.
    with tracer.start_as_current_span(CONVERSATION_SPAN_NAME) as conversation_span:
        set_trace_attributes(
            conversation_span,
            trace_name=f"{config.config_id} task {task.id}",
            session_id=thread_id,
            tags=[config.config_id, run_name],
            metadata={
                "config_id": config.config_id,
                "task_id": str(task.id),
                "trial_index": trial_index,
                "run_name": run_name,
                "is_smoke_run": is_smoke_run,
            },
        )
        record, messages = _run_traced_trial(
            config, task, trial_index, run_name, is_smoke_run, provider, settings, thread_id
        )
        conversation_span.set_attributes(
            {
                TERMINAL_STATE_ATTRIBUTE: record.terminal_state.value,
                PASSED_ATTRIBUTE: bool(record.passed),
                TOTAL_COST_ATTRIBUTE: record.total_cost_usd,
            }
        )
        if record.error_message is not None:
            conversation_span.set_status(Status(StatusCode.ERROR, record.error_message))
    return record, messages


def _run_traced_trial(
    config: EvalConfig,
    task: Task,
    trial_index: int,
    run_name: str,
    is_smoke_run: bool,
    provider: ModelProvider,
    settings: Settings,
    thread_id: str,
) -> tuple[TrialRecord, list[Message] | None]:
    """Run and score one conversation inside its trace. See `run_trial`."""
    log_prefix = "run_trial"
    trial_seed = settings.eval_seed + trial_index
    agent_usage, user_simulator_usage = UsageMeter(), UsageMeter()
    started_at = datetime.now(UTC).isoformat()
    timer_start = time.perf_counter()
    logger.info(
        "%s | start thread_id=%s task=%s trial=%d", log_prefix, thread_id, task.id, trial_index
    )

    record = TrialRecord(
        run_name=run_name,
        config_id=config.config_id,
        is_smoke_run=is_smoke_run,
        task_id=str(task.id),
        trial_index=trial_index,
        seed=trial_seed,
        thread_id=thread_id,
        terminal_state=TerminalState.ERROR,
        agent_usage=agent_usage,
        user_simulator_usage=user_simulator_usage,
        model_backend=provider.backend.value,
        agent_model=provider.resolve_model_name(config.agent_tier),
        user_simulator_model=provider.resolve_model_name(USER_SIMULATOR_TIER),
        benchmark_version=BENCHMARK_VERSION,
        started_at=started_at,
        expected_intents=[intent.value for intent in derive_expected_intents(task)],
    )
    messages: list[Message] | None = None
    try:
        with config.open_environment(thread_id, settings) as environment:
            agent = config.build_agent(environment, provider, agent_usage)
            # The same objects the agent fills in, so a trial that fails midway keeps its trace.
            record.knowledge_consultations = agent.knowledge_consultations
            record.blocked_tool_names = agent.blocked_tool_names
            record.graph_trace = agent.graph_trace
            orchestrator = Orchestrator(
                domain=BENCHMARK_DOMAIN,
                agent=agent,
                user=build_user_simulator(str(task.user_scenario), provider, user_simulator_usage),
                environment=environment,
                task=task,
                max_steps=settings.eval_max_steps,
                max_errors=settings.eval_max_errors,
                seed=trial_seed,
                simulation_id=thread_id,
                timeout=settings.eval_timeout_seconds,
            )
            # ENV grades DB state alone, with no LLM judge: golden rule 9.
            simulation = run_simulation(orchestrator, evaluation_type=EvaluationType.ENV)
        messages = simulation.messages or []
        _copy_simulation_outcome_to_record(record, simulation, task, messages)
    except Exception as error:  # noqa: BLE001 - one bad trial must not stop the run
        logger.exception(
            "%s | trial failed thread_id=%s task=%s trial=%d",
            log_prefix,
            thread_id,
            task.id,
            trial_index,
        )
        record.error_message = f"{type(error).__name__}: {error}"

    record.wall_clock_seconds = time.perf_counter() - timer_start
    logger.info(
        "%s | done thread_id=%s task=%s trial=%d state=%s passed=%s cost=%.4f",
        log_prefix,
        thread_id,
        task.id,
        trial_index,
        record.terminal_state.value,
        record.passed,
        record.total_cost_usd,
    )
    return record, messages


def _copy_simulation_outcome_to_record(
    record: TrialRecord, simulation: SimulationRun, task: Task, messages: list[Message]
) -> None:
    """Copy a finished simulation's outcome onto its record."""
    reward_info = simulation.reward_info
    db_match = bool(reward_info and reward_info.db_check and reward_info.db_check.db_match)
    termination_reason = simulation.termination_reason.value
    record.termination_reason = termination_reason
    record.passed = db_match
    record.terminal_state = classify_terminal_state(
        termination_reason, was_escalated_to_human(messages), db_match
    )
    record.tool_accuracy = compute_tool_accuracy(task, messages)
    record.assistant_turn_count = sum(
        1 for message in messages if isinstance(message, AssistantMessage)
    )


def _serialize_trajectory_line(record: TrialRecord, messages: list[Message]) -> str:
    """Serialize a conversation, dropping thinking blocks that only bloat the file."""
    serialized_messages = [
        message.model_dump(mode="json", exclude={"raw_data"}) for message in messages
    ]
    return json.dumps(
        {
            "task_id": record.task_id,
            "trial_index": record.trial_index,
            "messages": serialized_messages,
        }
    )


def run_eval_config(
    config: EvalConfig,
    trial_count: int,
    smoke_task_limit: int | None,
    budget_usd: float | None,
    settings: Settings,
    results_dir: Path = RESULTS_DIR,
    chosen_task_ids: list[str] | None = None,
    chosen_run_label: str | None = None,
) -> int:
    """Run or resume every pending trial of one configuration.

    Args:
        config: The configuration to run.
        trial_count: Trials per task.
        smoke_task_limit: Smoke run size, or None for the full benchmark.
        budget_usd: Spend cap for the whole run, across resumes.
        settings: Application settings.
        results_dir: Directory for results.
        chosen_task_ids: Run only these tasks, as a diagnostic. A hand-picked sample is biased,
            so the run is saved under `chosen_tasks/`, which no results table reads.
        chosen_run_label: Names a chosen-task run in place of its task IDs, which for a long
            list would exceed Windows' path length limit.

    Returns:
        A process exit code.

    Raises:
        ProviderError: The backend is not configured.
        RetrievalError: The config uses policy retrieval and it could not be set up.
        OSError: Results cannot be read or written.
    """
    log_prefix = "run_eval_config"
    provider = ModelProvider(settings)
    # Fails here, before any spend, rather than partway through a run.
    provider.validate_tier_configuration(config.agent_tier)
    provider.validate_tier_configuration(USER_SIMULATOR_TIER)
    for supporting_tier in config.supporting_tiers:
        provider.validate_tier_configuration(supporting_tier)
    config.prepare_run(settings)
    is_smoke_run = smoke_task_limit is not None or chosen_task_ids is not None
    if chosen_task_ids is not None:
        run_scope = chosen_run_label or "tasks" + "-".join(chosen_task_ids)
        results_dir = results_dir / CHOSEN_TASKS_DIR_NAME
    else:
        run_scope = f"smoke{smoke_task_limit}" if is_smoke_run else "full"
    run_name = f"{config.config_id}-{provider.backend.value}-{run_scope}-t{trial_count}"
    result_writer = TrialResultWriter(run_name, results_dir)

    recorded_attempts = read_trial_records(result_writer.records_path)
    finished_trials = {
        (record.task_id, record.trial_index)
        for record in keep_latest_record_per_trial(recorded_attempts)
        if record.terminal_state is not TerminalState.ERROR
    }
    # Every attempt was billed, including ones later retried.
    budget_guard = BudgetGuard(
        budget_usd, sum(record.total_cost_usd for record in recorded_attempts)
    )
    tasks = select_tasks(smoke_task_limit, settings.eval_seed)
    if chosen_task_ids is not None:
        tasks = [task for task in tasks if str(task.id) in set(chosen_task_ids)]
        if len(tasks) != len(set(chosen_task_ids)):
            raise ValueError(f"Unknown task IDs among {chosen_task_ids}")
    pending_trials = [
        (task, trial_index)
        for task in tasks
        for trial_index in range(trial_count)
        if (str(task.id), trial_index) not in finished_trials
    ]
    logger.info(
        "%s | run=%s tasks=%d pending=%d finished=%d spent=%.2f budget=%s",
        log_prefix,
        run_name,
        len(tasks),
        len(pending_trials),
        len(finished_trials),
        budget_guard.spent_usd,
        budget_usd,
    )

    def run_and_save_trial(task: Task, trial_index: int) -> None:
        """Run a trial unless the budget ran out while it was queued."""
        if budget_guard.is_exhausted:
            return
        record, messages = run_trial(
            config, task, trial_index, run_name, is_smoke_run, provider, settings
        )
        # Counted before the worker takes more work, so the cap binds on the next trial.
        budget_guard.record_spend(record.total_cost_usd)
        result_writer.write_trial(record, messages)

    with ThreadPoolExecutor(max_workers=settings.eval_max_concurrency) as executor:
        trial_futures = [
            executor.submit(run_and_save_trial, task, trial_index)
            for task, trial_index in pending_trials
        ]
        for trial_future in as_completed(trial_futures):
            trial_future.result()

    logger.info(
        "%s | run=%s spent=%.4f file=%s",
        log_prefix,
        run_name,
        budget_guard.spent_usd,
        result_writer.records_path,
    )
    if budget_guard.is_exhausted:
        logger.warning(
            "%s | budget reached at %.4f: rerun to resume", log_prefix, budget_guard.spent_usd
        )
        return EXIT_CODE_BUDGET_REACHED
    errored_trial_count = sum(
        record.terminal_state is TerminalState.ERROR
        for record in keep_latest_record_per_trial(read_trial_records(result_writer.records_path))
    )
    if errored_trial_count:
        logger.warning(
            "%s | run=%s has %d ERROR trials: results are not final, rerun to retry them",
            log_prefix,
            run_name,
            errored_trial_count,
        )
        return EXIT_CODE_TRIALS_ERRORED
    return EXIT_CODE_SUCCESS


def main() -> int:
    """Parse arguments and run the requested configurations.

    Returns:
        A process exit code.
    """
    argument_parser = argparse.ArgumentParser(description="Run tau2-bench retail evaluations.")
    argument_parser.add_argument(
        "--config", required=True, help="C0, or 'all' for every implemented config"
    )
    argument_parser.add_argument(
        "--trials", type=int, default=1, help="Trials per task: 1 or 4 for pass^4"
    )
    argument_parser.add_argument(
        "--limit", type=int, default=None, help="Smoke run of this many tasks"
    )
    argument_parser.add_argument(
        "--budget-usd", type=float, default=None, help="Stop at this total spend"
    )
    argument_parser.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated task IDs for a diagnostic run, kept out of every results table",
    )
    argument_parser.add_argument(
        "--run-label",
        default=None,
        help="With --task-ids: name the run by this label instead of its task IDs",
    )
    cli_arguments = argument_parser.parse_args()
    chosen_task_ids = cli_arguments.task_ids.split(",") if cli_arguments.task_ids else None
    if cli_arguments.run_label and chosen_task_ids is None:
        logger.error("main | --run-label needs --task-ids")
        return EXIT_CODE_SETUP_FAILED

    configure_logging()
    # tau2 logs through loguru; its per-step output would drown the run log.
    tau2_logger.remove()
    tau2_logger.add(sys.stderr, level="ERROR")

    if cli_arguments.config != "all" and cli_arguments.config not in EVAL_CONFIGS:
        logger.error(
            "main | config %s is not implemented yet: have %s",
            cli_arguments.config,
            list(EVAL_CONFIGS),
        )
        return EXIT_CODE_SETUP_FAILED
    selected_configs = (
        [config for config in EVAL_CONFIGS.values() if config.is_results_row]
        if cli_arguments.config == "all"
        else [EVAL_CONFIGS[cli_arguments.config]]
    )

    exit_code = EXIT_CODE_SUCCESS
    tracer_provider = None
    try:
        tracer_provider = configure_tracing(get_settings(), EVAL_SERVICE_NAME)
        for config in selected_configs:
            exit_code = run_eval_config(
                config,
                cli_arguments.trials,
                cli_arguments.limit,
                cli_arguments.budget_usd,
                get_settings(),
                chosen_task_ids=chosen_task_ids,
                chosen_run_label=cli_arguments.run_label,
            )
            if exit_code != EXIT_CODE_SUCCESS:
                break
    # ValueError covers pydantic's ValidationError and unknown task IDs.
    except (
        ProviderError,
        RetrievalError,
        TracingConfigurationError,
        OSError,
        ValueError,
    ) as error:
        logger.error("main | run could not proceed: %s", error)
        return EXIT_CODE_SETUP_FAILED
    finally:
        shutdown_tracing(tracer_provider)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
