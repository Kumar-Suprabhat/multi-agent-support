"""A free dry run of a config on every task, with the model replaced by a ground-truth replay.

Before a paid run, this drives the config through the real harness, tau2 orchestrator, MCP
servers, graph and grading on all 114 tasks, using `GroundTruthReplayClient` instead of a model.
It costs nothing, and catches anything that would end trials in `ERROR` before money is spent
on them. Because the replay performs the ground truth, every trial should also pass; one that
does not points at the plumbing, not at a model.

Nothing is written to `eval/results/`, so a dry run can never reach a results table.

Run with `python -m eval.dry_run --config C3`.
"""

import argparse
import logging
import sys
from collections import Counter

from loguru import logger as tau2_logger
from pydantic import ValidationError
from tau2.data_model.tasks import Task

from eval import harness
from eval.configs import EVAL_CONFIGS, EvalConfig
from eval.derived_datasets.intent_labels import derive_expected_intents
from eval.ground_truth_replay_client import GroundTruthReplayClient
from eval.trial_records import TerminalState, TrialRecord
from support_agent.config.settings import Settings, get_settings
from support_agent.observability.tracing import (
    TracingConfigurationError,
    configure_logging,
    configure_tracing,
    shutdown_tracing,
)
from support_agent.providers import ModelProvider, ProviderError
from support_agent.retrieval.policy_clauses import RetrievalError

logger = logging.getLogger(__name__)

DRY_RUN_NAME = "dry-run"
DRY_RUN_SERVICE_NAME = "support-agent-dry-run"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2
EXIT_CODE_PROBLEMS_FOUND = 6


def run_dry_trial(config: EvalConfig, task: Task, settings: Settings) -> TrialRecord:
    """Run one task through the harness with the ground truth replayed as the model.

    Args:
        config: The config to check.
        task: The benchmark task.
        settings: Application settings.

    Returns:
        The trial's record. `run_trial` never raises.
    """
    assistant_actions = [
        action
        for action in task.evaluation_criteria.actions or []
        if action.requestor == "assistant"
    ]
    replay_client = GroundTruthReplayClient(
        assistant_actions, [intent.value for intent in derive_expected_intents(task)]
    )
    provider = ModelProvider(settings, client=replay_client)
    record, _messages = harness.run_trial(config, task, 0, DRY_RUN_NAME, True, provider, settings)
    return record


def run_dry_run(
    config: EvalConfig, settings: Settings, task_limit: int | None = None
) -> list[TrialRecord]:
    """Dry-run a config on every task, or the first `task_limit`.

    Raises:
        RetrievalError: The config's setup failed, e.g. the policy index.
    """
    config.prepare_run(settings)
    tasks = harness.select_tasks(None, settings.eval_seed)
    if task_limit is not None:
        tasks = tasks[:task_limit]
    return [run_dry_trial(config, task, settings) for task in tasks]


def main() -> int:
    """Dry-run a config from the command line.

    Returns:
        0 when every trial finished without `ERROR` and passed.
    """
    argument_parser = argparse.ArgumentParser(description="Dry-run a config at no cost.")
    argument_parser.add_argument("--config", required=True, help="A config ID, e.g. C3")
    argument_parser.add_argument("--limit", type=int, default=None, help="Only the first N tasks")
    cli_arguments = argument_parser.parse_args()
    configure_logging()
    tau2_logger.remove()
    tau2_logger.add(sys.stderr, level="ERROR")
    if cli_arguments.config not in EVAL_CONFIGS:
        logger.error("main | unknown config %s", cli_arguments.config)
        return EXIT_CODE_SETUP_FAILED
    tracer_provider = None
    try:
        settings = get_settings()
        # Traced like a real run, which makes the dry run a free way to inspect traces.
        tracer_provider = configure_tracing(settings, DRY_RUN_SERVICE_NAME)
        records = run_dry_run(EVAL_CONFIGS[cli_arguments.config], settings, cli_arguments.limit)
    except (
        ProviderError,
        RetrievalError,
        TracingConfigurationError,
        OSError,
        ValidationError,
    ) as error:
        logger.error("main | dry run could not start: %s", error)
        return EXIT_CODE_SETUP_FAILED
    finally:
        shutdown_tracing(tracer_provider)
    terminal_state_counts = Counter(record.terminal_state.value for record in records)
    errored_records = [record for record in records if record.terminal_state is TerminalState.ERROR]
    failed_records = [record for record in records if not record.passed]
    for record in errored_records:
        logger.error("main | ERROR task=%s %s", record.task_id, record.error_message)
    logger.info(
        "main | config=%s trials=%d passed=%d states=%s",
        cli_arguments.config,
        len(records),
        len(records) - len(failed_records),
        dict(terminal_state_counts),
    )
    logger.info(
        "main | failed task IDs: %s", [record.task_id for record in failed_records] or "none"
    )
    return EXIT_CODE_PROBLEMS_FOUND if errored_records or failed_records else EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
