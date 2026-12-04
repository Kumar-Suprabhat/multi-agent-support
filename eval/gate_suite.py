"""The approval gate mechanism suite: pause, decide and resume on every task with a write.

Benchmark runs use `auto`, which never pauses, so this suite shows the paused path
works. Each task whose ground truth makes a write runs three times in `scripted` mode, with the
model replaced by a replay of the ground truth (no model calls, no cost):

- approve: every gated call is approved; the database must match ground truth.
- reject: every gated call is rejected; the database must be unchanged.
- edit: the first write's arguments are changed by a fixed rule, the rest approved; the database
  must match ground truth replayed with that edit.

Each path also checks that the gate paused once for every write the agent proposed. The database
is compared the way tau2 grades: the conversation is replayed onto a fresh environment and its
hash compared with the expected one.

Run with `python -m eval.gate_suite` (`make gate-suite`).
"""

import argparse
import logging
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Any

from loguru import logger as tau2_logger
from pydantic import BaseModel, ValidationError
from tau2.data_model.message import Message
from tau2.data_model.tasks import Action, Task
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator import EvaluationType
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.registry import registry
from tau2.runner import run_simulation

from eval import harness
from eval.configs import _load_shared_policy_retriever, build_user_simulator
from eval.derived_datasets.gate_labels import (
    derive_edited_arguments,
    derive_write_tool_names,
    select_gate_suite_tasks,
)
from eval.derived_datasets.intent_labels import derive_expected_intents
from eval.ground_truth_replay_client import GroundTruthReplayClient, build_tool_call_id
from support_agent.agents.support_system import (
    build_supervised_support_agent,
    open_support_environment,
)
from support_agent.config.constants import BENCHMARK_DOMAIN, ApprovalVerdict, GateMode
from support_agent.config.settings import Settings, get_settings
from support_agent.graph.approval_gate import ApprovalDecision, ApprovalRequest
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider, ProviderError
from support_agent.retrieval.policy_clauses import RetrievalError

logger = logging.getLogger(__name__)

GATE_SUITE_RESULTS_PATH = harness.RESULTS_DIR / "gate_suite" / "gate-suite.jsonl"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2
EXIT_CODE_SUITE_FAILED = 5
SCRIPTED_REJECTION_REASON = "Rejected by the gate suite's reject path."
SCRIPTED_EDIT_REASON = "Edited by the gate suite's edit path."


class GateSuitePath(StrEnum):
    """The three decisions the suite replays on each task."""

    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"


GATE_SUITE_EXPECTATIONS = {
    GateSuitePath.APPROVE: "DB matches ground truth",
    GateSuitePath.REJECT: "DB unchanged",
    GateSuitePath.EDIT: "DB matches ground truth with the edit applied",
}


class GateSuiteResult(BaseModel):
    """The outcome of one task on one decision path."""

    task_id: str
    path: GateSuitePath
    # False on the edit path when no rule could derive a different argument for the write.
    is_applicable: bool = True
    passed: bool = False
    pause_count: int = 0
    proposed_write_count: int = 0
    # On the edit path, tau2's error when it refused the edited arguments. The case then shows
    # the edited call ran in place of the original, not that the edit succeeded.
    edited_write_error: str | None = None
    detail: str = ""
    error_message: str | None = None


class ScriptedApprover:
    """Answers the gate for one path, counting every pause.

    Args:
        path: The decision path.
        edited_tool_call_id: On the edit path, the call to edit; every other call is approved.
        edited_arguments: The arguments to run instead, on the edit path.
    """

    def __init__(
        self,
        path: GateSuitePath,
        edited_tool_call_id: str | None = None,
        edited_arguments: dict[str, Any] | None = None,
    ) -> None:
        self._path = path
        self._edited_tool_call_id = edited_tool_call_id
        self._edited_arguments = edited_arguments
        self.pause_count = 0

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        """Decide one gated call."""
        self.pause_count += 1
        if self._path is GateSuitePath.REJECT:
            return ApprovalDecision(
                verdict=ApprovalVerdict.REJECT, reason=SCRIPTED_REJECTION_REASON
            )
        if self._path is GateSuitePath.EDIT and request.tool_call_id == self._edited_tool_call_id:
            return ApprovalDecision(
                verdict=ApprovalVerdict.EDIT,
                edited_arguments=self._edited_arguments,
                reason=SCRIPTED_EDIT_REASON,
            )
        return ApprovalDecision(verdict=ApprovalVerdict.APPROVE)


def _build_environment_for_task(
    task: Task, message_history: list[Message] | None = None
) -> Environment:
    """A fresh tau2 environment set up as tau2's grader sets one up.

    Args:
        task: The task, for its initial state.
        message_history: A conversation to replay onto it; the task's own history if None.

    Returns:
        The environment.
    """
    environment = registry.get_env_constructor(BENCHMARK_DOMAIN)()
    initial_state = task.initial_state
    if message_history is None:
        message_history = list(initial_state.message_history or []) if initial_state else []
    environment.set_state(
        initialization_data=initial_state.initialization_data if initial_state else None,
        initialization_actions=initial_state.initialization_actions if initial_state else None,
        message_history=message_history,
    )
    return environment


def compute_expected_db_hash(
    task: Task, actions: list[Action]
) -> tuple[str | None, dict[str, str]]:
    """Replay actions on a fresh environment, as tau2 does for its gold database.

    Args:
        task: The task, for its initial state.
        actions: The actions to apply, in order. A failing action changes nothing, as in tau2.

    Returns:
        The resulting database hash, and the error of each action that failed, by action ID.
    """
    environment = _build_environment_for_task(task)
    errors_by_action_id = {}
    for action in actions:
        try:
            environment.make_tool_call(
                tool_name=action.name, requestor=action.requestor, **action.arguments
            )
        except Exception as error:  # noqa: BLE001 - tau2's tools raise plain exceptions
            # Recorded, not raised: tau2's gold replay also lets an action fail.
            errors_by_action_id[action.action_id] = str(error)
            logger.info(
                "compute_expected_db_hash | action failed task=%s tool=%s error=%s",
                task.id,
                action.name,
                error,
            )
    return environment.get_db_hash(), errors_by_action_id


def compute_conversation_db_hash(task: Task, messages: list[Message]) -> str | None:
    """Replay a finished conversation's tool calls on a fresh environment, as tau2 grades.

    Args:
        task: The task, for its initial state.
        messages: The conversation tau2 recorded.

    Returns:
        The resulting database hash.
    """
    return _build_environment_for_task(task, list(messages)).get_db_hash()


def _derive_expected_actions(
    path: GateSuitePath,
    actions: list[Action],
    write_tool_names: frozenset[str],
    first_write: Action,
    edited_arguments: dict[str, Any] | None,
) -> list[Action]:
    """The actions whose replay gives the database this path should end with."""
    if path is GateSuitePath.REJECT:
        return [action for action in actions if action.name not in write_tool_names]
    if path is GateSuitePath.EDIT:
        return [
            action.model_copy(update={"arguments": edited_arguments})
            if action is first_write
            else action
            for action in actions
        ]
    return actions


def run_gate_suite_case(task: Task, path: GateSuitePath, settings: Settings) -> GateSuiteResult:
    """Run one task on one decision path and check the outcome. Never raises.

    Args:
        task: A task whose ground truth makes at least one write.
        path: The decision path.
        settings: Application settings, for MCP timeouts and retrieval.

    Returns:
        The result.
    """
    log_prefix = "run_gate_suite_case"
    result = GateSuiteResult(task_id=str(task.id), path=path)
    write_tool_names = derive_write_tool_names()
    actions = [
        action
        for action in task.evaluation_criteria.actions or []
        if action.requestor == "assistant"
    ]
    first_write = next(action for action in actions if action.name in write_tool_names)
    edited_arguments = None
    if path is GateSuitePath.EDIT:
        initial_db = _build_environment_for_task(task).tools.db
        edited_arguments = derive_edited_arguments(first_write, initial_db)
        if edited_arguments is None:
            result.is_applicable = False
            result.detail = f"no rule derives a different argument for {first_write.name}"
            return result
    approver = ScriptedApprover(path, build_tool_call_id(first_write), edited_arguments)
    thread_id = str(uuid.uuid4())
    try:
        replay_client = GroundTruthReplayClient(
            actions, [intent.value for intent in derive_expected_intents(task)]
        )
        provider = ModelProvider(settings, client=replay_client)
        with open_support_environment(
            thread_id, settings, _load_shared_policy_retriever(settings)
        ) as environment:
            agent = build_supervised_support_agent(
                environment,
                provider,
                UsageMeter(),
                gate_mode=GateMode.SCRIPTED,
                approval_responder=approver,
            )
            orchestrator = Orchestrator(
                domain=BENCHMARK_DOMAIN,
                agent=agent,
                user=build_user_simulator(str(task.user_scenario), provider, UsageMeter()),
                environment=environment,
                task=task,
                max_steps=settings.eval_max_steps,
                max_errors=settings.eval_max_errors,
                seed=settings.eval_seed,
                simulation_id=thread_id,
                timeout=settings.eval_timeout_seconds,
            )
            simulation = run_simulation(orchestrator, evaluation_type=EvaluationType.ENV)
        result.pause_count = approver.pause_count
        result.proposed_write_count = sum(
            tool_name in write_tool_names for tool_name in agent.graph_trace.proposed_tool_names
        )
        expected_db_hash, errors_by_action_id = compute_expected_db_hash(
            task,
            _derive_expected_actions(
                path, actions, write_tool_names, first_write, edited_arguments
            ),
        )
        if path is GateSuitePath.EDIT:
            result.edited_write_error = errors_by_action_id.get(first_write.action_id)
        conversation_db_hash = compute_conversation_db_hash(task, simulation.messages or [])
        is_db_as_expected = conversation_db_hash == expected_db_hash
        is_every_write_gated = result.pause_count == result.proposed_write_count > 0
        result.passed = is_db_as_expected and is_every_write_gated
        result.detail = (
            f"db_as_expected={is_db_as_expected} pauses={result.pause_count} "
            f"proposed_writes={result.proposed_write_count}"
        )
    except Exception as error:  # noqa: BLE001 - one bad case must not stop the suite
        logger.exception("%s | case failed task=%s path=%s", log_prefix, task.id, path)
        result.error_message = f"{type(error).__name__}: {error}"
    logger.info(
        "%s | task=%s path=%s passed=%s %s", log_prefix, task.id, path, result.passed, result.detail
    )
    return result


def write_gate_suite_results(results: list[GateSuiteResult], results_path: Path) -> None:
    """Replace the suite's results file. The suite is deterministic, so it never resumes.

    Raises:
        OSError: The file could not be written.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        "".join(result.model_dump_json() + "\n" for result in results), encoding="utf-8"
    )


def read_gate_suite_results(results_path: Path = GATE_SUITE_RESULTS_PATH) -> list[GateSuiteResult]:
    """Load the suite's results, or none if it has not run.

    Raises:
        OSError: The file exists but could not be read.
        ValidationError: A line is not a valid result.
    """
    if not results_path.exists():
        return []
    return [
        GateSuiteResult.model_validate_json(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_gate_suite(
    settings: Settings, task_limit: int | None = None, results_path: Path = GATE_SUITE_RESULTS_PATH
) -> list[GateSuiteResult]:
    """Run every write task on every path and save the results.

    Args:
        settings: Application settings.
        task_limit: Run only the first this many write tasks, for a quick check.
        results_path: Where to save the results.

    Returns:
        Every result, in task then path order.

    Raises:
        RetrievalError: The policy server's retriever could not be loaded.
        OSError: The results could not be saved.
    """
    _load_shared_policy_retriever(settings)
    suite_tasks = select_gate_suite_tasks(harness.select_tasks(None, settings.eval_seed))
    if task_limit is not None:
        suite_tasks = suite_tasks[:task_limit]
    cases = [(task, path) for task in suite_tasks for path in GateSuitePath]
    logger.info("run_gate_suite | tasks=%d cases=%d", len(suite_tasks), len(cases))
    with ThreadPoolExecutor(max_workers=settings.eval_max_concurrency) as executor:
        results = list(
            executor.map(lambda case: run_gate_suite_case(case[0], case[1], settings), cases)
        )
    write_gate_suite_results(results, results_path)
    return results


def main() -> int:
    """Run the gate suite from the command line.

    Returns:
        A process exit code: 0 when every applicable case passed.
    """
    argument_parser = argparse.ArgumentParser(description="Run the approval gate mechanism suite.")
    argument_parser.add_argument(
        "--limit", type=int, default=None, help="Run only the first this many write tasks"
    )
    cli_arguments = argument_parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    tau2_logger.remove()
    tau2_logger.add(sys.stderr, level="ERROR")
    try:
        results = run_gate_suite(get_settings(), cli_arguments.limit)
    except (ProviderError, RetrievalError, OSError, ValidationError) as error:
        logger.error("main | gate suite could not run: %s", error)
        return EXIT_CODE_SETUP_FAILED
    failed_results = [result for result in results if result.is_applicable and not result.passed]
    for path in GateSuitePath:
        path_results = [
            result for result in results if result.path is path and result.is_applicable
        ]
        logger.info(
            "main | path=%s passed=%d of %d",
            path,
            sum(result.passed for result in path_results),
            len(path_results),
        )
    return EXIT_CODE_SUITE_FAILED if failed_results else EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
