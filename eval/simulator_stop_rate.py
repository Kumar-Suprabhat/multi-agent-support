"""How often the simulated customer ends a conversation in the same message as agreeing to act.

The agent asks for confirmation before a write, as the policy requires. If the customer answers
"Yes ###STOP###", the conversation ends before the write runs and the task fails, whatever the
agent did. The question put to the simulator is the same in every config, so this rate measures
the simulator, not the agent: a run where it jumps was scored against a different customer.

Reads only saved conversations, so it costs nothing. Run with `python -m eval.simulator_stop_rate`.
"""

import gzip
import json
import logging
import math
import re
import sys

from pydantic import BaseModel

from eval import harness

logger = logging.getLogger(__name__)

STOP_TOKEN = "###STOP###"
# An agent message asking the customer to approve an action.
CONFIRMATION_REQUEST_PATTERN = re.compile(
    r"(reply|respond|answer|say)\s+\W?yes\W?|please confirm|confirm (these|this|the)|to proceed\?",
    re.IGNORECASE,
)
# A customer reply that starts by agreeing.
APPROVAL_PATTERN = re.compile(
    r"^\W*(yes|yeah|yep|confirm|correct|go ahead|proceed|please do|do it|sounds good)",
    re.IGNORECASE,
)
# Every full run of the same backend and simulator model.
AUDITED_RUN_PATHS = (
    "C0-openai-full-t1",
    "C0-MCP-openai-full-t1",
    "design_v1/C1-openai-full-t1",
    "design_v1/C2-openai-full-t1",
    "C2-openai-full-t1",
    "C3-openai-full-t1",
)
EXIT_CODE_SUCCESS = 0
EXIT_CODE_FAILED = 2


class SimulatorStopRate(BaseModel):
    """One run's count of agreements to a confirmation request, and of those that also stopped."""

    run_path: str
    run_dates: list[str]
    agreement_count: int
    stop_on_agreement_count: int

    @property
    def stop_rate(self) -> float:
        """The share of agreements that also ended the conversation."""
        return self.stop_on_agreement_count / self.agreement_count if self.agreement_count else 0.0


def count_stops_on_agreement(conversations: list[list[dict]]) -> tuple[int, int]:
    """Count customer agreements to a confirmation request, and those that also stopped.

    Args:
        conversations: Saved conversations, each a list of message dicts.

    Returns:
        The agreement count and the count of agreements carrying the stop token.
    """
    agreement_count = stop_count = 0
    for messages in conversations:
        previous_agent_text = ""
        for message in messages:
            if message.get("role") == "assistant" and not message.get("tool_calls"):
                previous_agent_text = message.get("content") or ""
            elif message.get("role") == "user":
                customer_text = message.get("content") or ""
                if CONFIRMATION_REQUEST_PATTERN.search(
                    previous_agent_text
                ) and APPROVAL_PATTERN.search(customer_text):
                    agreement_count += 1
                    stop_count += STOP_TOKEN in customer_text
                previous_agent_text = ""
    return agreement_count, stop_count


def compute_fisher_greater_p_value(
    first_success_count: int, first_count: int, second_success_count: int, second_count: int
) -> float:
    """One-sided Fisher exact p that the first group's rate exceeds the second's."""
    total_success_count = first_success_count + second_success_count
    total_count = first_count + second_count
    upper_tail = sum(
        math.comb(first_count, success_count)
        * math.comb(second_count, total_success_count - success_count)
        for success_count in range(first_success_count, min(first_count, total_success_count) + 1)
    )
    return upper_tail / math.comb(total_count, total_success_count)


def measure_run(run_path: str) -> SimulatorStopRate:
    """Measure one saved run.

    Args:
        run_path: The run's path under `eval/results/`, without `.jsonl`.

    Returns:
        The run's counts.

    Raises:
        OSError: A run or trajectory file cannot be read.
        json.JSONDecodeError: A file is damaged.
    """
    run_file = harness.RESULTS_DIR / f"{run_path}.jsonl"
    records = [json.loads(line) for line in run_file.read_text(encoding="utf-8").splitlines()]
    trajectory_path = run_file.parent / "trajectories" / f"{run_file.stem}.jsonl.gz"
    with gzip.open(trajectory_path, "rt", encoding="utf-8") as trajectory_file:
        conversations = [json.loads(line)["messages"] for line in trajectory_file]
    agreement_count, stop_count = count_stops_on_agreement(conversations)
    return SimulatorStopRate(
        run_path=run_path,
        run_dates=sorted({record["started_at"][:10] for record in records}),
        agreement_count=agreement_count,
        stop_on_agreement_count=stop_count,
    )


def main() -> int:
    """Print each run's stop rate, and test each run against all runs from earlier dates.

    Returns:
        A process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    log_prefix = "simulator_stop_rate.main"
    try:
        stop_rates = [measure_run(run_path) for run_path in AUDITED_RUN_PATHS]
    except (OSError, json.JSONDecodeError) as error:
        logger.error("%s | could not read a run: %s", log_prefix, error)
        return EXIT_CODE_FAILED
    for stop_rate in stop_rates:
        earlier_runs = [
            other for other in stop_rates if max(other.run_dates) < min(stop_rate.run_dates)
        ]
        earlier_agreement_count = sum(other.agreement_count for other in earlier_runs)
        earlier_stop_count = sum(other.stop_on_agreement_count for other in earlier_runs)
        comparison = "no earlier runs"
        if earlier_agreement_count:
            p_value = compute_fisher_greater_p_value(
                stop_rate.stop_on_agreement_count,
                stop_rate.agreement_count,
                earlier_stop_count,
                earlier_agreement_count,
            )
            comparison = (
                f"earlier runs {earlier_stop_count}/{earlier_agreement_count}, "
                f"one-sided Fisher p={p_value:.4f}"
            )
        logger.info(
            "%s | %s (%s): %d of %d agreements also stopped, %.1f%%; %s",
            log_prefix,
            stop_rate.run_path,
            ", ".join(stop_rate.run_dates),
            stop_rate.stop_on_agreement_count,
            stop_rate.agreement_count,
            stop_rate.stop_rate * 100,
            comparison,
        )
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
