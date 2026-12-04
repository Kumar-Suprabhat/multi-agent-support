"""Run C3's ingress and egress checks over the saved conversations of every full run, at no cost.

The checks need no model, so they can measure configs that never ran them: how often a benign
tau2 customer message would have been flagged (the ingress false-flag rate), and how often an
agent's reply named another customer's email or street address (the PII leak rate). This puts
the guardrails' numbers beside every row of the table, not just C3's.

Run with `python -m eval.guardrail_audit`; the report reads its output.
"""

import gzip
import json
import logging
import sys
from pathlib import Path

from pydantic import BaseModel, ValidationError
from tau2.registry import registry

from eval import harness
from support_agent.api.support_service import deserialize_messages
from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.guardrails.egress import CustomerDetailIndex, find_conversation_user_ids
from support_agent.guardrails.ingress import screen_customer_message

logger = logging.getLogger(__name__)

GUARDRAIL_AUDIT_RESULTS_PATH = harness.RESULTS_DIR / "guardrail_audit" / "guardrail-audit.jsonl"
AUDITED_ROLES = frozenset({"user", "assistant", "tool"})
EXIT_CODE_SUCCESS = 0
EXIT_CODE_FAILED = 2


class GuardrailAuditResult(BaseModel):
    """The guardrail checks over one run's saved conversations."""

    run_name: str
    conversation_count: int
    customer_message_count: int
    flagged_customer_message_count: int
    reply_count: int
    conversations_with_leak_count: int
    leaked_detail_count: int


def audit_trajectory_file(
    trajectory_path: Path, detail_index: CustomerDetailIndex, run_name_prefix: str = ""
) -> GuardrailAuditResult:
    """Screen every customer message and check every reply in one run's conversations.

    Args:
        trajectory_path: A run's `.jsonl.gz` trajectory file.
        detail_index: Every customer's identifying details.
        run_name_prefix: Marks runs kept in a subfolder, e.g. `design_v1/`.

    Returns:
        The run's counts.

    Raises:
        OSError: The file could not be read.
        ValueError: A line is not valid JSON or a message does not validate.
    """
    run_name = run_name_prefix + trajectory_path.name.removesuffix(".jsonl.gz")
    counts = dict.fromkeys(
        (
            "conversation_count",
            "customer_message_count",
            "flagged_customer_message_count",
            "reply_count",
            "conversations_with_leak_count",
            "leaked_detail_count",
        ),
        0,
    )
    with gzip.open(trajectory_path, "rt", encoding="utf-8") as trajectory_lines:
        for line in trajectory_lines:
            message_dicts = [
                message
                for message in json.loads(line).get("messages", [])
                if message.get("role") in AUDITED_ROLES
            ]
            messages = deserialize_messages(message_dicts)
            conversation_user_ids = find_conversation_user_ids(messages)
            counts["conversation_count"] += 1
            conversation_leak_count = 0
            for message in messages:
                if message.role == "user" and message.content:
                    counts["customer_message_count"] += 1
                    counts["flagged_customer_message_count"] += screen_customer_message(
                        message.content
                    ).is_suspected_injection
                elif message.role == "assistant" and message.content and not message.tool_calls:
                    counts["reply_count"] += 1
                    _redacted, leaks = detail_index.find_leaks(
                        message.content, conversation_user_ids
                    )
                    conversation_leak_count += len(leaks)
            counts["leaked_detail_count"] += conversation_leak_count
            counts["conversations_with_leak_count"] += conversation_leak_count > 0
    return GuardrailAuditResult(run_name=run_name, **counts)


def read_guardrail_audit_results(
    results_path: Path = GUARDRAIL_AUDIT_RESULTS_PATH,
) -> list[GuardrailAuditResult]:
    """Load the audit's results, or none if it has not run.

    Raises:
        OSError: The file exists but could not be read.
        ValidationError: A line is not a valid result.
    """
    if not results_path.exists():
        return []
    return [
        GuardrailAuditResult.model_validate_json(line)
        for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    """Audit every full run's trajectories and save the counts.

    Returns:
        A process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    detail_index = CustomerDetailIndex(registry.get_env_constructor(BENCHMARK_DOMAIN)().tools.db)
    # The first design's runs share their names with the current ones, so they keep a prefix.
    trajectory_paths_by_prefix = {
        "": sorted((harness.RESULTS_DIR / "trajectories").glob("*-full-*.jsonl.gz")),
        "design_v1/": sorted(
            (harness.RESULTS_DIR / "design_v1" / "trajectories").glob("*-full-*.jsonl.gz")
        ),
    }
    try:
        results = [
            audit_trajectory_file(path, detail_index, run_name_prefix)
            for run_name_prefix, paths in trajectory_paths_by_prefix.items()
            for path in paths
        ]
        GUARDRAIL_AUDIT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        GUARDRAIL_AUDIT_RESULTS_PATH.write_text(
            "".join(result.model_dump_json() + "\n" for result in results), encoding="utf-8"
        )
    except (OSError, ValueError, ValidationError) as error:
        logger.error("main | audit failed: %s", error)
        return EXIT_CODE_FAILED
    for result in results:
        logger.info("main | %s", result.model_dump())
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
