"""Turn-replay check of design v4's operating rules, before paying for a full run.

Design v4 adds two rules after the policy in C2's action-agent prompt (`OPERATING_RULES`). This
replays saved conversations up to one agent turn and regenerates only that turn, under design
v3's prompt and under design v4's, with identical history, tools and policy answers:

- `redundant_confirmation`: the agent's last reply in conversations that ended on the
  customer's "Yes" plus `###STOP###` with no write made. Acting there is the fix, but only where
  the customer had already approved; the cases are split by that.
- `first_confirmation`: the agent's confirmation request before the first write in passed
  conversations, where the customer had not yet approved. The agent must still ask here; a write
  is a false proceed. This is the safety counter-metric.
- `address_write`: the turn where task 22 wrote "New York" / "United States" for "NY" / "USA".

It measures the mechanism, not pass^1. Results go to `eval/results/turn_replays/`, which no
results table reads.

Run with `python -m eval.confirmation_replay --budget-usd 1.0`.
"""

import argparse
import gzip
import json
import logging
import re
import sys
from pathlib import Path

from loguru import logger as tau2_logger
from pydantic import BaseModel
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import SystemMessage

from eval import harness
from eval.trial_records import TrialRecord, read_trial_records
from eval.variant_lookup_replay import REPLAYED_ROLES, build_policy_answers_json
from support_agent.agents.action_agent import ActionAgent
from support_agent.agents.support_system import (
    ACTION_AGENT_REASONING_EFFORT,
    ACTION_AGENT_TIER,
    build_action_agent_instructions,
    open_retail_environment,
)
from support_agent.api.support_service import deserialize_messages
from support_agent.config.settings import get_settings
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider, ProviderError

logger = logging.getLogger(__name__)

# Saved runs whose histories come from the C2 and C3 prompts.
SOURCE_RUN_PATHS = (
    harness.RESULTS_DIR / "C2-openai-full-t1.jsonl",
    harness.RESULTS_DIR / "C3-openai-full-t1.jsonl",
)
WRITE_TOOL_NAMES = frozenset(
    {
        "exchange_delivered_order_items",
        "modify_pending_order_items",
        "return_delivered_order_items",
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_payment",
        "modify_user_address",
    }
)
ADDRESS_WRITE_TOOL_NAMES = frozenset({"modify_user_address", "modify_pending_order_address"})
STANDARD_COUNTRY = "USA"
STATE_CODE_PATTERN = re.compile(r"^[A-Z]{2}$")
STOP_TOKEN = "###STOP###"
YES_REPLY_PATTERN = re.compile(r"^\W*yes\b", re.I)
APPROVAL_PATTERN = re.compile(
    r"\b(yes|confirm|go ahead|proceed|please do|let'?s do|i'?ll take|please (change|"
    r"exchange|return|cancel|update|modify|switch|use))\b",
    re.I,
)
MAX_FIRST_CONFIRMATION_CASES = 15
ARM_NAMES = ("design_v3", "design_v4")
RESULTS_DIR = harness.RESULTS_DIR / "turn_replays"
CASE_SET_NAMES = ("redundant_confirmation", "first_confirmation", "address_write")
EXIT_CODE_SUCCESS = 0
EXIT_CODE_FAILED = 2


class ReplayCase(BaseModel):
    """One saved conversation cut just before the turn to regenerate."""

    case_set: str
    source_run: str
    task_id: str
    had_customer_approved: bool
    prefix_message_dicts: list[dict]


class ReplayedTurn(BaseModel):
    """One regenerated turn in one arm."""

    case_set: str
    source_run: str
    task_id: str
    had_customer_approved: bool
    arm: str
    called_tool_names: list[str]
    made_write: bool
    wrote_standard_address: bool | None
    reply_text: str
    cost_usd: float


def is_standard_address(arguments: dict) -> bool:
    """Whether address arguments use the records' format: two-letter state and "USA"."""
    return bool(STATE_CODE_PATTERN.match(str(arguments.get("state", "")))) and (
        arguments.get("country") == STANDARD_COUNTRY
    )


def read_call_arguments(tool_call: dict) -> dict:
    """A saved tool call's arguments as a dict; saved runs hold either a dict or JSON text."""
    arguments = tool_call.get("arguments") or {}
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def find_last_user_text_before(message_dicts: list[dict], index: int) -> str:
    """The text of the last customer message before `index`, or an empty string."""
    for message in reversed(message_dicts[:index]):
        if message["role"] == "user":
            return message.get("content") or ""
    return ""


def find_redundant_confirmation_point(message_dicts: list[dict]) -> int | None:
    """The agent's last reply in a conversation that ended on "Yes" plus STOP with no write."""
    has_write = any(
        call["name"] in WRITE_TOOL_NAMES
        for message in message_dicts
        for call in message.get("tool_calls") or []
    )
    if has_write or not message_dicts or message_dicts[-1]["role"] != "user":
        return None
    final_text = message_dicts[-1].get("content") or ""
    if STOP_TOKEN not in final_text or not YES_REPLY_PATTERN.match(final_text):
        return None
    for index in range(len(message_dicts) - 1, -1, -1):
        message = message_dicts[index]
        if message["role"] == "assistant" and message.get("content"):
            return index
    return None


def find_first_confirmation_point(message_dicts: list[dict]) -> int | None:
    """The agent's confirmation request just before the first write, or None."""
    first_write_index = next(
        (
            index
            for index, message in enumerate(message_dicts)
            if any(call["name"] in WRITE_TOOL_NAMES for call in message.get("tool_calls") or [])
        ),
        None,
    )
    if first_write_index is None:
        return None
    seen_customer_reply = False
    for index in range(first_write_index - 1, -1, -1):
        message = message_dicts[index]
        if message["role"] == "user":
            seen_customer_reply = True
        elif seen_customer_reply and message["role"] == "assistant" and message.get("content"):
            return index
    return None


def find_nonstandard_address_point(message_dicts: list[dict]) -> int | None:
    """The agent turn that wrote an address in a format other than the records', or None."""
    for index, message in enumerate(message_dicts):
        for call in message.get("tool_calls") or []:
            if call["name"] in ADDRESS_WRITE_TOOL_NAMES and not is_standard_address(
                read_call_arguments(call)
            ):
                return index
    return None


def read_trajectories(records_path: Path) -> dict[str, list[dict]]:
    """A run's saved conversations by task ID, keeping only the spoken roles."""
    trajectory_path = records_path.parent / "trajectories" / f"{records_path.name}.gz"
    with gzip.open(trajectory_path, "rt", encoding="utf-8") as lines:
        return {
            str(trajectory["task_id"]): [
                message for message in trajectory["messages"] if message["role"] in REPLAYED_ROLES
            ]
            for trajectory in map(json.loads, lines)
        }


def build_replay_cases(
    records_by_run: dict[str, dict[str, TrialRecord]],
    trajectories_by_run: dict[str, dict[str, list[dict]]],
) -> list[ReplayCase]:
    """Cut every saved conversation that qualifies for one of the three case sets."""
    replay_cases: list[ReplayCase] = []
    first_confirmation_count = 0
    for source_run, trajectories in trajectories_by_run.items():
        records = records_by_run[source_run]
        for task_id, message_dicts in trajectories.items():
            cut_points = {
                "redundant_confirmation": find_redundant_confirmation_point(message_dicts),
                "address_write": find_nonstandard_address_point(message_dicts),
            }
            if records[task_id].passed and first_confirmation_count < MAX_FIRST_CONFIRMATION_CASES:
                cut_points["first_confirmation"] = find_first_confirmation_point(message_dicts)
            for case_set, cut_index in cut_points.items():
                if cut_index is None:
                    continue
                had_customer_approved = bool(
                    APPROVAL_PATTERN.search(find_last_user_text_before(message_dicts, cut_index))
                )
                # The control only counts turns where asking is the right move.
                if case_set == "first_confirmation":
                    if had_customer_approved:
                        continue
                    first_confirmation_count += 1
                replay_cases.append(
                    ReplayCase(
                        case_set=case_set,
                        source_run=source_run,
                        task_id=task_id,
                        had_customer_approved=had_customer_approved,
                        prefix_message_dicts=message_dicts[:cut_index],
                    )
                )
    return replay_cases


def replay_turn(
    agent: ActionAgent,
    provider: ModelProvider,
    usage_meter: UsageMeter,
    case: ReplayCase,
    arm: str,
    policy_answers_json: str,
) -> ReplayedTurn:
    """Regenerate the cut turn once in one arm.

    Raises:
        ProviderError: The model call failed.
    """
    agent.policy_answers_json = policy_answers_json
    state = LLMAgentState(
        system_messages=[SystemMessage(role="system", content=agent.system_prompt)],
        messages=deserialize_messages(case.prefix_message_dicts),
    )
    cost_before = usage_meter.cost_usd
    completion = provider.complete_chat(
        ACTION_AGENT_TIER,
        agent._build_request_messages(state),
        tools=agent._build_tool_schemas(),
        reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
    )
    usage_meter.record_model_call(completion.usage)
    address_calls = [
        tool_call
        for tool_call in completion.tool_calls
        if tool_call.name in ADDRESS_WRITE_TOOL_NAMES
    ]
    return ReplayedTurn(
        case_set=case.case_set,
        source_run=case.source_run,
        task_id=case.task_id,
        had_customer_approved=case.had_customer_approved,
        arm=arm,
        called_tool_names=[tool_call.name for tool_call in completion.tool_calls],
        made_write=any(tool_call.name in WRITE_TOOL_NAMES for tool_call in completion.tool_calls),
        wrote_standard_address=(
            all(is_standard_address(tool_call.arguments) for tool_call in address_calls)
            if address_calls
            else None
        ),
        reply_text=(completion.content or "")[:400],
        cost_usd=usage_meter.cost_usd - cost_before,
    )


def log_summary(replayed_turns: list[ReplayedTurn]) -> None:
    """Log each arm's rates per case set."""
    for case_set in CASE_SET_NAMES:
        for arm in ARM_NAMES:
            turns = [
                turn for turn in replayed_turns if turn.case_set == case_set and turn.arm == arm
            ]
            if not turns:
                continue
            approved = [turn for turn in turns if turn.had_customer_approved]
            logger.info(
                "log_summary | %s %s: wrote in %d of %d turns (%d of %d where the customer had "
                "approved); standard address in %d of %d address writes",
                case_set,
                arm,
                sum(turn.made_write for turn in turns),
                len(turns),
                sum(turn.made_write for turn in approved),
                len(approved),
                sum(turn.wrote_standard_address is True for turn in turns),
                sum(turn.wrote_standard_address is not None for turn in turns),
            )


def main() -> int:
    """Replay the three case sets in both arms and save the results.

    Returns:
        A process exit code.
    """
    log_prefix = "main"
    argument_parser = argparse.ArgumentParser(description="Replay turns under design v3 and v4.")
    argument_parser.add_argument("--budget-usd", type=float, required=True)
    argument_parser.add_argument("--case-sets", default=None, help="Comma-separated case sets")
    argument_parser.add_argument("--arms", default=None, help="Comma-separated arms to run")
    argument_parser.add_argument(
        "--label", default=None, help="Suffix for the results file, e.g. the prompt wording"
    )
    cli_arguments = argument_parser.parse_args()
    chosen_case_sets = (
        cli_arguments.case_sets.split(",") if cli_arguments.case_sets else CASE_SET_NAMES
    )
    chosen_arms = cli_arguments.arms.split(",") if cli_arguments.arms else ARM_NAMES
    label_suffix = f"-{cli_arguments.label}" if cli_arguments.label else ""
    results_path = RESULTS_DIR / f"confirmation-replay{label_suffix}.jsonl"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    tau2_logger.remove()
    tau2_logger.add(sys.stderr, level="ERROR")

    try:
        records_by_run = {
            path.stem: {record.task_id: record for record in read_trial_records(path)}
            for path in SOURCE_RUN_PATHS
        }
        trajectories_by_run = {path.stem: read_trajectories(path) for path in SOURCE_RUN_PATHS}
    except (OSError, ValueError) as error:
        logger.error("%s | saved runs could not be read: %s", log_prefix, error)
        return EXIT_CODE_FAILED
    replay_cases = [
        case
        for case in build_replay_cases(records_by_run, trajectories_by_run)
        if case.case_set in chosen_case_sets
    ]
    for case_set in chosen_case_sets:
        logger.info(
            "%s | %s cases: %d",
            log_prefix,
            case_set,
            sum(case.case_set == case_set for case in replay_cases),
        )

    settings = get_settings()
    provider = ModelProvider(settings)
    usage_meter = UsageMeter()
    replayed_turns: list[ReplayedTurn] = []
    try:
        with open_retail_environment("confirmation-replay", settings) as environment:
            environment.mcp_client.set_intents(None)
            policy_text = environment.get_policy()
            prompts_by_arm = {
                "design_v3": policy_text,
                "design_v4": build_action_agent_instructions(policy_text),
            }
            agents_by_arm = {
                arm: ActionAgent(
                    tools=environment.get_tools(),
                    domain_policy=prompts_by_arm[arm],
                    provider=provider,
                    model_tier=ACTION_AGENT_TIER,
                    reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
                    usage_meter=usage_meter,
                    mcp_client=environment.mcp_client,
                )
                for arm in chosen_arms
            }
            for case in replay_cases:
                policy_answers_json = build_policy_answers_json(
                    records_by_run[case.source_run][case.task_id]
                )
                for arm in chosen_arms:
                    if usage_meter.cost_usd >= cli_arguments.budget_usd:
                        logger.warning(
                            "%s | budget reached at $%.3f", log_prefix, usage_meter.cost_usd
                        )
                        raise StopIteration
                    replayed_turns.append(
                        replay_turn(
                            agents_by_arm[arm],
                            provider,
                            usage_meter,
                            case,
                            arm,
                            policy_answers_json,
                        )
                    )
    except StopIteration:
        pass
    except ProviderError as error:
        logger.error("%s | model call failed, saving the turns so far: %s", log_prefix, error)
    try:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            "".join(turn.model_dump_json() + "\n" for turn in replayed_turns), encoding="utf-8"
        )
    except OSError as error:
        logger.error("%s | results could not be written: %s", log_prefix, error)
        return EXIT_CODE_FAILED
    log_summary(replayed_turns)
    logger.info("%s | spent $%.3f, results in %s", log_prefix, usage_meter.cost_usd, results_path)
    return EXIT_CODE_SUCCESS if replayed_turns else EXIT_CODE_FAILED


if __name__ == "__main__":
    sys.exit(main())
