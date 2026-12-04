"""Turn-replay check: does design v3's prompt make C2's agent look up product variants?

In C2 v2, the action agent skipped `get_product_details` in 23 of 61 item-change conversations
and passed 1 of them. Design v3 adds the policy's Domain basic section to its prompt. Rather than
pay for a full run to test that, this replays each of those 23 saved conversations up to the
agent's first reply after it saw the order, and regenerates only that one turn, twice: with
design v2's prompt as a control, and with design v3's. History, tools and policy answers are
identical in both arms, so a difference in lookups is the prompt's, not resampling.

It measures the mechanism, not pass^1. Results go to `eval/results/turn_replays/`, which no
results table reads.

Run with `python -m eval.variant_lookup_replay --budget-usd 1.5`.
"""

import argparse
import gzip
import json
import logging
import re
import sys

from loguru import logger as tau2_logger
from pydantic import BaseModel
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import SystemMessage

from eval import harness
from eval.trial_records import read_trial_records
from support_agent.agents.action_agent import (
    SUPERVISED_POLICY_INSTRUCTIONS,
    ActionAgent,
    build_instructions_with_general_rules,
)
from support_agent.agents.support_system import (
    ACTION_AGENT_REASONING_EFFORT,
    ACTION_AGENT_TIER,
    open_retail_environment,
)
from support_agent.api.support_service import deserialize_messages
from support_agent.config.settings import get_settings
from support_agent.observability.cost import UsageMeter
from support_agent.providers import ModelProvider, ProviderError
from support_agent.retrieval.policy_clauses import (
    ALWAYS_APPLICABLE_SECTIONS,
    DESIGN_V2_ALWAYS_APPLICABLE_SECTIONS,
    extract_always_applicable_rules,
)

logger = logging.getLogger(__name__)

SOURCE_RUN_STEM = "C2-openai-full-t1"
ITEM_CHANGE_TOOL_NAMES = frozenset({"exchange_delivered_order_items", "modify_pending_order_items"})
VARIANT_LOOKUP_TOOL_NAME = "get_product_details"
REPLAYED_ROLES = frozenset({"user", "assistant", "tool"})
REPLAY_RESULTS_DIR = harness.RESULTS_DIR / "turn_replays"
ITEM_ID_REQUEST_PATTERN = re.compile(
    r"((provide|send|need|tell me)[^.]{0,60}(new |replacement |exact |specific )*item id)|"
    r"((can.?t|cannot|unable to)[^.]{0,80}(look up|determine|find|choose)[^.]{0,60}"
    r"(item|replacement|variant))",
    re.I,
)
# first_reply: the agent's first reply after seeing the order (too early in most conversations,
# where it is rightly asking which item). item_id_request: the turn where it asked the customer
# for an item ID instead of looking variants up, the failure itself.
REPLAY_POINT_FINDERS = {
    "first_reply": "find_replay_point",
    "item_id_request": "find_item_id_request",
}
EXIT_CODE_SUCCESS = 0
EXIT_CODE_FAILED = 2


class ReplayedTurn(BaseModel):
    """One regenerated turn in one arm."""

    task_id: str
    arm: str
    called_tool_names: list[str]
    looked_up_variants: bool
    reply_text: str
    cost_usd: float


def find_item_id_request(message_dicts: list[dict]) -> int | None:
    """Index of the agent's first reply asking the customer for an item ID, or None.

    This is the failure turn itself: the agent should have looked the variants up instead.
    """
    for index, message in enumerate(message_dicts):
        if (
            message["role"] == "assistant"
            and not message.get("tool_calls")
            and ITEM_ID_REQUEST_PATTERN.search(message.get("content") or "")
        ):
            return index
    return None


def find_replay_point(message_dicts: list[dict]) -> int | None:
    """Index of the agent's first reply after it received an order's details, or None."""
    tool_names_by_call_id = {
        call["id"]: call["name"]
        for message in message_dicts
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or []
    }
    has_seen_order = False
    for index, message in enumerate(message_dicts):
        if (
            message["role"] == "tool"
            and tool_names_by_call_id.get(message.get("id")) == "get_order_details"
        ):
            has_seen_order = True
        elif (
            has_seen_order
            and message["role"] == "assistant"
            and message.get("content")
            and not message.get("tool_calls")
        ):
            return index
    return None


def build_policy_answers_json(record) -> str:  # noqa: ANN001 - a TrialRecord
    """The conversation's policy answers, in the shape C2 gives its action agent."""
    return json.dumps(
        [
            {
                "question": consultation.question,
                "answer": {
                    "answer": consultation.answer,
                    "citations": [
                        {"clause_id": clause_id} for clause_id in consultation.cited_clause_ids
                    ],
                    "confidence": consultation.confidence,
                    "is_abstention": consultation.is_abstention,
                },
            }
            for consultation in record.knowledge_consultations
        ]
    )


def main() -> int:
    """Replay the skipped-lookup turns in both arms and save the results.

    Returns:
        A process exit code.
    """
    argument_parser = argparse.ArgumentParser(description="Replay C2's skipped variant lookups.")
    argument_parser.add_argument("--budget-usd", type=float, required=True)
    argument_parser.add_argument(
        "--replay-point", choices=sorted(REPLAY_POINT_FINDERS), default="item_id_request"
    )
    argument_parser.add_argument("--arms", default=None, help="Comma-separated arms to run")
    cli_arguments = argument_parser.parse_args()
    find_point = globals()[REPLAY_POINT_FINDERS[cli_arguments.replay_point]]
    arms_suffix = f"-{cli_arguments.arms.replace(',', '+')}" if cli_arguments.arms else ""
    results_path = (
        REPLAY_RESULTS_DIR
        / f"variant-lookup-replay-{cli_arguments.replay_point}{arms_suffix}.jsonl"
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    tau2_logger.remove()
    tau2_logger.add(sys.stderr, level="ERROR")

    settings = get_settings()
    tasks = {str(task.id): task for task in harness.select_tasks(None, settings.eval_seed)}
    records = {
        record.task_id: record
        for record in read_trial_records(harness.RESULTS_DIR / f"{SOURCE_RUN_STEM}.jsonl")
    }
    with gzip.open(
        harness.RESULTS_DIR / "trajectories" / f"{SOURCE_RUN_STEM}.jsonl.gz", "rt", encoding="utf-8"
    ) as lines:
        trajectories = {
            str(json.loads(line)["task_id"]): json.loads(line)["messages"] for line in lines
        }

    replay_cases = []
    for task_id, message_dicts in trajectories.items():
        task_actions = tasks[task_id].evaluation_criteria.actions or []
        called = {
            call["name"]
            for message in message_dicts
            if message["role"] == "assistant"
            for call in message.get("tool_calls") or []
        }
        if (
            not any(action.name in ITEM_CHANGE_TOOL_NAMES for action in task_actions)
            or VARIANT_LOOKUP_TOOL_NAME in called
        ):
            continue
        spoken = [message for message in message_dicts if message["role"] in REPLAYED_ROLES]
        replay_index = find_point(spoken)
        if replay_index is None:
            logger.info("main | no replay point task=%s", task_id)
            continue
        replay_cases.append((task_id, deserialize_messages(spoken[:replay_index])))
    logger.info("main | conversations to replay: %d", len(replay_cases))

    provider = ModelProvider(settings)
    usage_meter = UsageMeter()
    policy_text = None
    replayed_turns: list[ReplayedTurn] = []
    try:
        with open_retail_environment("variant-lookup-replay", settings) as environment:
            environment.mcp_client.set_intents(None)
            policy_text = environment.get_policy()
            policy_text_by_arm = {
                "design_v2_control": extract_always_applicable_rules(
                    policy_text, DESIGN_V2_ALWAYS_APPLICABLE_SECTIONS
                ),
                "design_v3_domain_basic": extract_always_applicable_rules(
                    policy_text, ALWAYS_APPLICABLE_SECTIONS
                ),
                # C0's content: the whole policy, procedures included.
                "whole_policy": policy_text,
            }
            agents_by_arm = {
                arm: ActionAgent(
                    tools=environment.get_tools(),
                    domain_policy=build_instructions_with_general_rules(
                        SUPERVISED_POLICY_INSTRUCTIONS, arm_policy_text
                    ),
                    provider=provider,
                    model_tier=ACTION_AGENT_TIER,
                    reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
                    usage_meter=usage_meter,
                    mcp_client=environment.mcp_client,
                )
                for arm, arm_policy_text in policy_text_by_arm.items()
            }
            # C0's exact prompt: the whole policy with no C2 wrapper and no policy answers. If it
            # looks up where the whole-policy arm does not, the wrapper is the cause; if it also
            # does not, the inherited conversation history is.
            agents_by_arm["c0_prompt_no_wrapper"] = ActionAgent(
                tools=environment.get_tools(),
                domain_policy=policy_text,
                provider=provider,
                model_tier=ACTION_AGENT_TIER,
                reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
                usage_meter=usage_meter,
                mcp_client=environment.mcp_client,
            )
            # The same, but with the policy answers: separates the wrapper's wording from the
            # knowledge agent's answers as the cause.
            agents_by_arm["c0_prompt_with_answers"] = ActionAgent(
                tools=environment.get_tools(),
                domain_policy=policy_text,
                provider=provider,
                model_tier=ACTION_AGENT_TIER,
                reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
                usage_meter=usage_meter,
                mcp_client=environment.mcp_client,
            )
            if cli_arguments.arms:
                agents_by_arm = {
                    arm: agent
                    for arm, agent in agents_by_arm.items()
                    if arm in cli_arguments.arms.split(",")
                }
            for task_id, prefix_messages in replay_cases:
                for arm, agent in agents_by_arm.items():
                    if usage_meter.cost_usd >= cli_arguments.budget_usd:
                        logger.warning("main | budget reached at $%.3f", usage_meter.cost_usd)
                        raise StopIteration
                    agent.policy_answers_json = (
                        None
                        if arm == "c0_prompt_no_wrapper"
                        else build_policy_answers_json(records[task_id])
                    )
                    state = LLMAgentState(
                        system_messages=[SystemMessage(role="system", content=agent.system_prompt)],
                        messages=list(prefix_messages),
                    )
                    cost_before = usage_meter.cost_usd
                    completion = provider.complete_chat(
                        ACTION_AGENT_TIER,
                        agent._build_request_messages(state),
                        tools=agent._build_tool_schemas(),
                        reasoning_effort=ACTION_AGENT_REASONING_EFFORT,
                    )
                    usage_meter.record_model_call(completion.usage)
                    called_tool_names = [tool_call.name for tool_call in completion.tool_calls]
                    replayed_turns.append(
                        ReplayedTurn(
                            task_id=task_id,
                            arm=arm,
                            called_tool_names=called_tool_names,
                            looked_up_variants=VARIANT_LOOKUP_TOOL_NAME in called_tool_names,
                            reply_text=(completion.content or "")[:400],
                            cost_usd=usage_meter.cost_usd - cost_before,
                        )
                    )
    except StopIteration:
        pass
    except ProviderError as error:
        logger.error("main | model call failed: %s", error)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        "".join(turn.model_dump_json() + "\n" for turn in replayed_turns), encoding="utf-8"
    )
    for arm in sorted({turn.arm for turn in replayed_turns}):
        arm_turns = [turn for turn in replayed_turns if turn.arm == arm]
        lookups = sum(turn.looked_up_variants for turn in arm_turns)
        any_tool = sum(bool(turn.called_tool_names) for turn in arm_turns)
        logger.info(
            "main | %s: looked up variants in %d of %d turns; called any tool in %d",
            arm,
            lookups,
            len(arm_turns),
            any_tool,
        )
    logger.info("main | spent $%.3f", usage_meter.cost_usd)
    return EXIT_CODE_SUCCESS if replayed_turns else EXIT_CODE_FAILED


if __name__ == "__main__":
    sys.exit(main())
