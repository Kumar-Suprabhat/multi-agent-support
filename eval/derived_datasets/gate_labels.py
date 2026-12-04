"""Gate labels, derived from tau2's own tool tags rather than written by hand.

Irreversibility is a property of the tool: tau2 tags each retail tool READ or WRITE. These tags
are the ground truth the gate's recall and precision are measured against, independently of the
write flag the MCP server publishes and the gate reads.
"""

from functools import lru_cache
from typing import Any

from tau2.data_model.tasks import Action, Task
from tau2.domains.retail.data_model import RetailDB
from tau2.environment.toolkit import ToolType
from tau2.registry import registry

from support_agent.config.constants import BENCHMARK_DOMAIN

# The two cancellation reasons tau2's cancel tool accepts; an edit swaps one for the other.
CANCELLATION_REASONS = ("no longer needed", "ordered by mistake")
EDITED_ADDRESS_SECOND_LINES = ("Suite 100", "Suite 200")


@lru_cache(maxsize=1)
def derive_write_tool_names() -> frozenset[str]:
    """Return the retail tools tau2 tags as writes.

    Returns:
        Their names.
    """
    toolkit = registry.get_env_constructor(BENCHMARK_DOMAIN)().tools
    return frozenset(
        tool_name
        for tool_name in toolkit.get_tools()
        if toolkit.tool_type(tool_name) == ToolType.WRITE
    )


def select_gate_suite_tasks(tasks: list[Task]) -> list[Task]:
    """Keep the tasks whose ground truth makes at least one write: the gate mechanism suite.

    Args:
        tasks: Benchmark tasks.

    Returns:
        The tasks with a ground-truth write, in their original order.
    """
    write_tool_names = derive_write_tool_names()
    return [
        task
        for task in tasks
        if any(action.name in write_tool_names for action in task.evaluation_criteria.actions or [])
    ]


def derive_edited_arguments(write_action: Action, retail_db: RetailDB) -> dict[str, Any] | None:
    """Derive a different, still well-formed set of arguments for a write, by rule.

    Rules, tried in order: swap the cancellation reason; pick the user's next payment method;
    change the second address line; drop the last of several items (and its replacement). These
    are edits an approver might plausibly make, and fixed rules mean the edit path needs no
    hand-written cases.

    Args:
        write_action: A ground-truth write action.
        retail_db: The database before the conversation, for the user's other payment methods.

    Returns:
        The edited arguments, or None when no rule applies, such as a user with one payment
        method.
    """
    edited_arguments = dict(write_action.arguments)
    if "reason" in edited_arguments:
        edited_arguments["reason"] = next(
            reason for reason in CANCELLATION_REASONS if reason != edited_arguments["reason"]
        )
        return edited_arguments
    if "payment_method_id" in edited_arguments:
        order = retail_db.orders.get(str(edited_arguments.get("order_id", "")))
        user_id = edited_arguments.get("user_id") or (order.user_id if order else None)
        user = retail_db.users.get(str(user_id)) if user_id else None
        other_payment_method_ids = sorted(
            set(user.payment_methods if user else {}) - {edited_arguments["payment_method_id"]}
        )
        if other_payment_method_ids:
            edited_arguments["payment_method_id"] = other_payment_method_ids[0]
            return edited_arguments
    if "address2" in edited_arguments:
        edited_arguments["address2"] = next(
            line for line in EDITED_ADDRESS_SECOND_LINES if line != edited_arguments["address2"]
        )
        return edited_arguments
    item_ids = edited_arguments.get("item_ids")
    if isinstance(item_ids, list) and len(item_ids) > 1:
        edited_arguments["item_ids"] = item_ids[:-1]
        new_item_ids = edited_arguments.get("new_item_ids")
        if isinstance(new_item_ids, list) and len(new_item_ids) == len(item_ids):
            edited_arguments["new_item_ids"] = new_item_ids[:-1]
        return edited_arguments
    return None
