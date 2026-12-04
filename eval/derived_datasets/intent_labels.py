"""Intent labels derived mechanically from each task's ground-truth writes.

The spec says the first ground-truth action gives the intent, but for most tasks that is a user
lookup, which names no intent, so the writes are used instead.
"""

from tau2.data_model.tasks import Task

from support_agent.mcp_client.tool_scoping import SupportIntent, find_intent_for_write_tool


def derive_expected_intents(task: Task) -> list[SupportIntent]:
    """List the intents a task's ground-truth writes serve, in the order they first appear.

    Args:
        task: The benchmark task.

    Returns:
        The intents, or `[LOOKUP]` for the tasks whose ground truth makes no write.
    """
    write_intents = [
        find_intent_for_write_tool(action.name) for action in task.evaluation_criteria.actions or []
    ]
    ordered_intents = list(dict.fromkeys(intent for intent in write_intents if intent is not None))
    return ordered_intents or [SupportIntent.LOOKUP]
