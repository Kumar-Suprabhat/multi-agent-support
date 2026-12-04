"""Per-session tool scoping: each session sees only the write tools its intent requires."""

from collections.abc import Collection
from enum import StrEnum

from pydantic import BaseModel


class SupportIntent(StrEnum):
    """What a customer wants done. Triage produces this from Phase 4."""

    LOOKUP = "lookup"
    CANCEL_ORDER = "cancel_order"
    MODIFY_ORDER = "modify_order"
    MODIFY_PROFILE = "modify_profile"
    RETURN_ITEMS = "return_items"
    EXCHANGE_ITEMS = "exchange_items"


WRITE_TOOLS_BY_INTENT: dict[SupportIntent, frozenset[str]] = {
    SupportIntent.LOOKUP: frozenset(),
    SupportIntent.CANCEL_ORDER: frozenset({"cancel_pending_order"}),
    SupportIntent.MODIFY_ORDER: frozenset(
        {
            "modify_pending_order_address",
            "modify_pending_order_items",
            "modify_pending_order_payment",
        }
    ),
    SupportIntent.MODIFY_PROFILE: frozenset({"modify_user_address"}),
    SupportIntent.RETURN_ITEMS: frozenset({"return_delivered_order_items"}),
    SupportIntent.EXCHANGE_ITEMS: frozenset({"exchange_delivered_order_items"}),
}


class RemoteTool(BaseModel):
    """A tool offered by an MCP server."""

    name: str
    description: str
    input_schema: dict
    is_write: bool

    def to_openai_schema(self) -> dict:
        """Return the tool in the format the model provider sends.

        Returns:
            An OpenAI-format function tool schema.
        """
        # The MCP SDK moves "type" to the front in transit. The model reads this JSON as text,
        # so it goes back to where tau2 puts it, keeping requests byte-identical with C0.
        parameters = dict(self.input_schema)
        parameters["type"] = parameters.pop("type", "object")
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


def select_tools_in_scope(
    tools: list[RemoteTool], intents: Collection[SupportIntent] | None
) -> list[RemoteTool]:
    """Filter tools down to what a session's intents require.

    A set rather than one intent, because a quarter of conversations ask for two kinds of change.

    Args:
        tools: Every tool the server offers.
        intents: The session's intents so far, or None for no scoping.

    Returns:
        All non-write tools plus the intents' write tools, or every tool when intents is None.
    """
    if intents is None:
        return list(tools)
    allowed_write_tools = {
        tool_name for intent in intents for tool_name in WRITE_TOOLS_BY_INTENT[intent]
    }
    return [tool for tool in tools if not tool.is_write or tool.name in allowed_write_tools]


def find_intent_for_write_tool(tool_name: str) -> SupportIntent | None:
    """Return the intent a write tool serves, or None for a read or unknown tool.

    Args:
        tool_name: The tool's name.

    Returns:
        The intent, or None.
    """
    return next(
        (intent for intent, tool_names in WRITE_TOOLS_BY_INTENT.items() if tool_name in tool_names),
        None,
    )
