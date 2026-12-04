"""mcp-support-agent: the whole support system exposed as MCP tools, for any MCP client.

Claude Desktop, Cursor or another agent can hand a customer request to the supervisor graph and
act as the approver at its gate. The server is a thin client of the support API, as the UI is:
it holds no business logic, and every turn runs in the API's service.

The API must run with `GATE_MODE=blocking`, so a write waits for `decide_pending_action`.
Before sending a customer message, the server checks this and refuses on `auto`, where the
service would approve every write itself and the caller would never be asked.
"""

import json
import logging
from typing import Any, Literal

import anyio
import mcp_types as types
from mcp.server import Server
from pydantic import BaseModel, Field, ValidationError

from support_agent.api_client import PendingAction, SupportApiClient, SupportApiError, TurnEvent
from support_agent.mcp_servers.tool_results import build_text_tool_result

logger = logging.getLogger(__name__)

SERVER_NAME = "mcp-support-agent"
RESOLVE_SUPPORT_REQUEST_TOOL_NAME = "resolve_support_request"
DECIDE_PENDING_ACTION_TOOL_NAME = "decide_pending_action"
CHECK_ORDER_STATUS_TOOL_NAME = "check_order_status"
AWAITING_APPROVAL_STATUS = "awaiting_approval"
REQUIRED_GATE_MODE = "blocking"
# The agent authenticates the customer itself, as the store's policy requires, so a status
# check is phrased as a customer request rather than read from the database directly.
ORDER_STATUS_REQUEST_TEMPLATE = (
    "My email is {customer_email}. What is the status of order {order_id}?"
)


class GateNotBlockingError(Exception):
    """The API approves writes itself, so a customer message could change an order unasked."""


class ResolveSupportRequestArguments(BaseModel):
    """Arguments of resolve_support_request."""

    message: str = Field(min_length=1, description="The customer's message, in their words.")
    thread_id: str | None = Field(
        default=None,
        description="Continue this conversation. Leave out to start a new one.",
    )


class DecidePendingActionArguments(BaseModel):
    """Arguments of decide_pending_action."""

    thread_id: str = Field(min_length=1, description="The conversation with a pending action.")
    verdict: Literal["approve", "reject", "edit"] = Field(
        description="approve runs the action, reject stops it, edit runs it with new arguments."
    )
    reason: str = Field(default="", description="Why. The agent is told it on a rejection.")
    edited_arguments: dict[str, Any] | None = Field(
        default=None, description="For edit only: the full arguments to run instead."
    )


class CheckOrderStatusArguments(BaseModel):
    """Arguments of check_order_status."""

    order_id: str = Field(min_length=1, description='The order ID, e.g. "#W2378156".')
    # A loose shape check only: the agent looks the email up, which is the real validation.
    customer_email: str = Field(
        pattern=r"^[^@\s]+@[^@\s]+$", description="The email the customer's account uses."
    )


class SupportTurnResult(BaseModel):
    """What one turn of the support system did, returned to the calling MCP client."""

    thread_id: str
    status: str
    assistant_replies: list[str] = Field(default_factory=list)
    executed_tool_names: list[str] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    error_messages: list[str] = Field(default_factory=list)
    next_step: str


def build_tool_definitions() -> list[types.Tool]:
    """Describe the server's tools.

    Returns:
        The MCP tool definitions.
    """
    return [
        types.Tool(
            name=RESOLVE_SUPPORT_REQUEST_TOOL_NAME,
            description=(
                "Hand a retail customer's message to the multi-agent support system and return "
                "its reply. Changes to orders are never made by this call: they stop at an "
                "approval gate and are returned as pending_action, for decide_pending_action."
            ),
            input_schema=ResolveSupportRequestArguments.model_json_schema(),
            annotations=types.ToolAnnotations(read_only_hint=False, destructive_hint=False),
        ),
        types.Tool(
            name=DECIDE_PENDING_ACTION_TOOL_NAME,
            description=(
                "Approve, reject or edit the order change the support system is waiting on. "
                "Approving runs it against the store's database; show it to the user first."
            ),
            input_schema=DecidePendingActionArguments.model_json_schema(),
            annotations=types.ToolAnnotations(read_only_hint=False, destructive_hint=True),
        ),
        types.Tool(
            name=CHECK_ORDER_STATUS_TOOL_NAME,
            description=(
                "Ask the support system for an order's status, as the customer who placed it. "
                "The system checks the email against the order before answering."
            ),
            input_schema=CheckOrderStatusArguments.model_json_schema(),
            annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False),
        ),
    ]


def summarize_turn(
    api_client: SupportApiClient, thread_id: str, events: list[TurnEvent]
) -> SupportTurnResult:
    """Combine a turn's events with the thread's state into one result.

    Args:
        api_client: The API client, to read the thread after the turn.
        thread_id: The conversation.
        events: The turn's streamed events.

    Returns:
        The result for the MCP client.

    Raises:
        SupportApiError: The thread could not be read.
    """
    thread = api_client.read_thread(thread_id)
    error_messages = [
        str(event.data.get("message", "")) for event in events if event.event_type == "error"
    ]
    if thread.status == AWAITING_APPROVAL_STATUS and thread.pending_approval is not None:
        next_step = (
            f"The system wants to run {thread.pending_approval.tool_name}. Show the user the "
            "action and its arguments, then call decide_pending_action with their decision."
        )
    elif error_messages:
        next_step = "The turn failed; the error is in error_messages. The thread can continue."
    else:
        next_step = "Pass the reply to the user; continue with resolve_support_request."
    return SupportTurnResult(
        thread_id=thread_id,
        status=thread.status,
        assistant_replies=[
            str(event.data.get("content", ""))
            for event in events
            if event.event_type == "assistant_message"
        ],
        executed_tool_names=[
            str(event.data.get("name", "")) for event in events if event.event_type == "tool_call"
        ],
        pending_action=thread.pending_approval,
        error_messages=error_messages,
        next_step=next_step,
    )


def _require_blocking_gate(api_client: SupportApiClient) -> None:
    """Refuse to send a customer message unless writes will wait for the caller.

    Raises:
        GateNotBlockingError: The API runs in another gate mode.
        SupportApiError: The API could not be asked.
    """
    gate_mode = api_client.read_gate_mode()
    if gate_mode != REQUIRED_GATE_MODE:
        raise GateNotBlockingError(
            f"The support API runs with GATE_MODE={gate_mode}, so it would run order changes "
            f"without asking you. Restart it with GATE_MODE={REQUIRED_GATE_MODE}."
        )


def _run_tool(
    api_client: SupportApiClient, tool_name: str, arguments: dict[str, Any]
) -> SupportTurnResult | None:
    """Run one tool against the API; None for an unknown tool name."""
    if tool_name == RESOLVE_SUPPORT_REQUEST_TOOL_NAME:
        request_arguments = ResolveSupportRequestArguments.model_validate(arguments)
        _require_blocking_gate(api_client)
        thread_id = request_arguments.thread_id or api_client.create_thread()
        events = api_client.send_customer_message(thread_id, request_arguments.message)
        return summarize_turn(api_client, thread_id, events)
    if tool_name == DECIDE_PENDING_ACTION_TOOL_NAME:
        decision_arguments = DecidePendingActionArguments.model_validate(arguments)
        events = api_client.decide_pending_action(
            decision_arguments.thread_id,
            decision_arguments.verdict,
            decision_arguments.reason,
            decision_arguments.edited_arguments,
        )
        return summarize_turn(api_client, decision_arguments.thread_id, events)
    if tool_name == CHECK_ORDER_STATUS_TOOL_NAME:
        status_arguments = CheckOrderStatusArguments.model_validate(arguments)
        _require_blocking_gate(api_client)
        thread_id = api_client.create_thread()
        events = api_client.send_customer_message(
            thread_id,
            ORDER_STATUS_REQUEST_TEMPLATE.format(
                customer_email=status_arguments.customer_email,
                order_id=status_arguments.order_id,
            ),
        )
        return summarize_turn(api_client, thread_id, events)
    return None


def execute_tool(
    api_client: SupportApiClient, tool_name: str, arguments: dict[str, Any]
) -> types.CallToolResult:
    """Validate and run one tool. Never raises: this is the server's call boundary.

    Args:
        api_client: The support API client.
        tool_name: The tool called.
        arguments: Its arguments.

    Returns:
        A `SupportTurnResult` as JSON, or an error result.
    """
    log_prefix = "execute_tool"
    try:
        turn_result = _run_tool(api_client, tool_name, arguments)
    except ValidationError as error:
        logger.warning("%s | rejected tool=%s errors=%s", log_prefix, tool_name, error.errors())
        return build_text_tool_result(f"Invalid arguments for {tool_name}: {error}", is_error=True)
    except GateNotBlockingError as error:
        logger.error("%s | refused tool=%s: %s", log_prefix, tool_name, error)
        return build_text_tool_result(str(error), is_error=True)
    except SupportApiError as error:
        logger.error("%s | tool=%s failed: %s", log_prefix, tool_name, error)
        return build_text_tool_result(f"The support system is unavailable: {error}", is_error=True)
    if turn_result is None:
        return build_text_tool_result(f"Unknown tool {tool_name}", is_error=True)
    logger.info(
        "%s | tool=%s thread_id=%s status=%s",
        log_prefix,
        tool_name,
        turn_result.thread_id,
        turn_result.status,
    )
    return build_text_tool_result(
        json.dumps(turn_result.model_dump(mode="json"), indent=2),
        is_error=bool(turn_result.error_messages),
    )


def build_support_agent_server(api_client: SupportApiClient) -> Server:
    """Build the MCP server over a client of the support API.

    Args:
        api_client: The API client.

    Returns:
        A server ready to run over any MCP transport.
    """

    async def handle_list_tools(
        _context: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        """Return the server's tools."""
        return types.ListToolsResult(tools=build_tool_definitions())

    async def handle_call_tool(
        _context: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        """Run one tool. The SDK's middleware traces it, joined to the caller's trace."""
        # A turn can take a minute of model calls; a worker thread keeps the protocol's event
        # loop free meanwhile.
        return await anyio.to_thread.run_sync(
            execute_tool, api_client, params.name, params.arguments or {}
        )

    return Server(SERVER_NAME, on_list_tools=handle_list_tools, on_call_tool=handle_call_tool)
