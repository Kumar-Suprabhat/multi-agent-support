"""A synchronous MCP client for one session, applying per-session tool scoping.

The MCP SDK is async and tau2's orchestrator is synchronous, so the connection lives on its
own event loop in a background thread and each call waits for the result there.

That thread does not share the caller's trace context, so each call carries it across. The SDK
then puts the trace in the request's `_meta` (W3C `traceparent`), and its server middleware
reads it back, so a tool call's client and server spans join the conversation's trace even
when the server is another process.
"""

import asyncio
import contextvars
import logging
import threading
from types import TracebackType
from typing import Any, Self

import mcp_types as types
from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server import Server
from opentelemetry import context as trace_context
from pydantic import BaseModel
from tau2.environment.toolkit import ToolType

from support_agent.mcp_client.tool_scoping import (
    RemoteTool,
    SupportIntent,
    select_tools_in_scope,
)
from support_agent.mcp_servers.retail_tools.server import TOOL_TYPE_META_KEY

logger = logging.getLogger(__name__)


class McpClientError(Exception):
    """The MCP connection failed, as opposed to a tool reporting an error."""


class ToolCallOutcome(BaseModel):
    """What a tool call returned."""

    text: str
    is_error: bool


class ScopedMcpClient:
    """Connects to one MCP server for the length of a session.

    Args:
        server: An in-process server, a streamable HTTP URL, or stdio launch parameters.
        call_timeout_seconds: How long to wait for connecting and for each call.
        thread_id: Conversation ID for log lines.
        intents: The session's intents, or None for no scoping.
    """

    def __init__(
        self,
        server: Server | str | StdioServerParameters,
        call_timeout_seconds: float,
        thread_id: str = "",
        intents: frozenset[SupportIntent] | None = None,
    ) -> None:
        self._server = server
        self._call_timeout_seconds = call_timeout_seconds
        self._thread_id = thread_id
        self._intents = intents
        self._tools: list[RemoteTool] = []
        self._client: Client | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._stop_requested: asyncio.Event | None = None
        self._connection_ready = threading.Event()
        self._connection_error: BaseException | None = None
        # Started in the creator's context, so connecting is traced inside its conversation.
        self._connection_thread = threading.Thread(
            target=contextvars.copy_context().run, args=(self._run_connection,), daemon=True
        )

    @property
    def thread_id(self) -> str:
        """The conversation ID, for log lines."""
        return self._thread_id

    def __enter__(self) -> Self:
        """Connect and fetch the server's tools.

        Returns:
            This client.

        Raises:
            McpClientError: The connection could not be established in time.
        """
        self._connection_thread.start()
        if not self._connection_ready.wait(self._call_timeout_seconds):
            raise McpClientError("Timed out connecting to the MCP server")
        if self._connection_error is not None:
            raise McpClientError(
                f"Could not connect to the MCP server: {self._connection_error}"
            ) from self._connection_error
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the connection and stop its thread."""
        log_prefix = "ScopedMcpClient.__exit__"
        if self._event_loop is not None and self._stop_requested is not None:
            self._event_loop.call_soon_threadsafe(self._stop_requested.set)
        self._connection_thread.join(self._call_timeout_seconds)
        if self._connection_thread.is_alive():
            logger.warning(
                "%s | connection did not close thread_id=%s", log_prefix, self._thread_id
            )

    def set_intents(self, intents: frozenset[SupportIntent] | None) -> None:
        """Change the session's scope; triage calls this after each customer message.

        Args:
            intents: The intents now in scope, or None for no scoping.
        """
        self._intents = intents

    def is_tool_blocked_by_scope(self, tool_name: str) -> bool:
        """Return whether the server offers a tool that this session's scope excludes.

        Args:
            tool_name: The tool's name.

        Returns:
            True for a known tool outside the scope. Unknown tools are left to the server.
        """
        names_in_scope = {tool.name for tool in select_tools_in_scope(self._tools, self._intents)}
        known_names = {tool.name for tool in self._tools}
        return tool_name in known_names and tool_name not in names_in_scope

    def list_all_tools(self) -> list[RemoteTool]:
        """Return every tool the server offers, whatever the scope.

        Returns:
            The server's tools, in its order.
        """
        return list(self._tools)

    def list_tools_in_scope(self) -> list[RemoteTool]:
        """Return the tools this session may use, and log them so traces show the scope.

        Returns:
            The tools in scope, in the server's order.
        """
        tools_in_scope = select_tools_in_scope(self._tools, self._intents)
        logger.info(
            "ScopedMcpClient.list_tools_in_scope | thread_id=%s intents=%s tools=%s",
            self._thread_id,
            sorted(self._intents) if self._intents is not None else None,
            [tool.name for tool in tools_in_scope],
        )
        return tools_in_scope

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallOutcome:
        """Call a tool, refusing one that the server offers but this session's scope excludes.

        Args:
            tool_name: The tool to call.
            arguments: Its arguments.

        Returns:
            The tool's text output, and whether it reported an error.

        Raises:
            McpClientError: The call could not be completed.
        """
        log_prefix = "ScopedMcpClient.call_tool"
        if self.is_tool_blocked_by_scope(tool_name):
            logger.warning(
                "%s | blocked by scope thread_id=%s intents=%s tool=%s",
                log_prefix,
                self._thread_id,
                self._intents,
                tool_name,
            )
            return ToolCallOutcome(
                text=f"Tool '{tool_name}' is not available for this request.", is_error=True
            )
        if self._client is None or self._event_loop is None:
            raise McpClientError("The MCP client is not connected")
        pending_call = asyncio.run_coroutine_threadsafe(
            self._call_tool_in_trace_context(trace_context.get_current(), tool_name, arguments),
            self._event_loop,
        )
        try:
            result = pending_call.result(self._call_timeout_seconds)
        except Exception as error:  # noqa: BLE001 - any transport failure means the same to callers
            logger.error(
                "%s | call failed thread_id=%s tool=%s: %s",
                log_prefix,
                self._thread_id,
                tool_name,
                error,
            )
            raise McpClientError(f"Call to {tool_name} failed: {error}") from error
        return ToolCallOutcome(text=_read_result_text(result), is_error=result.is_error)

    async def _call_tool_in_trace_context(
        self, caller_trace_context: trace_context.Context, tool_name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """Make the call under the caller's trace context, which this loop's thread lacks."""
        context_token = trace_context.attach(caller_trace_context)
        try:
            return await self._client.call_tool(tool_name, arguments)
        finally:
            trace_context.detach(context_token)

    def _run_connection(self) -> None:
        """Run the connection on this thread's own event loop until asked to stop."""
        try:
            asyncio.run(self._hold_connection())
        except BaseException as error:  # noqa: BLE001 - reported to the waiting caller below
            logger.error(
                "ScopedMcpClient._run_connection | connection ended thread_id=%s: %s",
                self._thread_id,
                error,
            )
            self._connection_error = error
            self._connection_ready.set()

    async def _hold_connection(self) -> None:
        """Open the connection and keep it open; the SDK needs one task to open and close it."""
        self._event_loop = asyncio.get_running_loop()
        self._stop_requested = asyncio.Event()
        async with Client(self._server) as client:
            listed_tools = await client.list_tools()
            self._tools = [_to_remote_tool(tool) for tool in listed_tools.tools]
            self._client = client
            self._connection_ready.set()
            await self._stop_requested.wait()


def _to_remote_tool(tool: types.Tool) -> RemoteTool:
    """Convert an MCP tool, reading the write flag from its metadata."""
    tool_metadata = tool.meta or {}
    return RemoteTool(
        name=tool.name,
        description=tool.description or "",
        input_schema=tool.input_schema,
        is_write=tool_metadata.get(TOOL_TYPE_META_KEY) == ToolType.WRITE.value,
    )


def _read_result_text(result: types.CallToolResult) -> str:
    """Join the text blocks of a tool result."""
    return "".join(block.text for block in result.content if isinstance(block, types.TextContent))
