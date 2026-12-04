"""mcp-retail-tools: tau2's retail operations exposed over MCP.

Names, descriptions and schemas come straight from tau2's toolkit, and results are the text
tau2's own environment would produce. tau2 grades by replaying a conversation's writes and
comparing each result with the recorded one, so any difference here would fail a trial.
"""

import logging
from typing import Any

import mcp_types as types
from mcp.server import Server
from pydantic import ValidationError
from tau2.environment.environment import Environment
from tau2.environment.tool import Tool
from tau2.environment.toolkit import ToolKitBase, ToolType

from support_agent.mcp_servers.tool_results import build_text_tool_result

logger = logging.getLogger(__name__)

SERVER_NAME = "mcp-retail-tools"
TOOL_TYPE_META_KEY = "support_agent/tool_type"
# tau2 fails these itself, before the tool body runs, so no write can happen. Leaving them to
# tau2 keeps the error text identical to what replay will produce.
ERRORS_LEFT_TO_TAU2 = frozenset({"missing", "extra_forbidden", "missing_argument"})


def build_tool_definitions(toolkit: ToolKitBase) -> list[types.Tool]:
    """Describe a toolkit's tools for MCP, flagging writes in their metadata.

    Args:
        toolkit: The tau2 toolkit to expose.

    Returns:
        One MCP tool per toolkit tool, in the toolkit's order.
    """
    definitions = []
    for tool_name, tool in toolkit.get_tools().items():
        tool_type = toolkit.tool_type(tool_name)
        is_write = tool_type == ToolType.WRITE
        function_schema = tool.openai_schema["function"]
        definitions.append(
            types.Tool(
                name=tool_name,
                description=function_schema["description"],
                input_schema=function_schema["parameters"],
                annotations=types.ToolAnnotations(
                    read_only_hint=not is_write, destructive_hint=is_write
                ),
                meta={TOOL_TYPE_META_KEY: tool_type.value},
            )
        )
    return definitions


def find_invalid_argument_errors(tool: Tool, arguments: dict[str, Any]) -> list[str]:
    """Check arguments against a tool's schema before it runs.

    Args:
        tool: The tau2 tool about to be called.
        arguments: The arguments the client sent.

    Returns:
        A description of each invalid argument, leaving out the values themselves because
        they can hold customer data. Empty when the call should proceed.
    """
    try:
        tool.params.model_validate(arguments)
    except ValidationError as error:
        return [
            f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
            for detail in error.errors()
            if detail["type"] not in ERRORS_LEFT_TO_TAU2
        ]
    return []


def _execute_tool(
    toolkit: ToolKitBase, tool_name: str, arguments: dict[str, Any]
) -> types.CallToolResult:
    """Validate and run one tool. Never raises: this is the server's call boundary."""
    log_prefix = "_execute_tool"
    tool = toolkit.get_tools().get(tool_name)
    invalid_argument_errors = find_invalid_argument_errors(tool, arguments) if tool else []
    if invalid_argument_errors:
        logger.warning(
            "%s | rejected tool=%s errors=%s", log_prefix, tool_name, invalid_argument_errors
        )
        return build_text_tool_result(
            f"Invalid arguments for {tool_name}: {'; '.join(invalid_argument_errors)}",
            is_error=True,
        )
    try:
        tool_output = toolkit.use_tool(tool_name, **arguments)
    except Exception as error:  # noqa: BLE001 - tau2 reports business rules as many exception types
        logger.info("%s | tool=%s failed: %s", log_prefix, tool_name, error)
        return build_text_tool_result(str(error), is_error=True)
    return build_text_tool_result(Environment.to_json_str(tool_output))


def build_retail_tools_server(toolkit: ToolKitBase) -> Server:
    """Build the MCP server over a toolkit, whose database it reads and changes.

    Args:
        toolkit: The tau2 toolkit holding the database.

    Returns:
        A server ready to run over any MCP transport.
    """

    async def handle_list_tools(
        _context: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        """Return every tool; scoping is the client's job."""
        return types.ListToolsResult(tools=build_tool_definitions(toolkit))

    async def handle_call_tool(
        _context: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        """Run one tool. The SDK's middleware traces it, joined to the caller's trace."""
        return _execute_tool(toolkit, params.name, params.arguments or {})

    return Server(SERVER_NAME, on_list_tools=handle_list_tools, on_call_tool=handle_call_tool)
