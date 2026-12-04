"""The MCP tool result shape shared by every server in this package."""

import mcp_types as types


def build_text_tool_result(text: str, is_error: bool = False) -> types.CallToolResult:
    """Wrap text in an MCP tool result.

    Args:
        text: The result text the client receives.
        is_error: Mark the result as a tool error the model can read and correct.

    Returns:
        The tool result.
    """
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], is_error=is_error
    )
