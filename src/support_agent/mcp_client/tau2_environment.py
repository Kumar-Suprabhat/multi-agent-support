"""A tau2 environment whose agent tool calls travel over MCP.

tau2 grades by replaying the tool calls recorded in a conversation, so an agent calling MCP
privately would leave nothing to grade. Here tau2's orchestrator still runs and records every
call; only the final step, from environment to tool, goes over MCP.
"""

from typing import Any, Literal

from tau2.environment.environment import Environment

from support_agent.mcp_client.scoped_client import ScopedMcpClient


class McpToolError(Exception):
    """A tool reported an error. tau2 turns this into an error message for the agent."""


class McpBackedEnvironment(Environment):
    """Routes the assistant's tool calls through an MCP client.

    Args:
        local_environment: The tau2 environment to wrap. Its database must be the one the MCP
            server uses, so tau2's task setup and the tools see the same state.
        mcp_client: A connected client for this conversation.
        policy_mcp_client: A connected client for mcp-policy-knowledge, in configs that use it.
            Carried here because the environment is what a config's agent builder receives.
    """

    def __init__(
        self,
        local_environment: Environment,
        mcp_client: ScopedMcpClient,
        policy_mcp_client: ScopedMcpClient | None = None,
    ) -> None:
        super().__init__(
            domain_name=local_environment.get_domain_name(),
            policy=local_environment.get_policy(),
            tools=local_environment.tools,
        )
        self.mcp_client = mcp_client
        self.policy_mcp_client = policy_mcp_client

    def make_tool_call(
        self,
        tool_name: str,
        requestor: Literal["user", "assistant"] = "assistant",
        **arguments: Any,
    ) -> Any:
        """Call a tool over MCP on the assistant's behalf.

        Args:
            tool_name: The tool to call.
            requestor: Who is calling. Only the assistant goes over MCP.
            **arguments: The tool's arguments.

        Returns:
            The tool's output as text.

        Raises:
            McpToolError: The tool reported an error.
            McpClientError: The call could not be completed.
        """
        if requestor != "assistant":
            return super().make_tool_call(tool_name, requestor=requestor, **arguments)
        outcome = self.mcp_client.call_tool(tool_name, arguments)
        if outcome.is_error:
            raise McpToolError(outcome.text)
        return outcome.text
