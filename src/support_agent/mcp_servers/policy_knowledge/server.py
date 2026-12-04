"""mcp-policy-knowledge: the policy corpus exposed as tools, search_policy and get_clause."""

import json
import logging
from typing import Any

import mcp_types as types
from mcp.server import Server
from pydantic import BaseModel, Field, ValidationError

from support_agent.mcp_servers.tool_results import build_text_tool_result
from support_agent.retrieval.hybrid import HybridPolicyRetriever
from support_agent.retrieval.policy_clauses import RetrievalError

logger = logging.getLogger(__name__)

SERVER_NAME = "mcp-policy-knowledge"
SEARCH_POLICY_TOOL_NAME = "search_policy"
GET_CLAUSE_TOOL_NAME = "get_clause"
MAX_SEARCH_RESULT_COUNT = 20


class SearchPolicyArguments(BaseModel):
    """Arguments of search_policy."""

    query: str = Field(min_length=1, description="What to look for in the store's policy.")
    result_count: int | None = Field(
        default=None,
        ge=1,
        le=MAX_SEARCH_RESULT_COUNT,
        description="How many clauses to return. Leave out to use the server's default.",
    )


class GetClauseArguments(BaseModel):
    """Arguments of get_clause."""

    clause_id: str = Field(min_length=1, description="The clause's ID, from search_policy.")


def build_tool_definitions() -> list[types.Tool]:
    """Describe the server's tools, both read-only.

    Returns:
        The MCP tool definitions.
    """
    read_only_annotations = types.ToolAnnotations(read_only_hint=True, destructive_hint=False)
    return [
        types.Tool(
            name=SEARCH_POLICY_TOOL_NAME,
            description="Search the store's policy and return the most relevant clauses.",
            input_schema=SearchPolicyArguments.model_json_schema(),
            annotations=read_only_annotations,
        ),
        types.Tool(
            name=GET_CLAUSE_TOOL_NAME,
            description="Return one policy clause by its ID.",
            input_schema=GetClauseArguments.model_json_schema(),
            annotations=read_only_annotations,
        ),
    ]


def _execute_tool(
    retriever: HybridPolicyRetriever,
    default_result_count: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> types.CallToolResult:
    """Validate and run one tool. Never raises: this is the server's call boundary."""
    log_prefix = "_execute_tool"
    try:
        if tool_name == SEARCH_POLICY_TOOL_NAME:
            search_arguments = SearchPolicyArguments.model_validate(arguments)
            retrieved_clauses = retriever.search(
                search_arguments.query, search_arguments.result_count or default_result_count
            )
            return build_text_tool_result(
                json.dumps([clause.model_dump() for clause in retrieved_clauses])
            )
        if tool_name == GET_CLAUSE_TOOL_NAME:
            clause_id = GetClauseArguments.model_validate(arguments).clause_id
            clause = retriever.get_clause(clause_id)
            if clause is None:
                return build_text_tool_result(f"No clause has the ID {clause_id}", is_error=True)
            return build_text_tool_result(clause.model_dump_json())
    except ValidationError as error:
        logger.warning("%s | rejected tool=%s errors=%s", log_prefix, tool_name, error.errors())
        return build_text_tool_result(f"Invalid arguments for {tool_name}", is_error=True)
    except RetrievalError as error:
        logger.error("%s | tool=%s failed: %s", log_prefix, tool_name, error)
        return build_text_tool_result(f"Policy search is unavailable: {error}", is_error=True)
    return build_text_tool_result(f"Unknown tool {tool_name}", is_error=True)


def build_policy_knowledge_server(
    retriever: HybridPolicyRetriever, default_result_count: int
) -> Server:
    """Build the MCP server over a retriever.

    Args:
        retriever: The policy retriever.
        default_result_count: How many clauses a search returns unless asked for another number.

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
        return _execute_tool(retriever, default_result_count, params.name, params.arguments or {})

    return Server(SERVER_NAME, on_list_tools=handle_list_tools, on_call_tool=handle_call_tool)
