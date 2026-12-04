"""Runs mcp-policy-knowledge as a standalone server over stdio or streamable HTTP.

Usage:
    python -m support_agent.mcp_servers.policy_knowledge --transport stdio
    python -m support_agent.mcp_servers.policy_knowledge --transport http

Needs Postgres running, and builds the policy index first if it is missing or out of date.
"""

import argparse
import logging
import sys

import anyio
import uvicorn
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError
from tau2.registry import registry

from support_agent.config import Settings, get_settings
from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.mcp_servers.policy_knowledge.server import build_policy_knowledge_server
from support_agent.retrieval.hybrid import build_policy_retriever
from support_agent.retrieval.policy_clauses import RetrievalError

logger = logging.getLogger(__name__)

TRANSPORT_STDIO = "stdio"
TRANSPORT_HTTP = "http"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2


def _build_server(settings: Settings) -> Server:
    """Load the retriever and build the server over it."""
    policy_text = registry.get_env_constructor(BENCHMARK_DOMAIN)().get_policy()
    return build_policy_knowledge_server(
        build_policy_retriever(policy_text, settings), settings.retrieval_result_count
    )


async def _serve_over_stdio(settings: Settings) -> None:
    """Serve over stdin and stdout until the client disconnects."""
    server = _build_server(settings)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _serve_over_http(settings: Settings) -> None:
    """Serve over streamable HTTP until the process is stopped."""
    application = _build_server(settings).streamable_http_app(
        host=settings.mcp_policy_knowledge_host
    )
    uvicorn.run(
        application,
        host=settings.mcp_policy_knowledge_host,
        port=settings.mcp_policy_knowledge_port,
        log_level="warning",
    )


def main() -> int:
    """Parse arguments and serve.

    Returns:
        A process exit code.
    """
    argument_parser = argparse.ArgumentParser(description="Serve the store's policy over MCP.")
    argument_parser.add_argument(
        "--transport", choices=[TRANSPORT_STDIO, TRANSPORT_HTTP], default=TRANSPORT_STDIO
    )
    cli_arguments = argument_parser.parse_args()
    # Stderr, because stdout carries the protocol under stdio.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        settings = get_settings()
        if cli_arguments.transport == TRANSPORT_STDIO:
            anyio.run(_serve_over_stdio, settings)
        else:
            _serve_over_http(settings)
    except (RetrievalError, OSError, ValidationError) as error:
        logger.error("main | server could not run: %s", error)
        return EXIT_CODE_SETUP_FAILED
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
