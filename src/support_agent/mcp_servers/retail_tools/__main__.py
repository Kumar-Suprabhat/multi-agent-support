"""Runs mcp-retail-tools as a standalone server over stdio or streamable HTTP.

Usage:
    python -m support_agent.mcp_servers.retail_tools --transport stdio
    python -m support_agent.mcp_servers.retail_tools --transport http

One process serves one copy of the retail database, kept in memory until it exits.
"""

import argparse
import logging
import sys

import anyio
import uvicorn
from mcp.server.stdio import stdio_server
from pydantic import ValidationError
from tau2.registry import registry

from support_agent.config import Settings, get_settings
from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.mcp_servers.retail_tools.server import build_retail_tools_server

logger = logging.getLogger(__name__)

TRANSPORT_STDIO = "stdio"
TRANSPORT_HTTP = "http"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2


async def _serve_over_stdio() -> None:
    """Serve over stdin and stdout until the client disconnects."""
    server = build_retail_tools_server(registry.get_env_constructor(BENCHMARK_DOMAIN)().tools)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _serve_over_http(settings: Settings) -> None:
    """Serve over streamable HTTP until the process is stopped."""
    server = build_retail_tools_server(registry.get_env_constructor(BENCHMARK_DOMAIN)().tools)
    application = server.streamable_http_app(host=settings.mcp_retail_tools_host)
    uvicorn.run(
        application,
        host=settings.mcp_retail_tools_host,
        port=settings.mcp_retail_tools_port,
        log_level="warning",
    )


def main() -> int:
    """Parse arguments and serve.

    Returns:
        A process exit code.
    """
    argument_parser = argparse.ArgumentParser(description="Serve the retail tools over MCP.")
    argument_parser.add_argument(
        "--transport", choices=[TRANSPORT_STDIO, TRANSPORT_HTTP], default=TRANSPORT_STDIO
    )
    cli_arguments = argument_parser.parse_args()
    # Stderr, because stdout carries the protocol under stdio.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        if cli_arguments.transport == TRANSPORT_STDIO:
            anyio.run(_serve_over_stdio)
        else:
            _serve_over_http(get_settings())
    except (OSError, ValidationError) as error:
        logger.error("main | server could not run: %s", error)
        return EXIT_CODE_SETUP_FAILED
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
