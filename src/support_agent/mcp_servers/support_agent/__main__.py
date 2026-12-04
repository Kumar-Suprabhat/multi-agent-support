"""Runs mcp-support-agent over stdio, for Claude Desktop or Cursor, or over streamable HTTP.

Usage:
    python -m support_agent.mcp_servers.support_agent --transport stdio
    python -m support_agent.mcp_servers.support_agent --transport http

Needs the support API running (`make api`, with `GATE_MODE=blocking` so writes wait for
approval). The server itself loads no model, database or benchmark: it only calls the API.
"""

import argparse
import logging
import sys

import anyio
import uvicorn
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from support_agent.api_client import SupportApiClient
from support_agent.config import Settings, get_settings
from support_agent.mcp_servers.support_agent.server import build_support_agent_server

logger = logging.getLogger(__name__)

TRANSPORT_STDIO = "stdio"
TRANSPORT_HTTP = "http"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2


async def _serve_over_stdio(api_client: SupportApiClient) -> None:
    """Serve over stdin and stdout until the client disconnects."""
    server = build_support_agent_server(api_client)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _serve_over_http(api_client: SupportApiClient, settings: Settings) -> None:
    """Serve over streamable HTTP until the process is stopped."""
    application = build_support_agent_server(api_client).streamable_http_app(
        host=settings.mcp_support_agent_host
    )
    uvicorn.run(
        application,
        host=settings.mcp_support_agent_host,
        port=settings.mcp_support_agent_port,
        log_level="warning",
    )


def main() -> int:
    """Parse arguments and serve.

    Returns:
        A process exit code.
    """
    argument_parser = argparse.ArgumentParser(description="Serve the support system as MCP tools.")
    argument_parser.add_argument(
        "--transport", choices=[TRANSPORT_STDIO, TRANSPORT_HTTP], default=TRANSPORT_STDIO
    )
    cli_arguments = argument_parser.parse_args()
    # Stderr, because stdout carries the protocol under stdio.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        settings = get_settings()
    except ValidationError as error:
        logger.error("main | settings are invalid: %s", error)
        return EXIT_CODE_SETUP_FAILED
    api_client = SupportApiClient.connect(
        settings.support_api_url, settings.support_api_timeout_seconds
    )
    logger.info("main | serving over %s for %s", cli_arguments.transport, settings.support_api_url)
    try:
        if cli_arguments.transport == TRANSPORT_STDIO:
            anyio.run(_serve_over_stdio, api_client)
        else:
            _serve_over_http(api_client, settings)
    except OSError as error:
        logger.error("main | server could not run: %s", error)
        return EXIT_CODE_SETUP_FAILED
    finally:
        api_client.close()
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
