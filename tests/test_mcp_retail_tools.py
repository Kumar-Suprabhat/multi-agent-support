"""mcp-retail-tools: tool definitions, parity with direct tau2 calls, validation, transports."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest
from mcp.client.stdio import StdioServerParameters
from tau2.data_model.message import ToolCall
from tau2.environment.toolkit import ToolType
from tau2.registry import registry

from eval.configs import _open_mcp_environment
from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.config.settings import Settings
from support_agent.mcp_client.scoped_client import McpClientError, ScopedMcpClient
from support_agent.mcp_client.tool_scoping import WRITE_TOOLS_BY_INTENT
from support_agent.mcp_servers.retail_tools import server as retail_tools_server
from tests.test_harness import harness

SERVER_MODULE = "support_agent.mcp_servers.retail_tools"
SERVER_START_TIMEOUT_SECONDS = 90.0
PARITY_TASK_SAMPLE_SIZE = 15
NO_ORDER_ID = "#W0000000"


def open_mcp_environment():
    return _open_mcp_environment("test-thread", Settings(_env_file=None))


def build_plain_environment():
    return registry.get_env_constructor(BENCHMARK_DOMAIN)()


def build_tool_call(tool_name, arguments):
    return ToolCall(id="call", name=tool_name, arguments=arguments, requestor="assistant")


def test_definitions_match_tau2_schemas_exactly_and_in_order():
    plain_tools = build_plain_environment().get_tools()
    with open_mcp_environment() as environment:
        remote_tools = environment.mcp_client.list_all_tools()
    # Compared as text because dict equality ignores key order, and the model reads the text.
    assert json.dumps([tool.to_openai_schema() for tool in remote_tools]) == json.dumps(
        [tool.openai_schema for tool in plain_tools]
    )


def test_write_flags_come_from_tau2_tool_types():
    toolkit = build_plain_environment().tools
    expected_writes = {
        name for name in toolkit.get_tools() if toolkit.tool_type(name) == ToolType.WRITE
    }
    with open_mcp_environment() as environment:
        remote_tools = environment.mcp_client.list_all_tools()
    assert {tool.name for tool in remote_tools if tool.is_write} == expected_writes


def test_annotations_mark_reads_and_writes():
    definitions = retail_tools_server.build_tool_definitions(build_plain_environment().tools)
    by_name = {definition.name: definition for definition in definitions}
    assert by_name["get_order_details"].annotations.read_only_hint is True
    assert by_name["get_order_details"].annotations.destructive_hint is False
    assert by_name["cancel_pending_order"].annotations.read_only_hint is False
    assert by_name["cancel_pending_order"].annotations.destructive_hint is True


def test_every_write_tool_belongs_to_exactly_one_intent():
    toolkit = build_plain_environment().tools
    expected_writes = {
        name for name in toolkit.get_tools() if toolkit.tool_type(name) == ToolType.WRITE
    }
    scoped_write_tools = [name for names in WRITE_TOOLS_BY_INTENT.values() for name in names]
    assert sorted(scoped_write_tools) == sorted(expected_writes)


def test_ground_truth_actions_give_identical_results_and_database():
    """tau2's strict replay fails a trial on any difference in a write's result."""
    tasks = harness.select_tasks(None, 300)[:PARITY_TASK_SAMPLE_SIZE]
    compared_call_count = 0
    for task in tasks:
        plain_environment = build_plain_environment()
        with open_mcp_environment() as mcp_environment:
            for action in task.evaluation_criteria.actions or []:
                tool_call = build_tool_call(action.name, action.arguments)
                plain_response = plain_environment.get_response(tool_call)
                mcp_response = mcp_environment.get_response(tool_call)
                assert mcp_response.content == plain_response.content
                assert mcp_response.error == plain_response.error
                compared_call_count += 1
            assert mcp_environment.get_db_hash() == plain_environment.get_db_hash()
    assert compared_call_count > PARITY_TASK_SAMPLE_SIZE


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("get_order_details", {"order_id": NO_ORDER_ID}),
        ("cancel_pending_order", {"order_id": NO_ORDER_ID, "reason": "no longer needed"}),
        ("cancel_pending_order", {"order_id": NO_ORDER_ID}),
        ("cancel_pending_order", {"order_id": NO_ORDER_ID, "reason": "x", "invented": "y"}),
        ("tool_that_does_not_exist", {}),
    ],
    ids=["business-rule", "write-business-rule", "missing-argument", "unknown-argument", "no-tool"],
)
def test_errors_match_tau2_text_exactly(tool_name, arguments):
    tool_call = build_tool_call(tool_name, arguments)
    plain_response = build_plain_environment().get_response(tool_call)
    with open_mcp_environment() as environment:
        mcp_response = environment.get_response(tool_call)
    assert plain_response.error is True
    assert mcp_response.error is True
    assert mcp_response.content == plain_response.content


def test_wrong_argument_type_is_rejected_before_execution():
    with open_mcp_environment() as environment:
        hash_before_call = environment.get_db_hash()
        response = environment.get_response(
            build_tool_call("cancel_pending_order", {"order_id": ["secret"], "reason": "x"})
        )
        assert response.error is True
        assert "Invalid arguments for cancel_pending_order" in response.content
        assert "secret" not in response.content
        assert environment.get_db_hash() == hash_before_call


def find_free_port() -> int:
    with socket.socket() as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return probe_socket.getsockname()[1]


def assert_server_is_usable(mcp_client):
    assert len(mcp_client.list_all_tools()) == len(build_plain_environment().get_tools())
    outcome = mcp_client.call_tool("get_order_details", {"order_id": NO_ORDER_ID})
    assert outcome.is_error is True
    assert "not found" in outcome.text.lower()


def test_stdio_transport():
    server_parameters = StdioServerParameters(
        command=sys.executable, args=["-m", SERVER_MODULE, "--transport", "stdio"]
    )
    with ScopedMcpClient(server_parameters, SERVER_START_TIMEOUT_SECONDS) as mcp_client:
        assert_server_is_usable(mcp_client)


def test_streamable_http_transport():
    port = find_free_port()
    server_process = subprocess.Popen(
        [sys.executable, "-m", SERVER_MODULE, "--transport", "http"],
        env={**os.environ, "MCP_RETAIL_TOOLS_PORT": str(port)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + SERVER_START_TIMEOUT_SECONDS
        while True:
            try:
                with ScopedMcpClient(f"http://127.0.0.1:{port}/mcp", 10.0) as mcp_client:
                    assert_server_is_usable(mcp_client)
                return
            except McpClientError:
                if time.monotonic() > deadline or server_process.poll() is not None:
                    raise
                time.sleep(1.0)
    finally:
        server_process.terminate()
        server_process.wait(timeout=30)


def test_unreachable_server_raises_a_client_error():
    with pytest.raises(McpClientError):
        with ScopedMcpClient(f"http://127.0.0.1:{find_free_port()}/mcp", 10.0):
            pass
