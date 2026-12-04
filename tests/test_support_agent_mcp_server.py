"""mcp-support-agent and the API client it shares with the UI, against the real API service.

The model is the ground-truth replay, so these tests run the real graph, gate, MCP retail
server and HTTP layer without a model key.
"""

import json

import anyio
import httpx2
import pytest
from fastapi.testclient import TestClient
from mcp.client.client import Client

from support_agent.api.app import create_app
from support_agent.api_client import SupportApiClient, SupportApiError
from support_agent.api_client.support_api_client import parse_server_sent_events
from support_agent.config.constants import GateMode
from support_agent.mcp_servers.support_agent.server import (
    CHECK_ORDER_STATUS_TOOL_NAME,
    DECIDE_PENDING_ACTION_TOOL_NAME,
    RESOLVE_SUPPORT_REQUEST_TOOL_NAME,
    build_support_agent_server,
    execute_tool,
)
from tests.test_support_service import (
    CUSTOMER_MESSAGE,
    build_memory_persistence,
    build_service,
    find_cancellation,
    read_order_status,
)


def read_tool_result_json(tool_result):
    return json.loads(tool_result.content[0].text)


@pytest.fixture
def cancellation_through_the_api():
    """An API client over the real service, the order the replay cancels, and the service."""
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence())
    with TestClient(create_app(service)) as http_client:
        yield SupportApiClient(http_client), order_id, service
    service.close()


def test_sse_parsing_skips_keep_alive_comments_and_reads_json_data():
    events = parse_server_sent_events(
        [
            ": ping",
            "event: tool_call",
            'data: {"name": "x"}',
            "",
            "event: turn_complete",
            "data: {}",
        ]
    )
    assert [(event.event_type, event.data) for event in events] == [
        ("tool_call", {"name": "x"}),
        ("turn_complete", {}),
    ]
    with pytest.raises(SupportApiError):
        parse_server_sent_events(["event: error", "data: not json", ""])


def test_a_write_waits_for_the_mcp_caller_and_runs_once_it_approves(cancellation_through_the_api):
    api_client, order_id, service = cancellation_through_the_api
    paused = execute_tool(
        api_client, RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": CUSTOMER_MESSAGE}
    )
    paused_turn = read_tool_result_json(paused)
    assert not paused.is_error
    assert paused_turn["status"] == "awaiting_approval"
    assert paused_turn["pending_action"]["tool_name"] == "cancel_pending_order"
    assert "decide_pending_action" in paused_turn["next_step"]
    thread_id = paused_turn["thread_id"]
    assert read_order_status(service, thread_id, order_id) == "pending"

    approved = execute_tool(
        api_client, DECIDE_PENDING_ACTION_TOOL_NAME, {"thread_id": thread_id, "verdict": "approve"}
    )
    approved_turn = read_tool_result_json(approved)
    assert approved_turn["status"] == "active"
    assert approved_turn["executed_tool_names"] == ["cancel_pending_order"]
    assert approved_turn["assistant_replies"]
    assert approved_turn["pending_action"] is None
    assert read_order_status(service, thread_id, order_id) == "cancelled"


def test_a_rejection_through_mcp_never_runs_the_write(cancellation_through_the_api):
    api_client, order_id, service = cancellation_through_the_api
    paused_turn = read_tool_result_json(
        execute_tool(api_client, RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": CUSTOMER_MESSAGE})
    )
    rejected_turn = read_tool_result_json(
        execute_tool(
            api_client,
            DECIDE_PENDING_ACTION_TOOL_NAME,
            {"thread_id": paused_turn["thread_id"], "verdict": "reject", "reason": "Not today."},
        )
    )
    assert "cancel_pending_order" not in rejected_turn["executed_tool_names"]
    assert read_order_status(service, paused_turn["thread_id"], order_id) == "pending"


def test_api_refusals_and_bad_arguments_come_back_as_error_results(cancellation_through_the_api):
    api_client, _order_id, _service = cancellation_through_the_api
    paused_turn = read_tool_result_json(
        execute_tool(api_client, RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": CUSTOMER_MESSAGE})
    )
    conflict = execute_tool(
        api_client,
        RESOLVE_SUPPORT_REQUEST_TOOL_NAME,
        {"message": "hello?", "thread_id": paused_turn["thread_id"]},
    )
    assert conflict.is_error and "409" in conflict.content[0].text
    assert execute_tool(api_client, RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": ""}).is_error
    assert execute_tool(
        api_client, CHECK_ORDER_STATUS_TOOL_NAME, {"order_id": "#W1", "customer_email": "nope"}
    ).is_error
    assert execute_tool(api_client, "unknown_tool", {}).is_error


def test_an_api_that_approves_writes_itself_is_refused_before_any_message():
    task, actions, _order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence(), gate_mode=GateMode.AUTO)
    with TestClient(create_app(service)) as http_client:
        refused = execute_tool(
            SupportApiClient(http_client),
            RESOLVE_SUPPORT_REQUEST_TOOL_NAME,
            {"message": CUSTOMER_MESSAGE},
        )
    service.close()
    assert refused.is_error and "GATE_MODE=auto" in refused.content[0].text
    assert service._runtimes == {}


def test_an_unreachable_api_is_an_error_result_not_a_crash():
    def refuse_connection(request):
        raise httpx2.ConnectError("connection refused", request=request)

    api_client = SupportApiClient(
        httpx2.Client(base_url="http://api", transport=httpx2.MockTransport(refuse_connection))
    )
    unreachable = execute_tool(api_client, RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": "hi"})
    assert unreachable.is_error and "unavailable" in unreachable.content[0].text


def test_the_tools_are_listed_and_called_over_the_mcp_protocol(cancellation_through_the_api):
    api_client, _order_id, _service = cancellation_through_the_api
    server = build_support_agent_server(api_client)

    async def list_and_call():
        async with Client(server) as mcp_client:
            listed_tools = await mcp_client.list_tools()
            call_result = await mcp_client.call_tool(
                RESOLVE_SUPPORT_REQUEST_TOOL_NAME, {"message": CUSTOMER_MESSAGE}
            )
            return listed_tools, call_result

    listed_tools, call_result = anyio.run(list_and_call)
    tools_by_name = {tool.name: tool for tool in listed_tools.tools}
    assert set(tools_by_name) == {
        RESOLVE_SUPPORT_REQUEST_TOOL_NAME,
        DECIDE_PENDING_ACTION_TOOL_NAME,
        CHECK_ORDER_STATUS_TOOL_NAME,
    }
    assert tools_by_name[DECIDE_PENDING_ACTION_TOOL_NAME].annotations.destructive_hint is True
    assert read_tool_result_json(call_result)["status"] == "awaiting_approval"
