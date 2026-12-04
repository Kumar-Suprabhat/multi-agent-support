"""Tracing: Langfuse export settings, model calls as generations, one trace per conversation."""

import base64
import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, format_trace_id

import eval.configs as eval_configs
from eval import dry_run
from support_agent.api.app import create_app
from support_agent.config.constants import ModelTier
from support_agent.config.settings import Settings
from support_agent.graph.support_graph import PAUSED_FOR_APPROVAL_ATTRIBUTE, trace_node
from support_agent.observability.tracing import (
    LANGFUSE_OBSERVATION_COST_DETAILS,
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    LANGFUSE_OBSERVATION_TYPE,
    LANGFUSE_SESSION_ID,
    LANGFUSE_TRACE_NAME,
    TracingConfigurationError,
    build_langfuse_export_target,
    build_tracer_provider,
    configure_logging,
)
from support_agent.providers import ModelProvider, ProviderError
from tests.test_harness import build_test_settings, build_text_completion
from tests.test_knowledge_agent import FakeRetriever
from tests.test_supervisor_graph import find_cancellation_only_task
from tests.test_support_service import (
    CUSTOMER_MESSAGE,
    build_memory_persistence,
    build_service,
    find_cancellation,
    read_order_status,
    read_server_sent_events,
)

LANGFUSE_TEST_KEYS = {"langfuse_public_key": "pk-lf-test", "langfuse_secret_key": "sk-lf-test"}


@pytest.fixture(scope="module")
def recording_span_exporter():
    """Install one in-memory provider for the process; OpenTelemetry allows only one."""
    span_exporter = InMemorySpanExporter()
    tracer_provider = trace.get_tracer_provider()
    if not isinstance(tracer_provider, TracerProvider):
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return span_exporter


@pytest.fixture
def span_exporter(recording_span_exporter):
    recording_span_exporter.clear()
    return recording_span_exporter


def find_span(spans, span_name):
    return next(span for span in spans if span.name == span_name)


def build_provider(chat_client, **setting_overrides):
    settings = Settings(_env_file=None, openrouter_api_key="key", **setting_overrides)
    return ModelProvider(settings, client=chat_client)


def test_tracing_is_off_unless_enabled():
    assert build_tracer_provider(build_test_settings(), "support-agent-eval") is None


def test_enabled_tracing_without_langfuse_keys_refuses_to_start():
    settings = Settings(_env_file=None, tracing_enabled=True)
    with pytest.raises(TracingConfigurationError):
        build_tracer_provider(settings, "support-agent-eval")


def test_spans_go_to_langfuse_otlp_endpoint_with_basic_auth():
    settings = Settings(
        _env_file=None, langfuse_host="http://127.0.0.1:3000/", **LANGFUSE_TEST_KEYS
    )
    export_target = build_langfuse_export_target(settings)
    assert export_target.endpoint == "http://127.0.0.1:3000/api/public/otel/v1/traces"
    encoded_credentials = export_target.headers["Authorization"].removeprefix("Basic ")
    assert base64.b64decode(encoded_credentials).decode() == "pk-lf-test:sk-lf-test"


def test_enabled_provider_names_its_service():
    settings = Settings(_env_file=None, tracing_enabled=True, **LANGFUSE_TEST_KEYS)
    tracer_provider = build_tracer_provider(settings, "support-agent-eval")
    try:
        assert tracer_provider.resource.attributes["service.name"] == "support-agent-eval"
    finally:
        tracer_provider.shutdown()


def test_model_call_is_a_generation_with_its_tokens_cost_and_content(span_exporter):
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = build_text_completion("Hi.", cost_usd=0.02)
    build_provider(chat_client).complete_chat(
        ModelTier.CHEAP, [{"role": "user", "content": "Hello"}], observation_name="triage_agent"
    )
    attributes = find_span(span_exporter.get_finished_spans(), "triage_agent").attributes
    assert attributes[LANGFUSE_OBSERVATION_TYPE] == "generation"
    assert attributes["gen_ai.request.model"] == "anthropic/claude-haiku-5.5"
    assert attributes["gen_ai.usage.input_tokens"] == 10
    assert attributes["gen_ai.usage.output_tokens"] == 5
    assert json.loads(attributes[LANGFUSE_OBSERVATION_COST_DETAILS]) == {"total": 0.02}
    assert "Hello" in attributes[LANGFUSE_OBSERVATION_INPUT]
    assert json.loads(attributes[LANGFUSE_OBSERVATION_OUTPUT])["content"] == "Hi."


def test_content_capture_can_be_turned_off(span_exporter):
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = build_text_completion("Hi.")
    build_provider(chat_client, tracing_capture_content=False).complete_chat(
        ModelTier.CHEAP, [{"role": "user", "content": "Hello"}], observation_name="triage_agent"
    )
    attributes = find_span(span_exporter.get_finished_spans(), "triage_agent").attributes
    assert LANGFUSE_OBSERVATION_INPUT not in attributes
    assert LANGFUSE_OBSERVATION_OUTPUT not in attributes
    assert attributes["gen_ai.usage.input_tokens"] == 10


def test_failed_model_call_marks_its_generation_as_an_error(span_exporter):
    chat_client = MagicMock()
    chat_client.chat.completions.create.return_value = SimpleNamespace(choices=[], error="down")
    with pytest.raises(ProviderError):
        build_provider(chat_client).complete_chat(
            ModelTier.CHEAP, [{"role": "user", "content": "Hello"}], observation_name="triage_agent"
        )
    generation_span = find_span(span_exporter.get_finished_spans(), "triage_agent")
    assert generation_span.status.status_code is StatusCode.ERROR


def test_a_pause_at_the_gate_is_recorded_but_not_an_error(span_exporter):
    def pause_for_approval(_state):
        raise GraphInterrupt()

    with pytest.raises(GraphInterrupt):
        trace_node("approval_gate", pause_for_approval)({"thread_id": "thread-1"})
    gate_span = find_span(span_exporter.get_finished_spans(), "graph.approval_gate")
    assert gate_span.attributes[PAUSED_FOR_APPROVAL_ATTRIBUTE] is True
    assert gate_span.status.status_code is StatusCode.UNSET


def test_a_failing_node_is_an_error_span(span_exporter):
    def fail(_state):
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError):
        trace_node("triage", fail)({"thread_id": "thread-1"})
    triage_span = find_span(span_exporter.get_finished_spans(), "graph.triage")
    assert triage_span.status.status_code is StatusCode.ERROR


def test_c2_conversation_is_one_trace_across_graph_mcp_and_model_calls(
    span_exporter, monkeypatch
):
    """MCP calls run on another thread's event loop; their spans must still join the trace."""
    monkeypatch.setattr(eval_configs, "_shared_policy_retriever", FakeRetriever())
    record = dry_run.run_dry_trial(
        eval_configs.EVAL_CONFIGS["C2"], find_cancellation_only_task(), build_test_settings()
    )
    assert record.passed is True
    spans = span_exporter.get_finished_spans()
    conversation_span = find_span(spans, "conversation")
    assert {span.context.trace_id for span in spans} == {conversation_span.context.trace_id}
    assert conversation_span.attributes[LANGFUSE_SESSION_ID] == record.thread_id
    assert conversation_span.attributes[LANGFUSE_TRACE_NAME] == f"C2 task {record.task_id}"
    span_names = {span.name for span in spans}
    assert {
        "support_graph.turn",
        "graph.triage",
        "graph.supervisor",
        "graph.action",
        "graph.approval_gate",
        "triage_agent",
        "action_agent",
        "simulated_customer",
    } <= span_names
    # tau2 runs tool calls between agent turns, so the MCP server's span hangs off the
    # conversation, although it ran on the MCP client's event-loop thread.
    tool_call_span = find_span(spans, "tools/call cancel_pending_order")
    assert tool_call_span.kind is SpanKind.SERVER
    assert tool_call_span.parent.span_id == conversation_span.context.span_id


def test_api_turns_are_separate_traces_in_one_session_over_http(span_exporter, caplog):
    """The SSE stream is consumed piece by piece, so a span must never stay current across a
    yield; a detach error in OpenTelemetry's log would mean it did."""
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence())
    with TestClient(create_app(service)) as client:
        thread_id = client.post("/threads").json()["thread_id"]
        paused = read_server_sent_events(
            client.post(f"/threads/{thread_id}/messages", json={"content": CUSTOMER_MESSAGE})
        )
        resumed = read_server_sent_events(
            client.post(f"/threads/{thread_id}/resume", json={"verdict": "approve"})
        )
    assert read_order_status(service, thread_id, order_id) == "cancelled"
    service.close()
    assert paused[-1][0] == "approval_required"
    assert resumed[-1][0] == "turn_complete"
    assert "Failed to detach context" not in caplog.text

    spans = span_exporter.get_finished_spans()
    spans_by_id = {span.context.span_id: span for span in spans}
    assert all(span.parent is None or span.parent.span_id in spans_by_id for span in spans)
    turn_spans = [span for span in spans if span.name == "support_turn"]
    turn_trace_ids = [span.context.trace_id for span in turn_spans]
    assert len(set(turn_trace_ids)) == 2
    # FastAPI traces each request; the turn nests under it, and the request span is the root
    # Langfuse reads the trace's name and session from.
    request_spans = [spans_by_id[span.parent.span_id] for span in turn_spans]
    assert [span.name for span in request_spans] == [
        "POST /threads/{thread_id}/messages",
        "POST /threads/{thread_id}/resume",
    ]
    assert all(span.parent is None for span in request_spans)
    for labelled_span in [*request_spans, *turn_spans]:
        assert labelled_span.attributes[LANGFUSE_SESSION_ID] == thread_id
    assert [span.attributes[LANGFUSE_TRACE_NAME] for span in request_spans] == [
        "customer message",
        "approval decision",
    ]
    # The agent's work, MCP connections and tool calls included, stays inside the turns.
    agent_work_names = ("graph.", "tools/", "server/", "support_graph.", "action_agent")
    assert {
        span.context.trace_id for span in spans if span.name.startswith(agent_work_names)
    } == set(turn_trace_ids)
    # The first turn's lookups pass the gate; its last proposal, the cancellation, pauses there.
    first_turn_gate_spans = [
        span
        for span in spans
        if span.name == "graph.approval_gate" and span.context.trace_id == turn_trace_ids[0]
    ]
    assert first_turn_gate_spans[-1].attributes.get(PAUSED_FOR_APPROVAL_ATTRIBUTE) is True
    assert first_turn_gate_spans[-1].status.status_code is StatusCode.UNSET
    cancel_span = find_span(spans, "tools/call cancel_pending_order")
    assert cancel_span.context.trace_id == turn_trace_ids[1]


def test_log_lines_carry_the_current_trace_id(span_exporter, caplog):
    default_log_record_factory = logging.getLogRecordFactory()
    try:
        configure_logging()
        with trace.get_tracer(__name__).start_as_current_span("conversation") as span:
            logging.getLogger(__name__).warning("inside the trace")
        logging.getLogger(__name__).warning("outside any trace")
    finally:
        logging.setLogRecordFactory(default_log_record_factory)
    inside_record, outside_record = caplog.records[-2:]
    assert inside_record.trace_id == format_trace_id(span.get_span_context().trace_id)
    assert outside_record.trace_id == "-"
