"""OpenTelemetry tracing, exported to self-hosted Langfuse over OTLP.

Spans are created throughout the code with the OpenTelemetry API, which records nothing until
a tracer provider is installed. `configure_tracing` installs one in the processes that run
conversations: the benchmark harness, the dry run and the API service. With TRACING_ENABLED
off, nothing is installed and every span is a no-op, which is how tests and CI run.

Langfuse reads OpenTelemetry's GenAI attributes plus a few `langfuse.*` attributes of its own.
They make a model-call span a generation with tokens and cost, name each trace, and group a
conversation's traces into one session.
"""

import base64
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, format_trace_id

from support_agent.config.settings import Settings

logger = logging.getLogger(__name__)

# Langfuse's OTLP endpoint, which accepts HTTP with protobuf or JSON, not gRPC.
LANGFUSE_OTLP_TRACES_PATH = "/api/public/otel/v1/traces"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s trace_id=%(trace_id)s %(message)s"
NO_TRACE_ID = "-"

LANGFUSE_TRACE_NAME = "langfuse.trace.name"
LANGFUSE_SESSION_ID = "langfuse.session.id"
LANGFUSE_TRACE_TAGS = "langfuse.trace.tags"
LANGFUSE_TRACE_INPUT = "langfuse.trace.input"
LANGFUSE_TRACE_OUTPUT = "langfuse.trace.output"
LANGFUSE_TRACE_METADATA_PREFIX = "langfuse.trace.metadata."
LANGFUSE_OBSERVATION_TYPE = "langfuse.observation.type"
LANGFUSE_OBSERVATION_INPUT = "langfuse.observation.input"
LANGFUSE_OBSERVATION_OUTPUT = "langfuse.observation.output"
LANGFUSE_OBSERVATION_USAGE_DETAILS = "langfuse.observation.usage_details"
LANGFUSE_OBSERVATION_COST_DETAILS = "langfuse.observation.cost_details"
GENERATION_OBSERVATION_TYPE = "generation"

GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
CHAT_OPERATION_NAME = "chat"

THREAD_ID_ATTRIBUTE = "support_agent.thread_id"

_default_log_record_factory = logging.getLogRecordFactory()


class TracingConfigurationError(Exception):
    """Tracing is enabled but cannot be set up, e.g. the Langfuse keys are missing."""


@dataclass(frozen=True)
class OtlpExportTarget:
    """Where spans are sent, and the headers that authenticate them."""

    endpoint: str
    headers: dict[str, str]


def configure_logging(level: int = logging.INFO) -> None:
    """Log to stderr with the current trace ID on every line.

    Args:
        level: The root logger's level.
    """
    logging.setLogRecordFactory(_build_log_record_with_trace_id)
    logging.basicConfig(level=level, format=LOG_FORMAT)


def build_langfuse_export_target(settings: Settings) -> OtlpExportTarget:
    """Build Langfuse's OTLP endpoint and its Basic auth header from the project keys.

    Args:
        settings: Application settings.

    Returns:
        The endpoint and headers for the OTLP exporter.

    Raises:
        TracingConfigurationError: A Langfuse key is not set.
    """
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not settings.langfuse_public_key or not secret_key:
        raise TracingConfigurationError(
            "TRACING_ENABLED is true, but LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is not set"
        )
    credentials = f"{settings.langfuse_public_key}:{secret_key}".encode()
    return OtlpExportTarget(
        endpoint=settings.langfuse_host.rstrip("/") + LANGFUSE_OTLP_TRACES_PATH,
        headers={"Authorization": f"Basic {base64.b64encode(credentials).decode()}"},
    )


def build_tracer_provider(settings: Settings, service_name: str) -> TracerProvider | None:
    """Build a provider that batches spans to Langfuse, or None when tracing is off.

    Args:
        settings: Application settings.
        service_name: The process's name in traces, e.g. "support-agent-eval".

    Returns:
        The provider, not yet installed, or None if TRACING_ENABLED is false.

    Raises:
        TracingConfigurationError: Tracing is enabled without the Langfuse keys.
    """
    if not settings.tracing_enabled:
        return None
    export_target = build_langfuse_export_target(settings)
    tracer_provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service_name}))
    tracer_provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=export_target.endpoint,
                headers=export_target.headers,
                timeout=settings.tracing_export_timeout_seconds,
            )
        )
    )
    return tracer_provider


def configure_tracing(settings: Settings, service_name: str) -> TracerProvider | None:
    """Start exporting spans to Langfuse, if enabled. Call once at process start.

    Args:
        settings: Application settings.
        service_name: The process's name in traces.

    Returns:
        The installed provider, for `shutdown_tracing`, or None if tracing is off.

    Raises:
        TracingConfigurationError: Tracing is enabled without the Langfuse keys.
    """
    tracer_provider = build_tracer_provider(settings, service_name)
    if tracer_provider is None:
        logger.info("configure_tracing | tracing off service=%s", service_name)
        return None
    trace.set_tracer_provider(tracer_provider)
    logger.info(
        "configure_tracing | exporting service=%s to %s", service_name, settings.langfuse_host
    )
    return tracer_provider


def shutdown_tracing(tracer_provider: TracerProvider | None) -> None:
    """Send the spans still queued, then stop exporting.

    Args:
        tracer_provider: The provider from `configure_tracing`, or None if tracing is off.
    """
    if tracer_provider is not None:
        tracer_provider.shutdown()


def set_trace_attributes(
    span: Span,
    trace_name: str,
    session_id: str,
    tags: list[str],
    metadata: Mapping[str, str | int | bool],
) -> None:
    """Name the trace a root span starts, and group it into its conversation's session.

    Args:
        span: The trace's root span.
        trace_name: What Langfuse lists the trace as, e.g. "C3 task 7".
        session_id: The conversation's thread ID; every trace of a conversation shares it.
        tags: Labels to filter traces by, e.g. the config ID.
        metadata: Searchable key-value details.
    """
    span.set_attribute(LANGFUSE_TRACE_NAME, trace_name)
    span.set_attribute(LANGFUSE_SESSION_ID, session_id)
    span.set_attribute(THREAD_ID_ATTRIBUTE, session_id)
    span.set_attribute(LANGFUSE_TRACE_TAGS, tags)
    for metadata_key, metadata_value in metadata.items():
        span.set_attribute(LANGFUSE_TRACE_METADATA_PREFIX + metadata_key, metadata_value)


def serialize_span_content(content: Any) -> str:
    """Serialize prompts, replies or details into the JSON text a span attribute holds."""
    return json.dumps(content, default=str, ensure_ascii=False)


def _build_log_record_with_trace_id(*args: Any, **kwargs: Any) -> logging.LogRecord:
    """Build a log record carrying the current trace ID, so log lines join up with traces."""
    log_record = _default_log_record_factory(*args, **kwargs)
    span_context = trace.get_current_span().get_span_context()
    log_record.trace_id = (
        format_trace_id(span_context.trace_id) if span_context.is_valid else NO_TRACE_ID
    )
    return log_record
