"""The HTTP API: threads, customer messages and approval decisions, streamed over SSE.

Every operation goes through this layer, so a UI holds no business logic and could be swapped
for another client without backend changes.

Endpoints:

- `GET /health` reports liveness and the gate mode.
- `POST /threads` starts a conversation.
- `GET /threads/{thread_id}` returns its status, transcript and any pending approval.
- `POST /threads/{thread_id}/messages` sends a customer message and streams the turn.
- `POST /threads/{thread_id}/resume` answers a pending approval and streams the rest of the turn.

A turn's stream carries `tool_call`, `tool_result`, `approval_required`, `assistant_message`,
`turn_complete` and `error` events. `approval_required` carries the typed `ApprovalRequest`.
"""

import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from tau2.registry import registry

from support_agent.api.support_service import (
    ServiceEvent,
    SupportService,
    SupportThread,
    ThreadExpiredError,
    ThreadNotFoundError,
    ThreadStateConflictError,
    ThreadStatus,
    TranscriptEntry,
)
from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.config.settings import Settings, get_settings
from support_agent.graph.approval_gate import ApprovalDecision, ApprovalRequest
from support_agent.memory.checkpointer import open_postgres_persistence
from support_agent.providers import ModelProvider
from support_agent.retrieval.hybrid import build_policy_retriever

logger = logging.getLogger(__name__)


class CustomerMessageBody(BaseModel):
    """The body of `POST /threads/{thread_id}/messages`."""

    content: str = Field(min_length=1)


class ThreadCreated(BaseModel):
    """The response to `POST /threads`."""

    thread_id: str


class ThreadView(BaseModel):
    """A thread as a client sees it; the agent's private conversation is not exposed."""

    thread_id: str
    status: ThreadStatus
    created_at: datetime
    updated_at: datetime
    pending_approval: ApprovalRequest | None
    transcript: list[TranscriptEntry]

    @classmethod
    def from_thread(cls, thread: SupportThread) -> "ThreadView":
        """Build the client view of a thread record."""
        return cls(
            thread_id=thread.thread_id,
            status=thread.status,
            created_at=thread.created_at,
            updated_at=thread.updated_at,
            pending_approval=thread.pending_approval,
            transcript=thread.transcript,
        )


def _format_server_sent_events(events: Iterator[ServiceEvent]) -> Iterator[dict[str, str]]:
    """Turn service events into SSE messages: the event type as the name, the data as JSON."""
    for event in events:
        yield {"event": event.event_type.value, "data": json.dumps(event.data)}


def _raise_http_error(error: Exception) -> None:
    """Map a service error to its HTTP status.

    Raises:
        HTTPException: Always.
    """
    status_by_error_type = {
        ThreadNotFoundError: status.HTTP_404_NOT_FOUND,
        ThreadExpiredError: status.HTTP_410_GONE,
        ThreadStateConflictError: status.HTTP_409_CONFLICT,
    }
    raise HTTPException(status_code=status_by_error_type[type(error)], detail=str(error)) from error


def build_support_service_lifespan(
    settings: Settings,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """Build the lifespan that opens Postgres and the service on startup and closes them after.

    Args:
        settings: Application settings.

    Returns:
        A FastAPI lifespan function.
    """

    @asynccontextmanager
    async def support_service_lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider = ModelProvider(settings)
        policy_text = registry.get_env_constructor(BENCHMARK_DOMAIN)().get_policy()
        policy_retriever = build_policy_retriever(policy_text, settings)
        with open_postgres_persistence(
            settings.database_url.get_secret_value(), settings.database_connect_timeout_seconds
        ) as persistence:
            service = SupportService(
                settings,
                provider,
                policy_retriever,
                persistence.checkpointer,
                persistence.thread_store,
                settings.gate_mode,
            )
            app.state.support_service = service
            logger.info("support_service_lifespan | ready gate_mode=%s", settings.gate_mode)
            try:
                yield
            finally:
                service.close()

    return support_service_lifespan


def create_app(support_service: SupportService | None = None) -> FastAPI:
    """Create the API.

    Args:
        support_service: A ready service, as tests pass one; otherwise one is built on startup
            from settings, with Postgres persistence.

    Returns:
        The FastAPI application.
    """
    lifespan = (
        None if support_service is not None else build_support_service_lifespan(get_settings())
    )
    app = FastAPI(title="support-agent", lifespan=lifespan)
    if support_service is not None:
        app.state.support_service = support_service

    def read_service(request: Request) -> SupportService:
        """The service this app serves."""
        return request.app.state.support_service

    @app.get("/health")
    def read_health(request: Request) -> dict[str, str]:
        """Liveness check, with the gate mode, so a client can refuse to act on `auto`."""
        return {"status": "ok", "gate_mode": read_service(request).gate_mode.value}

    @app.post("/threads", status_code=status.HTTP_201_CREATED)
    def create_thread(request: Request) -> ThreadCreated:
        """Start a conversation."""
        return ThreadCreated(thread_id=read_service(request).create_thread().thread_id)

    @app.get("/threads/{thread_id}")
    def read_thread(thread_id: str, request: Request) -> ThreadView:
        """Return a conversation's status, transcript and any pending approval."""
        try:
            return ThreadView.from_thread(read_service(request).get_thread(thread_id))
        except ThreadNotFoundError as error:
            _raise_http_error(error)

    @app.post("/threads/{thread_id}/messages")
    def send_customer_message(
        thread_id: str, body: CustomerMessageBody, request: Request
    ) -> EventSourceResponse:
        """Send a customer message and stream the turn."""
        try:
            events = read_service(request).send_customer_message(thread_id, body.content)
        except (ThreadNotFoundError, ThreadExpiredError, ThreadStateConflictError) as error:
            _raise_http_error(error)
        return EventSourceResponse(_format_server_sent_events(events))

    @app.post("/threads/{thread_id}/resume")
    def resume_thread(
        thread_id: str, decision: ApprovalDecision, request: Request
    ) -> EventSourceResponse:
        """Approve, reject or edit the pending action, and stream the rest of the turn."""
        try:
            events = read_service(request).resume_thread(thread_id, decision)
        except (ThreadNotFoundError, ThreadExpiredError, ThreadStateConflictError) as error:
            _raise_http_error(error)
        return EventSourceResponse(_format_server_sent_events(events))

    return app
