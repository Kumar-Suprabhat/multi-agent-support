"""A typed client for the support API, shared by the Streamlit UI and the support-agent MCP server.

It depends only on the API's wire format, not on the service's Python classes, so it imports
neither tau2 nor LangGraph. That is what lets a client stay thin: any other frontend could
speak the same HTTP and SSE.
"""

import json
import logging
from typing import Any, Literal

import httpx2
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

SSE_EVENT_FIELD_PREFIX = "event:"
SSE_DATA_FIELD_PREFIX = "data:"
SSE_COMMENT_PREFIX = ":"


class SupportApiError(Exception):
    """The API could not be reached, refused the request, or answered in an unexpected shape."""


class TurnEvent(BaseModel):
    """One event streamed during a turn: a tool call, a result, a pause, a reply or an error."""

    event_type: str
    data: dict[str, Any] = Field(default_factory=dict)


class PendingAction(BaseModel):
    """A write waiting at the approval gate, as the API reports it."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    cited_clause_ids: list[str] = Field(default_factory=list)
    verifier_verdict: dict[str, Any] | None = None


class TranscriptLine(BaseModel):
    """One spoken message of a conversation."""

    role: Literal["customer", "assistant"]
    content: str


class ThreadSnapshot(BaseModel):
    """A conversation as `GET /threads/{thread_id}` returns it."""

    thread_id: str
    status: str
    pending_approval: PendingAction | None = None
    transcript: list[TranscriptLine] = Field(default_factory=list)


def parse_server_sent_events(lines: list[str]) -> list[TurnEvent]:
    """Parse an SSE stream into events, skipping keep-alive comments.

    Args:
        lines: The stream's lines, without line endings.

    Returns:
        The events in order.

    Raises:
        SupportApiError: An event's data is not a JSON object.
    """
    events: list[TurnEvent] = []
    event_type: str | None = None
    data_lines: list[str] = []
    for line in [*lines, ""]:
        if not line:
            if event_type is not None:
                try:
                    events.append(
                        TurnEvent(event_type=event_type, data=json.loads("\n".join(data_lines)))
                    )
                except (json.JSONDecodeError, ValidationError) as error:
                    raise SupportApiError(f"Unreadable {event_type} event: {error}") from error
            event_type, data_lines = None, []
        elif line.startswith(SSE_COMMENT_PREFIX):
            continue
        elif line.startswith(SSE_EVENT_FIELD_PREFIX):
            event_type = line.removeprefix(SSE_EVENT_FIELD_PREFIX).strip()
        elif line.startswith(SSE_DATA_FIELD_PREFIX):
            data_lines.append(line.removeprefix(SSE_DATA_FIELD_PREFIX).strip())
    return events


class SupportApiClient:
    """Calls the support API: start a thread, send a message, decide a pending write."""

    def __init__(self, http_client: httpx2.Client) -> None:
        """Wrap an HTTP client whose base URL is the API's.

        Args:
            http_client: The client; tests pass FastAPI's `TestClient`, which is one.
        """
        self._http_client = http_client

    @classmethod
    def connect(cls, api_url: str, timeout_seconds: float) -> "SupportApiClient":
        """Build a client for an API at a URL.

        Args:
            api_url: The API's base URL, e.g. http://127.0.0.1:8080.
            timeout_seconds: How long one request, including a whole streamed turn, may take.

        Returns:
            The client.
        """
        return cls(httpx2.Client(base_url=api_url, timeout=timeout_seconds))

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http_client.close()

    def read_gate_mode(self) -> str:
        """Read who answers the approval gate: `blocking` (a person) or `auto` (the service).

        Raises:
            SupportApiError: The request failed or the API did not report a gate mode.
        """
        response_body = self._request_json("GET", "/health")
        try:
            return str(response_body["gate_mode"])
        except KeyError as error:
            raise SupportApiError("GET /health reported no gate_mode") from error

    def create_thread(self) -> str:
        """Start a conversation.

        Returns:
            The new thread's ID.

        Raises:
            SupportApiError: The request failed.
        """
        response_body = self._request_json("POST", "/threads")
        try:
            return str(response_body["thread_id"])
        except KeyError as error:
            raise SupportApiError("POST /threads returned no thread_id") from error

    def read_thread(self, thread_id: str) -> ThreadSnapshot:
        """Read a conversation's status, transcript and any pending write.

        Raises:
            SupportApiError: The request failed or the thread does not exist.
        """
        response_body = self._request_json("GET", f"/threads/{thread_id}")
        try:
            return ThreadSnapshot.model_validate(response_body)
        except ValidationError as error:
            raise SupportApiError(f"Unexpected thread shape: {error}") from error

    def send_customer_message(self, thread_id: str, content: str) -> list[TurnEvent]:
        """Send a customer message and wait for the turn to finish or pause.

        Returns:
            Every event of the turn.

        Raises:
            SupportApiError: The request failed.
        """
        return self._stream_turn(f"/threads/{thread_id}/messages", {"content": content})

    def decide_pending_action(
        self,
        thread_id: str,
        verdict: Literal["approve", "reject", "edit"],
        reason: str = "",
        edited_arguments: dict[str, Any] | None = None,
    ) -> list[TurnEvent]:
        """Approve, reject or edit the write waiting at the gate, and wait for the turn.

        Args:
            thread_id: The conversation.
            verdict: The decision.
            reason: Why; the agent is told it on a rejection.
            edited_arguments: The arguments to run instead, for `edit` only.

        Returns:
            Every event of the rest of the turn.

        Raises:
            SupportApiError: The request failed, e.g. nothing was waiting for approval.
        """
        decision: dict[str, Any] = {"verdict": verdict, "reason": reason}
        if edited_arguments is not None:
            decision["edited_arguments"] = edited_arguments
        return self._stream_turn(f"/threads/{thread_id}/resume", decision)

    def _request_json(self, method: str, path: str) -> dict[str, Any]:
        """Send a request and return its JSON body."""
        log_prefix = "SupportApiClient._request_json"
        try:
            response = self._http_client.request(method, path)
            response.raise_for_status()
            return response.json()
        except httpx2.HTTPStatusError as error:
            logger.warning("%s | %s %s -> %s", log_prefix, method, path, error.response.status_code)
            raise SupportApiError(_describe_status_error(error)) from error
        except (httpx2.HTTPError, json.JSONDecodeError) as error:
            logger.error("%s | %s %s failed: %s", log_prefix, method, path, error)
            raise SupportApiError(f"{method} {path} failed: {error}") from error

    def _stream_turn(self, path: str, request_body: dict[str, Any]) -> list[TurnEvent]:
        """POST to a streaming endpoint and collect the whole turn's events."""
        log_prefix = "SupportApiClient._stream_turn"
        try:
            with self._http_client.stream("POST", path, json=request_body) as response:
                if response.is_error:
                    response.read()
                    response.raise_for_status()
                events = parse_server_sent_events(list(response.iter_lines()))
        except httpx2.HTTPStatusError as error:
            logger.warning("%s | POST %s -> %s", log_prefix, path, error.response.status_code)
            raise SupportApiError(_describe_status_error(error)) from error
        except httpx2.HTTPError as error:
            logger.error("%s | POST %s failed: %s", log_prefix, path, error)
            raise SupportApiError(f"POST {path} failed: {error}") from error
        logger.info(
            "%s | POST %s events=%s", log_prefix, path, [event.event_type for event in events]
        )
        return events


def _describe_status_error(error: httpx2.HTTPStatusError) -> str:
    """Say what the API refused, using its `detail` when it sent one."""
    try:
        detail = error.response.json().get("detail", error.response.text)
    except (json.JSONDecodeError, AttributeError):
        detail = error.response.text
    return f"The support API answered {error.response.status_code}: {detail}"
