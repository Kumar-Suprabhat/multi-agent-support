"""A typed client of the support API, for thin clients: the UI and the support-agent MCP server."""

from support_agent.api_client.support_api_client import (
    PendingAction,
    SupportApiClient,
    SupportApiError,
    ThreadSnapshot,
    TranscriptLine,
    TurnEvent,
)

__all__ = [
    "PendingAction",
    "SupportApiClient",
    "SupportApiError",
    "ThreadSnapshot",
    "TranscriptLine",
    "TurnEvent",
]
