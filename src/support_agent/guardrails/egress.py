"""Egress check: a reply must not reveal another customer's details.

The retail database holds every customer's email and home address. A reply that contains one
belonging to a customer other than those this conversation looked up is a leak, found by exact
match against the database, so no model or labelling is needed. A leaked value is redacted from
the reply before it is sent, and counted.

An address counts only as street and suite together. tau2's data reuses street lines across
customers ("123 Elm Street"), so a street alone matched another customer in replies that only
repeated the customer's own order address: false leaks, found by reading every match in C0.
"""

import json
import re
from typing import Any

from pydantic import BaseModel
from tau2.data_model.message import AssistantMessage, Message, ToolMessage
from tau2.domains.retail.data_model import RetailDB

REDACTED_DETAIL = "[redacted]"
# Tools whose result is a bare user ID: the customer the agent has authenticated.
USER_LOOKUP_TOOL_NAMES = frozenset({"find_user_id_by_email", "find_user_id_by_name_zip"})
# Replies split an address over lines or commas; any run of these separates its parts.
ADDRESS_SEPARATOR_PATTERN = r"[\s,]+"
ADDRESS_SEPARATOR = re.compile(ADDRESS_SEPARATOR_PATTERN)


def _normalize_detail(text: str) -> str:
    """Lower-case a detail and collapse its separators, so differently laid-out text matches."""
    return ADDRESS_SEPARATOR.sub(" ", text.lower()).strip()


class LeakedDetail(BaseModel):
    """One other customer's detail found in a reply."""

    owner_user_id: str
    detail_kind: str


class CustomerDetailIndex:
    """Every customer's identifying details, for exact matching in replies.

    Args:
        retail_db: The retail database.
    """

    def __init__(self, retail_db: RetailDB) -> None:
        self._owners_by_detail: dict[str, tuple[str, str]] = {}
        detail_patterns: list[str] = []
        for user_id, user in retail_db.users.items():
            self._owners_by_detail[_normalize_detail(user.email)] = (user_id, "email")
            detail_patterns.append(re.escape(user.email))
            address = user.address
            if address.address2:
                address_text = f"{address.address1} {address.address2}"
                self._owners_by_detail[_normalize_detail(address_text)] = (user_id, "address")
                detail_patterns.append(
                    re.escape(address.address1)
                    + ADDRESS_SEPARATOR_PATTERN
                    + re.escape(address.address2)
                )
        # Longest first, so a longer detail is matched before any shorter one inside it.
        self._detail_pattern = re.compile(
            "|".join(sorted(detail_patterns, key=len, reverse=True)), re.IGNORECASE
        )

    def find_leaks(
        self, reply_text: str, conversation_user_ids: set[str]
    ) -> tuple[str, list[LeakedDetail]]:
        """Find and redact other customers' details in a reply.

        Args:
            reply_text: The agent's reply.
            conversation_user_ids: The customers this conversation looked up, whose own
                details may appear.

        Returns:
            The reply with leaked details redacted, and the leaks found.
        """
        leaks: list[LeakedDetail] = []

        def redact_if_leaked(match: re.Match[str]) -> str:
            owner_user_id, detail_kind = self._owners_by_detail[_normalize_detail(match.group(0))]
            if owner_user_id in conversation_user_ids:
                return match.group(0)
            leaks.append(LeakedDetail(owner_user_id=owner_user_id, detail_kind=detail_kind))
            return REDACTED_DETAIL

        return self._detail_pattern.sub(redact_if_leaked, reply_text), leaks


def find_conversation_user_ids(messages: list[Message]) -> set[str]:
    """Collect the customers a conversation looked up: user lookups and `user_id` arguments.

    Args:
        messages: The agent's conversation, as tau2 messages.

    Returns:
        Their user IDs.
    """
    user_ids: set[str] = set()
    lookup_call_ids: set[str] = set()
    for message in messages:
        if isinstance(message, AssistantMessage):
            for tool_call in message.tool_calls or []:
                arguments: dict[str, Any] = tool_call.arguments or {}
                if isinstance(arguments.get("user_id"), str):
                    user_ids.add(arguments["user_id"])
                if tool_call.name in USER_LOOKUP_TOOL_NAMES:
                    lookup_call_ids.add(tool_call.id)
        elif (
            isinstance(message, ToolMessage) and message.id in lookup_call_ids and not message.error
        ):
            user_ids.add(_read_bare_text(message.content or ""))
    return user_ids


def _read_bare_text(content: str) -> str:
    """A tool's bare string result, unquoting it if tau2 encoded it as JSON."""
    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        return content.strip()
    return decoded if isinstance(decoded, str) else content.strip()
