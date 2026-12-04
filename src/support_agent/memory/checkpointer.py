"""Short-term memory: where C2's graph state and the API's threads are saved.

The graph state is saved by LangGraph's `PostgresSaver`, keyed by thread ID, so a turn paused at
the approval gate survives a restart. The service's own per-thread record (the conversation the
model sees and the tool calls already run) lives in LangGraph's `PostgresStore` beside it.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.store.postgres import PostgresStore
from psycopg import OperationalError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout
from tau2.data_model.message import AssistantMessage, ToolCall

from support_agent.agents.knowledge_agent import KnowledgeAnswer, PolicyCitation
from support_agent.agents.supervisor_agent import Route
from support_agent.agents.triage_agent import Triage
from support_agent.agents.verifier_agent import PolicyViolation, Verdict
from support_agent.config.constants import ApprovalVerdict
from support_agent.graph.approval_gate import (
    ApprovalDecision,
    ApprovalRequest,
    GatedToolCall,
    GateRejection,
    WriteReview,
)
from support_agent.graph.state import AnsweredPolicyQuestion
from support_agent.mcp_client.tool_scoping import SupportIntent

logger = logging.getLogger(__name__)

# Every non-builtin type the graph state can hold. Deserialising a checkpoint can construct
# objects, so only these are allowed; anything else is refused rather than trusted.
CHECKPOINTED_STATE_TYPES: tuple[type, ...] = (
    AnsweredPolicyQuestion,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalVerdict,
    AssistantMessage,
    GateRejection,
    GatedToolCall,
    KnowledgeAnswer,
    PolicyCitation,
    PolicyViolation,
    Route,
    SupportIntent,
    ToolCall,
    Triage,
    Verdict,
    WriteReview,
)
POOL_MAX_SIZE = 10


class PersistenceUnavailableError(Exception):
    """Postgres could not be reached to save or load conversations."""


@dataclass(frozen=True)
class PostgresPersistence:
    """The two Postgres-backed stores the API service needs."""

    checkpointer: PostgresSaver
    thread_store: PostgresStore


def build_checkpoint_serializer() -> JsonPlusSerializer:
    """Build a serializer that can only rebuild the graph's own types.

    Returns:
        LangGraph's serializer restricted to its safe built-ins plus `CHECKPOINTED_STATE_TYPES`.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=None).with_msgpack_allowlist(
        CHECKPOINTED_STATE_TYPES
    )


@contextmanager
def open_postgres_persistence(
    database_url: str, connect_timeout_seconds: int
) -> Iterator[PostgresPersistence]:
    """Open a connection pool and the checkpoint and thread stores on it, creating their tables.

    Args:
        database_url: The Postgres connection string.
        connect_timeout_seconds: How long one connection attempt may take.

    Yields:
        The checkpointer and thread store, valid until the block ends.

    Raises:
        PersistenceUnavailableError: Postgres could not be reached or its tables created.
    """
    log_prefix = "open_postgres_persistence"
    connection_options = {
        "autocommit": True,
        "row_factory": dict_row,
        # Prepared statements break behind poolers such as PgBouncer; LangGraph recommends 0.
        "prepare_threshold": 0,
        "connect_timeout": connect_timeout_seconds,
    }
    pool = ConnectionPool(
        database_url,
        max_size=POOL_MAX_SIZE,
        kwargs=connection_options,
        timeout=connect_timeout_seconds,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=connect_timeout_seconds)
        checkpointer = PostgresSaver(pool, serde=build_checkpoint_serializer())
        thread_store = PostgresStore(pool)
        checkpointer.setup()
        thread_store.setup()
    except (OperationalError, PoolTimeout) as error:
        logger.error("%s | could not prepare Postgres error=%s", log_prefix, error)
        pool.close()
        raise PersistenceUnavailableError(f"Postgres is not available: {error}") from error
    logger.info("%s | checkpointer and thread store ready", log_prefix)
    try:
        yield PostgresPersistence(checkpointer=checkpointer, thread_store=thread_store)
    finally:
        pool.close()
