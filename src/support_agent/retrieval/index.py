"""Embeds policy clauses and keeps them in Postgres with pgvector.

Usage:
    python -m support_agent.retrieval.index

Every run also rebuilds the index by itself when it is missing or out of date, so this command
is only needed to build it ahead of time.
"""

import hashlib
import logging
import sys
from collections.abc import Sequence
from typing import Any

import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector
from psycopg import sql
from pydantic import ValidationError

from support_agent.config import Settings, get_settings
from support_agent.retrieval.policy_clauses import (
    PolicyClause,
    RetrievalError,
    split_policy_into_clauses,
)

logger = logging.getLogger(__name__)

POLICY_CLAUSES_TABLE = "policy_clauses"
EXIT_CODE_SUCCESS = 0
EXIT_CODE_SETUP_FAILED = 2


class TextEmbedder:
    """Embeds text with a local model, so retrieval needs no API key on any backend.

    Args:
        model_name: A fastembed model name.

    Raises:
        RetrievalError: The model could not be downloaded or loaded.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        try:
            self._model = TextEmbedding(model_name)
        except (OSError, ValueError, RuntimeError) as error:
            raise RetrievalError(f"Could not load embedding model {model_name}: {error}") from error

    def embed_clauses(self, clause_texts: Sequence[str]) -> list[Any]:
        """Embed clauses for storage.

        Args:
            clause_texts: The texts to embed.

        Returns:
            One vector per text.
        """
        return list(self._model.passage_embed(clause_texts))

    def embed_query(self, query: str) -> Any:
        """Embed a search query, which this model family treats differently from a passage.

        Args:
            query: The search query.

        Returns:
            The query's vector.
        """
        return next(iter(self._model.query_embed(query)))


class PolicyClauseStore:
    """Stores clauses and their embeddings in one derived table, safe to drop and rebuild.

    Args:
        database_url: Postgres connection string.
        connect_timeout_seconds: How long to wait for a connection.
        table_name: The table to use.

    Raises:
        RetrievalError: No connection string is configured.
    """

    def __init__(
        self,
        database_url: str,
        connect_timeout_seconds: int,
        table_name: str = POLICY_CLAUSES_TABLE,
    ) -> None:
        if not database_url:
            raise RetrievalError("DATABASE_URL is not set, so the policy index cannot be reached")
        self._database_url = database_url
        self._connect_timeout_seconds = connect_timeout_seconds
        self._table = sql.Identifier(table_name)

    def _connect(self) -> psycopg.Connection:
        """Open a connection. Without a timeout, an unanswered address waits forever on Windows."""
        return psycopg.connect(self._database_url, connect_timeout=self._connect_timeout_seconds)

    def read_index_fingerprint(self) -> str | None:
        """Read the fingerprint of what was last indexed.

        Returns:
            The fingerprint, or None if nothing has been indexed.

        Raises:
            RetrievalError: The database could not be reached.
        """
        query = sql.SQL("SELECT index_fingerprint FROM {} LIMIT 1").format(self._table)
        try:
            with self._connect() as connection:
                row = connection.execute(query).fetchone()
        except psycopg.errors.UndefinedTable:
            return None
        except psycopg.Error as error:
            raise RetrievalError(f"Could not read the policy index: {error}") from error
        return row[0] if row else None

    def replace_clauses(
        self, clauses: list[PolicyClause], embeddings: list[Any], index_fingerprint: str
    ) -> None:
        """Replace the whole index in one transaction.

        Args:
            clauses: The clauses, in document order.
            embeddings: One vector per clause.
            index_fingerprint: Identifies the policy text and model that produced them.

        Raises:
            RetrievalError: The database could not be written.
        """
        insert_statement = sql.SQL(
            "INSERT INTO {} (clause_id, position, section, clause_text, index_fingerprint, "
            "embedding) VALUES (%s, %s, %s, %s, %s, %s)"
        ).format(self._table)
        # Dropped, not emptied, because a new embedding model can change the vector size.
        create_statement = sql.SQL(
            "CREATE TABLE {} (clause_id text PRIMARY KEY, position integer NOT NULL, "
            "section text NOT NULL, clause_text text NOT NULL, index_fingerprint text NOT NULL, "
            "embedding vector({}) NOT NULL)"
        ).format(self._table, sql.Literal(len(embeddings[0])))
        try:
            with self._connect() as connection:
                connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                register_vector(connection)
                connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
                connection.execute(create_statement)
                for position, (clause, embedding) in enumerate(
                    zip(clauses, embeddings, strict=True)
                ):
                    connection.execute(
                        insert_statement,
                        (
                            clause.clause_id,
                            position,
                            clause.section,
                            clause.text,
                            index_fingerprint,
                            embedding,
                        ),
                    )
        except psycopg.Error as error:
            raise RetrievalError(f"Could not write the policy index: {error}") from error

    def load_clauses(self) -> list[PolicyClause]:
        """Load every clause, in document order.

        Returns:
            The clauses.

        Raises:
            RetrievalError: The database could not be read.
        """
        query = sql.SQL("SELECT clause_id, section, clause_text FROM {} ORDER BY position").format(
            self._table
        )
        try:
            with self._connect() as connection:
                rows = connection.execute(query).fetchall()
        except psycopg.Error as error:
            raise RetrievalError(f"Could not load the policy index: {error}") from error
        return [
            PolicyClause(clause_id=clause_id, section=section, text=clause_text)
            for clause_id, section, clause_text in rows
        ]

    def find_nearest_clause_ids(self, query_embedding: Any, result_count: int) -> list[str]:
        """Find the clauses closest to a query by cosine distance.

        Args:
            query_embedding: The query's vector.
            result_count: How many clause IDs to return.

        Returns:
            Clause IDs, nearest first.

        Raises:
            RetrievalError: The database could not be read.
        """
        # An exact scan: with a few dozen rows, an approximate index would save nothing.
        query = sql.SQL("SELECT clause_id FROM {} ORDER BY embedding <=> %s LIMIT %s").format(
            self._table
        )
        try:
            with self._connect() as connection:
                register_vector(connection)
                rows = connection.execute(query, (query_embedding, result_count)).fetchall()
        except psycopg.Error as error:
            raise RetrievalError(f"Could not search the policy index: {error}") from error
        return [row[0] for row in rows]


def build_index_fingerprint(policy_text: str, embedding_model_name: str) -> str:
    """Identify an index by the text and model that produced it.

    Args:
        policy_text: The policy document.
        embedding_model_name: The embedding model.

    Returns:
        A hash that changes when either changes.
    """
    return hashlib.sha256(f"{embedding_model_name}\n{policy_text}".encode()).hexdigest()


def ensure_policy_index(
    policy_text: str, store: PolicyClauseStore, embedder: TextEmbedder
) -> list[PolicyClause]:
    """Rebuild the index only if the policy or the model has changed.

    Args:
        policy_text: The policy document.
        store: The clause store.
        embedder: The embedding model.

    Returns:
        The indexed clauses.

    Raises:
        RetrievalError: The index could not be read or written.
    """
    log_prefix = "ensure_policy_index"
    index_fingerprint = build_index_fingerprint(policy_text, embedder.model_name)
    if store.read_index_fingerprint() == index_fingerprint:
        logger.info("%s | index is current", log_prefix)
        return store.load_clauses()
    clauses = split_policy_into_clauses(policy_text)
    embeddings = embedder.embed_clauses([clause.searchable_text for clause in clauses])
    store.replace_clauses(clauses, embeddings, index_fingerprint)
    logger.info("%s | indexed clause_count=%d", log_prefix, len(clauses))
    return clauses


def main() -> int:
    """Build the policy index from the benchmark's policy document.

    Returns:
        A process exit code.
    """
    # Imported here because loading tau2 is slow and only this command needs it.
    from tau2.registry import registry

    from support_agent.config.constants import BENCHMARK_DOMAIN

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings: Settings
    try:
        settings = get_settings()
        policy_text = registry.get_env_constructor(BENCHMARK_DOMAIN)().get_policy()
        store = PolicyClauseStore(
            settings.database_url.get_secret_value(), settings.database_connect_timeout_seconds
        )
        ensure_policy_index(policy_text, store, TextEmbedder(settings.embedding_model_name))
    except (RetrievalError, OSError, ValidationError) as error:
        logger.error("main | could not build the policy index: %s", error)
        return EXIT_CODE_SETUP_FAILED
    return EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
