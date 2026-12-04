"""Hybrid policy search: BM25 and pgvector, fused by rank, then reranked."""

import re

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from support_agent.config import Settings
from support_agent.retrieval.index import PolicyClauseStore, TextEmbedder, ensure_policy_index
from support_agent.retrieval.policy_clauses import PolicyClause
from support_agent.retrieval.rerank import CrossEncoderReranker

WORD_PATTERN = re.compile(r"[a-z0-9]+")


class RetrievedClause(BaseModel):
    """A clause returned by a search."""

    clause_id: str
    section: str
    text: str
    relevance_score: float


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase words for BM25."""
    return WORD_PATTERN.findall(text.lower())


def fuse_rankings_by_reciprocal_rank(
    rankings: list[list[str]], fusion_rank_constant: int
) -> list[str]:
    """Combine rankings using ranks alone, because BM25 and cosine scores are not comparable.

    Args:
        rankings: Each ranking's IDs, best first.
        fusion_rank_constant: Larger values flatten the advantage of the top ranks.

    Returns:
        Every ID found, best first. Ties keep first-seen order.
    """
    fused_scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, clause_id in enumerate(ranking, start=1):
            fused_scores[clause_id] = fused_scores.get(clause_id, 0.0) + 1 / (
                fusion_rank_constant + rank
            )
    return sorted(fused_scores, key=lambda clause_id: fused_scores[clause_id], reverse=True)


class HybridPolicyRetriever:
    """Searches policy clauses. Holds its models, so one instance serves a whole run.

    Args:
        clauses: Every indexed clause.
        store: The clause store, for vector search.
        embedder: Embeds queries.
        reranker: Reranks the fused candidates.
        candidate_count: How many candidates each search method contributes.
        fusion_rank_constant: The constant used in reciprocal rank fusion.
    """

    def __init__(
        self,
        clauses: list[PolicyClause],
        store: PolicyClauseStore,
        embedder: TextEmbedder,
        reranker: CrossEncoderReranker,
        candidate_count: int,
        fusion_rank_constant: int,
    ) -> None:
        self._clauses_by_id = {clause.clause_id: clause for clause in clauses}
        self._ordered_clause_ids = [clause.clause_id for clause in clauses]
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._candidate_count = candidate_count
        self._fusion_rank_constant = fusion_rank_constant
        self._bm25_index = BM25Okapi([_tokenize(clause.searchable_text) for clause in clauses])

    def get_clause(self, clause_id: str) -> PolicyClause | None:
        """Look up one clause.

        Args:
            clause_id: The clause's ID.

        Returns:
            The clause, or None if no clause has this ID.
        """
        return self._clauses_by_id.get(clause_id)

    def search(self, query: str, result_count: int) -> list[RetrievedClause]:
        """Find the clauses most relevant to a query.

        Args:
            query: The search query.
            result_count: How many clauses to return.

        Returns:
            Clauses, most relevant first.

        Raises:
            RetrievalError: Vector search failed.
        """
        candidate_clause_ids = fuse_rankings_by_reciprocal_rank(
            [self._rank_by_keywords(query), self._rank_by_meaning(query)],
            self._fusion_rank_constant,
        )
        if not candidate_clause_ids:
            return []
        candidates = [self._clauses_by_id[clause_id] for clause_id in candidate_clause_ids]
        scores = self._reranker.score_documents(
            query, [clause.searchable_text for clause in candidates]
        )
        reranked_candidates = sorted(
            zip(candidates, scores, strict=True), key=lambda pair: pair[1], reverse=True
        )
        return [
            RetrievedClause(
                clause_id=clause.clause_id,
                section=clause.section,
                text=clause.text,
                relevance_score=score,
            )
            for clause, score in reranked_candidates[:result_count]
        ]

    def _rank_by_keywords(self, query: str) -> list[str]:
        """Rank clauses by BM25, leaving out those sharing no useful word with the query."""
        scores = self._bm25_index.get_scores(_tokenize(query))
        scored_clause_ids = sorted(
            zip(self._ordered_clause_ids, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            clause_id
            for clause_id, score in scored_clause_ids[: self._candidate_count]
            if score > 0
        ]

    def _rank_by_meaning(self, query: str) -> list[str]:
        """Rank clauses by embedding distance in pgvector."""
        return self._store.find_nearest_clause_ids(
            self._embedder.embed_query(query), self._candidate_count
        )


def build_policy_retriever(policy_text: str, settings: Settings) -> HybridPolicyRetriever:
    """Bring the index up to date and load everything a search needs.

    Args:
        policy_text: The policy document.
        settings: Application settings.

    Returns:
        A ready retriever.

    Raises:
        RetrievalError: A model could not be loaded, or the database could not be used.
    """
    store = PolicyClauseStore(
        settings.database_url.get_secret_value(), settings.database_connect_timeout_seconds
    )
    embedder = TextEmbedder(settings.embedding_model_name)
    clauses = ensure_policy_index(policy_text, store, embedder)
    return HybridPolicyRetriever(
        clauses,
        store,
        embedder,
        CrossEncoderReranker(settings.reranker_model_name),
        settings.retrieval_candidate_count,
        settings.retrieval_fusion_rank_constant,
    )
