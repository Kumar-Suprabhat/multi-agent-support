"""Reranks retrieval candidates with a local cross-encoder."""

from collections.abc import Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder

from support_agent.retrieval.policy_clauses import RetrievalError


class CrossEncoderReranker:
    """Scores each candidate against the query, reading both together.

    Args:
        model_name: A fastembed cross-encoder model name.

    Raises:
        RetrievalError: The model could not be downloaded or loaded.
    """

    def __init__(self, model_name: str) -> None:
        try:
            self._model = TextCrossEncoder(model_name)
        except (OSError, ValueError, RuntimeError) as error:
            raise RetrievalError(f"Could not load reranker {model_name}: {error}") from error

    def score_documents(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score documents against a query.

        Args:
            query: The search query.
            documents: The candidate texts.

        Returns:
            One score per document, higher meaning more relevant.
        """
        return [float(score) for score in self._model.rerank(query, documents)]
