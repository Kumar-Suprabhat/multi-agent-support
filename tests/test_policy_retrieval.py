"""Policy retrieval: clause splitting, rank fusion, reranking, and the real pgvector store."""

import os

import numpy
import pytest
from tau2.registry import registry

from support_agent.config.constants import BENCHMARK_DOMAIN
from support_agent.retrieval.hybrid import HybridPolicyRetriever, fuse_rankings_by_reciprocal_rank
from support_agent.retrieval.index import (
    PolicyClauseStore,
    build_index_fingerprint,
    ensure_policy_index,
)
from support_agent.retrieval.policy_clauses import (
    PolicyClause,
    RetrievalError,
    extract_always_applicable_rules,
    split_policy_into_clauses,
)

STORE_TEST_DATABASE_URL_VARIABLE = "POLICY_STORE_TEST_DATABASE_URL"
STORE_TEST_TABLE = "policy_clauses_test"
CONNECT_TIMEOUT_SECONDS = 2
SAMPLE_POLICY = """# Title

Opening rule.

The tools are:

- one
- two

## Cancel order

Only pending orders.

### Reasons

No other reasons.
"""


def read_real_policy():
    return registry.get_env_constructor(BENCHMARK_DOMAIN)().get_policy()


class FakeEmbedder:
    model_name = "fake-model"

    def __init__(self):
        self.embedded_batches = []

    def embed_clauses(self, clause_texts):
        self.embedded_batches.append(list(clause_texts))
        return [[float(index), 1.0, 0.0] for index, _text in enumerate(clause_texts)]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FakeStore:
    def __init__(self, fingerprint=None, clauses=None, nearest_clause_ids=None):
        self.fingerprint = fingerprint
        self.clauses = clauses or []
        self.nearest_clause_ids = nearest_clause_ids or []
        self.replace_call_count = 0

    def read_index_fingerprint(self):
        return self.fingerprint

    def load_clauses(self):
        return self.clauses

    def replace_clauses(self, clauses, embeddings, index_fingerprint):
        self.replace_call_count += 1
        self.clauses = clauses
        self.fingerprint = index_fingerprint

    def find_nearest_clause_ids(self, query_embedding, result_count):
        return self.nearest_clause_ids[:result_count]


class FakeReranker:
    """Ranks documents by how many times they contain a chosen word."""

    def __init__(self, preferred_word):
        self.preferred_word = preferred_word
        self.scored_document_counts = []

    def score_documents(self, query, documents):
        self.scored_document_counts.append(len(documents))
        return [float(document.count(self.preferred_word)) for document in documents]


def build_retriever(clauses, nearest_clause_ids, preferred_word="refund"):
    return HybridPolicyRetriever(
        clauses,
        FakeStore(nearest_clause_ids=nearest_clause_ids),
        FakeEmbedder(),
        FakeReranker(preferred_word),
        candidate_count=3,
        fusion_rank_constant=60,
    )


def test_clauses_keep_their_section_path_and_lists_stay_with_their_introduction():
    clauses = split_policy_into_clauses(SAMPLE_POLICY)
    assert [(clause.clause_id, clause.section, clause.text) for clause in clauses] == [
        ("general-rules-1", "General rules", "Opening rule."),
        ("general-rules-2", "General rules", "The tools are:\n- one\n- two"),
        ("cancel-order-1", "Cancel order", "Only pending orders."),
        ("reasons-1", "Cancel order > Reasons", "No other reasons."),
    ]


def test_always_applicable_rules_are_the_general_sections_of_the_real_policy():
    general_rules = extract_always_applicable_rules(read_real_policy())
    assert general_rules.startswith("## General rules\n\n")
    assert "authenticate the user identity" in general_rules
    assert "## Generic action rules" in general_rules
    assert "collected into a list" in general_rules
    assert "no longer needed" not in general_rules
    assert "## Cancel pending order" not in general_rules


def test_always_applicable_rules_fail_loudly_when_a_section_is_missing():
    with pytest.raises(RetrievalError):
        extract_always_applicable_rules(SAMPLE_POLICY)


def test_every_line_of_the_real_policy_reaches_a_clause_with_a_unique_id():
    policy_text = read_real_policy()
    clauses = split_policy_into_clauses(policy_text)
    assert len({clause.clause_id for clause in clauses}) == len(clauses)
    indexed_text = "\n".join(clause.text for clause in clauses)
    for line in policy_text.splitlines():
        if line.strip() and not line.startswith("#"):
            assert line.strip() in indexed_text


def test_a_clause_found_by_both_methods_outranks_one_found_by_either():
    fused = fuse_rankings_by_reciprocal_rank([["a", "shared"], ["shared", "b"]], 60)
    assert fused[0] == "shared"
    assert set(fused) == {"a", "b", "shared"}


def test_search_fuses_both_methods_then_lets_the_reranker_decide():
    clauses = [
        PolicyClause(clause_id="keyword", section="S", text="cancel an order"),
        PolicyClause(clause_id="meaning", section="S", text="refund refund to the original card"),
        PolicyClause(clause_id="unrelated", section="S", text="times are in EST"),
    ]
    retriever = build_retriever(clauses, nearest_clause_ids=["meaning"])
    retrieved = retriever.search("cancel", result_count=2)
    assert [clause.clause_id for clause in retrieved] == ["meaning", "keyword"]
    assert retrieved[0].relevance_score > retrieved[1].relevance_score


def test_search_stops_at_the_requested_count_and_get_clause_looks_up_by_id():
    clauses = [
        PolicyClause(clause_id=f"clause-{index}", section="S", text=f"refund rule {index}")
        for index in range(3)
    ]
    retriever = build_retriever(clauses, nearest_clause_ids=["clause-0", "clause-1", "clause-2"])
    assert len(retriever.search("refund", result_count=2)) == 2
    assert retriever.get_clause("clause-1").text == "refund rule 1"
    assert retriever.get_clause("missing") is None


def test_index_is_built_when_missing_and_left_alone_when_current():
    store, embedder = FakeStore(), FakeEmbedder()
    built_clauses = ensure_policy_index(SAMPLE_POLICY, store, embedder)
    assert store.replace_call_count == 1
    assert built_clauses == split_policy_into_clauses(SAMPLE_POLICY)
    assert ensure_policy_index(SAMPLE_POLICY, store, embedder) == built_clauses
    assert store.replace_call_count == 1
    assert len(embedder.embedded_batches) == 1


def test_index_is_rebuilt_when_the_policy_or_the_model_changes():
    store, embedder = FakeStore(), FakeEmbedder()
    ensure_policy_index(SAMPLE_POLICY, store, embedder)
    ensure_policy_index(SAMPLE_POLICY + "\nNew rule.\n", store, embedder)
    assert store.replace_call_count == 2
    assert build_index_fingerprint("text", "one") != build_index_fingerprint("text", "two")


def test_store_without_a_database_url_is_a_typed_error():
    with pytest.raises(RetrievalError, match="DATABASE_URL"):
        PolicyClauseStore("", CONNECT_TIMEOUT_SECONDS)


def test_store_reports_an_unreachable_database_as_a_typed_error():
    store = PolicyClauseStore("postgresql://nobody:wrong@127.0.0.1:1/none", CONNECT_TIMEOUT_SECONDS)
    with pytest.raises(RetrievalError, match="Could not read"):
        store.read_index_fingerprint()


@pytest.mark.skipif(
    not os.environ.get(STORE_TEST_DATABASE_URL_VARIABLE),
    reason=f"{STORE_TEST_DATABASE_URL_VARIABLE} is not set, so no Postgres to test against",
)
def test_store_round_trip_against_real_pgvector():
    store = PolicyClauseStore(
        os.environ[STORE_TEST_DATABASE_URL_VARIABLE], CONNECT_TIMEOUT_SECONDS, STORE_TEST_TABLE
    )
    clauses = [
        PolicyClause(clause_id="near", section="S", text="close to the query"),
        PolicyClause(clause_id="far", section="S", text="far from the query"),
    ]
    # NumPy arrays, because that is what fastembed returns.
    embeddings = [numpy.array([1.0, 0.0, 0.0]), numpy.array([0.0, 1.0, 0.0])]
    store.replace_clauses(clauses, embeddings, "fingerprint-1")
    assert store.read_index_fingerprint() == "fingerprint-1"
    assert store.load_clauses() == clauses
    assert store.find_nearest_clause_ids(numpy.array([0.9, 0.1, 0.0]), 2) == ["near", "far"]
