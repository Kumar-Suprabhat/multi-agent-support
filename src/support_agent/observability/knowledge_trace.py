"""The per-conversation trace of policy questions, behind the citation and abstention rates."""

from pydantic import BaseModel


class KnowledgeConsultation(BaseModel):
    """One question put to the knowledge agent and how it was answered."""

    question: str
    answer: str
    cited_clause_ids: list[str]
    confidence: float
    is_abstention: bool
