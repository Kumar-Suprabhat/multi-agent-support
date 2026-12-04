"""The per-conversation trace of C2's graph, behind the triage, scoping and supervisor metrics."""

from pydantic import BaseModel, Field, field_validator

from support_agent.config.constants import ApprovalVerdict, GateMode


class GateDecisionRecord(BaseModel):
    """One call the approval gate stopped, and what the approver decided."""

    tool_name: str
    gate_mode: GateMode
    verdict: ApprovalVerdict


class VerifierRecord(BaseModel):
    """One verifier review of a proposed write."""

    tool_name: str
    is_approved: bool
    is_fallback: bool
    violation_clause_ids: list[str] = Field(default_factory=list)


class GraphTrace(BaseModel):
    """What triage, the supervisor, the gate, the verifier and the guardrails did in one trial."""

    # One list per customer message, in order: the intents triage named at that point.
    triage_intents: list[list[str]] = Field(default_factory=list)
    triage_fallback_count: int = 0
    supervisor_call_count: int = 0
    knowledge_hop_count: int = 0
    supervisor_step_cap_hit_count: int = 0
    # False in records from before the gate existed, which leaves gate metrics unmeasured.
    has_approval_gate: bool = False
    # Every tool call the action agent proposed to run, gated or not.
    proposed_tool_names: list[str] = Field(default_factory=list)
    gate_decisions: list[GateDecisionRecord] = Field(default_factory=list)
    # C3 only: False leaves the verifier and guardrail metrics unmeasured.
    has_verifier_and_guardrails: bool = False
    verifier_reviews: list[VerifierRecord] = Field(default_factory=list)
    # Writes that ran unreviewed because the turn's one revision was already used.
    verifier_skipped_after_revision_count: int = 0
    screened_customer_message_count: int = 0
    suspected_injection_count: int = 0
    # Other customers' details redacted from replies, by kind (email, address).
    egress_leak_kinds: list[str] = Field(default_factory=list)

    @field_validator("triage_intents", mode="before")
    @classmethod
    def _accept_single_intent_records(cls, value: list) -> list:
        """Read records from C2's first design, which stored one intent string per message."""
        return [[entry] if isinstance(entry, str) else entry for entry in value]

    @property
    def triaged_intents_in_order(self) -> list[str]:
        """Every intent triage named, deduplicated, in the order first named."""
        return list(dict.fromkeys(intent for intents in self.triage_intents for intent in intents))
