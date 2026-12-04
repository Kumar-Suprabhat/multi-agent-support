"""Named constants shared across the application."""

from enum import StrEnum
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = REPO_ROOT / ".env"
BENCHMARK_DOMAIN = "retail"
# Stops a model looping forever inside one turn on calls the agent answers itself: policy
# questions in C1, and calls outside the session's scope.
MAX_INTERNAL_TOOL_ROUNDS_PER_TURN = 5
# The supervisor's model calls per customer message, after which C2 goes to the action agent.
MAX_SUPERVISOR_STEPS_PER_TURN = 3
# Rejected proposals the action agent may follow with a new one in a single turn. Higher than
# the internal-round cap because a task can hold several writes, each rejected in turn.
MAX_GATE_REJECTIONS_PER_TURN = 10
# The verifier's one bounded revision loop: after it rejects a proposal
# once in a turn, the agent's next proposal in that turn runs unreviewed.
MAX_VERIFIER_REJECTIONS_PER_TURN = 1
# Model and tool steps the API service runs for one customer message before it gives up.
MAX_SERVICE_STEPS_PER_CUSTOMER_MESSAGE = 30


class ModelBackend(StrEnum):
    """Backends that can serve every model tier."""

    OPENROUTER = "openrouter"
    OPENAI = "openai"
    VLLM = "vllm"


class ModelTier(StrEnum):
    """Capability tiers. Call sites name a tier, never a model."""

    CHEAP = "cheap"
    MID = "mid"
    STRONG = "strong"


class GateMode(StrEnum):
    """Approval gate behaviours.

    The gate decides the same way in all three; they differ only in who answers. `blocking`
    pauses for a person, `scripted` pauses for a test fixture, and `auto` never pauses.
    """

    BLOCKING = "blocking"
    AUTO = "auto"
    SCRIPTED = "scripted"


class ApprovalVerdict(StrEnum):
    """The answers an approver can give to a gated tool call."""

    APPROVE = "approve"
    REJECT = "reject"
    EDIT = "edit"
