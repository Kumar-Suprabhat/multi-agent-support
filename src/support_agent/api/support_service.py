"""The support service behind the API: conversations that can pause for approval and resume.

The service plays the part tau2's orchestrator plays in benchmark runs: it hands each customer
message to C2's agent, runs the tool calls the approval gate let through, and feeds the results
back until the agent replies in words. It holds no business logic of its own; the agents decide.

Every step is saved, so a thread survives a restart:

- the graph state, including a turn paused at the gate, in LangGraph's checkpointer;
- the conversation the model sees and the tool calls already run, in the thread store.

After a restart the retail database is rebuilt by replaying the tool calls already run, the way
tau2 rebuilds it for grading, because the demo database lives in memory.
"""

import logging
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import BaseModel, Field
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)

from support_agent.agents.supervised_support_agent import SupervisedSupportAgent, TurnOutcome
from support_agent.agents.support_system import (
    build_supervised_support_agent,
    open_support_environment,
)
from support_agent.config.constants import MAX_SERVICE_STEPS_PER_CUSTOMER_MESSAGE, GateMode
from support_agent.config.settings import Settings
from support_agent.graph.approval_gate import ApprovalDecision, ApprovalRequest
from support_agent.mcp_client.tau2_environment import McpBackedEnvironment
from support_agent.observability.cost import UsageMeter
from support_agent.observability.tracing import (
    LANGFUSE_TRACE_INPUT,
    LANGFUSE_TRACE_OUTPUT,
    set_trace_attributes,
)
from support_agent.providers import ModelProvider
from support_agent.retrieval.hybrid import HybridPolicyRetriever

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

THREAD_STORE_NAMESPACE = ("support_threads",)
TURN_SPAN_NAME = "support_turn"
CUSTOMER_MESSAGE_TRACE_NAME = "customer message"
APPROVAL_DECISION_TRACE_NAME = "approval decision"
API_TRACE_TAG = "api"
PAUSED_FOR_TOOL_ATTRIBUTE = "support_agent.paused_for_tool"
MESSAGE_TYPES_BY_ROLE: dict[str, type[Message]] = {
    "user": UserMessage,
    "assistant": AssistantMessage,
    "tool": ToolMessage,
}


class ThreadStatus(StrEnum):
    """Where a conversation stands."""

    ACTIVE = "active"
    AWAITING_APPROVAL = "awaiting_approval"
    EXPIRED = "expired"


class ThreadNotFoundError(Exception):
    """No thread has this ID."""


class ThreadExpiredError(Exception):
    """The thread waited for approval longer than APPROVAL_TTL_SECONDS."""


class ThreadStateConflictError(Exception):
    """The request does not fit the thread's status, e.g. a message while approval is pending."""


class ExecutedToolCall(BaseModel):
    """A tool call that reached the retail tools, kept so the database can be rebuilt."""

    name: str
    arguments: dict[str, Any]


class TranscriptEntry(BaseModel):
    """One spoken message, as a client would show it."""

    role: Literal["customer", "assistant"]
    content: str


class SupportThread(BaseModel):
    """Everything the service saves about one conversation, apart from the graph state."""

    thread_id: str
    status: ThreadStatus = ThreadStatus.ACTIVE
    created_at: datetime
    updated_at: datetime
    approval_requested_at: datetime | None = None
    pending_approval: ApprovalRequest | None = None
    # The agent's private conversation, as tau2 messages in JSON form.
    agent_messages: list[dict[str, Any]] = Field(default_factory=list)
    executed_tool_calls: list[ExecutedToolCall] = Field(default_factory=list)
    transcript: list[TranscriptEntry] = Field(default_factory=list)


class ServiceEventType(StrEnum):
    """The kinds of event streamed to a client during a turn."""

    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL_REQUIRED = "approval_required"
    ASSISTANT_MESSAGE = "assistant_message"
    TURN_COMPLETE = "turn_complete"
    ERROR = "error"


class ServiceEvent(BaseModel):
    """One streamed event, with a typed payload in `data`."""

    event_type: ServiceEventType
    data: dict[str, Any]


def serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Turn tau2 messages into JSON-ready dicts, keeping each message's role."""
    return [message.model_dump(mode="json") for message in messages]


def _use_turn_span(turn_span: Span) -> AbstractContextManager[Span]:
    """Make a turn's span current for one step that does not yield.

    A turn streams through a generator, which the server may resume on another thread, so the
    span cannot stay current across a `yield`. Errors are recorded once, at the stream boundary.
    """
    return trace.use_span(turn_span, record_exception=False, set_status_on_exception=False)


def deserialize_messages(message_dicts: list[dict[str, Any]]) -> list[Message]:
    """Rebuild tau2 messages from `serialize_messages` output, choosing each type by role.

    Raises:
        ValueError: A message has an unknown role or does not validate.
    """
    messages = []
    for message_dict in message_dicts:
        message_type = MESSAGE_TYPES_BY_ROLE.get(message_dict.get("role", ""))
        if message_type is None:
            raise ValueError(f"Unknown message role: {message_dict.get('role')!r}")
        messages.append(message_type.model_validate(message_dict))
    return messages


@dataclass
class ThreadRuntime:
    """The live objects behind one open thread: its MCP connections, agent and conversation."""

    exit_stack: ExitStack
    environment: McpBackedEnvironment
    agent: SupervisedSupportAgent
    agent_state: LLMAgentState
    lock: threading.Lock = field(default_factory=threading.Lock)


class SupportService:
    """Runs support conversations for the API, one saved thread per conversation.

    Args:
        settings: Application settings.
        provider: The model provider.
        policy_retriever: The loaded retriever behind the policy server.
        checkpointer: Where graph state is saved; Postgres in the service.
        thread_store: Where thread records are saved; Postgres in the service.
        gate_mode: `blocking` to pause writes for a person, or `auto` to approve and log them.
    """

    def __init__(
        self,
        settings: Settings,
        provider: ModelProvider,
        policy_retriever: HybridPolicyRetriever,
        checkpointer: BaseCheckpointSaver,
        thread_store: BaseStore,
        gate_mode: GateMode,
    ) -> None:
        if gate_mode is GateMode.SCRIPTED:
            raise ValueError("The service runs in blocking or auto mode; scripted is for tests")
        self._settings = settings
        self._provider = provider
        self._policy_retriever = policy_retriever
        self._checkpointer = checkpointer
        self._thread_store = thread_store
        self._gate_mode = gate_mode
        self._runtimes: dict[str, ThreadRuntime] = {}
        self._runtimes_lock = threading.Lock()

    @property
    def gate_mode(self) -> GateMode:
        """Who answers the approval gate: a person (`blocking`) or the service itself (`auto`)."""
        return self._gate_mode

    def create_thread(self) -> SupportThread:
        """Start a new conversation.

        Returns:
            The new thread.
        """
        now = datetime.now(UTC)
        thread = SupportThread(thread_id=str(uuid.uuid4()), created_at=now, updated_at=now)
        self._save_thread(thread)
        logger.info("SupportService.create_thread | thread_id=%s", thread.thread_id)
        return thread

    def get_thread(self, thread_id: str) -> SupportThread:
        """Load a thread, expiring it first if its approval wait has run out.

        Raises:
            ThreadNotFoundError: No thread has this ID.
        """
        thread = self._load_thread(thread_id)
        if self._has_approval_expired(thread):
            thread.status = ThreadStatus.EXPIRED
            self._save_thread(thread)
            logger.warning("SupportService.get_thread | approval expired thread_id=%s", thread_id)
        return thread

    def send_customer_message(self, thread_id: str, content: str) -> Iterator[ServiceEvent]:
        """Check the thread can take a message, then return the turn's event stream.

        Args:
            thread_id: The conversation.
            content: What the customer wrote.

        Returns:
            Events up to the agent's reply or a pause for approval.

        Raises:
            ThreadNotFoundError: No thread has this ID.
            ThreadExpiredError: The thread has expired.
            ThreadStateConflictError: The thread is waiting for an approval decision.
        """
        thread = self._load_open_thread(thread_id)
        if thread.status is ThreadStatus.AWAITING_APPROVAL:
            raise ThreadStateConflictError("This thread is waiting for an approval decision")
        return self._stream_customer_turn(thread, content)

    def resume_thread(self, thread_id: str, decision: ApprovalDecision) -> Iterator[ServiceEvent]:
        """Check the thread is paused, then return the event stream that continues it.

        Args:
            thread_id: The conversation.
            decision: The approver's decision on the pending request.

        Returns:
            Events up to the agent's reply or the next pause.

        Raises:
            ThreadNotFoundError: No thread has this ID.
            ThreadExpiredError: The thread has expired.
            ThreadStateConflictError: The thread is not waiting for a decision.
        """
        thread = self._load_open_thread(thread_id)
        if thread.status is not ThreadStatus.AWAITING_APPROVAL:
            raise ThreadStateConflictError("This thread is not waiting for an approval decision")
        return self._stream_resumed_turn(thread, decision)

    def close(self) -> None:
        """Close every open thread's connections. Saved threads stay resumable."""
        with self._runtimes_lock:
            runtimes = list(self._runtimes.values())
            self._runtimes.clear()
        for runtime in runtimes:
            runtime.exit_stack.close()

    def _stream_customer_turn(self, thread: SupportThread, content: str) -> Iterator[ServiceEvent]:
        """Run the agent on a new customer message, streaming each step."""
        turn_span = self._start_turn_span(thread, CUSTOMER_MESSAGE_TRACE_NAME, content)
        try:
            with _use_turn_span(turn_span):
                runtime = self._get_runtime(thread)
            with runtime.lock:
                thread.transcript.append(TranscriptEntry(role="customer", content=content))
                yield from self._run_turn_safely(
                    thread,
                    runtime,
                    turn_span,
                    lambda: runtime.agent.start_turn(
                        UserMessage(role="user", content=content), runtime.agent_state
                    ),
                )
        finally:
            turn_span.end()

    def _stream_resumed_turn(
        self, thread: SupportThread, decision: ApprovalDecision
    ) -> Iterator[ServiceEvent]:
        """Continue a paused turn with the approver's decision, streaming each step."""
        turn_span = self._start_turn_span(
            thread, APPROVAL_DECISION_TRACE_NAME, decision.model_dump_json()
        )
        try:
            with _use_turn_span(turn_span):
                runtime = self._get_runtime(thread)
                logger.info(
                    "SupportService._stream_resumed_turn | thread_id=%s verdict=%s",
                    thread.thread_id,
                    decision.verdict,
                )
            with runtime.lock:
                thread.status = ThreadStatus.ACTIVE
                thread.pending_approval = None
                thread.approval_requested_at = None
                yield from self._run_turn_safely(
                    thread,
                    runtime,
                    turn_span,
                    lambda: runtime.agent.resume_turn(decision, runtime.agent_state),
                )
        finally:
            turn_span.end()

    def _start_turn_span(self, thread: SupportThread, trace_name: str, turn_input: str) -> Span:
        """Start the span for one turn, in the thread's session. The caller ends it.

        FastAPI traces each request itself, so under the API the turn is a child of the
        request's span, which is the trace's root. Langfuse reads a trace's name and session
        from its root, so the request span is labelled too. Called directly, as in tests, the
        turn's span is the root.
        """
        request_span = trace.get_current_span()
        turn_span = tracer.start_span(TURN_SPAN_NAME)
        for labelled_span in (request_span, turn_span):
            if not labelled_span.is_recording():
                continue
            set_trace_attributes(
                labelled_span,
                trace_name=trace_name,
                session_id=thread.thread_id,
                tags=[API_TRACE_TAG, self._gate_mode.value],
                metadata={"gate_mode": self._gate_mode.value},
            )
            if self._settings.tracing_capture_content:
                labelled_span.set_attribute(LANGFUSE_TRACE_INPUT, turn_input)
        return turn_span

    def _run_turn_safely(
        self,
        thread: SupportThread,
        runtime: ThreadRuntime,
        turn_span: Span,
        start_turn: Callable[[], TurnOutcome],
    ) -> Iterator[ServiceEvent]:
        """Run a turn, turning any failure into an error event. This is the stream's boundary."""
        log_prefix = "SupportService._run_turn_safely"
        try:
            with _use_turn_span(turn_span):
                outcome = start_turn()
            yield from self._run_agent_until_reply(thread, runtime, turn_span, outcome)
        except Exception as error:  # noqa: BLE001 - the stream boundary must report, not crash
            turn_span.record_exception(error)
            turn_span.set_status(Status(StatusCode.ERROR, str(error)))
            with _use_turn_span(turn_span):
                logger.exception("%s | turn failed thread_id=%s", log_prefix, thread.thread_id)
            self._save_thread(thread, runtime)
            yield ServiceEvent(
                event_type=ServiceEventType.ERROR,
                data={"message": f"{type(error).__name__}: {error}"},
            )

    def _run_agent_until_reply(
        self,
        thread: SupportThread,
        runtime: ThreadRuntime,
        turn_span: Span,
        outcome: TurnOutcome,
    ) -> Iterator[ServiceEvent]:
        """Run approved tool calls and feed back their results until a reply or a pause.

        Raises:
            RuntimeError: The agent kept calling tools past the step limit.
        """
        for _step in range(MAX_SERVICE_STEPS_PER_CUSTOMER_MESSAGE):
            if isinstance(outcome, ApprovalRequest):
                thread.status = ThreadStatus.AWAITING_APPROVAL
                thread.pending_approval = outcome
                thread.approval_requested_at = datetime.now(UTC)
                turn_span.set_attribute(PAUSED_FOR_TOOL_ATTRIBUTE, outcome.tool_name)
                self._save_thread(thread, runtime)
                yield ServiceEvent(
                    event_type=ServiceEventType.APPROVAL_REQUIRED,
                    data=outcome.model_dump(mode="json"),
                )
                return
            # tau2's agent base class appends its reply to the conversation; do the same here.
            runtime.agent_state.messages.append(outcome)
            if not outcome.tool_calls:
                thread.transcript.append(
                    TranscriptEntry(role="assistant", content=outcome.content or "")
                )
                if self._settings.tracing_capture_content:
                    # The request's span, current here between steps, is the trace's root.
                    reply_text = outcome.content or ""
                    for labelled_span in (trace.get_current_span(), turn_span):
                        if labelled_span.is_recording():
                            labelled_span.set_attribute(LANGFUSE_TRACE_OUTPUT, reply_text)
                self._save_thread(thread, runtime)
                yield ServiceEvent(
                    event_type=ServiceEventType.ASSISTANT_MESSAGE,
                    data={"content": outcome.content or ""},
                )
                yield ServiceEvent(event_type=ServiceEventType.TURN_COMPLETE, data={})
                return
            tool_messages = []
            for tool_call in outcome.tool_calls:
                yield ServiceEvent(
                    event_type=ServiceEventType.TOOL_CALL,
                    data={"name": tool_call.name, "arguments": tool_call.arguments},
                )
                with _use_turn_span(turn_span):
                    tool_message = runtime.environment.get_response(tool_call)
                thread.executed_tool_calls.append(
                    ExecutedToolCall(name=tool_call.name, arguments=tool_call.arguments)
                )
                tool_messages.append(tool_message)
                yield ServiceEvent(
                    event_type=ServiceEventType.TOOL_RESULT,
                    data={
                        "name": tool_call.name,
                        "content": tool_message.content,
                        "is_error": tool_message.error,
                    },
                )
            self._save_thread(thread, runtime)
            next_message = (
                tool_messages[0]
                if len(tool_messages) == 1
                else MultiToolMessage(role="tool", tool_messages=tool_messages)
            )
            with _use_turn_span(turn_span):
                outcome = runtime.agent.start_turn(next_message, runtime.agent_state)
        raise RuntimeError(
            f"More than {MAX_SERVICE_STEPS_PER_CUSTOMER_MESSAGE} steps for one customer message"
        )

    def _get_runtime(self, thread: SupportThread) -> ThreadRuntime:
        """Return the thread's live objects, rebuilding them from storage after a restart."""
        with self._runtimes_lock:
            runtime = self._runtimes.get(thread.thread_id)
            if runtime is None:
                runtime = self._open_runtime(thread)
                self._runtimes[thread.thread_id] = runtime
            return runtime

    def _open_runtime(self, thread: SupportThread) -> ThreadRuntime:
        """Connect the thread's MCP servers and agent, restoring any saved state.

        Raises:
            McpClientError: A connection could not be made.
            ValueError: The saved conversation could not be read.
        """
        log_prefix = "SupportService._open_runtime"
        exit_stack = ExitStack()
        try:
            environment = exit_stack.enter_context(
                open_support_environment(thread.thread_id, self._settings, self._policy_retriever)
            )
            agent = build_supervised_support_agent(
                environment,
                self._provider,
                UsageMeter(),
                gate_mode=self._gate_mode,
                checkpointer=self._checkpointer,
            )
            agent_state = agent.get_init_state(deserialize_messages(thread.agent_messages))
            if thread.agent_messages:
                agent.restore_from_checkpoint()
                self._replay_executed_tool_calls(thread, environment)
                logger.info(
                    "%s | restored thread_id=%s messages=%d tool_calls=%d",
                    log_prefix,
                    thread.thread_id,
                    len(thread.agent_messages),
                    len(thread.executed_tool_calls),
                )
        except BaseException:
            exit_stack.close()
            raise
        return ThreadRuntime(exit_stack, environment, agent, agent_state)

    def _replay_executed_tool_calls(
        self, thread: SupportThread, environment: McpBackedEnvironment
    ) -> None:
        """Rebuild the in-memory retail database by rerunning the calls already made.

        They run on the tools directly, not over MCP: they were approved and run before, so
        scoping and the gate do not apply again. A call that failed then fails again harmlessly.
        """
        for executed_call in thread.executed_tool_calls:
            try:
                environment.use_tool(executed_call.name, **executed_call.arguments)
            except Exception as error:  # noqa: BLE001 - tau2's tools raise plain exceptions
                logger.info(
                    "SupportService._replay_executed_tool_calls | call failed again "
                    "thread_id=%s tool=%s error=%s",
                    thread.thread_id,
                    executed_call.name,
                    error,
                )

    def _load_open_thread(self, thread_id: str) -> SupportThread:
        """Load a thread that can still take requests.

        Raises:
            ThreadNotFoundError: No thread has this ID.
            ThreadExpiredError: The thread has expired.
        """
        thread = self.get_thread(thread_id)
        if thread.status is ThreadStatus.EXPIRED:
            raise ThreadExpiredError("This thread waited too long for approval and has expired")
        return thread

    def _has_approval_expired(self, thread: SupportThread) -> bool:
        """Whether a paused thread has waited longer than the approval TTL."""
        if thread.status is not ThreadStatus.AWAITING_APPROVAL or not thread.approval_requested_at:
            return False
        waited = datetime.now(UTC) - thread.approval_requested_at
        return waited > timedelta(seconds=self._settings.approval_ttl_seconds)

    def _load_thread(self, thread_id: str) -> SupportThread:
        """Read a thread record.

        Raises:
            ThreadNotFoundError: No thread has this ID.
        """
        item = self._thread_store.get(THREAD_STORE_NAMESPACE, thread_id)
        if item is None:
            raise ThreadNotFoundError(f"No thread {thread_id}")
        return SupportThread.model_validate(item.value)

    def _save_thread(self, thread: SupportThread, runtime: ThreadRuntime | None = None) -> None:
        """Write a thread record, with the agent's conversation when a runtime is open."""
        if runtime is not None:
            thread.agent_messages = serialize_messages(runtime.agent_state.messages)
        thread.updated_at = datetime.now(UTC)
        self._thread_store.put(
            THREAD_STORE_NAMESPACE, thread.thread_id, thread.model_dump(mode="json")
        )
