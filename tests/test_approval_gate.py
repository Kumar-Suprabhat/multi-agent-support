"""The approval gate: typed contracts, the three modes, checkpointing, and gate metrics."""

import pytest
from pydantic import BaseModel, ValidationError
from tau2.data_model.message import AssistantMessage, ToolCall

from eval.derived_datasets.gate_labels import (
    derive_edited_arguments,
    derive_write_tool_names,
    select_gate_suite_tasks,
)
from eval.gate_suite import GateSuitePath, run_gate_suite_case
from eval.metrics import summarize_run
from eval.trial_records import TerminalState
from support_agent.agents.knowledge_agent import KnowledgeAnswer, PolicyCitation
from support_agent.agents.supervisor_agent import Route
from support_agent.agents.triage_agent import Triage
from support_agent.config.constants import ApprovalVerdict, GateMode
from support_agent.graph.approval_gate import (
    INVALID_DECISION_REASON,
    REJECTED_TOOL_RESULT,
    UNEXECUTED_ALONGSIDE_REJECTION_RESULT,
    ApprovalDecision,
    ApprovalRequest,
    GatedToolCall,
    GateRejection,
    apply_approved_edits,
    build_approval_requests,
    build_rejection_tool_messages,
    parse_approval_decision,
)
from support_agent.graph.state import AnsweredPolicyQuestion
from support_agent.mcp_client.tool_scoping import SupportIntent
from support_agent.memory.checkpointer import build_checkpoint_serializer
from support_agent.observability.graph_trace import GateDecisionRecord, GraphTrace
from tests.test_harness import build_test_settings, build_tool_call_completion, harness
from tests.test_metrics import build_trial_record
from tests.test_supervisor_graph import (
    build_c2_client,
    fake_policy_retriever,  # noqa: F401 - pytest fixture
    find_cancellation_only_task,
    run_c2_trial,
)

CANCEL_TOOL_CALL = ToolCall(
    id="call-cancel",
    name="cancel_pending_order",
    arguments={"order_id": "#W1", "reason": "no longer needed"},
)
LOOKUP_TOOL_CALL = ToolCall(
    id="call-lookup", name="get_order_details", arguments={"order_id": "#W1"}
)
WRITE_TOOL_NAMES = frozenset({"cancel_pending_order"})


def build_request(tool_call=CANCEL_TOOL_CALL):
    return ApprovalRequest(
        thread_id="thread",
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        arguments=tool_call.arguments,
    )


def test_an_edit_must_carry_arguments_and_nothing_else_may():
    ApprovalDecision(verdict=ApprovalVerdict.EDIT, edited_arguments={"order_id": "#W2"})
    with pytest.raises(ValidationError):
        ApprovalDecision(verdict=ApprovalVerdict.EDIT)
    with pytest.raises(ValidationError):
        ApprovalDecision(verdict=ApprovalVerdict.APPROVE, edited_arguments={})


def test_an_unreadable_decision_becomes_a_rejection():
    decision = parse_approval_decision({"verdict": "maybe"}, "thread")
    assert decision.verdict is ApprovalVerdict.REJECT
    assert decision.reason == INVALID_DECISION_REASON


def test_only_writes_are_gated_and_requests_carry_the_cited_clauses():
    message = AssistantMessage(role="assistant", tool_calls=[LOOKUP_TOOL_CALL, CANCEL_TOOL_CALL])
    requests = build_approval_requests(message, WRITE_TOOL_NAMES, ["cancel-1"], "thread")
    assert [request.tool_name for request in requests] == ["cancel_pending_order"]
    assert requests[0].cited_clause_ids == ["cancel-1"]


def test_an_approved_edit_replaces_only_that_calls_arguments():
    message = AssistantMessage(role="assistant", tool_calls=[LOOKUP_TOOL_CALL, CANCEL_TOOL_CALL])
    edited_arguments = {"order_id": "#W1", "reason": "ordered by mistake"}
    gated = GatedToolCall(
        request=build_request(),
        decision=ApprovalDecision(verdict=ApprovalVerdict.EDIT, edited_arguments=edited_arguments),
    )
    edited_message = apply_approved_edits(message, [gated])
    assert edited_message.tool_calls[1].arguments == edited_arguments
    assert edited_message.tool_calls[0] == LOOKUP_TOOL_CALL
    assert message.tool_calls[1].arguments["reason"] == "no longer needed"


def test_a_rejection_answers_every_call_in_the_message():
    message = AssistantMessage(role="assistant", tool_calls=[LOOKUP_TOOL_CALL, CANCEL_TOOL_CALL])
    rejection = GateRejection(
        proposed_message=message,
        gated_tool_calls=[
            GatedToolCall(
                request=build_request(),
                decision=ApprovalDecision(verdict=ApprovalVerdict.REJECT, reason="Not allowed."),
            )
        ],
    )
    lookup_result, cancel_result = build_rejection_tool_messages(rejection)
    assert lookup_result.content == UNEXECUTED_ALONGSIDE_REJECTION_RESULT
    assert cancel_result.content == REJECTED_TOOL_RESULT.format(
        tool_name="cancel_pending_order", reason="Not allowed."
    )
    assert cancel_result.error is True


def test_the_checkpoint_serializer_round_trips_every_state_type():
    serializer = build_checkpoint_serializer()
    message = AssistantMessage(role="assistant", content=None, tool_calls=[CANCEL_TOOL_CALL])
    state_values = {
        "triages": [Triage(intents=[SupportIntent.CANCEL_ORDER])],
        "scoped_intents": [SupportIntent.LOOKUP, SupportIntent.CANCEL_ORDER],
        "answered_policy_questions": [
            AnsweredPolicyQuestion(
                question="q",
                answer=KnowledgeAnswer(
                    answer="a",
                    citations=[PolicyCitation(clause_id="cancel-1", text="t")],
                    confidence=1.0,
                    is_abstention=False,
                ),
            )
        ],
        "route": Route(next_agent="action", reason="r"),
        "assistant_message": message,
        "gate_rejection": GateRejection(
            proposed_message=message,
            gated_tool_calls=[
                GatedToolCall(
                    request=build_request(),
                    decision=ApprovalDecision(verdict=ApprovalVerdict.REJECT),
                )
            ],
        ),
    }
    for value in state_values.values():
        assert serializer.loads_typed(serializer.dumps_typed(value)) == value


def test_the_checkpoint_serializer_refuses_types_outside_the_allow_list():
    class UnlistedModel(BaseModel):
        value: int = 1

    serializer = build_checkpoint_serializer()
    restored = serializer.loads_typed(serializer.dumps_typed(UnlistedModel()))
    assert not isinstance(restored, UnlistedModel)


def test_auto_mode_records_an_approval_for_every_write_and_changes_nothing(
    fake_policy_retriever,  # noqa: F811 - pytest fixture
):
    task = find_cancellation_only_task()
    chat_client = build_c2_client(
        [build_tool_call_completion(action) for action in task.evaluation_criteria.actions]
    )
    record, _messages = run_c2_trial(chat_client, task)
    assert record.passed is True
    trace = record.graph_trace
    assert trace.has_approval_gate is True
    assert [decision.verdict for decision in trace.gate_decisions] == [ApprovalVerdict.APPROVE]
    assert {decision.gate_mode for decision in trace.gate_decisions} == {GateMode.AUTO}
    graph_summary = summarize_run([record]).graph_summary
    assert graph_summary.gate_recall == 1.0
    assert graph_summary.gate_precision == 1.0
    assert graph_summary.gated_trial_rate == 1.0


def test_a_pause_inside_tau2_without_an_approver_is_an_error_trial(
    fake_policy_retriever,  # noqa: F811 - pytest fixture
    monkeypatch,
):
    from eval import configs as eval_configs
    from support_agent.agents.support_system import build_supervised_support_agent

    def build_blocking_agent(environment, provider, usage_meter):
        return build_supervised_support_agent(
            environment, provider, usage_meter, gate_mode=GateMode.BLOCKING
        )

    blocking_config = eval_configs.EvalConfig(
        "C2",
        "blocking",
        eval_configs.C0_AGENT_TIER,
        build_blocking_agent,
        open_environment=eval_configs._open_mcp_environment_with_policy,
    )
    task = find_cancellation_only_task()
    chat_client = build_c2_client(
        [build_tool_call_completion(action) for action in task.evaluation_criteria.actions]
    )
    provider = harness.ModelProvider(build_test_settings(), client=chat_client)
    record, _messages = harness.run_trial(
        blocking_config, task, 0, "run", False, provider, build_test_settings()
    )
    assert record.terminal_state is TerminalState.ERROR
    assert "ApprovalResponderMissingError" in record.error_message


@pytest.mark.parametrize("path", list(GateSuitePath))
def test_the_scripted_suite_passes_each_path_on_a_cancellation(
    path,
    fake_policy_retriever,  # noqa: F811 - pytest fixture
):
    result = run_gate_suite_case(find_cancellation_only_task(), path, build_test_settings())
    assert result.error_message is None
    assert result.passed is True
    assert result.pause_count == result.proposed_write_count == 1


def test_gate_metrics_count_against_tau2s_own_write_tags():
    record = build_trial_record("1")
    record.graph_trace = GraphTrace(
        has_approval_gate=True,
        proposed_tool_names=["get_order_details", "cancel_pending_order", "modify_user_address"],
        gate_decisions=[
            GateDecisionRecord(
                tool_name="cancel_pending_order",
                gate_mode=GateMode.AUTO,
                verdict=ApprovalVerdict.REJECT,
            ),
            GateDecisionRecord(
                tool_name="get_order_details",
                gate_mode=GateMode.AUTO,
                verdict=ApprovalVerdict.APPROVE,
            ),
        ],
    )
    graph_summary = summarize_run([record]).graph_summary
    # Two proposed writes, one gated; two gated calls, one a write.
    assert graph_summary.gate_recall == 0.5
    assert graph_summary.gate_precision == 0.5
    assert graph_summary.gate_rejection_count == 1


def test_records_from_before_the_gate_report_no_gate_metrics():
    record = build_trial_record("1")
    record.graph_trace = GraphTrace()
    graph_summary = summarize_run([record]).graph_summary
    assert graph_summary.gate_recall is None
    assert graph_summary.gated_trial_rate is None


def test_gate_labels_come_from_tau2s_tags_and_cover_every_write_task():
    write_tool_names = derive_write_tool_names()
    assert "cancel_pending_order" in write_tool_names
    assert "get_order_details" not in write_tool_names
    assert len(select_gate_suite_tasks(harness.select_tasks(None, 300))) == 104


def test_edits_are_derived_by_rule():
    from tau2.data_model.tasks import Action
    from tau2.registry import registry

    retail_db = registry.get_env_constructor("retail")().tools.db
    cancel_action = Action(
        action_id="a",
        name="cancel_pending_order",
        arguments={"order_id": "#W1", "reason": "no longer needed"},
    )
    assert derive_edited_arguments(cancel_action, retail_db)["reason"] == "ordered by mistake"
    item_action = Action(
        action_id="b",
        name="return_delivered_order_items",
        arguments={"order_id": "#W0", "item_ids": ["1", "2"], "payment_method_id": "missing"},
    )
    assert derive_edited_arguments(item_action, retail_db)["item_ids"] == ["1"]
    assert (
        derive_edited_arguments(
            Action(action_id="c", name="get_order_details", arguments={"order_id": "#W1"}),
            retail_db,
        )
        is None
    )
