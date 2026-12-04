"""The API service: pausing at the gate, resuming, surviving a restart, and the HTTP layer."""

import json
import os
import re

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from eval.derived_datasets.intent_labels import derive_expected_intents
from eval.ground_truth_replay_client import GroundTruthReplayClient
from support_agent.api.app import create_app
from support_agent.api.support_service import (
    ServiceEventType,
    SupportService,
    ThreadExpiredError,
    ThreadStateConflictError,
    ThreadStatus,
)
from support_agent.config.constants import ApprovalVerdict, GateMode
from support_agent.graph.approval_gate import REJECTED_TOOL_RESULT, ApprovalDecision
from support_agent.memory.checkpointer import build_checkpoint_serializer, open_postgres_persistence
from support_agent.providers import ModelProvider
from tests.test_harness import build_test_settings
from tests.test_knowledge_agent import FakeRetriever
from tests.test_supervisor_graph import find_cancellation_only_task

PERSISTENCE_TEST_DATABASE_URL_VARIABLE = "PERSISTENCE_TEST_DATABASE_URL"
CUSTOMER_MESSAGE = "Please cancel my pending order."
SSE_EVENT_PATTERN = re.compile(r"event: (\w+)\r?\ndata: (.*)")


def find_cancellation():
    """A task whose only write is a cancellation, its actions, and the order it cancels."""
    task = find_cancellation_only_task()
    actions = task.evaluation_criteria.actions
    cancel_action = next(action for action in actions if action.name == "cancel_pending_order")
    return task, actions, cancel_action.arguments["order_id"]


def build_service(
    actions, task, checkpointer, thread_store, gate_mode=GateMode.BLOCKING, settings=None
):
    """A service whose model calls replay the given actions; the customer is the test."""
    replay_client = GroundTruthReplayClient(
        actions, [intent.value for intent in derive_expected_intents(task)]
    )
    settings = settings or build_test_settings()
    return SupportService(
        settings,
        ModelProvider(settings, client=replay_client),
        FakeRetriever(),
        checkpointer,
        thread_store,
        gate_mode,
    )


def build_memory_persistence():
    return InMemorySaver(serde=build_checkpoint_serializer()), InMemoryStore()


def read_order_status(service, thread_id, order_id):
    return service._runtimes[thread_id].environment.tools.db.orders[order_id].status


def list_event_types(events):
    return [event.event_type for event in events]


def test_a_write_pauses_for_approval_and_runs_once_approved():
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence())
    thread_id = service.create_thread().thread_id
    events = list(service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
    assert events[-1].event_type is ServiceEventType.APPROVAL_REQUIRED
    assert events[-1].data["tool_name"] == "cancel_pending_order"
    assert service.get_thread(thread_id).status is ThreadStatus.AWAITING_APPROVAL
    assert read_order_status(service, thread_id, order_id) == "pending"
    with pytest.raises(ThreadStateConflictError):
        service.send_customer_message(thread_id, "hello?")

    resumed_events = list(
        service.resume_thread(thread_id, ApprovalDecision(verdict=ApprovalVerdict.APPROVE))
    )
    assert list_event_types(resumed_events) == [
        ServiceEventType.TOOL_CALL,
        ServiceEventType.TOOL_RESULT,
        ServiceEventType.ASSISTANT_MESSAGE,
        ServiceEventType.TURN_COMPLETE,
    ]
    assert read_order_status(service, thread_id, order_id) == "cancelled"
    thread = service.get_thread(thread_id)
    assert thread.status is ThreadStatus.ACTIVE
    assert [entry.role for entry in thread.transcript] == ["customer", "assistant"]
    service.close()


def test_a_rejected_write_never_runs_and_the_agent_is_told_why():
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence())
    thread_id = service.create_thread().thread_id
    list(service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
    resumed_events = list(
        service.resume_thread(
            thread_id, ApprovalDecision(verdict=ApprovalVerdict.REJECT, reason="Not today.")
        )
    )
    assert ServiceEventType.TOOL_CALL not in list_event_types(resumed_events)
    assert read_order_status(service, thread_id, order_id) == "pending"
    agent_messages = service._runtimes[thread_id].agent_state.messages
    rejection_text = REJECTED_TOOL_RESULT.format(
        tool_name="cancel_pending_order", reason="Not today."
    )
    assert any(getattr(message, "content", None) == rejection_text for message in agent_messages)
    service.close()


def test_a_paused_thread_survives_a_restart_and_resumes():
    task, actions, order_id = find_cancellation()
    checkpointer, thread_store = build_memory_persistence()
    first_service = build_service(actions, task, checkpointer, thread_store)
    thread_id = first_service.create_thread().thread_id
    list(first_service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
    first_service.close()

    # A new process: nothing in memory but what the checkpointer and store saved. Its model
    # has no actions left to replay, as the paused cancellation is the last one.
    second_service = build_service([], task, checkpointer, thread_store)
    resumed_events = list(
        second_service.resume_thread(thread_id, ApprovalDecision(verdict=ApprovalVerdict.APPROVE))
    )
    assert ServiceEventType.ERROR not in list_event_types(resumed_events)
    assert resumed_events[0].data["name"] == "cancel_pending_order"
    assert read_order_status(second_service, thread_id, order_id) == "cancelled"
    second_service.close()


def test_an_approval_wait_past_the_ttl_expires_the_thread():
    task, actions, _order_id = find_cancellation()
    settings = build_test_settings().model_copy(update={"approval_ttl_seconds": -1})
    service = build_service(actions, task, *build_memory_persistence(), settings=settings)
    thread_id = service.create_thread().thread_id
    list(service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
    assert service.get_thread(thread_id).status is ThreadStatus.EXPIRED
    with pytest.raises(ThreadExpiredError):
        service.resume_thread(thread_id, ApprovalDecision(verdict=ApprovalVerdict.APPROVE))
    service.close()


def test_auto_mode_runs_writes_without_pausing():
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence(), gate_mode=GateMode.AUTO)
    thread_id = service.create_thread().thread_id
    events = list(service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
    assert ServiceEventType.APPROVAL_REQUIRED not in list_event_types(events)
    assert events[-1].event_type is ServiceEventType.TURN_COMPLETE
    assert read_order_status(service, thread_id, order_id) == "cancelled"
    service.close()


def test_the_scripted_mode_is_refused_by_the_service():
    task, actions, _order_id = find_cancellation()
    with pytest.raises(ValueError):
        build_service(actions, task, *build_memory_persistence(), gate_mode=GateMode.SCRIPTED)


def read_server_sent_events(response):
    return [
        (event_name, json.loads(data))
        for event_name, data in SSE_EVENT_PATTERN.findall(response.text)
    ]


def test_the_http_api_streams_a_pause_and_a_resume():
    task, actions, order_id = find_cancellation()
    service = build_service(actions, task, *build_memory_persistence())
    with TestClient(create_app(service)) as client:
        thread_id = client.post("/threads").json()["thread_id"]
        paused = read_server_sent_events(
            client.post(f"/threads/{thread_id}/messages", json={"content": CUSTOMER_MESSAGE})
        )
        assert paused[-1][0] == "approval_required"
        assert client.get(f"/threads/{thread_id}").json()["status"] == "awaiting_approval"
        conflict = client.post(f"/threads/{thread_id}/messages", json={"content": "hello?"})
        assert conflict.status_code == 409
        resumed = read_server_sent_events(
            client.post(f"/threads/{thread_id}/resume", json={"verdict": "approve"})
        )
        assert [event_name for event_name, _data in resumed][-2:] == [
            "assistant_message",
            "turn_complete",
        ]
        assert (
            client.post(f"/threads/{thread_id}/resume", json={"verdict": "approve"}).status_code
            == 409
        )
        assert client.get("/threads/unknown").status_code == 404
        assert (
            client.post(f"/threads/{thread_id}/resume", json={"verdict": "edit"}).status_code == 422
        )
    assert read_order_status(service, thread_id, order_id) == "cancelled"
    service.close()


@pytest.mark.skipif(
    not os.environ.get(PERSISTENCE_TEST_DATABASE_URL_VARIABLE),
    reason=f"set {PERSISTENCE_TEST_DATABASE_URL_VARIABLE} to run against real Postgres",
)
def test_a_paused_thread_survives_a_restart_with_postgres():
    task, actions, order_id = find_cancellation()
    database_url = os.environ[PERSISTENCE_TEST_DATABASE_URL_VARIABLE]
    with open_postgres_persistence(database_url, 5) as persistence:
        first_service = build_service(
            actions, task, persistence.checkpointer, persistence.thread_store
        )
        thread_id = first_service.create_thread().thread_id
        list(first_service.send_customer_message(thread_id, CUSTOMER_MESSAGE))
        first_service.close()
    # A fresh connection pool, as after a container restart.
    with open_postgres_persistence(database_url, 5) as persistence:
        second_service = build_service([], task, persistence.checkpointer, persistence.thread_store)
        assert second_service.get_thread(thread_id).status is ThreadStatus.AWAITING_APPROVAL
        resumed_events = list(
            second_service.resume_thread(
                thread_id, ApprovalDecision(verdict=ApprovalVerdict.APPROVE)
            )
        )
        assert ServiceEventType.ERROR not in list_event_types(resumed_events)
        assert read_order_status(second_service, thread_id, order_id) == "cancelled"
        second_service.close()
