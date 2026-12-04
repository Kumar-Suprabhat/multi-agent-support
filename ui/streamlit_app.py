"""The Streamlit chat client: a customer conversation, with the approver's controls beside it.

A thin client with no business logic. Every action is one call to the support API through
`SupportApiClient`, so a React frontend could replace this file without backend changes.
Run the API with `GATE_MODE=blocking` to see writes pause here.

Run with `make ui`, or `uv run --group ui streamlit run ui/streamlit_app.py`.
"""

import json
import logging

import streamlit as st

from support_agent.api_client import SupportApiClient, SupportApiError, ThreadSnapshot, TurnEvent
from support_agent.config import get_settings

logger = logging.getLogger(__name__)

PAGE_TITLE = "Support agent"
THREAD_ID_KEY = "thread_id"
LAST_TURN_EVENTS_KEY = "last_turn_events"
STEP_LABELS_BY_EVENT_TYPE = {
    "tool_call": "Tool call",
    "tool_result": "Tool result",
    "approval_required": "Paused for approval",
    "error": "Error",
}


@st.cache_resource
def open_api_client() -> SupportApiClient:
    """One API client for the Streamlit server process, reused across reruns."""
    settings = get_settings()
    return SupportApiClient.connect(settings.support_api_url, settings.support_api_timeout_seconds)


def start_new_conversation(api_client: SupportApiClient) -> None:
    """Ask the API for a new thread and make it the current one."""
    try:
        st.session_state[THREAD_ID_KEY] = api_client.create_thread()
        st.session_state[LAST_TURN_EVENTS_KEY] = []
    except SupportApiError as error:
        logger.error("start_new_conversation | %s", error)
        st.error(f"Could not start a conversation: {error}")


def render_turn_steps(turn_events: list[TurnEvent]) -> None:
    """Show what the agents did during the last turn: tool calls, results, pauses, errors."""
    shown_events = [event for event in turn_events if event.event_type in STEP_LABELS_BY_EVENT_TYPE]
    if not shown_events:
        return
    with st.expander(f"Steps in the last turn ({len(shown_events)})"):
        for event in shown_events:
            st.markdown(f"**{STEP_LABELS_BY_EVENT_TYPE[event.event_type]}**")
            st.code(json.dumps(event.data, indent=2), language="json")


def render_approval_panel(api_client: SupportApiClient, thread: ThreadSnapshot) -> None:
    """Show the pending write with approve, reject and edit controls."""
    pending_action = thread.pending_approval
    if pending_action is None:
        return
    st.warning(f"The agent wants to run **{pending_action.tool_name}**. Approve it?")
    st.code(json.dumps(pending_action.arguments, indent=2), language="json")
    if pending_action.verifier_verdict is not None:
        st.caption("Verifier's review")
        st.json(pending_action.verifier_verdict)
    if pending_action.cited_clause_ids:
        st.caption("Policy clauses cited so far: " + ", ".join(pending_action.cited_clause_ids))
    reason = st.text_input("Reason (told to the agent on a rejection)")
    edited_arguments_text = st.text_area(
        "Arguments to run instead (for edit)", json.dumps(pending_action.arguments, indent=2)
    )
    approve_column, reject_column, edit_column = st.columns(3)
    verdict, edited_arguments = None, None
    if approve_column.button("Approve", type="primary"):
        verdict = "approve"
    if reject_column.button("Reject"):
        verdict = "reject"
    if edit_column.button("Run edited"):
        try:
            edited_arguments = json.loads(edited_arguments_text)
            verdict = "edit"
        except json.JSONDecodeError as error:
            st.error(f"The edited arguments are not valid JSON: {error}")
    if verdict is None:
        return
    try:
        st.session_state[LAST_TURN_EVENTS_KEY] = api_client.decide_pending_action(
            thread.thread_id, verdict, reason, edited_arguments
        )
    except SupportApiError as error:
        logger.error("render_approval_panel | thread_id=%s %s", thread.thread_id, error)
        st.error(str(error))
        return
    st.rerun()


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title=PAGE_TITLE)
    st.title(PAGE_TITLE)
    api_client = open_api_client()
    with st.sidebar:
        st.caption(f"API: {get_settings().support_api_url}")
        if st.button("New conversation") or THREAD_ID_KEY not in st.session_state:
            start_new_conversation(api_client)
    thread_id = st.session_state.get(THREAD_ID_KEY)
    if thread_id is None:
        return
    try:
        thread = api_client.read_thread(thread_id)
    except SupportApiError as error:
        st.error(f"Could not read the conversation: {error}")
        return
    st.sidebar.caption(f"Thread {thread.thread_id} · {thread.status}")

    for line in thread.transcript:
        with st.chat_message("user" if line.role == "customer" else "assistant"):
            st.markdown(line.content)
    render_turn_steps(st.session_state.get(LAST_TURN_EVENTS_KEY, []))
    render_approval_panel(api_client, thread)

    customer_message = st.chat_input(
        "Write as the customer", disabled=thread.pending_approval is not None
    )
    if customer_message:
        try:
            st.session_state[LAST_TURN_EVENTS_KEY] = api_client.send_customer_message(
                thread.thread_id, customer_message
            )
        except SupportApiError as error:
            logger.error("main | thread_id=%s %s", thread.thread_id, error)
            st.error(str(error))
            return
        st.rerun()


main()
