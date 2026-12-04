"""The simulated customer's stop-on-agreement count and its significance test."""

import pytest

from eval.simulator_stop_rate import compute_fisher_greater_p_value, count_stops_on_agreement


def build_message(role, content):
    return {"role": role, "content": content}


def test_only_agreements_to_a_confirmation_request_are_counted():
    conversations = [
        [
            build_message("assistant", "Please reply yes to confirm the return."),
            build_message("user", "Yes. ###STOP###"),
        ],
        [
            build_message("assistant", "Please confirm these details."),
            build_message("user", "Yes, go ahead."),
            build_message("assistant", "Done."),
            build_message("user", "###STOP###"),
        ],
        # Agreeing to something that was not a confirmation request is not counted.
        [build_message("assistant", "Anything else?"), build_message("user", "Yes ###STOP###")],
        # A tool call between the request and the reply breaks the pairing.
        [
            build_message("assistant", "Reply yes to proceed."),
            {"role": "assistant", "content": None, "tool_calls": [{"name": "x"}]},
            build_message("user", "Yes ###STOP###"),
        ],
    ]
    assert count_stops_on_agreement(conversations) == (3, 2)


def test_fisher_matches_a_hand_computed_value():
    # 2 of 2 against 0 of 2: one table as extreme out of six, so p = 1/6.
    assert compute_fisher_greater_p_value(2, 2, 0, 2) == pytest.approx(1 / 6)
    assert compute_fisher_greater_p_value(0, 5, 0, 5) == pytest.approx(1.0)
