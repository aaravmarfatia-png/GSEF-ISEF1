"""Only approved status words ever reach the display."""

import logging

from bioscan import status
from bioscan.counting import status_for
from bioscan.display import create_app
from bioscan.state import SharedState


def test_only_approved_status_words_reach_the_display(caplog):
    assert {"okay", "critical"} <= status.APPROVED
    # everything the counting code can produce is approved
    for counts in [(0, 0), (99, 1), (49, 1)]:
        assert status_for(*counts) in status.APPROVED

    state = SharedState()
    client = create_app(state).test_client()
    for word in sorted(status.APPROVED):
        state.update(status=word)
        assert client.get("/stats").get_json()["status"] == word

    with caplog.at_level(logging.WARNING, logger="bioscan.status"):
        for bad in ["OK", "Critical!", "", None, 42, ["okay"], "<script>"]:
            state.update(status=bad)
            assert client.get("/stats").get_json()["status"] == status.ERROR
    assert "Unknown status" in caplog.text
