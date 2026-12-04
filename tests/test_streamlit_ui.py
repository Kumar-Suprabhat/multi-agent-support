"""The Streamlit client degrades to an error message, not a crash, when the API is down.

Skipped where the optional `ui` dependency group is not installed, as in CI.
"""

import pytest

from support_agent.config.constants import REPO_ROOT

streamlit_testing = pytest.importorskip("streamlit.testing.v1")

UI_SCRIPT_PATH = REPO_ROOT / "ui" / "streamlit_app.py"
UNREACHABLE_API_URL = "http://127.0.0.1:9"


def test_an_unreachable_api_shows_an_error_instead_of_crashing(monkeypatch):
    monkeypatch.setenv("SUPPORT_API_URL", UNREACHABLE_API_URL)
    from support_agent.config.settings import get_settings

    get_settings.cache_clear()
    try:
        app = streamlit_testing.AppTest.from_file(str(UI_SCRIPT_PATH), default_timeout=30).run()
    finally:
        get_settings.cache_clear()
    assert not app.exception
    assert any("Could not start a conversation" in error.value for error in app.error)
