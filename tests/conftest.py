"""Keeps unit tests independent of the developer's environment."""

import pytest

from support_agent.config.settings import Settings


@pytest.fixture(autouse=True)
def clean_settings_environment(monkeypatch):
    """Remove settings from the environment; importing tau2 loads .env into it."""
    for setting_name in Settings.model_fields:
        monkeypatch.delenv(setting_name.upper(), raising=False)
