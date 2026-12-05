"""All tests are offline, even if a developer has a real key in .env."""
import os
import socket

import pytest

os.environ["MOCK_MODE"] = "true"
os.environ["GEMINI_API_KEY"] = ""
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network access is forbidden in offline tests")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
