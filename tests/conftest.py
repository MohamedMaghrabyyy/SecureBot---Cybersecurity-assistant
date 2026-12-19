"""Shared test setup."""

import pytest

from securebot import tracing


@pytest.fixture(autouse=True)
def tracing_off():
    """Tests never send spans to LangFuse, even when the real .env holds its keys.
    test_tracing.py swaps in its own fake client on top of this."""
    tracing._client = None
    yield
    tracing.reset()
