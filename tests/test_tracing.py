"""Tests for tracing.py: tracing must never break the app, and must never hide
the app's own errors.

The real Langfuse is never contacted. For the two tests that need tracing
"on", the Langfuse client is replaced by a tiny fake that records how the span
was closed.
"""

import pytest

import matchday.tracing as tracing
from matchday.tracing import observation, tracing_enabled


def set_fake_keys(monkeypatch):
    """Make tracing_enabled() return True using obviously fake values.

    Input:  pytest's monkeypatch (undoes the changes after the test)
    Output: nothing. The fake values are never sent anywhere because each test
            also replaces the Langfuse client.
    """
    monkeypatch.setenv("MATCHDAY_TRACING", "on")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "not-a-real-value")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "not-a-real-value")


class FakeSpan:
    """Stands in for the Langfuse span context manager.

    It remembers how it was closed: exit_args stays None until the "with"
    block ends, and then holds (exception type, exception, traceback).
    """

    def __init__(self):
        self.exit_args = None

    def __enter__(self):
        return self

    def update(self, **kwargs):
        pass

    def __exit__(self, exc_type, exc, traceback):
        self.exit_args = (exc_type, exc, traceback)


class FakeClient:
    """Stands in for the Langfuse client; hands out one FakeSpan."""

    def __init__(self):
        self.span = FakeSpan()

    def start_as_current_observation(self, **kwargs):
        return self.span


def test_tracing_is_a_noop_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    # 1. Write an assert that tracing_enabled() is False.
    assert tracing_enabled() is False
    with observation("step") as span:
        span.update(output="x")  # must not raise
        result = 42
    # 2. Write an assert that the code inside the block really ran (result is 42).
    assert result == 42


def test_our_errors_reach_the_caller_and_are_recorded_on_the_span(monkeypatch):
    set_fake_keys(monkeypatch)
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", lambda: fake)

    # pytest.raises passes only if the code inside raises a ValueError.
    with pytest.raises(ValueError):
        with observation("step"):
            raise ValueError("our own error")

    # 3. Write an assert that the span was closed (exit_args is not None).
    assert fake.span.exit_args is not None
    # 4. Write an assert that the recorded exception TYPE (first item of
    #    exit_args) is ValueError.
    assert fake.span.exit_args[0] is ValueError


def test_a_broken_langfuse_does_not_stop_the_app(monkeypatch):
    set_fake_keys(monkeypatch)

    def broken():
        raise RuntimeError("langfuse is down")

    monkeypatch.setattr(tracing, "_client", broken)
    ran = False
    with observation("step") as span:
        span.update(output="x")
        ran = True
    assert ran