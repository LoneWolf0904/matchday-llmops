"""tracing.py - safe wrappers around Langfuse, so tracing can never break the app.

HIGH-LEVEL OVERVIEW
-------------------
The pipeline (rag.py) wraps its steps in the helpers below, and Langfuse turns
each wrapped step into a span in a trace. The rule that shapes everything here:

    TRACING IS OBSERVATION, NOT PART OF THE PRODUCT.
    If Langfuse is unreachable, the keys are wrong, or the SDK throws an error,
    the user's request must still succeed. We lose that trace and nothing else.

The Langfuse docs do not say what the SDK does when it cannot reach the server
or has no keys, so we do not rely on it: every call into the SDK goes through
a guard that catches the SDK's own errors and writes them to the log.

What the guard does NOT do: swallow errors from OUR code. If something inside a
traced step fails (for example Gemini errors out), that error still reaches the
caller exactly as before, and the span is closed with the error attached.

Tracing is switched off (every helper becomes a no-op) when:
  - LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is missing (tests, CI, a fresh
    clone), or
  - MATCHDAY_TRACING=off is set (handy for debugging or for comparing speed).

The langfuse package is imported only when tracing is actually used, so the app
still starts if it is missing.

Usage, in rag.py:
    with trace_attributes(trace_name="ask", metadata={"prompt_version": "answer_v2"}):
        with observation("ask", input={"question": question}) as root:
            with observation("search") as span:
                hits = search(question)
                span.update(output=...)
"""

import logging
import os
import sys
from contextlib import contextmanager

# Importing config has a useful side effect: it loads <repo>/.env, so the
# Langfuse keys are in the environment before we look for them below.
import matchday.config  # noqa: F401

logger = logging.getLogger("matchday.tracing")


def tracing_enabled():
    """Say whether tracing should run right now.

    Input:  nothing (reads environment variables)
    Output: True if both Langfuse keys are set and MATCHDAY_TRACING is not "off"
    Why:    one place decides this, so tests, CI and a fresh clone (no keys)
            automatically run without tracing and without errors.
    """
    if os.getenv("MATCHDAY_TRACING", "on").strip().lower() == "off":
        return False
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _client():
    """Return the shared Langfuse client (created on first use).

    Input:  nothing
    Output: the Langfuse client object. It reads the keys and the base URL
            from the LANGFUSE_* environment variables.
    Note:   the import is inside the function on purpose (see the module
            docstring). Callers must be ready for this to raise.
    """
    from langfuse import get_client

    return get_client()


class _NoOpObservation:
    """Stands in for a span when tracing is off or failed to start.

    It has the same update() method as a real span, and does nothing, so the
    pipeline code never has to ask "is tracing on?".
    """

    def update(self, **kwargs):
        pass


class _SafeObservation:
    """Wraps a real Langfuse span so that a failing update() cannot reach the app."""

    def __init__(self, observation):
        # The real span object from the Langfuse SDK
        self._observation = observation

    def update(self, **kwargs):
        """Attach input, output, metadata, model, usage_details etc. to the span.

        Input:  keyword arguments, passed straight to the Langfuse span
        Output: nothing
        Errors: caught and logged, never raised
        """
        try:
            self._observation.update(**kwargs)
        except Exception:
            logger.warning("Tracing: updating a span failed; continuing", exc_info=True)


def _exit_quietly(context_manager, exc_type, exc, traceback):
    """Close a Langfuse context manager, swallowing any error the SDK raises.

    Input:  the context manager and the exception details (all None if the
            traced step finished normally)
    Output: nothing
    """
    try:
        context_manager.__exit__(exc_type, exc, traceback)
    except Exception:
        logger.warning("Tracing: closing a span failed; continuing", exc_info=True)


@contextmanager
def _guarded(create, wrap, fallback):
    """Enter a Langfuse context manager without letting tracing errors out.

    Input:  create   - a function that builds the Langfuse context manager
            wrap     - turns the entered object into what the caller receives
            fallback - what to hand the caller if tracing could not start
    Output: yields whatever the caller should use inside the "with" block
    Behaviour:
      - If starting fails, log it and yield the fallback (a no-op), so the
        caller's code runs normally.
      - If the caller's code inside the block raises, close the span with the
        error attached and RE-RAISE it: our own errors are never hidden.
      - If closing the span fails, log it and carry on.
    """
    try:
        context_manager = create()
        entered = context_manager.__enter__()
    except Exception:
        logger.warning("Tracing could not start; continuing without it", exc_info=True)
        yield fallback
        return

    try:
        yield wrap(entered)
    except BaseException:
        # An error in the traced code: record it on the span, then pass it on.
        _exit_quietly(context_manager, *sys.exc_info())
        raise
    else:
        _exit_quietly(context_manager, None, None, None)


@contextmanager
def observation(name, as_type="span", **kwargs):
    """Trace one step of the pipeline. Use it in a "with" block.

    Input:  name    - how the step is labelled in Langfuse, e.g. "search"
            as_type - "span" for an ordinary step, "generation" for an LLM call
                      (generations also carry model, token usage and cost)
            kwargs  - extra Langfuse arguments, e.g. input={...} or model="..."
    Output: an object with update(**fields) to attach output, metadata,
            usage_details etc. while the step runs
    Nesting: an observation opened inside another one becomes its child, so the
             trace tree mirrors the structure of our code.
    """
    if not tracing_enabled():
        yield _NoOpObservation()
        return

    with _guarded(
        lambda: _client().start_as_current_observation(as_type=as_type, name=name, **kwargs),
        wrap=_SafeObservation,
        fallback=_NoOpObservation(),
    ) as span:
        yield span


@contextmanager
def trace_attributes(**attributes):
    """Attach trace-level information (name, metadata such as the prompt version).

    Input:  keyword arguments for Langfuse's propagate_attributes, for example
            trace_name="ask" or metadata={"prompt_version": "answer_v2"}
    Output: nothing is yielded; use it as an outer "with" around the root
            observation, so everything inside the trace carries these values
    """
    if not tracing_enabled():
        yield
        return

    def create():
        from langfuse import propagate_attributes

        return propagate_attributes(**attributes)

    with _guarded(create, wrap=lambda entered: None, fallback=None):
        yield


def flush():
    """Send any buffered trace data to Langfuse now.

    Input:  nothing
    Output: nothing; errors are logged, never raised
    Why:    the SDK sends in the background in batches. A short script can exit
            before the last batch leaves, so scripts call this before exiting.
    """
    if not tracing_enabled():
        return
    try:
        _client().flush()
    except Exception:
        logger.warning("Tracing: flush failed", exc_info=True)


def shutdown():
    """Flush and stop Langfuse's background threads (call when the server stops).

    Input:  nothing
    Output: nothing; errors are logged, never raised
    """
    if not tracing_enabled():
        return
    try:
        _client().shutdown()
    except Exception:
        logger.warning("Tracing: shutdown failed", exc_info=True)
