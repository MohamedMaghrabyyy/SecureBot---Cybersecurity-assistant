"""The one place pipeline steps log to LangFuse (design.md §11, build-spec.md §6).

    with span("bm25", strategy="structure", k=50) as s:
        hits = bm25.search(tokens, 50)
        s.update(output=hits, n_hits=len(hits))
    score(current_trace_id(), "rr", 0.5)

When LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is unset, every function here does
nothing (no import of langfuse, no network), so tests and offline runs work as before.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from securebot.settings import load_env

KEY_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

_UNSET = object()
_client: Any = _UNSET  # resolved on first use: a LangFuse client, or None when tracing is off


def _make_client() -> Any:
    """Return a LangFuse client, or None when the keys are missing."""
    load_env()
    if not all(os.environ.get(k) for k in KEY_VARS):
        return None
    from langfuse import get_client  # imported only when tracing is on

    return get_client()  # reads the keys and LANGFUSE_BASE_URL from the environment


def _get_client() -> Any:
    global _client
    if _client is _UNSET:
        _client = _make_client()
    return _client


def reset() -> None:
    """Forget the cached client, so the next call checks the keys again (used by tests)."""
    global _client
    _client = _UNSET


def enabled() -> bool:
    return _get_client() is not None


class SpanHandle:
    """What `span` yields: call `.update(output=..., **metadata)` once results exist."""

    def __init__(self, observation: Any = None):
        self._obs = observation

    def update(self, output: Any = None, **metadata: Any) -> None:
        if self._obs is not None:
            self._obs.update(output=output, metadata=metadata or None)


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[SpanHandle]:
    """Time one pipeline step as a LangFuse span; `attrs` become its metadata.

    Spans opened inside another span become its children, so one question gives one
    trace. An exception inside the block marks the span as an error and is re-raised.
    """
    client = _get_client()
    if client is None:
        yield SpanHandle()
        return
    with client.start_as_current_observation(name=name, metadata=attrs or None) as obs:
        try:
            yield SpanHandle(obs)
        except BaseException as e:
            obs.update(level="ERROR", status_message=f"{type(e).__name__}: {e}")
            raise


def current_trace_id() -> str | None:
    """The trace the current span belongs to; None outside a span or when tracing is off."""
    client = _get_client()
    return None if client is None else client.get_current_trace_id()


def score(trace_id: str | None, name: str, value: float | str, comment: str | None = None) -> None:
    """Attach a score (e.g. 'rr', 'recall@budget') to a trace. No-op without a trace.

    The score ID is derived from trace and name, so scoring again (a rescore) replaces the
    trace's score instead of adding a second one."""
    client = _get_client()
    if client is None or trace_id is None:
        return
    client.create_score(trace_id=trace_id, name=name, value=value, comment=comment,
                        score_id=f"{trace_id}-{name}")


def flush() -> None:
    """Send buffered spans now; call at the end of an eval run or CLI command."""
    client = _get_client()
    if client is not None:
        client.flush()
