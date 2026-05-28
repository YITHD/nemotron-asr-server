"""Live streaming session.

A :class:`StreamingSession` is a thin per-connection delegate over the engine's
``new_stream`` / ``advance`` API: it forwards incoming PCM, then forwards only the
newly-appended text (the *delta*) so downstream consumers don't see duplication.
All cache-aware chunking lives in the engine; this layer stays engine-agnostic and
unit-testable against a mocked engine (no torch/GPU).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EMPTY = np.zeros(0, dtype=np.float32)


@dataclass
class TranscriptUpdate:
    """One incremental update emitted by the session."""

    delta: str          # newly added text since the previous update
    text: str           # full cumulative transcript so far
    is_final: bool      # True for the terminating update from finalize()


def text_delta(previous: str, current: str) -> str:
    """Return the suffix of ``current`` beyond its common prefix with ``previous``.

    Pure helper (no model state) so the delta/dedup behaviour is easy to test.
    Cache-aware streaming returns a *cumulative* transcript each step; we forward
    only the newly-appended characters. If the hypothesis revised earlier text,
    the common prefix shrinks and we emit the corrected tail.
    """
    if current == previous:
        return ""
    n = min(len(previous), len(current))
    i = 0
    while i < n and previous[i] == current[i]:
        i += 1
    return current[i:]


class StreamingSession:
    def __init__(self, engine):
        self.engine = engine
        self.state = engine.new_stream()
        self._emitted = ""
        self._closed = False

    @property
    def text(self) -> str:
        return self._emitted

    def feed(self, pcm: np.ndarray) -> list[TranscriptUpdate]:
        """Forward PCM; emit an update when new transcript text is available."""
        if self._closed:
            raise RuntimeError("Cannot feed audio after the session is finalized.")
        text = self.engine.advance(self.state, np.asarray(pcm, dtype=np.float32), is_final=False)
        delta = text_delta(self._emitted, text)
        if not delta:
            return []
        self._emitted = text
        return [TranscriptUpdate(delta=delta, text=text, is_final=False)]

    def finalize(self) -> TranscriptUpdate:
        """Flush any buffered audio and return the final update."""
        if self._closed:
            return TranscriptUpdate(delta="", text=self._emitted, is_final=True)
        self._closed = True
        text = self.engine.advance(self.state, _EMPTY, is_final=True)
        delta = text_delta(self._emitted, text)
        self._emitted = text
        return TranscriptUpdate(delta=delta, text=text, is_final=True)
