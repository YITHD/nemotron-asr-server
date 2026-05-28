"""Cache-aware streaming session.

A :class:`StreamingSession` owns the per-connection cache state and turns a
continuous flow of raw 16 kHz mono float32 PCM into incremental transcript
updates. It is engine-agnostic: it only calls the small ``AsrEngine`` surface
(``init_cache`` / ``preprocess`` / ``stream_step`` + the ``samples_per_chunk``,
``feature_hop_samples`` and ``subsampling_factor`` attributes), which is what
lets it be unit-tested against a mocked engine without torch or a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
        self.state = engine.init_cache(batch_size=1)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._emitted = ""
        self._closed = False

    @property
    def text(self) -> str:
        return self._emitted

    def feed(self, pcm: np.ndarray) -> list[TranscriptUpdate]:
        """Append PCM and emit an update for every complete chunk now available."""
        if self._closed:
            raise RuntimeError("Cannot feed audio after the session is finalized.")
        if pcm.size:
            self._buffer = np.concatenate([self._buffer, np.asarray(pcm, dtype=np.float32)])

        updates: list[TranscriptUpdate] = []
        chunk = self.engine.samples_per_chunk
        while self._buffer.shape[0] >= chunk:
            piece, self._buffer = self._buffer[:chunk], self._buffer[chunk:]
            upd = self._step(piece, is_final=False)
            if upd is not None:
                updates.append(upd)
        return updates

    def finalize(self) -> TranscriptUpdate:
        """Flush remaining audio with trailing silence and return the final update."""
        if self._closed:
            return TranscriptUpdate(delta="", text=self._emitted, is_final=True)
        self._closed = True

        tail = self._buffer
        self._buffer = np.zeros(0, dtype=np.float32)

        # Pad enough silence to flush the encoder look-ahead so trailing words land.
        pad_frames = (self._right_context() + 1) * self.engine.subsampling_factor
        pad = np.zeros(pad_frames * self.engine.feature_hop_samples, dtype=np.float32)
        final_chunk = np.concatenate([tail, pad]) if tail.size else pad

        upd = self._step(final_chunk, is_final=True)
        if upd is None:
            upd = TranscriptUpdate(delta="", text=self._emitted, is_final=True)
        else:
            upd = TranscriptUpdate(delta=upd.delta, text=upd.text, is_final=True)
        return upd

    # ------------------------------------------------------------------ internals
    def _right_context(self) -> int:
        return self.engine.settings.right_context()

    def _step(self, samples: np.ndarray, *, is_final: bool) -> TranscriptUpdate | None:
        if samples.size == 0:
            return None
        processed, processed_len = self.engine.preprocess(samples)
        text = self.engine.stream_step(
            self.state, processed, processed_len, is_final=is_final
        )
        delta = text_delta(self._emitted, text)
        self._emitted = text
        if not delta and not is_final:
            return None
        return TranscriptUpdate(delta=delta, text=text, is_final=is_final)
