"""Shared test fixtures: a fake AsrEngine that needs no torch/NeMo/GPU."""

from __future__ import annotations

import numpy as np
import pytest

from nemotron_asr_server.config import get_settings
from nemotron_asr_server.model import StreamState


class FakeEngine:
    """Mock engine emitting a deterministic, *cumulative* transcript.

    Each streaming step appends the next word from ``script``; ``finalize``'s
    final step appends any remaining words. Mirrors the cumulative-text contract
    of NeMo's ``conformer_stream_step``.
    """

    def __init__(self, script: list[str] | None = None, samples_per_chunk: int = 1600):
        self.settings = get_settings(profile="ultra_low_80ms")
        self.samples_per_chunk = samples_per_chunk
        self.feature_hop_samples = 160
        self.subsampling_factor = 8
        self.model = object()  # non-None => "loaded"
        self._script = script or ["hello", "world", "foo", "bar", "baz"]
        self._emitted_words = 0

    def init_cache(self, batch_size: int = 1) -> StreamState:
        return StreamState(cache_last_channel=0, cache_last_time=0, cache_last_channel_len=0)

    def preprocess(self, samples: np.ndarray):
        return ("features", len(samples))

    def stream_step(self, state, processed_signal, processed_length, *, is_final: bool) -> str:
        if is_final:
            self._emitted_words = len(self._script)
        elif self._emitted_words < len(self._script):
            self._emitted_words += 1
        return " ".join(self._script[: self._emitted_words])

    def transcribe(self, samples: np.ndarray) -> str:
        return " ".join(self._script)


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()
