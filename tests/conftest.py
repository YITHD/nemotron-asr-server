"""Shared test fixtures: a fake AsrEngine that needs no torch/NeMo/GPU."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from nemotron_asr_server.config import get_settings


@dataclass
class FakeStreamState:
    raw: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    consumed_chunks: int = 0
    last_text: str = ""


class FakeEngine:
    """Mock engine emitting a deterministic, *cumulative* transcript.

    One scripted word is revealed per ``samples_per_chunk`` of accumulated audio;
    ``advance(..., is_final=True)`` flushes all remaining words. Mirrors the
    cumulative-text contract of the real engine without torch/NeMo.
    """

    def __init__(self, script: list[str] | None = None, samples_per_chunk: int = 1600):
        self.settings = get_settings(profile="ultra_low_80ms")
        self.samples_per_chunk = samples_per_chunk
        self.feature_hop_samples = 160
        self.subsampling_factor = 8
        self.model = object()  # non-None => "loaded"
        self._script = script or ["hello", "world", "foo", "bar", "baz"]

    # --- streaming ---
    def new_stream(self) -> FakeStreamState:
        return FakeStreamState()

    def advance(self, state: FakeStreamState, raw_audio: np.ndarray, is_final: bool) -> str:
        if raw_audio is not None and raw_audio.size:
            state.raw = np.concatenate([state.raw, np.asarray(raw_audio, dtype=np.float32)])
        if is_final:
            words = len(self._script)
        else:
            words = min(len(self._script), state.raw.shape[0] // self.samples_per_chunk)
        state.consumed_chunks = words
        state.last_text = " ".join(self._script[:words])
        return state.last_text

    def stream_file(self, samples: np.ndarray):
        for i in range(1, len(self._script) + 1):
            yield " ".join(self._script[:i])

    # --- offline ---
    def transcribe(self, samples: np.ndarray) -> str:
        return " ".join(self._script)


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()
