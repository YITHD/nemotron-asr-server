"""Audio helper tests — no model or GPU required."""

import io

import numpy as np
import pytest

from nemotron_asr_server import TARGET_SAMPLE_RATE
from nemotron_asr_server.audio import (
    AudioDecodeError,
    decode_audio,
    pcm16_to_float32,
    resample,
    to_mono,
)


def test_pcm16_to_float32_roundtrip():
    ints = np.array([0, 16384, -16384, 32767, -32768], dtype="<i2")
    out = pcm16_to_float32(ints.tobytes())
    assert out.dtype == np.float32
    assert np.isclose(out[0], 0.0)
    assert np.isclose(out[1], 0.5, atol=1e-3)
    assert np.isclose(out[2], -0.5, atol=1e-3)


def test_pcm16_drops_odd_trailing_byte():
    out = pcm16_to_float32(b"\x00\x10\x7f")  # 3 bytes -> one sample
    assert out.shape == (1,)


def test_to_mono_collapses_stereo():
    stereo = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
    mono = to_mono(stereo)
    assert mono.shape == (2,)
    assert np.allclose(mono, [2.0, 3.0])


def test_resample_changes_length_to_target_rate():
    sr = 8000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    out = resample(tone, sr, TARGET_SAMPLE_RATE)
    # 1 s at 16 kHz -> ~16000 samples
    assert abs(out.shape[0] - TARGET_SAMPLE_RATE) <= 4
    assert out.dtype == np.float32


def test_resample_noop_when_rates_match():
    x = np.arange(10, dtype=np.float32)
    out = resample(x, TARGET_SAMPLE_RATE, TARGET_SAMPLE_RATE)
    assert np.array_equal(out, x)


def test_decode_empty_raises():
    with pytest.raises(AudioDecodeError):
        decode_audio(b"")


def test_decode_wav_via_soundfile():
    sf = pytest.importorskip("soundfile")
    sr = 22050
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV", subtype="PCM_16")
    out = decode_audio(buf.getvalue(), TARGET_SAMPLE_RATE)
    assert out.dtype == np.float32
    # ~0.5 s resampled to 16 kHz
    assert abs(out.shape[0] - int(TARGET_SAMPLE_RATE * 0.5)) <= 8
