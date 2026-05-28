"""Audio helper tests — no model or GPU required."""

import io

import numpy as np
import pytest

from nemotron_asr_server import TARGET_SAMPLE_RATE
from nemotron_asr_server.audio import (
    AudioDecodeError,
    InputResampler,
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


def test_input_resampler_noop_when_rates_match():
    r = InputResampler(16000, 16000)
    x = np.arange(100, dtype=np.float32)
    assert np.array_equal(r.process(x), x)


def test_input_resampler_8k_to_16k_doubles_length():
    r = InputResampler(8000, 16000)
    # Feed in chunks; total output ~= 2x total input, with stable continuity.
    total_in = 0
    total_out = 0
    for _ in range(5):
        chunk = np.zeros(160, dtype=np.float32)  # 20 ms @ 8 kHz
        out = r.process(chunk)
        total_in += chunk.shape[0]
        total_out += out.shape[0]
        assert out.dtype == np.float32
    assert abs(total_out - total_in * 2) <= 4  # ~2x within filter slack


def test_input_resampler_preserves_a_tone_band():
    # A 1 kHz tone at 8 kHz should survive upsampling to 16 kHz (well under Nyquist).
    sr = 8000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    r = InputResampler(sr, 16000)
    out = np.concatenate([r.process(tone[i:i + 400]) for i in range(0, len(tone), 400)])
    assert abs(out.shape[0] - 2 * len(tone)) <= 8
    assert np.max(np.abs(out)) > 0.5  # energy preserved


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
