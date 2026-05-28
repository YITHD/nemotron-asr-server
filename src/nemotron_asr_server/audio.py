"""Audio decoding & resampling utilities.

The model consumes 16 kHz mono float32 PCM. This module turns arbitrary uploaded
audio bytes (wav/flac/ogg via libsndfile, or mp3/m4a/webm/... via ffmpeg) into
that canonical form, and provides helpers for the raw-PCM WebSocket path.
"""

from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np

from . import TARGET_SAMPLE_RATE

try:  # soundfile is a hard server dependency, but keep the import resilient.
    import soundfile as sf
except Exception:  # pragma: no cover - exercised only when libsndfile is missing
    sf = None


class AudioDecodeError(ValueError):
    """Raised when uploaded audio cannot be decoded into PCM."""


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Collapse a (frames, channels) or (frames,) array to mono float32."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def resample(samples: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample mono float32 PCM to ``target_sr`` using polyphase filtering."""
    if orig_sr == target_sr:
        return np.ascontiguousarray(samples, dtype=np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    out = resample_poly(samples, up, down).astype(np.float32)
    return np.ascontiguousarray(out)


class InputResampler:
    """Stateful upsampler for a live PCM stream (e.g. 8 kHz phone -> 16 kHz model).

    Carries a small tail of input samples between calls so the polyphase filter
    has context across chunk boundaries, avoiding clicks. A no-op when the input
    is already at the target rate.
    """

    _CARRY = 64  # input samples of context to retain between calls

    def __init__(self, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE):
        self.orig_sr = int(orig_sr)
        self.target_sr = int(target_sr)
        self._tail = np.zeros(0, dtype=np.float32)

    def process(self, samples: np.ndarray) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.float32)
        if self.orig_sr == self.target_sr or samples.size == 0:
            return samples
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(self.orig_sr, self.target_sr)
        up, down = self.target_sr // g, self.orig_sr // g
        x = np.concatenate([self._tail, samples])
        y = resample_poly(x, up, down).astype(np.float32)
        drop = int(round(self._tail.shape[0] * up / down))
        self._tail = x[-self._CARRY:].copy()
        return np.ascontiguousarray(y[drop:])


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Interpret a little-endian int16 PCM byte string as float32 in [-1, 1)."""
    if len(data) % 2:  # drop a trailing odd byte rather than misalign samples
        data = data[:-1]
    ints = np.frombuffer(data, dtype="<i2")
    return (ints.astype(np.float32) / 32768.0).copy()


def _decode_with_soundfile(data: bytes) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return to_mono(samples), int(sr)


def _decode_with_ffmpeg(data: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode via ffmpeg straight to mono float32 at the target rate."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioDecodeError(
            "Could not decode audio with libsndfile and ffmpeg is not installed. "
            "Install ffmpeg (e.g. `apt-get install -y ffmpeg`) to support compressed formats."
        )
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "f32le", "-ac", "1", "-ar", str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=data, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip() or "unknown ffmpeg error"
        raise AudioDecodeError(f"ffmpeg failed to decode audio: {msg}")
    samples = np.frombuffer(proc.stdout, dtype="<f4").copy()
    return samples, target_sr


def decode_audio(data: bytes, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Decode arbitrary audio bytes to mono float32 PCM at ``target_sr``.

    Tries libsndfile first (wav/flac/ogg), then falls back to ffmpeg for
    compressed/container formats (mp3/m4a/webm/...).
    """
    if not data:
        raise AudioDecodeError("Empty audio payload.")

    last_err: Exception | None = None
    if sf is not None:
        try:
            samples, sr = _decode_with_soundfile(data)
            return resample(samples, sr, target_sr)
        except AudioDecodeError:
            raise
        except Exception as exc:  # not a libsndfile-supported format; try ffmpeg
            last_err = exc

    try:
        samples, sr = _decode_with_ffmpeg(data, target_sr)
        return resample(samples, sr, target_sr)
    except AudioDecodeError:
        if last_err is not None:
            # ffmpeg unavailable *and* libsndfile failed: surface both causes.
            raise AudioDecodeError(
                f"Failed to decode audio (libsndfile: {last_err}); ffmpeg unavailable."
            ) from last_err
        raise
