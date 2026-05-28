"""OpenAI-compatible streaming ASR server for nvidia/nemotron-speech-streaming-en-0.6b."""

__version__ = "0.1.0"

# Sample rate expected by the model (Hz). The Nemotron streaming model operates on
# 16 kHz mono audio; all decoded audio is resampled to this rate before inference.
TARGET_SAMPLE_RATE = 16000

__all__ = ["__version__", "TARGET_SAMPLE_RATE"]
