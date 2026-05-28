"""Runtime configuration.

All settings can be overridden via environment variables prefixed with
``NEMOTRON_ASR_`` (e.g. ``NEMOTRON_ASR_PORT=9000``) or via CLI flags in
``__main__.py``. This is the single source of truth for tunable behaviour.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

# Latency / accuracy operating points for the Cache-Aware FastConformer encoder.
#
# att_context_size is [left_context, right_context] in encoder frames. The encoder
# downsamples to ~80 ms per frame, so the right context directly sets the streaming
# look-ahead (and therefore the end-to-end latency floor):
#   right=0  -> ~80 ms   (ultra low latency)
#   right=1  -> ~160 ms
#   right=6  -> ~560 ms  (balanced)
#   right=13 -> ~1120 ms (highest accuracy)
# The left context is kept at 70 (the model's trained streaming left context).
PROFILES: dict[str, list[int]] = {
    "ultra_low_80ms": [70, 0],
    "low_160ms": [70, 1],
    "balanced_560ms": [70, 6],
    "high_1120ms": [70, 13],
}

DEFAULT_PROFILE = "ultra_low_80ms"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NEMOTRON_ASR_",
        env_file=".env",
        extra="ignore",
    )

    # Model / device
    model_name: str = "nvidia/nemotron-speech-streaming-en-0.6b"
    device: str = "cuda"  # "cuda", "cuda:0", or "cpu"
    profile: str = DEFAULT_PROFILE

    # Server
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"

    # Decoding
    rnnt_max_symbols: int = 10  # greedy RNNT cap per frame; guards against runaway loops

    # Streaming engine: "rebuild" (default, known-good — uses NeMo's append_audio
    # each step; now fast-forwarded to skip re-slicing consumed chunks) or
    # "incremental" (experimental: persist features, O(new audio) per step).
    stream_mode: str = "rebuild"

    # Streaming
    # Number of raw audio samples the simple WS accumulates before logging a warning
    # if a client sends an unexpectedly large single frame (defensive only).
    max_ws_frame_samples: int = 16000 * 30  # 30 s

    def att_context_size(self) -> list[int]:
        if self.profile not in PROFILES:
            valid = ", ".join(PROFILES)
            raise ValueError(f"Unknown profile {self.profile!r}. Valid profiles: {valid}")
        return PROFILES[self.profile]

    def right_context(self) -> int:
        return self.att_context_size()[1]


def get_settings(**overrides: object) -> Settings:
    """Build settings, applying any explicit overrides (e.g. from CLI flags)."""
    clean = {k: v for k, v in overrides.items() if v is not None}
    return Settings(**clean)
