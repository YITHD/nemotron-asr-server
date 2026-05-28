"""NeMo model wrapper (``AsrEngine``).

Encapsulates loading ``nvidia/nemotron-speech-streaming-en-0.6b`` and exposes a
small, testable surface used by the HTTP and WebSocket layers:

* :meth:`AsrEngine.transcribe`        — offline transcription of a full clip.
* :meth:`AsrEngine.init_cache`        — fresh streaming cache state.
* :meth:`AsrEngine.preprocess`        — raw PCM -> mel features for a chunk.
* :meth:`AsrEngine.stream_step`       — one cache-aware streaming step.

Heavy imports (``torch`` / ``nemo``) are deferred to :meth:`load` so this module
(and everything that imports it) stays importable without the CUDA stack — which
is what lets the unit tests run on a CPU-only / dependency-light machine.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from . import TARGET_SAMPLE_RATE
from .config import Settings


@dataclass
class StreamState:
    """Per-connection streaming state for one audio stream."""

    cache_last_channel: Any
    cache_last_time: Any
    cache_last_channel_len: Any
    previous_hypotheses: Any = None
    pred_out_stream: Any = None
    step: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class AsrEngine:
    """Thin wrapper around a NeMo cache-aware streaming ASR model."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any = None
        self._torch: Any = None
        # NeMo model calls are not thread-safe; serialize all GPU access.
        self.lock = threading.Lock()

        # Filled in after load():
        self.samples_per_chunk: int = TARGET_SAMPLE_RATE  # 1 s fallback
        self.subsampling_factor: int = 8
        self.feature_hop_samples: int = 160  # 10 ms @ 16 kHz

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        import nemo.collections.asr as nemo_asr
        import torch  # noqa: F401

        self._torch = torch
        s = self.settings
        logger.info("Loading {} on {} (profile={})", s.model_name, s.device, s.profile)

        model = nemo_asr.models.ASRModel.from_pretrained(model_name=s.model_name)
        model = model.to(self._resolve_device())
        model.eval()

        # Pick the latency/accuracy operating point. Cache-aware multi-lookahead
        # models expose set_default_att_context_size; tolerate models that don't.
        att = s.att_context_size()
        if hasattr(model.encoder, "set_default_att_context_size"):
            model.encoder.set_default_att_context_size(att_context_size=att)
            logger.info("Set att_context_size={} ({})", att, s.profile)
        else:
            logger.warning("Encoder has no set_default_att_context_size; using model default.")

        # Greedy RNNT decoding keeps latency low and is well-behaved for streaming.
        self._configure_greedy_decoding(model)

        self.model = model
        self._derive_chunking()
        logger.info(
            "Model ready: samples_per_chunk={} (~{:.0f} ms), subsampling={}",
            self.samples_per_chunk,
            1000.0 * self.samples_per_chunk / TARGET_SAMPLE_RATE,
            self.subsampling_factor,
        )

    def _resolve_device(self):
        torch = self._torch
        dev = self.settings.device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU.")
            return torch.device("cpu")
        return torch.device(dev)

    def _configure_greedy_decoding(self, model) -> None:
        try:
            from omegaconf import open_dict

            cfg = model.cfg.decoding
            with open_dict(cfg):
                cfg.strategy = "greedy"
                if "greedy" in cfg:
                    cfg.greedy.max_symbols = self.settings.rnnt_max_symbols
            model.change_decoding_strategy(cfg)
        except Exception as exc:  # non-fatal: model keeps its default decoding
            logger.warning("Could not force greedy decoding ({}); using model default.", exc)

    def _derive_chunking(self) -> None:
        """Compute how many raw samples make up one streaming step."""
        model = self.model
        # Feature hop (window stride) in samples.
        try:
            stride_s = float(model.cfg.preprocessor.window_stride)
            self.feature_hop_samples = int(round(stride_s * TARGET_SAMPLE_RATE))
        except Exception:
            self.feature_hop_samples = 160

        # Encoder subsampling factor (FastConformer = 8).
        for attr in ("subsampling_factor", "_subsampling_factor"):
            val = getattr(model.encoder, attr, None)
            if isinstance(val, int) and val > 0:
                self.subsampling_factor = val
                break
        else:
            self.subsampling_factor = int(getattr(model.cfg.encoder, "subsampling_factor", 8))

        # Prefer the streaming config NeMo computes for the chosen att context.
        chunk_feat = None
        streaming_cfg = getattr(model.encoder, "streaming_cfg", None)
        if streaming_cfg is not None:
            chunk = getattr(streaming_cfg, "chunk_size", None)
            if isinstance(chunk, (list, tuple)):
                chunk = chunk[-1]
            if isinstance(chunk, int) and chunk > 0:
                chunk_feat = chunk

        if chunk_feat is None:
            # One encoder frame of look-ahead worth of audio per step:
            # (right_context + 1) encoder frames * subsampling feature frames.
            enc_frames = self.settings.right_context() + 1
            chunk_feat = enc_frames * self.subsampling_factor

        self.samples_per_chunk = max(1, chunk_feat * self.feature_hop_samples)

    # -------------------------------------------------------------- offline
    def transcribe(self, samples: np.ndarray) -> str:
        """Offline transcription of a full mono 16 kHz float32 clip."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        with self.lock:
            out = self.model.transcribe([samples], batch_size=1, verbose=False)
        return _extract_text(out[0])

    # ------------------------------------------------------------ streaming
    def init_cache(self, batch_size: int = 1) -> StreamState:
        ch, tm, ch_len = self.model.encoder.get_initial_cache_state(batch_size=batch_size)
        return StreamState(cache_last_channel=ch, cache_last_time=tm, cache_last_channel_len=ch_len)

    def preprocess(self, samples: np.ndarray):
        """Turn mono float32 PCM into (processed_signal, processed_length) tensors."""
        torch = self._torch
        device = next(self.model.parameters()).device
        sig = torch.tensor(samples, dtype=torch.float32, device=device).unsqueeze(0)
        length = torch.tensor([sig.shape[1]], dtype=torch.int64, device=device)
        processed, processed_len = self.model.preprocessor(input_signal=sig, length=length)
        return processed, processed_len

    def stream_step(
        self, state: StreamState, processed_signal, processed_length, *, is_final: bool
    ):
        """Run one cache-aware streaming step, returning cumulative transcript text."""
        with self.lock:
            (
                pred_out_stream,
                transcribed_texts,
                cache_last_channel,
                cache_last_time,
                cache_last_channel_len,
                previous_hypotheses,
            ) = self.model.conformer_stream_step(
                processed_signal=processed_signal,
                processed_signal_length=processed_length,
                cache_last_channel=state.cache_last_channel,
                cache_last_time=state.cache_last_time,
                cache_last_channel_len=state.cache_last_channel_len,
                keep_all_outputs=is_final,
                previous_hypotheses=state.previous_hypotheses,
                previous_pred_out=state.pred_out_stream,
                return_transcription=True,
            )
        state.cache_last_channel = cache_last_channel
        state.cache_last_time = cache_last_time
        state.cache_last_channel_len = cache_last_channel_len
        state.previous_hypotheses = previous_hypotheses
        state.pred_out_stream = pred_out_stream
        state.step += 1
        return _extract_text(transcribed_texts[0] if transcribed_texts else "")


def _extract_text(item: Any) -> str:
    """Normalize NeMo's hypothesis/text return shapes to a plain string."""
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    text = getattr(item, "text", None)
    if text is not None:
        return text
    return str(item)
