"""NeMo model wrapper (``AsrEngine``).

Encapsulates loading ``nvidia/nemotron-speech-streaming-en-0.6b`` and exposes a
small, testable surface used by the HTTP and WebSocket layers:

* :meth:`AsrEngine.transcribe`   — offline transcription of a full clip.
* :meth:`AsrEngine.new_stream`   — fresh per-connection streaming state.
* :meth:`AsrEngine.advance`      — feed more audio to a live stream, get the
                                    cumulative transcript so far.
* :meth:`AsrEngine.stream_file`  — iterate cumulative transcripts over a full clip
                                    (used by the SSE file endpoint).

Streaming is built on NeMo's ``CacheAwareStreamingAudioBuffer`` +
``calc_drop_extra_pre_encoded`` — the supported cache-aware streaming path — rather
than hand-rolled chunk math (which mishandles the pre-encode cache and the
first-step ``drop_extra_pre_encoded``, producing zero-frame encoder inputs).

Heavy imports (``torch`` / ``nemo``) are deferred to :meth:`load` (and the
streaming helpers) so this module stays importable without the CUDA stack — which
is what lets the unit tests run on a CPU-only / dependency-light machine.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from . import TARGET_SAMPLE_RATE
from .config import Settings


def _regular(value: Any, default: int) -> int:
    """streaming_cfg fields may be a scalar or ``[first, regular]`` — take regular."""
    if isinstance(value, (list, tuple)):
        return int(value[-1]) if len(value) else default
    if isinstance(value, int):
        return value
    return default


def _calc_drop_extra_pre_encoded(model, step_num: int, pad_and_drop: bool = False) -> int:
    """Frames to drop from the pre-encode cache for this streaming step.

    Mirrors NeMo's example helper (which lives in the example script, not the
    library): drop nothing on the first step, otherwise drop the configured count.
    """
    if step_num == 0 and not pad_and_drop:
        return 0
    return model.encoder.streaming_cfg.drop_extra_pre_encoded


@dataclass
class LiveStreamState:
    """Per-connection state for one live audio stream.

    Holds the rolling raw audio, the persistent mel features computed from it so
    far (so we never re-preprocess old audio), the streaming buffer position to
    resume from, and the cache-aware decoder state.
    """

    cache_last_channel: Any
    cache_last_time: Any
    cache_last_channel_len: Any
    raw: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    feats: Any = None        # persistent mel features tensor [1, F, T_done]
    feat_done: int = 0       # number of feature frames already extracted
    buffer_idx: int = 0      # CacheAwareStreamingAudioBuffer position to resume at
    step: int = 0            # global streaming step (chunk index)
    consumed_chunks: int = 0
    previous_hypotheses: Any = None
    pred_out_stream: Any = None
    last_text: str = ""


class AsrEngine:
    """Thin wrapper around a NeMo cache-aware streaming ASR model."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Any = None
        self._torch: Any = None
        # NeMo model calls are not thread-safe; serialize all GPU access.
        self.lock = threading.Lock()

        # Filled in after load():
        self.subsampling_factor: int = 8
        self.feature_hop_samples: int = 160      # 10 ms @ 16 kHz
        self.feature_window_samples: int = 400   # 25 ms @ 16 kHz
        self.chunk_size_frames: int = 0          # encoder-feature frames per streaming step
        self.online_normalization: bool = True
        # Drain trigger: how many new raw samples warrant running a streaming step.
        self.samples_per_chunk: int = TARGET_SAMPLE_RATE
        self.max_buffered_seconds: float = 300.0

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

        # Pick the latency/accuracy operating point. This also (re)computes the
        # encoder's streaming_cfg for cache-aware multi-lookahead models.
        att = s.att_context_size()
        if hasattr(model.encoder, "set_default_att_context_size"):
            model.encoder.set_default_att_context_size(att_context_size=att)
            logger.info("Set att_context_size={} ({})", att, s.profile)
        else:
            logger.warning("Encoder has no set_default_att_context_size; using model default.")

        # Greedy RNNT decoding keeps latency low and is well-behaved for streaming.
        self._configure_greedy_decoding(model)

        self.model = model
        self._derive_streaming_params()
        logger.info(
            "Model ready: chunk={} frames (~{:.0f} ms/step), subsampling={}, online_norm={}",
            self.chunk_size_frames,
            1000.0 * self.samples_per_chunk / TARGET_SAMPLE_RATE,
            self.subsampling_factor,
            self.online_normalization,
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

    def _derive_streaming_params(self) -> None:
        model = self.model
        # Feature hop (window stride) and window length in samples.
        try:
            stride_s = float(model.cfg.preprocessor.window_stride)
            self.feature_hop_samples = int(round(stride_s * TARGET_SAMPLE_RATE))
        except Exception:
            self.feature_hop_samples = 160
        try:
            win_s = float(model.cfg.preprocessor.window_size)
            self.feature_window_samples = int(round(win_s * TARGET_SAMPLE_RATE))
        except Exception:
            self.feature_window_samples = 400

        # Encoder subsampling factor (FastConformer = 8).
        for attr in ("subsampling_factor", "_subsampling_factor"):
            val = getattr(model.encoder, attr, None)
            if isinstance(val, int) and val > 0:
                self.subsampling_factor = val
                break
        else:
            self.subsampling_factor = int(getattr(model.cfg.encoder, "subsampling_factor", 8))

        # Per-chunk normalization is required for stable streaming when the model
        # normalizes features globally (per_feature/all_features).
        norm = getattr(model.cfg.preprocessor, "normalize", "per_feature")
        self.online_normalization = norm in ("per_feature", "all_features")

        # Streaming chunk size (in encoder-feature frames) drives the drain trigger.
        scfg = getattr(model.encoder, "streaming_cfg", None)
        self.chunk_size_frames = _regular(getattr(scfg, "chunk_size", None), 0) if scfg else 0
        if self.chunk_size_frames <= 0:
            # Fallback: one look-ahead window of audio per step.
            self.chunk_size_frames = (self.settings.right_context() + 1) * self.subsampling_factor

        # Each feature frame == hop samples; drain when ~one chunk of new audio arrived.
        self.samples_per_chunk = max(
            self.feature_hop_samples, self.chunk_size_frames * self.feature_hop_samples
        )

    # -------------------------------------------------------------- offline
    def transcribe(self, samples: np.ndarray) -> str:
        """Offline transcription of a full mono 16 kHz float32 clip."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        with self.lock:
            out = self.model.transcribe([samples], batch_size=1, verbose=False)
        return _extract_text(out[0])

    # ------------------------------------------------------------ streaming
    def _new_buffer(self):
        from nemo.collections.asr.parts.utils.streaming_utils import (
            CacheAwareStreamingAudioBuffer,
        )

        return CacheAwareStreamingAudioBuffer(
            model=self.model,
            online_normalization=self.online_normalization,
            pad_and_drop_preencoded=False,
        )

    def new_stream(self) -> LiveStreamState:
        ch, tm, ch_len = self.model.encoder.get_initial_cache_state(batch_size=1)
        return LiveStreamState(
            cache_last_channel=ch, cache_last_time=tm, cache_last_channel_len=ch_len
        )

    def _safe_frames(self, n_samples: int) -> int:
        """Feature frames whose centered window lies fully within real audio."""
        win, hop = self.feature_window_samples, self.feature_hop_samples
        return max(0, (n_samples - win) // hop + 1)

    def _extract_new_features(self, state: LiveStreamState) -> int:
        """Incrementally compute seam-free mel features for newly-arrived audio.

        Runs the model preprocessor on a small sliding window of the most recent
        raw audio (not the whole utterance), discarding the leading ``guard``
        frames that are contaminated by the window's own zero-padding so the kept
        frames match a full-clip preprocessing. O(new audio) per call.
        """
        torch = self._torch
        hop, win = self.feature_hop_samples, self.feature_window_samples
        n = state.raw.shape[0]
        safe = self._safe_frames(n)
        if safe <= state.feat_done:
            return 0

        guard = win // hop + 3  # frames contaminated by the sub-window's left pad
        start_frame = max(0, state.feat_done - guard)
        seg = state.raw[start_frame * hop:]

        device = next(self.model.parameters()).device
        sig = torch.tensor(seg, dtype=torch.float32, device=device).unsqueeze(0)
        length = torch.tensor([sig.shape[1]], dtype=torch.int64, device=device)
        processed, _ = self.model.preprocessor(input_signal=sig, length=length)

        local_start = state.feat_done - start_frame
        want = safe - state.feat_done
        new = processed[:, :, local_start : local_start + want]
        if new.shape[-1] <= 0:
            return 0
        new = new.contiguous()
        state.feats = new if state.feats is None else torch.cat([state.feats, new], dim=-1)
        state.feat_done += new.shape[-1]
        return new.shape[-1]

    def advance(self, state: LiveStreamState, raw_audio: np.ndarray, is_final: bool) -> str:
        """Append audio and run streaming steps for any newly-complete chunks.

        Returns the cumulative transcript so far. Cheap no-op (returns the last
        text) until at least one new full chunk of audio is available, unless
        ``is_final`` forces a flush. Work per call is O(new audio), so it stays
        fast for long utterances and many concurrent streams.
        """
        if raw_audio is not None and raw_audio.size:
            state.raw = np.concatenate([state.raw, np.asarray(raw_audio, dtype=np.float32)])

        # Cheap pre-check (no lock) — skip until ~a full new chunk is available.
        if not is_final:
            avail_frames = self._safe_frames(state.raw.shape[0]) - state.buffer_idx
            if avail_frames < self.chunk_size_frames:
                return state.last_text
            if state.raw.shape[0] > self.max_buffered_seconds * TARGET_SAMPLE_RATE:
                logger.warning(
                    "Streaming buffer exceeded {:.0f}s without a finalize/commit; "
                    "send a finalize/reset for long sessions.",
                    self.max_buffered_seconds,
                )

        if self.settings.stream_mode == "rebuild":
            return self._advance_rebuild(state, is_final)

        with self.lock, self._torch.no_grad():
            self._extract_new_features(state)
            if state.feats is None:
                return state.last_text
            t_done = state.feats.shape[-1]
            if not is_final and (t_done - state.buffer_idx) < self.chunk_size_frames:
                return state.last_text

            buffer = self._new_buffer()
            buffer.append_processed_signal(state.feats, stream_id=-1)
            # Resume where we left off — no re-slicing of already-processed chunks.
            buffer.buffer_idx = state.buffer_idx
            buffer.step = state.step

            for chunk_audio, chunk_lengths in buffer:
                idx = buffer.buffer_idx  # start frame of the chunk just yielded
                available = t_done - idx
                if available <= 0:
                    break
                is_last = available <= self.chunk_size_frames
                if not is_final and is_last:
                    break  # defer the trailing partial chunk until more audio
                keep = is_final and is_last
                (
                    state.pred_out_stream,
                    transcribed_texts,
                    state.cache_last_channel,
                    state.cache_last_time,
                    state.cache_last_channel_len,
                    state.previous_hypotheses,
                ) = self.model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=state.cache_last_channel,
                    cache_last_time=state.cache_last_time,
                    cache_last_channel_len=state.cache_last_channel_len,
                    keep_all_outputs=keep,
                    previous_hypotheses=state.previous_hypotheses,
                    previous_pred_out=state.pred_out_stream,
                    drop_extra_pre_encoded=_calc_drop_extra_pre_encoded(self.model, state.step),
                    return_transcription=True,
                )
                state.step += 1
                if transcribed_texts:
                    state.last_text = _extract_text(transcribed_texts[0])
                if keep:
                    break
            state.buffer_idx = buffer.buffer_idx

        return state.last_text

    def _advance_rebuild(self, state: LiveStreamState, is_final: bool) -> str:
        """Default path: re-preprocess the whole utterance each drain (known-good
        feature path), but fast-forward the buffer to the already-consumed position
        so we don't re-slice/re-emit old chunks. O(n) mel per drain; bounded per
        utterance (reset on finalize/commit)."""
        if state.raw.shape[0] == 0:
            return state.last_text
        with self.lock, self._torch.no_grad():
            buffer = self._new_buffer()
            buffer.append_audio(state.raw, stream_id=-1)
            # Resume where we left off (buffer.__iter__ does not reset the pointer).
            buffer.buffer_idx = state.buffer_idx
            buffer.step = state.consumed_chunks
            for chunk_audio, chunk_lengths in buffer:
                if not is_final and buffer.is_buffer_empty():
                    break
                (
                    state.pred_out_stream,
                    transcribed_texts,
                    state.cache_last_channel,
                    state.cache_last_time,
                    state.cache_last_channel_len,
                    state.previous_hypotheses,
                ) = self.model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=state.cache_last_channel,
                    cache_last_time=state.cache_last_time,
                    cache_last_channel_len=state.cache_last_channel_len,
                    keep_all_outputs=buffer.is_buffer_empty(),
                    previous_hypotheses=state.previous_hypotheses,
                    previous_pred_out=state.pred_out_stream,
                    drop_extra_pre_encoded=_calc_drop_extra_pre_encoded(
                        self.model, state.consumed_chunks
                    ),
                    return_transcription=True,
                )
                state.consumed_chunks += 1
                if transcribed_texts:
                    state.last_text = _extract_text(transcribed_texts[0])
            state.buffer_idx = buffer.buffer_idx
        return state.last_text

    def stream_file(self, samples: np.ndarray) -> Iterator[str]:
        """Yield the cumulative transcript after each streaming step over a full clip."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        with self.lock, self._torch.no_grad():
            ch, tm, ch_len = self.model.encoder.get_initial_cache_state(batch_size=1)
            previous_hypotheses = pred_out_stream = None
            buffer = self._new_buffer()
            buffer.append_audio(np.asarray(samples, dtype=np.float32), stream_id=-1)
            for step_num, (chunk_audio, chunk_lengths) in enumerate(buffer):
                (
                    pred_out_stream,
                    transcribed_texts,
                    ch,
                    tm,
                    ch_len,
                    previous_hypotheses,
                ) = self.model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=ch,
                    cache_last_time=tm,
                    cache_last_channel_len=ch_len,
                    keep_all_outputs=buffer.is_buffer_empty(),
                    previous_hypotheses=previous_hypotheses,
                    previous_pred_out=pred_out_stream,
                    drop_extra_pre_encoded=_calc_drop_extra_pre_encoded(self.model, step_num),
                    return_transcription=True,
                )
                if transcribed_texts:
                    yield _extract_text(transcribed_texts[0])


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
