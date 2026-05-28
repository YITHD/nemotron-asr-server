# nemotron-asr-server

An **OpenAI-compatible, streaming speech-to-text server** for NVIDIA's
[`nvidia/nemotron-speech-streaming-en-0.6b`](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
— a 600M-parameter **Cache-Aware FastConformer + RNNT** English ASR model with native
punctuation/capitalization and runtime-selectable latency.

It gives you:

- **OpenAI-compatible HTTP** — `POST /v1/audio/transcriptions` and `GET /v1/models`, so the
  official `openai` SDK and most Whisper-compatible tooling work unchanged.
- **Real-time streaming** over two WebSockets:
  - `WS /ws` — **lowest latency**: raw `int16` PCM frames in, JSON transcript deltas out.
  - `WS /v1/realtime` — **OpenAI Realtime**-style transcription session (base64 PCM events).
- **CUDA 13** support, **native (`uv`) install recommended**, Docker optional.
- A **sample `systemd` unit** for running it as a managed service.

> ⚡ The model exposes a latency/accuracy *pareto curve* you pick at runtime — no retraining.
> This server defaults to the **80 ms ultra-low-latency** profile; change it with `--profile`.

---

## Contents
- [Requirements](#requirements)
- [Install (CUDA 13, native — recommended)](#install-cuda-13-native--recommended)
- [Run](#run)
- [Configuration](#configuration)
- [API reference](#api-reference)
  - [`POST /v1/audio/transcriptions`](#post-v1audiotranscriptions)
  - [`WS /ws` (raw PCM, lowest latency)](#ws-ws--raw-pcm-lowest-latency)
  - [`WS /v1/realtime` (OpenAI Realtime subset)](#ws-v1realtime--openai-realtime-subset)
- [Client examples](#client-examples)
  - [Browser tester (no install)](#browser-tester-no-install)
- [Run as a systemd service](#run-as-a-systemd-service)
- [Docker (optional)](#docker-optional)
- [Latency profiles](#latency-profiles)
- [8 kHz / phone audio](#8-khz--phone-audio)
- [Concurrency & performance](#concurrency--performance)
- [Development & tests](#development--tests)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)

---

## Requirements

- **NVIDIA GPU** with a recent driver (Blackwell/Hopper/Ada all fine). The model is ~600M
  params; ~2–4 GB VRAM is plenty.
- **CUDA 13.x** runtime (driver providing CUDA 13 support).
- **Python 3.10–3.12**.
- System libraries: `ffmpeg` and `libsndfile1` (for decoding uploaded audio).
- [`uv`](https://docs.astral.sh/uv/) (recommended) — `curl -LsSf https://astral.sh/uv/install.sh | sh`.

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1
```

---

## Install (CUDA 13, native — recommended)

Docker is **not required** and not the recommended path; a native install is leaner and lets the
process talk to the GPU directly. (A Dockerfile is provided as a fallback — see
[Docker](#docker-optional).)

```bash
git clone https://github.com/yithd/nemotron-asr-server.git
cd nemotron-asr-server

# 1) Create the environment and install the lightweight server deps.
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .

# 2) Install the GPU stack against the CUDA 13 PyTorch index.
#    (Kept separate so the server/test deps don't drag in a CUDA toolchain.)
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu13

# 3) Install NeMo (ASR extra). Pulls the FastConformer/RNNT components.
uv pip install "nemo-toolkit[asr]"
```

> **NeMo + CUDA 13:** if a released wheel lags your CUDA/PyTorch combo, install NeMo from source:
> ```bash
> uv pip install Cython packaging
> uv pip install "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main"
> ```

**Verify Torch sees the GPU:**
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### Pre-download the model (recommended)
So the first request (or service start) isn't blocked on a download:
```bash
python -c "import nemo.collections.asr as a; a.models.ASRModel.from_pretrained('nvidia/nemotron-speech-streaming-en-0.6b')"
```
Weights cache under `$HF_HOME` (default `~/.cache/huggingface`).

---

## Run

```bash
nemotron-asr-server --host 0.0.0.0 --port 8080 --profile ultra_low_80ms
# or
python -m nemotron_asr_server --port 8080
```

Smoke test:
```bash
curl -s http://localhost:8080/health | python -m json.tool
curl -s http://localhost:8080/v1/audio/transcriptions \
  -F file=@sample.wav -F response_format=text
```

> **Always include the `http://` scheme.** `curl host:port/v1/...` (no scheme) and an
> accidental double slash like `host:port//v1/...` will not reach the right route — you'll get
> `{"detail":"Not Found"}` even though the server is up. Use
> `curl http://198.55.52.116:8777/v1/audio/transcriptions ...`.

---

## Configuration

Every setting is a CLI flag **and** an env var (prefix `NEMOTRON_ASR_`). CLI flags win.

| Setting     | CLI flag       | Env var                       | Default                                      |
|-------------|----------------|-------------------------------|----------------------------------------------|
| Model       | `--model`      | `NEMOTRON_ASR_MODEL_NAME`     | `nvidia/nemotron-speech-streaming-en-0.6b`   |
| Device      | `--device`     | `NEMOTRON_ASR_DEVICE`         | `cuda`                                       |
| Profile     | `--profile`    | `NEMOTRON_ASR_PROFILE`        | `ultra_low_80ms`                             |
| Host        | `--host`       | `NEMOTRON_ASR_HOST`           | `0.0.0.0`                                     |
| Port        | `--port`       | `NEMOTRON_ASR_PORT`           | `8080`                                       |
| Log level   | `--log-level`  | `NEMOTRON_ASR_LOG_LEVEL`      | `INFO`                                       |
| Stream mode | —              | `NEMOTRON_ASR_STREAM_MODE`    | `incremental`                                |

`--profile` ∈ `ultra_low_80ms`, `low_160ms`, `balanced_560ms`, `high_1120ms`
(see [Latency profiles](#latency-profiles)).

`NEMOTRON_ASR_STREAM_MODE` is `incremental` (default — O(new audio) per step, so latency stays flat
over long utterances and across concurrent streams) or `rebuild` (re-preprocesses the whole
utterance each step; correct but O(n²) — a fallback only if incremental output ever looks wrong).

---

## API reference

### `POST /v1/audio/transcriptions`

OpenAI Whisper-compatible. `multipart/form-data`:

| Field             | Notes                                                            |
|-------------------|------------------------------------------------------------------|
| `file`            | **required** — wav/flac/ogg (libsndfile) or mp3/m4a/webm (ffmpeg) |
| `model`           | accepted, ignored (single-model server)                          |
| `response_format` | `json` (default), `text`, `verbose_json`                         |
| `stream`          | `true` to receive Server-Sent Events                             |
| `language`        | accepted (model is English-only)                                 |
| `temperature`     | accepted                                                         |

Non-streaming response: `{"text": "..."}`.
Streaming (`stream=true`) emits SSE events:
```
data: {"type":"transcript.text.delta","delta":" hello"}
data: {"type":"transcript.text.delta","delta":" world"}
data: {"type":"transcript.text.done","text":"hello world"}
data: [DONE]
```

### `WS /ws` — raw PCM, lowest latency

The leanest path: send **little-endian `int16` mono PCM** as **binary** frames; there's no
base64/JSON envelope per chunk, so it's the lowest-overhead option.

- **Sample rate:** defaults to 16 kHz. For other rates (e.g. **8 kHz phone audio**) connect with
  `?sample_rate=8000` and the server upsamples to 16 kHz for the model. See
  [8 kHz / phone audio](#8-khz--phone-audio).
- On connect, server sends `{"type":"ready","sample_rate":<in>,"model_sample_rate":16000,"format":"pcm_s16le"}`.
- **Binary** message → audio chunk (any size; smaller = lower latency).
- **Text** control messages:
  - `{"type":"finalize"}` → flush, emit a final transcript, keep the connection (new segment).
  - `{"type":"reset"}` → drop state and start a fresh segment.
  - `{"type":"end"}` → flush, emit final, close.
- Server → client:
  `{"type":"transcript","text":"<cumulative>","delta":"<new>","is_final":false|true}`.

### `WS /v1/realtime` — OpenAI Realtime subset

Mirrors OpenAI's realtime **transcription** events for drop-in compatibility:

Also accepts `?sample_rate=8000` for phone audio (upsampled to 16 kHz server-side).

- Client → server (JSON):
  - `{"type":"input_audio_buffer.append","audio":"<base64 pcm16>"}`
  - `{"type":"input_audio_buffer.commit"}` → finalize current segment
  - `{"type":"input_audio_buffer.clear"}` → reset
  - `{"type":"session.update", ...}` → acknowledged
- Server → client (JSON):
  - `{"type":"transcription_session.created", ...}`
  - `{"type":"conversation.item.input_audio_transcription.delta","delta":"..."}`
  - `{"type":"conversation.item.input_audio_transcription.completed","transcript":"..."}`

---

## Client examples

### Browser tester (no install)

[`tools/tester.html`](tools/tester.html) is a self-contained page — just **open it in your
browser** (double-click, or `file://...`). It exercises all three transcription paths and shows
latency:

- **File transcription** (HTTP) — pick a file, optionally enable SSE streaming; reports time-to-first-token, total time, and real-time factor.
- **Raw-PCM stream** (`/ws`) — microphone or file; live partials + finalize, time-to-first-partial.
- **OpenAI Realtime** (`/v1/realtime`) — microphone or file; streaming deltas.

Enter your server URL at the top (e.g. `http://198.55.52.116:8777` — **include `http://`**) and hit
**Check /health**. Because the page is served from `file://`, the server enables permissive CORS so
the browser can read responses (tighten `allow_origins` in `app.py` for locked-down deployments).
Microphone capture requires a secure context — `localhost` is fine; for a remote IP either use the
**File** source or front the server with HTTPS.

### Command-line examples

Runnable scripts live in [`examples/`](examples/) (install client extras with
`uv pip install -e ".[examples]"`):

```bash
# OpenAI SDK against the file endpoint (batch + SSE streaming)
python examples/openai_client.py sample.wav

# Lowest-latency raw-PCM WebSocket (streams a wav in real time)
python examples/ws_simple_client.py sample.wav

# OpenAI Realtime-style WebSocket transcription session
python examples/ws_realtime_client.py sample.wav
```

The OpenAI SDK just needs the base URL pointed at this server:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="not-needed")
with open("sample.wav", "rb") as f:
    print(client.audio.transcriptions.create(
        model="nvidia/nemotron-speech-streaming-en-0.6b", file=f).text)
```

---

## Run as a systemd service

A sample unit is provided at [`deploy/nemotron-asr.service`](deploy/nemotron-asr.service).

1. **Place the app** somewhere stable (e.g. `/opt/nemotron-asr-server`) and install it there with
   `uv` as above. Note the absolute path to the `uv` binary (`which uv`).
2. **Create a service user** (optional but recommended):
   ```bash
   sudo useradd --system --home /opt/nemotron-asr-server --shell /usr/sbin/nologin nemotron || true
   sudo chown -R nemotron:nemotron /opt/nemotron-asr-server
   ```
3. **Pre-download the model** as that user so the first start isn't blocked (see above). Point
   `HF_HOME` at a writable cache (the unit sets `/opt/nemotron-asr-server/hf_cache`).
4. **Install & edit the unit** — adjust `User`, `WorkingDirectory`, the `uv` path in `ExecStart`,
   and the `Environment=` lines for your box:
   ```bash
   sudo cp deploy/nemotron-asr.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now nemotron-asr
   ```
5. **Operate it:**
   ```bash
   systemctl status nemotron-asr
   journalctl -u nemotron-asr -f      # live logs
   sudo systemctl restart nemotron-asr
   ```

---

## Docker (optional)

Native install is recommended; Docker is provided only as a fallback (e.g. for hermetic CI).

```bash
docker build -t nemotron-asr-server .
docker run --gpus all -p 8080:8080 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  nemotron-asr-server
```

The image is based on `nvidia/cuda:13.x` and installs NeMo + Torch at build time. Mount your HF
cache (as above) to avoid re-downloading weights on every run.

---

## Latency profiles

The Cache-Aware FastConformer picks its operating point from `att_context_size = [left, right]`,
where each encoder frame is ~80 ms. Only the **right** (look-ahead) context changes latency:

| Profile           | `att_context_size` | Approx. latency | Use for                          |
|-------------------|--------------------|-----------------|----------------------------------|
| `ultra_low_80ms`  | `[70, 0]`          | ~80 ms          | voice agents, barge-in (default) |
| `low_160ms`       | `[70, 1]`          | ~160 ms         | responsive dictation            |
| `balanced_560ms`  | `[70, 6]`          | ~560 ms         | general / good accuracy         |
| `high_1120ms`     | `[70, 13]`         | ~1120 ms        | live captioning, max accuracy   |

---

## 8 kHz / phone audio

The model runs at 16 kHz, but telephony is 8 kHz. Two ways to feed phone audio:

- **HTTP upload** — just send the 8 kHz file; `/v1/audio/transcriptions` resamples any rate to
  16 kHz automatically.
- **WebSockets** — connect with `?sample_rate=8000` and send 8 kHz `int16` PCM; the server upsamples
  to 16 kHz per stream:
  ```
  ws://host:8080/ws?sample_rate=8000
  ws://host:8080/v1/realtime?sample_rate=8000
  ```
  CLI: `python examples/ws_simple_client.py call.wav --sample-rate 8000`.
  In `tools/tester.html`, set the WS panel's **input rate** to **8 kHz (phone)** — it band-limits the
  source to 8 kHz (real phone quality) and the server upsamples, exercising the full phone pipeline.

## Concurrency & performance

Live streaming is **O(new audio) per step** (incremental features + cache-aware decoding), so a
single stream's latency stays flat for the whole utterance, and **several concurrent streams (≈2–8
on one GPU)** interleave without slowing down. Inference is serialized by a lock (one GPU; NeMo isn't
thread-safe), but each step is only a few milliseconds. For much higher concurrency, batching
multiple streams into one forward pass would be the next step (not implemented). If you ever see
latency grow with utterance length, confirm `NEMOTRON_ASR_STREAM_MODE=incremental` (the default).

---

## Development & tests

The server package is intentionally importable **without** torch/NeMo, so the unit tests run on a
CPU-only machine using a mocked engine.

```bash
uv pip install -e ".[dev]"
pytest -q
ruff check .
```

What the tests cover (no GPU): audio decode/resample, the streaming delta/dedup + finalize logic
against a fake engine, and HTTP/WebSocket route wiring via `TestClient`.

### Manual GPU acceptance (run on a CUDA-13 box)

1. `nemotron-asr-server --port 8080` and confirm `/health` reports `"status":"ok"`.
2. `curl -F file=@sample.wav -F response_format=text localhost:8080/v1/audio/transcriptions`.
3. `python examples/openai_client.py sample.wav` (batch + `--stream`).
4. `python examples/ws_simple_client.py sample.wav` and `examples/ws_realtime_client.py sample.wav`.

---

## How it works

- **Loading** — `nemo.collections.asr.models.ASRModel.from_pretrained(...)`, moved to the GPU,
  `eval()`, with `encoder.set_default_att_context_size(...)` set from the chosen profile and greedy
  RNNT decoding for low latency.
- **Streaming** — chunking uses NeMo's `CacheAwareStreamingAudioBuffer` slicing +
  `conformer_stream_step(...)` + `calc_drop_extra_pre_encoded(...)` (the supported cache-aware path).
  In the default `incremental` mode, each step computes mel features only for the **newly-arrived**
  audio (a seam-free sliding-window over the model preprocessor) and feeds them as pre-computed
  features, resuming the buffer at the last position — so per-step work is O(new audio), not O(whole
  utterance). Each connection threads its own `cache_last_channel` / `cache_last_time` /
  `cache_last_channel_len` and `previous_hypotheses`; inference runs under `torch.no_grad()` so the
  graph isn't retained. The model returns a *cumulative* transcript; the server emits only the new
  delta. The trailing (look-ahead) chunk is deferred until more audio arrives or the stream is
  finalized, so trailing words land on finalize. Long-running streams should send a periodic
  `finalize`/`commit` to bound per-utterance memory.
- **Audio** — uploads are decoded to 16 kHz mono float32 via libsndfile, falling back to ffmpeg for
  compressed formats; the WebSockets accept 16 kHz `int16` PCM directly.
- **Concurrency** — one shared model on the GPU with inference serialized by a lock; each stream owns
  independent cache tensors, so sessions don't interfere.

---

## Troubleshooting

- **`CUDA not available` in logs / runs on CPU** — driver/Torch CUDA mismatch. Re-check
  `torch.cuda.is_available()` and that Torch was installed from the `cu13` index.
- **`ffmpeg failed to decode` / unsupported format** — install `ffmpeg`; or send wav/flac.
- **First request hangs** — it's downloading weights. Pre-download (see above) or watch
  `journalctl -u nemotron-asr -f`.
- **Words appear late at the end of an utterance** — expected with look-ahead; send a
  `finalize`/`commit` (or `input_audio_buffer.commit`) to flush, or use a lower-latency profile.

---

## License & attribution

Server code: Apache-2.0. The model is distributed by NVIDIA under its own license — review the
[model card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) before production use.
Built on [NVIDIA NeMo](https://github.com/NVIDIA-NeMo/NeMo).
