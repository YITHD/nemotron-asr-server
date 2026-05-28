"""FastAPI application: OpenAI-compatible HTTP + two streaming WebSockets.

Routes
------
GET  /health                     liveness + model/device/profile info
GET  /v1/models                  OpenAI-shaped model listing
POST /v1/audio/transcriptions    OpenAI Whisper-compatible (file upload; optional SSE stream)
WS   /ws                         lowest-latency raw int16 PCM stream  -> JSON transcripts
WS   /v1/realtime                OpenAI Realtime transcription-session subset (base64 PCM)
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from loguru import logger

from . import TARGET_SAMPLE_RATE, __version__
from .audio import AudioDecodeError, InputResampler, decode_audio, pcm16_to_float32
from .config import Settings, get_settings
from .streaming import StreamingSession, text_delta


def create_app(settings: Settings | None = None, engine: Any | None = None) -> FastAPI:
    """Build the app. Pass ``engine`` to inject a (real or mock) engine for tests."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            from .model import AsrEngine

            eng = AsrEngine(settings)
            logger.info("Loading model (this may take a while on first run)...")
            await asyncio.to_thread(eng.load)
            app.state.engine = eng
            logger.info("Startup complete.")
        yield

    app = FastAPI(title="nemotron-asr-server", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine

    # Permissive CORS so the bundled browser tester (tools/tester.html, opened via
    # file://) and other web clients can read responses. Tighten allow_origins for
    # a locked-down deployment.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _engine():
        eng = app.state.engine
        if eng is None:
            raise RuntimeError("Engine not initialized.")
        return eng

    # --------------------------------------------------------------- health
    @app.get("/health")
    async def health() -> dict:
        eng = app.state.engine
        return {
            "status": "ok" if eng is not None and eng.model is not None else "loading",
            "model": settings.model_name,
            "device": settings.device,
            "profile": settings.profile,
            "att_context_size": settings.att_context_size(),
            "version": __version__,
        }

    @app.get("/v1/models")
    async def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "nvidia",
                }
            ],
        }

    # ----------------------------------------------- POST /v1/audio/transcriptions
    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        model: str = Form(default=""),
        response_format: str = Form(default="json"),
        stream: bool = Form(default=False),
        language: str = Form(default=""),
        temperature: float = Form(default=0.0),
    ):
        raw = await file.read()
        try:
            samples = await asyncio.to_thread(decode_audio, raw, TARGET_SAMPLE_RATE)
        except AudioDecodeError as exc:
            return _error(str(exc), status=400)

        eng = _engine()

        if stream:
            return StreamingResponse(
                _sse_transcribe(eng, samples),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        text = await asyncio.to_thread(eng.transcribe, samples)
        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "verbose_json":
            return {
                "task": "transcribe",
                "language": language or "en",
                "duration": round(len(samples) / TARGET_SAMPLE_RATE, 3),
                "text": text,
            }
        return {"text": text}

    # ---------------------------------------------------------- WS /ws (simple)
    @app.websocket("/ws")
    async def ws_simple(ws: WebSocket) -> None:
        await ws.accept()
        eng = _engine()
        session = StreamingSession(eng)
        in_sr = _input_sample_rate(ws)
        resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
        await ws.send_json(
            {"type": "ready", "sample_rate": in_sr, "model_sample_rate": TARGET_SAMPLE_RATE,
             "format": "pcm_s16le"}
        )
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if (data := msg.get("bytes")) is not None:
                    pcm = resampler.process(pcm16_to_float32(data))
                    for upd in await asyncio.to_thread(session.feed, pcm):
                        await ws.send_json(
                            {"type": "transcript", "text": upd.text, "delta": upd.delta,
                             "is_final": False}
                        )
                elif (text := msg.get("text")) is not None:
                    cmd = _parse_json(text)
                    action = cmd.get("type")
                    if action in ("end", "stop", "finalize"):
                        final = await asyncio.to_thread(session.finalize)
                        await ws.send_json(
                            {"type": "transcript", "text": final.text, "delta": final.delta,
                             "is_final": True}
                        )
                        if action == "end":
                            break
                        session = StreamingSession(eng)  # ready for the next segment
                        resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
                    elif action == "reset":
                        session = StreamingSession(eng)
                        resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
                        await ws.send_json({"type": "reset_ack"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # surface unexpected errors to the client
            logger.exception("WS /ws error")
            await _ws_safe_send(ws, {"type": "error", "message": str(exc)})

    # --------------------------------------------- WS /v1/realtime (OpenAI subset)
    @app.websocket("/v1/realtime")
    async def ws_realtime(ws: WebSocket) -> None:
        await ws.accept()
        eng = _engine()
        session = StreamingSession(eng)
        in_sr = _input_sample_rate(ws)
        resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
        item_id = f"item_{int(time.time()*1000)}"
        await ws.send_json({"type": "transcription_session.created",
                            "session": {"model": settings.model_name, "sample_rate": in_sr}})
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                text = msg.get("text")
                if text is None:
                    # Some clients send raw audio frames; accept them too.
                    if (data := msg.get("bytes")) is not None:
                        pcm = resampler.process(pcm16_to_float32(data))
                        await _realtime_feed(ws, session, pcm, item_id)
                    continue
                evt = _parse_json(text)
                etype = evt.get("type")
                if etype == "input_audio_buffer.append":
                    audio_b64 = evt.get("audio", "")
                    pcm = (
                        resampler.process(pcm16_to_float32(base64.b64decode(audio_b64)))
                        if audio_b64
                        else np.zeros(0, np.float32)
                    )
                    await _realtime_feed(ws, session, pcm, item_id)
                elif etype in ("input_audio_buffer.commit", "input_audio_buffer.end"):
                    final = await asyncio.to_thread(session.finalize)
                    await ws.send_json({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id, "transcript": final.text,
                    })
                    session = StreamingSession(eng)
                    resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
                    item_id = f"item_{int(time.time()*1000)}"
                elif etype == "input_audio_buffer.clear":
                    session = StreamingSession(eng)
                    resampler = InputResampler(in_sr, TARGET_SAMPLE_RATE)
                elif etype in ("session.update", "transcription_session.update"):
                    await ws.send_json({"type": "transcription_session.updated",
                                        "session": {"model": settings.model_name}})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.exception("WS /v1/realtime error")
            await _ws_safe_send(ws, {"type": "error", "error": {"message": str(exc)}})

    async def _realtime_feed(
        ws: WebSocket, session: StreamingSession, pcm: np.ndarray, item_id: str
    ):
        for upd in await asyncio.to_thread(session.feed, pcm):
            if upd.delta:
                await ws.send_json({
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item_id, "delta": upd.delta,
                })

    return app


# --------------------------------------------------------------------- helpers
async def _sse_transcribe(engine, samples: np.ndarray):
    """Server-Sent Events stream of OpenAI transcription delta/done events.

    Drives the cache-aware streaming loop over the full clip (``stream_file``),
    forwarding only the new text each step.
    """
    # stream_file is a blocking generator; drain it in a worker thread and hand
    # cumulative transcripts back as deltas.
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _produce():
        try:
            for text in engine.stream_file(samples):
                loop.call_soon_threadsafe(queue.put_nowait, ("text", text))
        except Exception as exc:  # surface to the consumer
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    asyncio.get_running_loop().run_in_executor(None, _produce)

    emitted = ""
    while True:
        kind, payload = await queue.get()
        if kind == "text":
            delta = text_delta(emitted, payload)
            if delta:
                emitted = payload
                yield _sse({"type": "transcript.text.delta", "delta": delta})
        elif kind == "error":
            yield _sse({"type": "error", "error": {"message": payload}})
            break
        else:  # done
            break
    yield _sse({"type": "transcript.text.done", "text": emitted})
    yield "data: [DONE]\n\n"


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}},
                        status_code=status)


def _input_sample_rate(ws: WebSocket) -> int:
    """Read the client's PCM sample rate from ?sample_rate= (default 16 kHz)."""
    raw = ws.query_params.get("sample_rate")
    try:
        sr = int(raw) if raw else TARGET_SAMPLE_RATE
    except (TypeError, ValueError):
        sr = TARGET_SAMPLE_RATE
    return sr if 4000 <= sr <= 192000 else TARGET_SAMPLE_RATE


def _parse_json(text: str) -> dict:
    try:
        out = json.loads(text)
        return out if isinstance(out, dict) else {}
    except json.JSONDecodeError:
        return {}


async def _ws_safe_send(ws: WebSocket, payload: dict) -> None:
    try:
        await ws.send_json(payload)
    except Exception:
        pass
