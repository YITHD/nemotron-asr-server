"""HTTP + WebSocket route wiring, with the engine mocked (no GPU)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.conftest import FakeEngine

import nemotron_asr_server.app as app_module
from nemotron_asr_server.app import create_app
from nemotron_asr_server.config import get_settings


@pytest.fixture
def client(monkeypatch):
    eng = FakeEngine(script=["hello", "there"], samples_per_chunk=100)
    # Skip real audio decoding; return a deterministic clip.
    monkeypatch.setattr(app_module, "decode_audio",
                        lambda data, sr=16000: np.ones(350, dtype=np.float32))
    app = create_app(settings=get_settings(profile="ultra_low_80ms"), engine=eng)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["profile"] == "ultra_low_80ms"
    assert body["att_context_size"] == [70, 0]


def test_list_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data[0]["id"] == "nvidia/nemotron-speech-streaming-en-0.6b"


def test_transcriptions_json(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF....", "audio/wav")},
        data={"response_format": "json"},
    )
    assert r.status_code == 200
    assert r.json()["text"] == "hello there"


def test_transcriptions_text_format(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF....", "audio/wav")},
        data={"response_format": "text"},
    )
    assert r.status_code == 200
    assert r.text == "hello there"


def test_transcriptions_sse_stream(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"RIFF....", "audio/wav")},
        data={"stream": "true"},
    )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "transcript.text.delta" in r.text
    assert "transcript.text.done" in r.text
    assert "[DONE]" in r.text


def _recv_until(ws, type_):
    """Read messages until one of the given type arrives (drains queued deltas)."""
    for _ in range(50):
        msg = ws.receive_json()
        if msg["type"] == type_:
            return msg
    raise AssertionError(f"did not receive a {type_} message")


def test_ws_simple_stream(client):
    pcm = (np.ones(400, dtype=np.float32) * 0.1 * 32768).astype("<i2").tobytes()
    with client.websocket_connect("/ws") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_bytes(pcm)
        msg = ws.receive_json()
        assert msg["type"] == "transcript"
        assert msg["delta"]  # incremental text delivered
        ws.send_text('{"type": "end"}')
        final = _recv_until(ws, "transcript")
        while not final["is_final"]:
            final = _recv_until(ws, "transcript")
        assert final["text"] == "hello there"


def test_ws_realtime_stream(client):
    import base64
    import json as _json
    pcm = (np.ones(400, dtype=np.float32) * 0.1 * 32768).astype("<i2").tobytes()
    with client.websocket_connect("/v1/realtime") as ws:
        created = ws.receive_json()
        assert created["type"] == "transcription_session.created"
        b64 = base64.b64encode(pcm).decode()
        ws.send_text(_json.dumps({"type": "input_audio_buffer.append", "audio": b64}))
        delta = _recv_until(ws, "conversation.item.input_audio_transcription.delta")
        assert delta["delta"]
        ws.send_text('{"type": "input_audio_buffer.commit"}')
        done = _recv_until(ws, "conversation.item.input_audio_transcription.completed")
        assert done["transcript"] == "hello there"
