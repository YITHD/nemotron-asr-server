#!/usr/bin/env python3
"""Stream a wav over the OpenAI Realtime-style transcription WebSocket (`/v1/realtime`).

    pip install websockets soundfile numpy
    python examples/ws_realtime_client.py sample.wav

Sends base64 `input_audio_buffer.append` events, then `input_audio_buffer.commit`,
and prints transcription deltas followed by the completed transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json

import numpy as np
import soundfile as sf
import websockets

TARGET_SR = 16000


def load_pcm16(path: str) -> bytes:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--url", default="ws://localhost:8080/v1/realtime")
    ap.add_argument("--chunk-ms", type=int, default=100)
    args = ap.parse_args()

    pcm = load_pcm16(args.audio)
    bytes_per_chunk = int(TARGET_SR * args.chunk_ms / 1000) * 2

    async with websockets.connect(args.url, max_size=None) as ws:
        print(json.loads(await ws.recv()))  # transcription_session.created

        async def sender():
            for i in range(0, len(pcm), bytes_per_chunk):
                b64 = base64.b64encode(pcm[i:i + bytes_per_chunk]).decode()
                await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": b64}))
                await asyncio.sleep(args.chunk_ms / 1000)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        send_task = asyncio.create_task(sender())
        async for raw in ws:
            msg = json.loads(raw)
            t = msg.get("type", "")
            if t.endswith("transcription.delta"):
                print(msg["delta"], end="", flush=True)
            elif t.endswith("transcription.completed"):
                print(f"\n[COMPLETED] {msg['transcript']}")
                break
        await send_task


if __name__ == "__main__":
    asyncio.run(main())
