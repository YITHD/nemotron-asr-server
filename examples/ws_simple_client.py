#!/usr/bin/env python3
"""Stream a wav file over the lowest-latency raw-PCM WebSocket (`/ws`).

    pip install websockets soundfile numpy
    python examples/ws_simple_client.py sample.wav

Sends 16 kHz mono int16 PCM in small chunks (simulating real time) and prints
incremental transcript deltas, then the final transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np
import soundfile as sf
import websockets

TARGET_SR = 16000


def load_pcm16(path: str, out_sr: int) -> bytes:
    """Load audio and return little-endian int16 PCM at ``out_sr``.

    Use ``--sample-rate 8000`` to simulate phone-band audio (the server upsamples
    8 kHz back to 16 kHz for the model).
    """
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != out_sr:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, out_sr)
        audio = resample_poly(audio, out_sr // g, sr // g).astype(np.float32)
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--url", default="ws://localhost:8080/ws")
    ap.add_argument("--chunk-ms", type=int, default=80)
    ap.add_argument("--sample-rate", type=int, default=16000,
                    help="PCM rate to send (e.g. 8000 to simulate phone audio).")
    args = ap.parse_args()

    pcm = load_pcm16(args.audio, args.sample_rate)
    bytes_per_chunk = int(args.sample_rate * args.chunk_ms / 1000) * 2
    url = args.url + ("&" if "?" in args.url else "?") + f"sample_rate={args.sample_rate}"

    async with websockets.connect(url, max_size=None) as ws:
        print(json.loads(await ws.recv()))  # {"type":"ready",...}

        async def sender():
            for i in range(0, len(pcm), bytes_per_chunk):
                await ws.send(pcm[i:i + bytes_per_chunk])
                await asyncio.sleep(args.chunk_ms / 1000)  # pace ~ real time
            await ws.send(json.dumps({"type": "end"}))

        send_task = asyncio.create_task(sender())
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "transcript":
                tag = "FINAL" if msg["is_final"] else "partial"
                print(f"[{tag}] {msg['text']}")
                if msg["is_final"]:
                    break
        await send_task


if __name__ == "__main__":
    asyncio.run(main())
