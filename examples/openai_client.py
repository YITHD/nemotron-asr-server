#!/usr/bin/env python3
"""Transcribe a file via the OpenAI-compatible HTTP endpoint.

    pip install openai
    python examples/openai_client.py sample.wav            # batch
    python examples/openai_client.py sample.wav --stream   # SSE streaming

The point: the official OpenAI SDK works unchanged — just repoint base_url.
"""

from __future__ import annotations

import argparse

from openai import OpenAI

MODEL = "nvidia/nemotron-speech-streaming-en-0.6b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--base-url", default="http://localhost:8080/v1")
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")

    with open(args.audio, "rb") as f:
        if args.stream:
            # SSE streaming: print deltas as they arrive.
            stream = client.audio.transcriptions.create(
                model=MODEL, file=f, response_format="json", stream=True
            )
            for event in stream:
                delta = getattr(event, "delta", None)
                if delta:
                    print(delta, end="", flush=True)
            print()
        else:
            resp = client.audio.transcriptions.create(model=MODEL, file=f)
            print(resp.text)


if __name__ == "__main__":
    main()
