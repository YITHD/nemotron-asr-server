"""CLI entrypoint: ``nemotron-asr-server`` / ``python -m nemotron_asr_server``."""

from __future__ import annotations

import argparse

from .config import PROFILES, get_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nemotron-asr-server",
        description="OpenAI-compatible streaming ASR server for "
        "nvidia/nemotron-speech-streaming-en-0.6b.",
    )
    p.add_argument("--host", default=None, help="Bind host (default 0.0.0.0).")
    p.add_argument("--port", type=int, default=None, help="Bind port (default 8080).")
    p.add_argument("--model", dest="model_name", default=None, help="Model name or .nemo path.")
    p.add_argument("--device", default=None, help="cuda | cuda:0 | cpu.")
    p.add_argument("--profile", default=None, choices=list(PROFILES),
                   help="Latency/accuracy profile (default ultra_low_80ms).")
    p.add_argument("--log-level", dest="log_level", default=None)
    p.add_argument("--reload", action="store_true", help="Auto-reload (development only).")
    return p


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = build_parser().parse_args(argv)
    settings = get_settings(
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        device=args.device,
        profile=args.profile,
        log_level=args.log_level,
    )

    from .app import create_app

    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
