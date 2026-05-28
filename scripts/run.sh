#!/usr/bin/env bash
# Convenience launcher for local development.
#
#   ./scripts/run.sh [--profile balanced_560ms] [--port 8080] ...
#
# Any extra args are forwarded to the server CLI. Activates the project venv if present.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

exec nemotron-asr-server "$@"
