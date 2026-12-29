#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -z "${API_BEARER_TOKEN:-}" && "${API_ALLOW_UNAUTHENTICATED:-}" != "true" ]]; then
  echo "API_BEARER_TOKEN is required (or set API_ALLOW_UNAUTHENTICATED=true for local-only use)." >&2
  exit 1
fi

exec python3 -m uvicorn api.server:app --host "${API_HOST:-127.0.0.1}" --port "${API_PORT:-8000}"
