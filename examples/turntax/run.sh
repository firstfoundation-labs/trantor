#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TRANTOR_BIN="${TRANTOR_BIN:-trantor}"
if ! command -v "$TRANTOR_BIN" >/dev/null 2>&1; then
  echo "turntax: trantor binary not found; set TRANTOR_BIN=/path/to/trantor or put trantor on PATH" >&2
  exit 2
fi

echo "== turn-tax workload =="
"$TRANTOR_BIN" turntax --trace examples/turntax/sample-trace.json

echo
echo "== happy-path control =="
"$TRANTOR_BIN" turntax --trace examples/turntax/sample-trace-happy.json
