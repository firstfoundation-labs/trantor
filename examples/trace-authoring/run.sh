#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TRANTOR_BIN="${TRANTOR_BIN:-trantor}"
if ! command -v "$TRANTOR_BIN" >/dev/null 2>&1; then
  echo "trace-authoring: trantor binary not found; set TRANTOR_BIN=/path/to/trantor or put trantor on PATH" >&2
  exit 2
fi

echo "== minimal trace =="
"$TRANTOR_BIN" run --trace examples/trace-authoring/minimal.json

echo
echo "== result-side quarantine trace =="
"$TRANTOR_BIN" run --trace examples/trace-authoring/with-poison.json --engine mock
