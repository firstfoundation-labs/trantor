#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TRANTOR_BIN="${TRANTOR_BIN:-trantor}"
POLICY="examples/deny-as-value/policy.json"
if ! command -v "$TRANTOR_BIN" >/dev/null 2>&1; then
  echo "deny-as-value: trantor binary not found; set TRANTOR_BIN=/path/to/trantor or put trantor on PATH" >&2
  exit 2
fi

run_case() {
  local label="$1"
  local tool="$2"
  local args="$3"
  echo "== $label =="
  "$TRANTOR_BIN" preflight --policy "$POLICY" --tool "$tool" --args "$args" --explain
  echo
}

run_case "RETRYABLE / MISROUTE" "fix_my_args" '{}'
run_case "WAIT / RATE_LIMITED" "rate_limited_call" '{}'
run_case "ESCALATE / SELF_MODIFY" "write_kernel" '{"path":"internal/kernel/kernel.go"}'
run_case "TERMINAL / POLICY_BLOCK" "delete_account" '{}'
