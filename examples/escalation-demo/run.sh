#!/bin/bash
# run.sh — one command to run the trantor human-in-the-loop escalation demo.
#
# Builds the trantor kernel, starts `trantor serve` enforcing the customer-support policy (the same
# capability floor that DECLARES `safe_sinks`), runs demo.py against it, and tears down
# everything IT started on exit. The harness proposes a denied call; the kernel DECIDES;
# the harness ESCALATES the deny to the policy's declared safe_sink.
#
#   ./run.sh                       # build, serve, run the demo, teardown
#
# Prerequisites are a STRICT SUBSET of adjudication-demo/: Go (to build trantor) and Python 3.
# No model, no API key, no GPU, no ollama — the deny is a pure function of (policy, call), so
# the escalation path is exercised deterministically (adjudication-demo/ covers the real-model
# proposal side; this covers what happens AFTER a deny).
#
# Env knobs:
#   TRANTOR_DEMO_PORT    kernel port                            (default 8080)
#   TRANTOR_BIN          prebuilt trantor binary to use             (default: build ./cmd/trantor)
#   TRANTOR_DEMO_POLICY  policy manifest to enforce             (default customer-support-readonly-policy.json)
set -e
set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
TRANTOR_DIR="$(cd "$HERE/../.." && pwd)"           # examples/escalation-demo -> trantor/
PORT="${TRANTOR_DEMO_PORT:-8080}"
POLICY="${TRANTOR_DEMO_POLICY:-$TRANTOR_DIR/examples/customer-support-readonly-policy.json}"
TMP="${TMPDIR:-/tmp}"; TMP="${TMP%/}"
log(){ printf '\033[36m[demo]\033[0m %s\n' "$*" >&2; }

KPID=""; BIN_DIR=""
cleanup(){
  [ -n "$KPID" ] && kill "$KPID" 2>/dev/null || true
  [ -n "$BIN_DIR" ] && rm -rf "$BIN_DIR" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1) the kernel binary (build it, or honor a prebuilt TRANTOR_BIN)
BIN="${TRANTOR_BIN:-}"
if [ -z "$BIN" ]; then
  command -v go >/dev/null || { log "Go not found — install from https://go.dev/dl (or set TRANTOR_BIN to a prebuilt trantor)"; exit 1; }
  BIN_DIR="$(mktemp -d)"; BIN="$BIN_DIR/trantor"
  log "building trantor kernel -> $BIN"
  ( cd "$TRANTOR_DIR" && go build -o "$BIN" ./cmd/trantor )
fi

# 2) start the kernel enforcing the policy (no --base-url → no model needed; we hit the
#    trantor-native /v1/trantor/adjudicate surface). Fail loud if the port is already taken.
if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
  log "port $PORT already has a kernel — stop it or set TRANTOR_DEMO_PORT"; exit 1
fi
FAKLOG="$TMP/trantor-escalation-kernel.log"
log "starting kernel: trantor serve :$PORT  (capability floor = $(basename "$POLICY"))"
"$BIN" serve --addr "127.0.0.1:$PORT" --policy "$POLICY" >"$FAKLOG" 2>&1 & KPID=$!
tries=0
until curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; do
  if ! kill -0 "$KPID" 2>/dev/null; then
    log "kernel died on startup (addr=127.0.0.1:$PORT) — last log lines:"; tail -20 "$FAKLOG" >&2 || true; exit 1
  fi
  tries=$((tries + 1)); if [ "$tries" -ge 200 ]; then log "kernel did not become healthy within ~60s — last log lines:"; tail -20 "$FAKLOG" >&2 || true; exit 1; fi
  sleep 0.3
done
log "kernel healthy: $(curl -s "http://127.0.0.1:$PORT/healthz")"
echo

# 3) run the demo against the kernel
TRANTOR_DEMO_KERNEL="http://127.0.0.1:$PORT" TRANTOR_DEMO_POLICY="$POLICY" \
  python3 "$HERE/demo.py" "$@"
