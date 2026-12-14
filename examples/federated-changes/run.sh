#!/bin/bash
# run.sh — one command to run the trantor federated "what changed" feed + revoke demo (#340).
#
# It builds the trantor kernel (or honors a prebuilt TRANTOR_BIN), starts TWO `trantor serve`
# instances on different ports (A and B) with a tiny capability-floor policy that
# allow-lists the write-shaped tools the demo drives (a write only lands on
# /v1/trantor/changes once the kernel lets it COMPLETE), drives demo.py across both
# instances, and tears down everything IT started on exit.
#
# NO MODEL is needed: the change feed and the refutation are pure kernel state, so
# the load-bearing observations fire with `--engine mock` alone. The demo's exit
# code gates on those observations.
#
#   ./run.sh                       # build, serve x2, run the demo, teardown
#   ./run.sh --no-color            # plain output
#   TRANTOR_BIN=./trantor ./run.sh         # use a prebuilt binary instead of building
#
# Env knobs:
#   TRANTOR_PORT_A   instance A port                            (default 8431)
#   TRANTOR_PORT_B   instance B port                            (default 8432)
#   TRANTOR_BIN      prebuilt trantor binary to use                 (default: build ./cmd/trantor)
set -e
set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
TRANTOR_DIR="$(cd "$HERE/../.." && pwd)"           # examples/federated-changes -> trantor/
PORT_A="${TRANTOR_PORT_A:-8431}"
PORT_B="${TRANTOR_PORT_B:-8432}"
POLICY="$HERE/federated-policy.json"
TMP="${TMPDIR:-/tmp}"; TMP="${TMP%/}"
log(){ printf '\033[36m[demo]\033[0m %s\n' "$*" >&2; }

PID_A=""; PID_B=""; BIN_DIR=""
cleanup(){
  [ -n "$PID_A" ] && kill "$PID_A" 2>/dev/null || true
  [ -n "$PID_B" ] && kill "$PID_B" 2>/dev/null || true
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

# start_one PORT NAME LOGFILE PIDVAR — start a kernel and wait for /healthz.
start_one(){
  local port="$1" name="$2" logf="$3"
  if curl -sf "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then
    log "port $port already has a kernel — stop it or set TRANTOR_PORT_$name"; exit 1
  fi
  log "starting kernel $name: trantor serve :$port  (policy=$(basename "$POLICY"))"
  "$BIN" serve --addr "127.0.0.1:$port" --engine mock --policy "$POLICY" >"$logf" 2>&1 &
  local pid=$!
  local tries=0
  until curl -sf "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "kernel $name died on startup (addr=127.0.0.1:$port) — last log lines:"; tail -20 "$logf" >&2 || true; exit 1
    fi
    tries=$((tries + 1)); if [ "$tries" -ge 200 ]; then log "kernel $name did not become healthy within ~60s"; tail -20 "$logf" >&2 || true; exit 1; fi
    sleep 0.3
  done
  echo "$pid"
}

# 2) start BOTH instances (the federated pair)
PID_A="$(start_one "$PORT_A" A "$TMP/trantor-fed-a.log")"
PID_B="$(start_one "$PORT_B" B "$TMP/trantor-fed-b.log")"
log "A healthy: $(curl -s "http://127.0.0.1:$PORT_A/healthz")"
log "B healthy: $(curl -s "http://127.0.0.1:$PORT_B/healthz")"
echo

# 3) run the demo across the two kernels' native coherence wires
TRANTOR_A="http://127.0.0.1:$PORT_A" TRANTOR_B="http://127.0.0.1:$PORT_B" python3 "$HERE/demo.py" "$@"
