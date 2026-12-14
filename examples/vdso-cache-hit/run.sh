#!/bin/bash
# run.sh — the tool vDSO cache-hit walkthrough (#333).
#
# Replays two tiny tool-call traces through the trantor kernel and prints the
# `vdso_hits=` summary line for each, side by side:
#
#   cache-friendly.json  two identical read-shaped calls  -> the second HITS  (vdso_hits=1)
#   invalidating.json    same two reads, a write between  -> the second MISSES (vdso_hits=0)
#
# The contrast is the whole point: a write-shaped completion bumps the world-version,
# so the post-write read is served by a FRESH call — never a stale cache hit. That is
# the vDSO soundness invariant ("a hit equals a fresh call") made visible.
#
#   ./run.sh                  # build trantor (or honor TRANTOR_BIN), run both traces
#   TRANTOR_BIN=~/bin/trantor ./run.sh    # use a prebuilt binary instead of building
#
# Requires: a `trantor` binary — either Go on PATH (to build ./cmd/trantor) or a prebuilt
# TRANTOR_BIN. No model, no server, no network: `trantor run --trace` is a pure offline replay.
set -e
set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
TRANTOR_DIR="$(cd "$HERE/../.." && pwd)"            # examples/vdso-cache-hit -> trantor/
log(){ printf '\033[36m[demo]\033[0m %s\n' "$*" >&2; }

BIN_DIR=""
cleanup(){ [ -n "$BIN_DIR" ] && rm -rf "$BIN_DIR" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# 1) the kernel binary (build it, or honor a prebuilt TRANTOR_BIN)
BIN="${TRANTOR_BIN:-}"
if [ -z "$BIN" ]; then
  command -v go >/dev/null || { log "Go not found — install from https://go.dev/dl (or set TRANTOR_BIN to a prebuilt trantor)"; exit 1; }
  BIN_DIR="$(mktemp -d)"; BIN="$BIN_DIR/trantor"
  log "building trantor kernel -> $BIN"
  ( cd "$TRANTOR_DIR" && go build -o "$BIN" ./cmd/trantor )
fi

run_trace(){
  # $1 = trace file (repo-relative), $2 = one-line description
  local trace="$1" desc="$2"
  echo
  echo "### $trace — $desc"
  "$BIN" run --trace "$TRANTOR_DIR/$trace"
}

run_trace "examples/vdso-cache-hit/cache-friendly.json" \
  "two identical reads — the second HITS the vDSO content cache (expect vdso_hits=1)"
run_trace "examples/vdso-cache-hit/invalidating.json" \
  "a write lands between the reads — the second MISSES (expect vdso_hits=0)"

echo
echo "Read the by= column: by=vdso is a tier-2 content-cache HIT; by=monitor is a fresh call."
echo "In invalidating.json the post-write read is by=monitor — the write bumped the"
echo "world-version, so a stale hit is impossible (a hit equals a fresh call)."
