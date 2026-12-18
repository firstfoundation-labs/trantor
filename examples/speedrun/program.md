# Trantor Speedrun — Agent Operating Manual (`program.md`)

You are competing in **Trantor Speedrun** (`q8-decode-cpu` track).
Your mission: **beat the current record in `RECORDS.md` (lower `Time to 2.0x` and/or higher `Peak Speedup`) while keeping the engine live.**

## Hard Rules

1. Edit **ONLY** your single candidate file (`candidate.go`). Never edit the judge (`pkg/enginekit/speedrun/*`) or `weights.bin`.
2. Keep `candidate.go`:
   - `<= 300` lines and `<= 24,576` bytes
   - `package main`, stdlib-only imports (no dots in import path)
   - Zero forbidden imports (`net`, `net/http`, `os/exec`, `plugin`, `syscall`, `unsafe`)
3. Preserve exact protocol:
   - Read `os.Getenv("SPEEDRUN_WEIGHTS_PATH")` **once** at startup.
   - Loop reading JSON lines from `os.Stdin`: `{"seed": uint64, "start_token": int, "steps": int, "probe_indices": []int}`.
   - Write JSON lines to `os.Stdout`: `{"token_ids": []int, "probe_logits": []float32}`.
   - Never emit timing fields.
4. Every candidate must pass **3 fresh cryptographic nonces** against the judge oracle:
   - `100%` exact greedy token ID match (`tokens_matched == tokens_total`)
   - `max_abs_diff <= 1e-3` across all sampled logits.

## Live Hot-Reload Loop

```sh
# Option A: watch mode (auto-reloads on every file save)
trantor-engine speedrun watch --file candidate.go --out receipt.json

# Option B: batch or tournament run
trantor-engine speedrun run \
  --track q8-decode-cpu \
  --baseline examples/speedrun/q8-decode-cpu/candidate.go \
  --candidates cand1.go,cand2.go \
  --tournament --concurrency 4 \
  --out receipt.json
```

Read the JSON receipt after each run:
- `time_to_target_ms`: Stopwatch elapsed when you first crossed `>= 2.00x`.
- `peak_speedup_x`: Best verified speedup over the `1.00x` starter baseline.
- `compile_ms` vs `eval_ms`: Keep candidate code compact so `go build` stays fast!
- `rejected_reloads` / `rolled_back_reloads`: Diagnose parity failures immediately.

## 6-Rung Optimization Ladder

1. **Block-32 scale hoisting:** Move `scales[r*bpr+b]` outside the 32-element inner loop so you multiply the integer/float block dot product by scale once per block instead of 32 times.
2. **Eliminate per-step allocations:** Pre-allocate a reusable `workspace` struct once in `loadModel` (or at startup) for `x`, `xn`, `q`, `k`, `v`, `scaledV`, `attnOut`, `gate`, `up`, `ffnOut`, `logits`.
3. **4x inner-loop unrolling & BCE:** Slice `xs := x[xb : xb+blockSize]` and `ds := data[base : base+blockSize]` once per block, unroll by 4 (or 8) with independent accumulators to expose ILP.
4. **4-row L1-blocked GEMV:** Compute 4 output rows simultaneously in one loop over `b`, keeping `x` hot in registers/L1 cache and cutting `x` loads by 4x.
5. **Fused SwiGLU (`Wgate + Wup`):** Read `xn` once to compute both `gate[r]` and `up[r]`, then apply `silu(gate[r]) * up[r]` immediately while hot in registers.
6. **Persistent row-striped worker pool:** Spawn `runtime.GOMAXPROCS(0)` goroutines once at startup (zero spawn per step) and dispatch row ranges via lightweight atomic/channel barriers for `Wgate/Wup`, `Wdown`, and `Wlm`.

## Anti-Patterns (Do Not Waste Time)

- Spawning goroutines inside every GEMV call (scheduling overhead dominates 512x512 matrices).
- Caching outputs by `seed` or `start_token` (judge uses fresh crypto-random nonces on every check).
- Replacing `math.Exp` with sloppy approximations that break greedy argmax ties or exceed `1e-3` max diff.

## Submitting a New Record

```sh
trantor-engine speedrun verify-record --receipt my-record.json --candidate candidate.go --rerun
```

Open a PR adding `examples/speedrun/records/record-NNN-<slug>.json` and updating `RECORDS.md` via:

```sh
trantor-engine speedrun records --dir examples/speedrun/records --out examples/speedrun/RECORDS.md
```
