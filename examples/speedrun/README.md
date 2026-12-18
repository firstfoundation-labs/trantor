# Trantor Speedrun — The 60-Second Hot-Reload Inference Challenge

> Inspired by Karpathy's [`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) and [`autoresearch`](https://github.com/karpathy/autoresearch): **one constrained file, one immutable judge, a live stopwatch.**
>
> Instead of training a model for hours, you optimize a **live serving engine in place** — keeping weights pinned in memory (`0 B` re-upload), keeping live traffic flowing (`0` dropped requests), passing fresh-nonce parity checks on every swap, and racing from **1.00x baseline to >= 2.00x in under 60 seconds**.

## Two Tracks

| Track | Hardware | Editable File | Target | Status |
| --- | --- | --- | --- | --- |
| **`q8-decode-cpu`** | Any laptop/desktop (zero GPU) | `candidate.go` (`<= 300` LOC, stdlib-only Go) | `>= 2.00x` over starter in `< 60s` | Active (`SW-VERIFIED`) |
| **`cuda-ptx`** | NVIDIA CUDA GPU (`sm_80`–`sm_120`) | `candidate.cu` (`k_q8_0_gemv` ABI) | `>= 2.00x` over paired `llama.cpp` decode | Open Bounty (`HW-WITNESSED` anchor) |

## 3-Command Quickstart (Zero GPU)

```sh
# 1. Scaffold your starter pack
trantor-engine speedrun init --dir ./my-speedrun --track q8-decode-cpu

# 2. Start the live stopwatch (watches candidate.go and hot-reloads on every save!)
trantor-engine speedrun watch --dir ./my-speedrun --file ./my-speedrun/candidate.go --out ./my-speedrun/receipt.json

# 3. Verify your receipt independently (re-runs candidate in a fresh arena)
trantor-engine speedrun verify-record --receipt ./my-speedrun/receipt.json --candidate ./my-speedrun/candidate.go --rerun
```

Or run a pre-built climb sequence right from this repo:

```sh
trantor-engine speedrun run \
  --track q8-decode-cpu \
  --baseline examples/speedrun/q8-decode-cpu/candidate.go \
  --candidates examples/speedrun/q8-decode-cpu/bad_parity.go,examples/speedrun/q8-decode-cpu/climbs/r1_block_unroll.go \
  --out my-receipt.json
```

## Rules (Enforced by the Judge)

1. **One editable file:** `<= 300` lines and `<= 24,576` bytes.
2. **Stdlib only (CPU track):** No external imports, no `net`, `net/http`, `os/exec`, `plugin`, `syscall`, or `unsafe`.
3. **Zero fake timings:** Candidates emit only `token_ids` and `probe_logits` over NDJSON. The judge times wall-clock latency externally using monotonic clocks.
4. **Fresh-nonce parity gate:** Every reload is checked on 3 fresh cryptographic nonces against the reference oracle (`100%` exact greedy token IDs, `max_abs_diff <= 1e-3`). Bad edits are rejected and auto-rolled back without interrupting live requests.
5. **Zero weight re-upload & zero drops:** `weights.bin` is written once at arena startup (`0 B` re-upload across reloads). Live `/v1/speedrun/infer` traffic keeps flowing (`0` dropped requests).

## Medals

- `SUB_60S` / `SUB_30S` / `SUB_15S`: Crossed `>= 2.00x` target within 60s / 30s / 15s.
- `ZERO_REUPLOAD`: `0 B` weight re-upload across all reloads.
- `ZERO_DROP`: `0` dropped live requests across all swaps.
- `ROLLBACK_PROVEN`: Demonstrated at least one rejected or rolled-back attempt while keeping the incumbent healthy.
- `OVERDRIVE_4X` / `HYPERDRIVE_8X`: Peak speedup `>= 4.00x` / `>= 8.00x`.

## Next Steps

- Hand an agent **[`program.md`](program.md)** and tell it: *"Beat the current record in [`RECORDS.md`](RECORDS.md)."*
- Check live records and open bounties in **[`RECORDS.md`](RECORDS.md)**.
- Read the full design & epistemic rules in **[`docs/speedrun.md`](../../docs/speedrun.md)**.
