# Human-Scale Control, Comprehension & Social Proof

Fast optimization loops only earn trust when humans remain firmly in charge of the boundaries, can understand what changed in ten seconds, and can share verified results without hand-waving.

## 1. Where the Human Sits: Pinning `LockedFloors` & `ControlGuardrails`

In Trantor, **humans own the outer boundary; agents run the inner loop**.

Before starting an engine or inviting a coding agent to optimize it, the human operator pins immutable policy floors in `engine/spec.go`:

- **`LockedFloors` (non-negotiable security & compliance invariants):**
  - `zero_egress` — Blocks outbound network calls from engine slots.
  - `quarantine` — Isolates untrusted or experimental slots from production tenant state.
  - `tenant_isolation` — Enforces strict per-tenant **KV cache (Key-Value cache, attention state memory)** and memory boundaries.
  - `signed_receipts` — Requires every promoted bundle to carry a valid hash-chained `BundleReceipt`.
- **`ControlGuardrails` (numeric quality & latency ceilings):**
  - Maximum **KL divergence (Kullback-Leibler divergence, probability distribution distance)** in `nats` (`<= 1.00e-04` pass / `<= 1.00e-03` tight).
  - Exact greedy token parity (`64/64` for lossless kernels).
  - p99 latency SLOs (`LatencySLOGate`) and VRAM ceilings (`MemoryEnvelopeGate`).

No hot-reload HTTP call or MCP tool can relax a `LockedFloor`. Changing a floor requires an explicit human edit to `engine/spec.go` and a clean process restart.

## 2. Three-Part Human-Scale Receipts

Raw benchmark dumps are hard to audit. Trantor's verification receipts and operator summaries follow a concise **3-part structure** with plain-English glosses on first use:

1. **What changed & so what:** The exact slot or policy updated, and the concrete operational impact (for example, *warm **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** reload of `argmax_f32` in `0.35 ms` with `0 GiB` weight re-upload*).
2. **Strongest tradeoff & hardware envelope:** The honest boundary where this result holds (for example, *verified on NVIDIA RTX 5080 `sm_120`, CUDA 12.x, greedy decode; cold **NVRTC (NVIDIA Runtime Compilation, in-process CUDA compiler)** compile adds `~5.9 ms` on first load*).
3. **Verification proof & rollback handle:** The exact parity/KL numbers (`64/64` greedy parity, `14/14` probes, `0` dropped requests), the `X-Trantor-Spec-Digest` / `X-Trantor-Receipt-Digest` hashes, and the one-line rollback command (`trantor-engine rollback`, `0.084 ms` warm).

## 3. Calm Live Narration Over SSE

Instead of drowning operators in noisy debug logs, `GET /v1/engine/events?stream=1` emits calm, structured Server-Sent Events (SSE) for every meaningful lifecycle transition:

- `reload.staged` — Candidate slot compiled or parsed in isolation.
- `gate.evaluated` — Parity, KL divergence, and latency gate verdicts.
- `reload.promoted` — Atomic **RCU (Read-Copy-Update, lock-free snapshot pointer swap)** / slot swap completed with new `SpecDigest`.
- `reload.rolled_back` — Candidate rejected or manually reverted; previous verified slot active with `0` dropped requests.

Watch the live narration from any terminal:

```bash
curl -N http://127.0.0.1:8080/v1/engine/events?stream=1
```

## 4. Built for Sharing, Remixing & Honest Proof

Hot-reloadable engines turn inference optimization from a private fork into a social, reproducible engineering craft:

- **60-second zero-signup "break it & watch it heal" demo:** Anyone with Go installed can run `trantor-engine serve`, intentionally break parity, and watch automatic rollback with 0 dropped requests in under a minute—no GPU or account required.
- **Portable `KernelBundle` + hash-chained receipts:** Share a single JSON manifest and its `BundleReceipt` chain instead of a 40-file fork diff. Recipients verify the receipt chain with `VerifyReceiptChain` and hot-load the cartridge directly.
- **Remixable preset gallery:** Start from any of the 6 presets in `trantor-engine gallery list` (such as `consumer-16gb-128k`), customize only your user-owned `engine/spec.go` and `engine/kernel.go`, and publish your preset or cartridge for others to test.
- **Honest apples-to-apples envelopes:** Every receipt binds its numbers to the exact GPU architecture, model, and probe suite—no cherry-picked synthetic multipliers.
- **Pure Apache-2.0 + DCO reciprocity (no CLA):** Contributions to Trantor use standard Apache-2.0 licensing with Developer Certificate of Origin (`Signed-off-by:`) sign-off—no corporate Contributor License Agreement required.

## Next Steps

- Run the 60-second demo yourself: **[Getting Started](./getting-started.md)**
- Return to the learning map: **[Start Here (`README.md`)](./README.md)**
