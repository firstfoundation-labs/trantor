# Mental Models: Intuitions, Spectrum & Day-2 Questions

To get the most out of hot-reloadable inference engines, it helps to separate *what lives for hours* from *what changes in milliseconds*, and to know exactly where hot-swapping stops and a clean restart begins.

## 1. Lifetime Decoupling

Traditional inference servers collapse three completely different lifetimes into one OS process:

> **Engine lifetime** (hours to weeks: GPU context, pinned model weights, network listeners)
> **>> Forward-pass lifetime** (milliseconds: one request or decode step)
> **>> Measurement lifetime** (seconds: evaluating a candidate kernel or scheduler policy)

When these lifetimes are coupled, every 5-line kernel edit pays the full cold-start tax of reloading 10–100+ GB of weights. Trantor decouples them by treating every optimization as a **typed, content-addressed, reversible delta** applied to a long-lived host process rather than a cold launch.

## 2. Familiar Web & Systems Analogies

If you have built web apps or Linux systems software, you already know every primitive in `pkg/enginekit`:

| Web / Systems Concept | Trantor Equivalent | What It Gives You |
| :--- | :--- | :--- |
| **Vite HMR** (Hot Module Replacement) | `trantor-engine dev` / `/v1/engine/components/reload` | Sub-millisecond live updates without losing resident memory state |
| **Vite Error Overlay** | Parity-gated auto-rollback + `/v1/engine/events?stream=1` | Immediate, structured feedback on why a candidate failed, while keeping the last good version serving |
| **FastAPI `/openapi.json`** | `GET /v1/engine/schema` | Single machine-readable contract of all 8 planes, slots, and policy floors |
| **Swagger UI for AI Agents** | `POST /v1/engine/mcp` (9 core + 4 bundle tools) | Native Model Context Protocol interface so coding agents inspect, dry-run, and promote safely |
| **`package-lock.json` + ownership fence** | `engine.lock.json` (`user` vs. `generated` paths) | Reproducible builds and clean upstream upgrades without merge conflicts |
| **eBPF (Extended Berkeley Packet Filter, safe in-kernel extension hooks)** | Typed `KernelSlot` + `KernelBundle` | Verified, ABI-checked code cartridges hot-loaded into a live runtime |

## 3. The 4-Tier Hot-Swap Spectrum

Not every change has the same cost or concurrency mechanism. Trantor organizes live updates into four tiers:

| Tier | Mechanism | Typical Hot-Path Overhead | Examples |
| :--- | :--- | :--- | :--- |
| **Tier 0: Atomic Scalars** | Lock-free atomic loads (`atomic.Uint64` / `atomic.Int64`) | `< 1 ns` | Batch token caps, timeout budgets, sampling thresholds, concurrency limits |
| **Tier 1: RCU Policies** | **RCU (Read-Copy-Update, lock-free snapshot pointer swap)** | `1–5 ns` | Routing rules, speculative draft policies, admission & rate-limit policies, canary weights |
| **Tier 2: Elastic KV & Memory Quotas** | Watermark & slab re-partitioning | Microseconds (between steps) | **KV cache (Key-Value cache, attention state memory)** block budgets, prefix cache eviction weights, scratchpad pools |
| **Tier 3: Compiled Go / CUDA PTX Slots** | **NVRTC (NVIDIA Runtime Compilation, in-process CUDA compiler)** → **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** module swap + `KernelBundle` | `~5.9 ms` cold NVRTC, `0.35 ms` warm reload, `0.084 ms` warm rollback (RTX 5080) | `argmax_f32`, fused RMSNorm/RoPE, attention epilogues, custom quantize/dequantize kernels |

> **Dev/Staging vs. Production scope:** Tier-3 compute-kernel **PTX** hot-swap is built for **dev and staging** iteration velocity (not mutating live customer compute for `+1%` perf). Production live-traffic hot-swap focuses on control-plane continuity — policies, security floors, key revocation, tool grammars, routing/residency, admission postures, context compaction, and KV prompt warming. See [Hot-Reload, Live Traffic, Gateway/Router, and Scheduler Boundaries](../architecture/HOT-RELOAD-TRAFFIC-SCHEDULER-BOUNDARIES.md).

### The Honest Restart Boundary

Hot reload is powerful precisely because it is honest about what **cannot** be hot-swapped safely. A clean process restart is required for:

1. **Base model weights or model file changes** — Swapping to a different checkpoint or quantization layout requires re-allocating weight buffers in VRAM.
2. **CUDA driver or primary GPU context initialization** — Driver upgrades, device visibility (`CUDA_VISIBLE_DEVICES`), or primary context flags require a fresh process.
3. **Go ABI breaks** — Changing the compiled Go binary's core struct layouts or upgrading the Go toolchain requires rebuilding and restarting the host binary.
4. **Human-owned `LockedFloors` edits** — Security and compliance floors (`zero_egress`, `quarantine`, `tenant_isolation`, `signed_receipts`) cannot be relaxed over the hot-reload API; changing them requires an explicit human config change and restart.

## 4. Self-Interpreting Verification Math

Hot-swapping a kernel is only useful if you know whether it silently degraded output quality. Trantor's `verify_standards.go` uses self-interpreting bands so neither humans nor agents misread raw floats:

- **KL divergence (Kullback-Leibler divergence, probability distribution distance)** in `nats`:
  - `<= 1.00e-04` (`pass`): Numerically indistinguishable from baseline.
  - `<= 1.00e-03` (`tight`): Acceptable for explicitly approved lossy quantization budgets; requires review.
  - `> 1.00e-03` (`fail`): Rejected automatically by `KLDivergenceGate`.
- **Why `92%` greedy token parity is `poor`, not "pretty good":**
  - A `92%` per-token match means the output diverges roughly once every **12.5 tokens** (`1 / 0.08`).
  - Over a 64-token greedy sequence, the probability of an exact match collapses to `0.92^64 ≈ 0.47%` (`< 1%`).
  - That is why Trantor's `ParityGate` targets **100% (`64/64`) exact greedy parity** for lossless kernel optimizations (such as the verified RTX 5080 `argmax_f32` receipt).
- **Cosine similarity by "nines":**
  - `>= 0.99999` (5 nines): `pass` for FP16/BF16/FP32 kernel equivalence.
  - `0.999` (3 nines) looks high at a glance but often hides catastrophic tail-logit drift.
- **Speculative draft acceptance (`60–85%`):**
  - Unlike kernel parity, speculative decoding uses exact target-model verification on every step. A `60–85%` draft acceptance rate is a **lossless speedup** because rejected tokens are resampled from the exact target distribution.

## 5. Ten Day-2 Operational Questions Answered

1. **How do you prevent "snowflake" ephemeral servers?**
   Every live state has a deterministic **CAS (Compare-And-Swap, atomic conflict-checked update)** `SpecDigest`. You promote winning states to disk as `KernelBundle` manifests (`--promote-out`) and boot production from immutable bundles.
2. **What happens when multiple agents optimize the same engine at once?**
   Mutations serialize through `reloadMu` and require a matching CAS `base_digest`. Agents can also submit grouped proposals via `engine_reload_batch` or `engine_autotune_bundle` so conflicting edits never clobber each other.
3. **How do you stop silent drift or Goodharting a single benchmark?**
   Combine `ParityGate` and `KLDivergenceGate` with held-out prompt sets, ABBA interleaved timing (eliminating thermal/clock drift), trajectory replay, and `CanaryWatchdog` (single-instance post-swap watchdog monitoring error rate and p95 latency across 100% of turns on a staging/canary host; router-level `%`/header traffic splits across separate pools are tracked separately by `router-traffic-split-and-shadow-seam`).
4. **What happens to in-flight requests during a swap?**
   Requests hold an active generation reference. New requests route to the new slot immediately while in-flight requests finish on the previous slot, yielding **0 dropped requests**.
5. **Is PTX hot-swap safe with CUDA Graphs?**
   Yes. Trantor enforces an inactive bitmask gate, resets/re-captures graphs cleanly after a slot load, and suppresses `stderr` writes during CUDA graph capture windows.
6. **What will a CISO ask about live code loading?**
   Live dev hot-reload is intended for **dev and staging**, not locked production. PTX modules pass ABI and forbidden **CDP (CUDA Dynamic Parallelism)** checks before loading, and production fleets should run in **locked mode** (optimize in staging → deploy signed immutable bundle to production with live-dev disabled; `RuntimeStage` / `--locked` CLI enforcement is tracked by `hotreload-runtime-stage-locked-mode`, and unified auth across reload surfaces is tracked by `control-reload-surface-unification-auth`).
7. **Are optimized kernels portable across GPU architectures?**
   Each `KernelBundle` records its hardware envelope (`sm_80`..`sm_120`, driver, VRAM, model). PTX targets forward-compatible virtual architectures, and bundles declare their verified envelope so you never silently run an unverified kernel on a different GPU.
8. **How do you debug which version generated a specific response?**
   Every inference response carries `X-Trantor-Spec-Digest` and `X-Trantor-Receipt-Digest` headers, tying any output back to the exact active slot bundle and its verification receipt.
9. **What is the iteration-velocity economics?**
   Replacing a 30–120 second cold restart with a `~5.9 ms` cold NVRTC compile or `0.35 ms` warm reload lets an engineer or coding agent test **hundreds of verified hypotheses per hour** instead of a handful.
10. **What if a promoted change regresses 10 minutes later under real traffic?**
    Warm slots remain resident in the rollback pool. Triggering `trantor-engine rollback` or `engine_rollback_instant` restores the previous verified slot in **`0.084 ms`** (O(1) pointer swap).

## Next Steps

- See how this eliminates upstream fork maintenance: **[Hot Reload vs. Forking](./vs-forking.md)**
- Connect your coding agent to the live loop: **[Agent Quickstart](./agent-quickstart.md)**
