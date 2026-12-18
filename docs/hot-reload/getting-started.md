# Getting Started: 60s Zero-GPU Demo → 5m Custom Engine → CUDA GPU

This guide walks you through three progressive rungs. You do **not** need a GPU for Rung 0 or Rung 1.

## Rung 0: 60-Second Zero-GPU Demo

Run a live, hot-reloadable Trantor engine on any laptop (macOS, Linux, or Windows), inspect its machine-readable contract, intentionally break parity to watch automatic rollback, and then apply a valid optimization.

### 1. Start the engine server

```bash
go run ./cmd/trantor-engine serve --addr 127.0.0.1:8080
```

You can also run `trantor-engine guide` at any time for an interactive CLI summary of available subcommands (`serve`, `dev`, `reload`, `rollback`, `gallery`, `init`, `selfcheck`, `components`, `upgrade`, `climb`, `hot-reload`, `backends`).

### 2. Inspect the live contract

Every running engine exposes its complete, self-describing contract over HTTP:

```bash
curl -s http://127.0.0.1:8080/v1/engine/schema | jq .
```

`/v1/engine/schema` returns the active **8 engine planes** (`hardware`, `model`, `kvmmu`, `scheduler`, `decoding`, `cybernetics`, `cyber`, `surface`), every hot-swappable component, current **CAS (Compare-And-Swap, atomic conflict-checked update)** `spec_digest`, and the human-pinned policy floors.

### 3. Trigger a parity-breaking reload (watch it auto-rollback)

Submit a candidate reload that violates the parity gate (for example, an invalid or intentionally perturbed policy/kernel parameter):

```bash
trantor-engine reload \
  --addr http://127.0.0.1:8080 \
  --component decoding.sampler \
  --param temperature_bias=99.0
```

What happens under the hood:
1. The engine stages the candidate in isolation without touching in-flight requests.
2. The built-in verification gates (`ParityGate`, `KLDivergenceGate`, `LatencySLOGate`) evaluate the candidate against the active baseline.
3. Because the candidate breaches the parity threshold, the engine **rejects the promotion**, automatically rolls back to the last verified slot, emits a structured rollback event on `/v1/engine/events?stream=1`, and serves **0 dropped requests**.

### 4. Apply a valid optimization

Now apply a valid, parity-preserving tuning update:

```bash
trantor-engine reload \
  --addr http://127.0.0.1:8080 \
  --component scheduler.batch \
  --param max_batch_tokens=4096
```

The candidate passes all verification gates, swaps atomically, updates the `X-Trantor-Spec-Digest` response header, and records a signed verification receipt. If you ever want to revert manually:

```bash
trantor-engine rollback --addr http://127.0.0.1:8080
```

---

## Rung 1: 5-Minute Custom Engine

Instead of forking Trantor, scaffold a standalone Go module that imports `firstfoundation.si/trantor/pkg/enginekit` and owns only your custom spec, hooks, and kernels.

### 1. Browse the preset gallery

```bash
trantor-engine gallery list
```

The gallery includes 6 curated presets covering laptop CPU, consumer 16 GB VRAM, long-context **KV cache (Key-Value cache, attention state memory)**, multi-tenant serving, low-latency coding, and high-throughput batching.

### 2. Scaffold your engine

```bash
trantor-engine init \
  --dir ./my-engine \
  --module example.com/my-engine \
  --preset consumer-16gb-128k
cd ./my-engine
```

This creates a clean ownership boundary:
- **User-owned (never overwritten on upgrade):** `engine/spec.go`, `engine/hooks.go`, `engine/kernel.go`, `README.md`.
- **Generated (managed by Trantor):** `engine.lock.json` and the runtime entrypoint glue.

### 3. Verify and launch live dev mode

Run the built-in self-check to validate your spec, locked floors, and component bindings:

```bash
trantor-engine selfcheck --dir .
```

Then start the live watch loop so edits to your spec, policies, or kernel slots hot-reload on save:

```bash
trantor-engine dev --addr 127.0.0.1:8080
# Equivalent to: go run ./cmd/engine --serve --watch
```

For a complete runnable policy hot-reload walkthrough, see [examples/policy-hot-reload/README.md](../../examples/policy-hot-reload/README.md).

---

## Rung 2: Live CUDA GPU Kernel Hot-Swap (`sm_80`..`sm_120`)

On an NVIDIA GPU (Ampere `sm_80` through Blackwell `sm_120`), Trantor compiles custom CUDA C kernels in-process using **NVRTC (NVIDIA Runtime Compilation, in-process CUDA compiler)** into **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** and hot-swaps them into typed `KernelSlot`s without restarting the process or re-uploading model weights.

### 1. Check available GPU backends

```bash
trantor-engine backends
```

### 2. Run a live PTX hot-reload

Point `trantor-engine hot-reload` at a running CUDA-backed server and a candidate kernel source or `KernelBundle` JSON manifest:

```bash
trantor-engine hot-reload \
  --addr http://127.0.0.1:8080 \
  --slot argmax_f32 \
  --source ./kernels/argmax_f32_v2.cu \
  --verify-parity
```

### 3. Verified RTX 5080 Hardware Receipt

On an NVIDIA RTX 5080 (`sm_120`), live NVRTC PTX hot-swap of `argmax_f32` produced the following verified hardware test log:

- **Weight re-upload:** `0 GiB` (model weights stay resident in VRAM)
- **Greedy parity:** `64/64` exact token match on `argmax_f32`
- **Verification probes:** `14/14` passed
- **Cold NVRTC compile + load:** `~5.9 ms`
- **Warm PTX reload:** `0.35 ms`
- **Warm O(1) rollback:** `0.084 ms`
- **Dropped requests under concurrent load:** `0`

See [examples/engines/native-cuda-16gb/README.md](../../examples/engines/native-cuda-16gb/README.md) for the full 16 GB native CUDA engine example.

## Next Steps

- Understand *why* this architecture works and where the restart boundary lies: **[Mental Models](./mental-models.md)**
- Compare hot-reloadable slots against maintaining a fork: **[Hot Reload vs. Forking](./vs-forking.md)**
- Hand the optimization loop to a coding agent: **[Agent Quickstart](./agent-quickstart.md)**
