# How Hot Reload Differs From a Fork

When teams need custom scheduling, memory layouts, or fused GPU kernels in `llama.cpp`, `vLLM`, or a standard inference server, they usually fork the repository. Within three months, upstream moves on, rebases become multi-day chores, and custom optimizations are trapped in a private branch.

Trantor replaces forking with **`pkg/enginekit` + `engine.lock.json` + hot-swappable slots**.

## Forking vs. `pkg/enginekit` Hot-Swappable Slots

| Dimension | Maintaining a Fork (`llama.cpp` / `vLLM` / Trantor) | `pkg/enginekit` + `engine.lock.json` + Slots |
| :--- | :--- | :--- |
| **Upstream upgrades** | Manual git rebase / merge conflict resolution across core files | `trantor-engine upgrade --to <ver> --dry-run` with automatic ownership fence |
| **Iteration cycle** | Edit C++/Python/Go → rebuild → restart process → re-upload weights (30–120s) | Edit slot or policy → live parity-gated hot-reload (`~5.9 ms` cold NVRTC, `0.35 ms` warm, `0 GiB` weight re-upload) |
| **Blast radius of a bad edit** | Server crash or silent quality regression until rollback deploy | Isolated dry-run + automatic rollback (`0.084 ms` warm, `0` dropped requests) |
| **Sharing an optimization** | Patch set or whole-repo fork that only works on one commit | Portable `KernelBundle` JSON manifest + hash-chained `BundleReceipt` |
| **Dependency pinning** | All-or-nothing git submodule or monolithic pin | Per-component pinning (`follow-root`, `semver`, `sha`, `local`) |
| **Coding-agent friendliness** | Agent must navigate 100k+ lines of core runtime internals | Agent targets bounded slots via `GET /v1/engine/schema` and `POST /v1/engine/mcp` |

*(Note: **NVRTC** is NVIDIA Runtime Compilation, an in-process CUDA compiler; **PTX** is Parallel Thread Execution, NVIDIA GPU virtual assembly.)*

## The Ownership Fence (`engine.lock.json`)

When you scaffold a custom engine with `trantor-engine init`, Trantor writes an `engine.lock.json` manifest that explicitly partitions every file into `user` or `generated` ownership:

```json
{
  "contract_version": "v1",
  "preset": "consumer-16gb-128k",
  "ownership": {
    "engine/spec.go": "user",
    "engine/hooks.go": "user",
    "engine/kernel.go": "user",
    "README.md": "user",
    "engine.lock.json": "generated",
    "cmd/engine/main.go": "generated"
  }
}
```

- **`user`-owned files** (`engine/spec.go`, `engine/hooks.go`, `engine/kernel.go`, `README.md`) belong strictly to you. Trantor's upgrade tooling never overwrites them.
- **`generated` files** (`engine.lock.json`, runtime entrypoint wiring) are regenerated cleanly when you upgrade Trantor.

## Per-Component Pinning & Safe Upstream Upgrades

You do not have to upgrade every subsystem at once. Pin individual components across the 8 engine planes (`hardware`, `model`, `kvmmu`, `scheduler`, `decoding`, `cybernetics`, `cyber`, `surface`) using four modes:

```bash
# Follow the root Trantor module version (default)
trantor-engine components pin --component scheduler.batch --mode follow-root

# Pin a specific semver range
trantor-engine components pin --component kvmmu.allocator --mode semver --ref v1.4.2

# Pin an exact immutable git commit SHA
trantor-engine components pin --component decoding.speculative --mode sha --ref a1b2c3d4

# Point to a local checkout during active development
trantor-engine components pin --component hardware.cuda --mode local --ref ../my-cuda-slot
```

When a new Trantor release ships, preview the upgrade, apply it, or roll it back without touching your user-owned files:

```bash
# 1. Preview generated-file diffs and contract checks
trantor-engine upgrade --to v1.5.0 --dry-run

# 2. Apply the upgrade and run selfcheck
trantor-engine upgrade --to v1.5.0

# 3. Roll back cleanly if anything unexpected occurs
trantor-engine upgrade --rollback
```

## "Don't Fork, Publish a Cartridge"

Instead of asking collaborators or customers to build your fork, package your winning kernel or policy as a **`KernelBundle`** paired with its hash-chained **`BundleReceipt`**:

- A `KernelBundle` is a self-contained JSON manifest referencing content-addressed **CAS (Compare-And-Swap / Content-Addressed Storage, digest-verified artifact)** PTX or policy payloads, target GPU envelope (`sm_80`..`sm_120`), and slot bindings.
- A `BundleReceipt` records the exact parity, **KL divergence (Kullback-Leibler divergence, probability distribution distance)**, and latency measurements that proved the cartridge safe.
- Anyone running a compatible Trantor engine can load, verify, and hot-swap your cartridge in milliseconds—without rebuilding their binary or inheriting your fork's maintenance burden.

## Next Steps

- Put a coding agent to work on your custom slots: **[Agent Quickstart](./agent-quickstart.md)**
- Learn how to persist and deploy bundles to production: **[Deploy & Upgrades](./deploy-upgrades.md)**
