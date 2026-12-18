# Deploy & Upgrades: Persist, Package, Roll Out & Share

Live hot-reload in RAM is ideal for fast exploration, but production systems must be **reproducible, auditable, and boot-deterministic**. This guide shows how to promote ephemeral search winners into signed, portable artifacts and deploy them across workstations, staging canaries, and locked production fleets.

## 1. From Ephemeral RAM Search to Persistent Artifacts

When a candidate wins during `trantor-engine dev` or `trantor-engine climb`, persist it out of RAM immediately:

1. **Promote to disk (`--promote-out`):** Export the active winning state as a `KernelBundle` JSON manifest (containing content-addressed **CAS (Compare-And-Swap / Content-Addressed Storage, digest-verified artifact)** digests, **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** or Go slot bindings, and hardware envelope metadata).
2. **Commit user-owned source:** For custom Go or CUDA C kernels, commit the promoted source into your user-owned `engine/kernel.go` or `kernels/*.cu` alongside the `KernelBundle` manifest.
3. **Verify the hash-chained `BundleReceipt`:** Every reload and promotion appends a cryptographically linked `BundleReceipt` to the bundle's receipt chain. Before deploying to another host, verify the entire chain offline or at boot using `VerifyReceiptChain`:
   - Confirms no receipt was tampered with or reordered.
   - Confirms the **KL divergence (Kullback-Leibler divergence, probability distribution distance)**, greedy parity, and hardware envelope match your deployment policy.

## 2. Four Production Deployment Patterns

### Pattern A: Single-Workstation Boot Persistence
Export your winning `KernelBundle` to `./bundles/prod-bundle.json` and pass it at startup:

```bash
trantor-engine serve \
  --addr 127.0.0.1:8080 \
  --bundle ./bundles/prod-bundle.json \
  --verify-receipt-chain
```

On boot, Trantor verifies the receipt chain, loads the exact PTX and policy slots into memory, and serves with the identical `X-Trantor-Spec-Digest` you validated in dev.

### Pattern B: Post-Swap Watchdog (`CanaryWatchdog`) vs. Router Traffic Splits
Trantor separates single-instance health watching from multi-instance traffic splitting (see [Hot-Reload, Live Traffic, Gateway/Router, and Scheduler Boundaries](../architecture/HOT-RELOAD-TRAFFIC-SCHEDULER-BOUNDARIES.md)):

- **Shipped today (`CanaryConfig` / `CanaryWatchdog`):** Runs on a single staging or canary instance, watches **100% of post-swap turns** in a sliding ring buffer for error rate and p95 latency breaches, and triggers automatic warm rollback with **0 dropped requests** (`pkg/enginekit/canary.go`). It does **not** split traffic by percentage inside the engine.
- **Target contract (Router/Gateway layer):** Percentage-weighted and header-pinned canary splits (plus async shadow mirroring) belong at the **Router/Gateway** layer across separate stable and candidate instances/pools (tracked by native ticket `router-traffic-split-and-shadow-seam`).

### Pattern C: Airgapped / Locked Production Fleet (`prod-locked` Target Contract)
Security-sensitive production fleets should **never** run an open live-dev compiler endpoint. Instead, separate optimization from serving:

1. **Optimize in dev/staging:** Run `trantor-engine dev` / **NVRTC (NVIDIA Runtime Compilation, in-process CUDA compiler)** and coding agents in an isolated dev or staging environment on matching GPUs.
2. **Sign & package:** Export the verified `KernelBundle` and hash-chained `BundleReceipt`.
3. **Deploy to locked production:** Ship the immutable bundle to production servers with live-dev/compute-mutation endpoints disabled while keeping control-plane (policy, routing, admission, context) hot-reload active. *(Note: `--locked`, `--stage`, `--bundle`, and `--verify-receipt-chain` CLI/runtime enforcement in `cmd/trantor-engine` and `pkg/enginekit` are a **target contract** tracked by native ticket `hotreload-runtime-stage-locked-mode`, not yet shipped flags.)*

### Pattern D: Upgrading Trantor Underneath Custom Engines
Because `engine.lock.json` enforces an ownership fence (`user` vs. `generated` files), upgrading Trantor underneath your custom engine is a routine, reversible operation:

```bash
# Preview generated-file changes without touching engine/spec.go or engine/kernel.go
trantor-engine upgrade --to v1.5.0 --dry-run

# Apply upgrade and validate all slots and LockedFloors
trantor-engine upgrade --to v1.5.0
trantor-engine selfcheck --dir .

# Revert cleanly if needed
trantor-engine upgrade --rollback
```

## 3. Instant O(1) Warm Rollback & Generation Auditability

- **Instant rollback (`< 0.1 ms`):** Trantor retains prior verified slots in a warm rollback pool. Calling `trantor-engine rollback` or the MCP tool `engine_rollback_instant` executes an O(1) atomic pointer swap—verified at **`0.084 ms`** on an RTX 5080 (`sm_120`) with **`0 GiB`** weight re-upload and **`0`** dropped requests.
- **Per-response generation auditability:** Every inference response includes `X-Trantor-Spec-Digest` and `X-Trantor-Receipt-Digest` HTTP headers. If an incident occurs hours later, you can trace any single generation back to the exact active `KernelBundle`, its `BundleReceipt` chain, and the hardware envelope that produced it.

## Next Steps

- Architectural boundaries for live traffic, Router/Gateway, scheduling, and Dev/Staging/Prod-Locked separation: **[Hot-Reload, Live Traffic, Gateway/Router, and Scheduler Boundaries](../architecture/HOT-RELOAD-TRAFFIC-SCHEDULER-BOUNDARIES.md)**
- See how humans stay in control and share verified cartridges with the community: **[Human-Scale Control & Social Proof](./human-scale-and-social.md)**
- Return to the learning map: **[Start Here (`README.md`)](./README.md)**
