# Trantor Hot-Reloadable Engines: Start Here & Learning Map

> **30-second intuition:** Think of **Vite Hot Module Replacement (HMR)** combined with **eBPF (Extended Berkeley Packet Filter, safe in-kernel extension hooks)** cartridges, built for LLM inference engines. In **dev and staging**, keep gigabytes of model weights pinned in memory, hot-swap scheduling policies or compiled GPU kernels in milliseconds, verify output parity automatically, and roll back instantaneously on any regression with **0 dropped requests**. In **production**, separate compute-kernel iteration from serving: ship verified immutable `KernelBundle` artifacts while keeping live hot-reload for control-plane policy, routing, admission, and context updates. See [Hot-Reload, Live Traffic, Gateway/Router, and Scheduler Boundaries](../architecture/HOT-RELOAD-TRAFFIC-SCHEDULER-BOUNDARIES.md).

Traditional inference servers couple the lifetime of your model weights to the lifetime of your optimization code. Every kernel tweak or scheduler change forces a cold restart, re-uploading gigabytes of weights to VRAM and interrupting live traffic. Trantor's `pkg/enginekit` and `trantor-engine` decouple those lifetimes so humans and coding agents can iterate on live engines safely, reproducibly, and without forking upstream.

## The 4-Rung Learning Ladder

Follow the ladder in order, or jump straight to the rung that matches your goal:

| Rung | Time | Hardware | What You Will Do | Guide |
| :--- | :--- | :--- | :--- | :--- |
| **Rung 0** | 60 sec | Any laptop (no GPU) | Start `trantor-engine serve`, inspect `/v1/engine/schema`, trigger a parity-breaking reload to watch automatic rollback with 0 dropped requests, then apply a valid optimization. | [Getting Started](./getting-started.md#rung-0-60-second-zero-gpu-demo) |
| **Rung 1** | 5 min | Any laptop (no GPU) | Scaffold a custom engine from a preset (`consumer-16gb-128k`), run `--selfcheck`, and iterate live with `trantor-engine dev`. | [Getting Started](./getting-started.md#rung-1-5-minute-custom-engine) |
| **Rung 2** | 10 min | Laptop or CUDA GPU | Connect a coding agent (Claude Code, Codex, Cursor, Antigravity, OpenCode, or custom MCP client) to `POST /v1/engine/mcp` and run a parity-gated closed optimization loop. | [Agent Quickstart](./agent-quickstart.md) |
| **Rung 3** | Production | Workstation → Fleet | Persist winning kernels as portable `KernelBundle` manifests with hash-chained `BundleReceipt` proofs, roll out via canary, and upgrade Trantor cleanly underneath. | [Deploy & Upgrades](./deploy-upgrades.md) |

## Complete Guide Suite

1. **[Getting Started (`getting-started.md`)](./getting-started.md)** — Hands-on walkthrough from the 60-second zero-GPU demo to a 5-minute custom engine and live CUDA **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** hot-swap.
2. **[Mental Models (`mental-models.md`)](./mental-models.md)** — Lifetime decoupling, familiar web/systems analogies, the 4-tier hot-swap spectrum, the honest restart boundary, self-interpreting verification math, and answers to 10 day-2 operational questions.
3. **[Hot Reload vs. Forking (`vs-forking.md`)](./vs-forking.md)** — Why `pkg/enginekit` + `engine.lock.json` beats maintaining a private fork of `llama.cpp`, `vLLM`, or Trantor; ownership fences, per-component pinning, safe upgrades, and publishing portable cartridges.
4. **[Agent Quickstart (`agent-quickstart.md`)](./agent-quickstart.md)** — Cold-start playbook for coding agents over MCP (`POST /v1/engine/mcp`) and `/v1/engine/schema`, the 5-step closed optimization loop, proposer/verifier separation, multi-agent contention, and a copy-paste starter prompt.
5. **[Deploy & Upgrades (`deploy-upgrades.md`)](./deploy-upgrades.md)** — Persisting ephemeral search winners, hash-chained `BundleReceipt` verification (`VerifyReceiptChain`), 4 deployment patterns (workstation, canary, locked/airgapped fleet, upstream upgrades), and O(1) warm rollback.
6. **[Human-Scale Control & Social Proof (`human-scale-and-social.md`)](./human-scale-and-social.md)** — Pinning `LockedFloors` and `ControlGuardrails`, 3-part human-scale receipts, calm live narration over `/v1/engine/events?stream=1`, and shareable Apache-2.0 + DCO cartridges.

## Verified Hardware Receipt (RTX 5080, `sm_120`)

Every performance claim in this guide suite is grounded in verified hardware test logs rather than synthetic projections. On an NVIDIA RTX 5080 (`sm_120`) running live **NVRTC (NVIDIA Runtime Compilation, in-process CUDA compiler)** PTX hot-swap:

| Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| Weight re-upload on kernel swap | **0 GiB** | Model weights remain pinned in GPU VRAM across swaps |
| Greedy decode parity (`argmax_f32`) | **64 / 64** exact | 100% token-for-token match against reference baseline |
| Verification probes | **14 / 14** pass | Full parity and invariant probe suite |
| Cold NVRTC compile + swap | **~5.9 ms** | First compilation from CUDA C source to PTX |
| Warm PTX reload | **0.35 ms** | Reloading a cached or precompiled PTX module |
| Warm rollback | **0.084 ms** | O(1) atomic swap back to previous verified slot |
| Dropped requests under concurrent load | **0** | In-flight requests drain cleanly on the previous slot |

## Related Examples & Repository Links

- [Hot-Reload, Live Traffic, Gateway/Router, and Scheduler Boundaries](../architecture/HOT-RELOAD-TRAFFIC-SCHEDULER-BOUNDARIES.md)
- [Trantor Repository Overview](../../README.md)
- [Native CUDA 16 GB Custom Engine Example](../../examples/engines/native-cuda-16gb/README.md)
- [Policy Hot-Reload Example](../../examples/policy-hot-reload/README.md)
