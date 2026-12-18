# Agent Quickstart: Where a Coding Agent Starts

Trantor is designed so coding agents (Claude Code, Codex, Cursor, Antigravity, OpenCode, or any custom **MCP (Model Context Protocol, standard agent tool interface)** client) can inspect a live engine, propose bounded optimizations, verify parity, and promote winners—without ever touching core runtime internals or bypassing human-owned policy floors.

## 1. Cold-Start Connection (MCP + Schema)

Every running `trantor-engine serve` or `trantor-engine dev` instance exposes two discovery endpoints:

1. **MCP JSON-RPC endpoint:** `POST http://127.0.0.1:8080/v1/engine/mcp`
2. **Machine-readable contract:** `GET http://127.0.0.1:8080/v1/engine/schema`

### Copy-paste MCP client configuration

Add the live engine to your MCP client config (or call `POST /v1/engine/mcp` directly):

```json
{
  "mcpServers": {
    "trantor-engine": {
      "url": "http://127.0.0.1:8080/v1/engine/mcp",
      "headers": {
        "Authorization": "Bearer ${TRANTOR_ENGINE_TOKEN}"
      }
    }
  }
}
```

Verify tool discovery with `tools/list`:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/engine/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | jq '.result.tools[].name'
```

### The 13 Built-In MCP Tools (9 Core + 4 Bundle)

| Group | MCP Tool Name | Purpose |
| :--- | :--- | :--- |
| **Core (9)** | `engine_spec` | Read current engine spec, `spec_digest`, and `LockedFloors` |
| | `engine_components` | List all hot-swappable components across the 8 planes |
| | `engine_telemetry` | Capture live latency, throughput, and memory telemetry |
| | `engine_metrics` | Read structured metrics counters and histograms |
| | `engine_reload` | Dry-run or apply a single component reload (CAS-guarded) |
| | `engine_reload_batch` | Atomically evaluate and apply a batch of component updates |
| | `engine_rollback` | Revert to the previous verified component generation |
| | `engine_policy_apply` | Apply a runtime **RCU (Read-Copy-Update, lock-free snapshot pointer swap)** policy update |
| | `engine_policy_revert` | Revert the active runtime policy snapshot |
| **Bundle (4)** | `engine_bundle_status` | Inspect active `KernelBundle` slots, warm pool, and receipt chain |
| | `engine_hotreload_bundle` | Compile/load a **PTX (Parallel Thread Execution, NVIDIA GPU virtual assembly)** or Go `KernelBundle` |
| | `engine_rollback_instant` | O(1) warm rollback to a prior verified bundle (`0.084 ms` on RTX 5080) |
| | `engine_autotune_bundle` | Run a bounded, parity-gated autotune sweep over candidate bundle parameters |

## 2. The 5-Step Closed Optimization Loop

Every agent session should follow the same 5-step regression ratchet:

1. **Discover & check locked floors:** Call `GET /v1/engine/schema` and `engine_spec`. Record the current **CAS (Compare-And-Swap, atomic conflict-checked update)** `spec_digest` and confirm which `LockedFloors` (`zero_egress`, `quarantine`, `tenant_isolation`, `signed_receipts`) and `ControlGuardrails` are immutable.
2. **Capture baseline telemetry:** Call `engine_telemetry` and `engine_metrics` under a repeatable workload so every candidate is compared against a real baseline.
3. **Dry-run candidate:** Propose a bounded edit (1 component or 1 `KernelSlot`) with `base_digest` set to the current `spec_digest`. Use dry-run / staging mode first so live traffic is untouched.
4. **Gate parity/latency & stream events:** Watch `/v1/engine/events?stream=1` while `ParityGate`, `KLDivergenceGate` (**KL divergence**, probability distribution distance in `nats` `<= 1.00e-04` pass), and `LatencySLOGate` run.
5. **Promote winner or auto-rollback:** If all gates pass and latency improves, promote the candidate and persist it (`--promote-out` or `KernelBundle`). If any gate fails, the engine auto-rolls back with **0 dropped requests**; log the finding and try the next hypothesis.

## 3. Role Separation & Multi-Agent Contention

- **Proposer ≠ Verifier (never self-grade):** The agent that writes a candidate kernel or policy must not weaken or bypass the verification gates. Trantor's server-side gates (`ParityGate`, `KLDivergenceGate`, `MemoryEnvelopeGate`, `LatencySLOGate`) act as the independent judge and reject regressions automatically.
- **Multi-agent contention safety:** When multiple agents optimize the same engine concurrently, every mutation serializes through `reloadMu` and checks `base_digest`. Use `engine_reload_batch` for coordinated multi-component updates and `engine_autotune_bundle` for structured search sweeps so parallel agents never clobber each other's winners.

## 4. Copy-Paste Starter Prompt for Any Coding Agent

Hand this prompt directly to Claude Code, Codex, Cursor, Antigravity, or OpenCode:

```text
You are optimizing a live Trantor inference engine via MCP at http://127.0.0.1:8080/v1/engine/mcp
(schema at http://127.0.0.1:8080/v1/engine/schema).

Follow this 5-step closed optimization loop:
1. Call `engine_spec` and `engine_components`. Record `spec_digest` and respect all `LockedFloors`.
2. Call `engine_telemetry` and `engine_metrics` to record the baseline.
3. Propose one bounded candidate change (policy or KernelSlot) using `engine_reload` or
   `engine_hotreload_bundle` with `base_digest` set to the current `spec_digest`.
4. Verify that `ParityGate` (64/64 greedy parity for lossless kernels), `KLDivergenceGate`
   (<= 1.00e-04 nats), and `LatencySLOGate` all pass. Never weaken or bypass gates.
5. If verified faster, report the 3-part receipt (what changed & so what, strongest tradeoff
   & hardware envelope, verification proof & rollback digest). If rejected, note the auto-rollback
   reason and iterate. Stop after 5 iterations or when gains plateau.
```

## Next Steps

- Persist winning bundles and roll them out to production: **[Deploy & Upgrades](./deploy-upgrades.md)**
- Understand how humans set the boundaries and read receipts: **[Human-Scale Control & Social Proof](./human-scale-and-social.md)**
