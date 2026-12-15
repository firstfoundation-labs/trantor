# Inference Engine Archetypes on `pkg/enginekit`

Five iconic inference engine architectures composed purely on the public `firstfoundation.si/trantor/pkg/enginekit` SDK — **zero `internal/*` imports, zero forks, zero Python**.

Every archetype keeps its native wire protocol and core runtime mechanism while automatically inheriting Trantor's unified 8-plane control plane:

- OpenAI-compatible `/v1/chat/completions`, `/v1/models`, and `/healthz`
- Live parity-gated hot-reload (`POST /v1/engine/components/reload`) and rollback (`POST /v1/engine/components/rollback`)
- Fail-closed `LockedFloors` (HTTP `403` `policy_violation` on `POST /v1/engine/rsi/policy`)
- Self-describing schema (`GET /v1/engine/schema`), SSE events (`GET /v1/engine/events?stream=1`), and 9-tool MCP (`POST /v1/engine/mcp`)

## The 5 Archetypes

| Archetype ID | Inspired By | Native Wire Routes | Core Mechanism | Locked Floors |
| :--- | :--- | :--- | :--- | :--- |
| `ollama-lite` | Ollama | `GET /api/version`, `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `POST /api/generate`, `POST /api/chat` | `OllamaRegistry` with `keep_alive` TTL residency, Modelfile metadata, and NDJSON streaming | `zero_egress` |
| `vllm-lite` | vLLM | `GET /health`, `GET /version`, `POST /v1/completions`, `GET /metrics` | `PagedBlockTable` allocation/preemption + `TokenBudgetScheduler` (HTTP `429`) + Prometheus `vllm:*` metrics | `tenant_isolation`, `signed_receipts` |
| `sglang-lite` | SGLang | `GET /health_generate`, `GET /get_model_info`, `POST /flush_cache`, `POST /generate` | `RadixCache` prefix trie with LRU eviction + `JSONConstraint` structured output forcing | `quarantine`, `signed_receipts` |
| `llamacpp-lite` | `llama.cpp` (`llama-server`) | `GET /health`, `GET /props`, `GET /slots`, `POST /tokenize`, `POST /detokenize`, `POST /completion` | `SlotPool` longest-prefix affinity, `n_probs` completion probabilities, optional real GGUF via `TRANTOR_GGUF_PATH` | `zero_egress` |
| `aldrise-lite` | ALDRISE Engine V8.0 (Apache-2.0 archetype) | `POST /v1/messages` (JSON+SSE), `GET /v1/drafters`, `POST /v1/state/save`, `POST /v1/state/restore` | 4-domain `DrafterPool` (`code`/`prose`/`json_tool`/`math`), feature proposer router, `PrefixStateStore`, exact `ParityGate{1.0}` | `zero_egress`, `signed_receipts` |

## Run It Yourself (Zero GPU, Zero Python)

From `examples/engines/archetypes`:

```sh
# 1. List all 5 archetypes
GOWORK=off go run ./cmd/archetypes list

# 2. Prove all 5 live over loopback HTTP (native wires, hot-reload, parity reject, rollback, 403 floors)
GOWORK=off go run ./cmd/archetypes prove --json

# 3. Serve any single archetype locally
GOWORK=off go run ./cmd/archetypes serve --engine aldrise-lite --addr 127.0.0.1:8080
```

On Windows PowerShell 5.1, prefix commands with `$env:GOWORK="off";`.

To bind `llamacpp-lite` to a real GGUF file via `pkg/enginekit/runtime`:

```sh
TRANTOR_GGUF_PATH=/path/to/model.gguf GOWORK=off go run ./cmd/archetypes serve --engine llamacpp-lite
```

## Epistemic Boundaries (`[SW-VERIFIED]` vs `[HW-WITNESSED]`)

- Offline runs (`go test ./...`, `go run ./cmd/archetypes prove --json`) are strictly **`[SW-VERIFIED]`**. They verify 8-plane composition, native wire compatibility, real KV/Radix/BlockTable/SlotPool/DrafterPool algorithms, live parity-gated hot-reload and rollback, and HTTP `403` `LockedFloors` enforcement.
- They do **not** claim `[HW-WITNESSED]` throughput, tokens/sec, or performance parity with bare-metal CUDA engines such as ALDRISE Engine V8.0 on NVIDIA DGX Spark.
- For verified physical silicon hot-swap receipts (`0 GiB` weight re-upload, `0.35 ms` warm PTX swap, `0.084 ms` rollback, `64/64` greedy parity on RTX 5080), see [`examples/engines/native-cuda-16gb`](../native-cuda-16gb/README.md) and [`docs/hot-reload/README.md`](../../../docs/hot-reload/README.md).

## Attribution

`aldrise-lite` is an architectural archetype inspired by **ALDRISE Engine V8.0** (Apache-2.0) — single-node bespoke serving with Anthropic `/v1/messages`, hot domain-specialist drafters, and warm prefix state checkpoints.
