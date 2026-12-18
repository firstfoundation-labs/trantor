# Trantor

**The perpetual live-dev inference platform. One zero-Python Go+CUDA binary your agents optimize in place for your workloads, without cold restarts or broken safety floors.**

![Trantor perpetual live-dev hot-reload loop](assets/trantor-hotreload-loop.jpg)

Static inference servers lock knobs behind startup flags, wipe warm KV caches on every cold restart, and force teams to choose between fork-hell and throwaway wrapper scripts. Trantor (`firstfoundation.si/trantor`) pairs a single zero-Python Go+CUDA binary with an 8-plane Engine Kit (`pkg/enginekit`) and human-owned policy floors (`default_open` by default for zero-friction local serving, with opt-in `--posture fail_closed` and pinned `policy.json` floors), so agents tune kernels, routing, and KV policies live while humans lock the invariants.

## How the Closed Ratchet Works

Every optimization cycle runs as a closed ratchet:

1. **Propose:** A human or agent edits a CUDA kernel, routing rule, or KV policy through `trantor-engine dev`, `/v1/engine/mcp`, or the SHA-256 file watcher.
2. **Gate:** Trantor compiles in-process, checks numerical parity against the active baseline, and enforces locked policy floors.
3. **Promote or auto-rollback:** Verified wins switch live with zero weight re-upload. Parity failures or regressions revert automatically in under `0.1 ms`.

- **Zero-restart CUDA PTX hot-swap:** Swap 10 live CUDA PTX slots (`rmsnorm`, `swiglu`, `add`, `argmax`, `rope`, `q4k_gemv`, `q8_0_gemv`, `flash_attention`, `gdn_decode`, `routed_expert_gemv`) via `~6 ms` in-process NVRTC with `0 GiB` weight re-upload, `0` dropped requests, and `<0.1 ms` auto-rollback.
- **Human-owned policy floors:** Runs `default_open` by default with the compiled-in structural safety floor active; pass `--posture fail_closed` or pin `zero_egress`, `quarantine`, `tenant_isolation`, `signed_receipts`, and `ControlGuardrails` so any attempt to weaken a floor returns `HTTP 403 policy_violation`.
- **One zero-Python binary from 16 GB GPUs to cluster fronting:** Keep `128K` context (`24/24` expert layers, `0 GiB` host spill) resident on a 16 GB Blackwell GPU via opt-in `nvfp4` KV cache, or front existing vLLM and SGLang clusters under the same OpenAI API, policy floors, and receipts.
- **Own your engine, keep upgrading (`pkg/enginekit`):** Compose 8 typed Go planes (`hardware`, `model`, `kvmmu`, `scheduler`, `decoding`, `cybernetics`, `cyber`, `surface`) from 6 built-in presets; `engine.lock.json` separates user-owned `engine/spec.go`, `engine/hooks.go`, and `engine/kernel.go` from generated runtime scaffolding so upstream upgrades never clobber your code.

### Explore Hot Reload

| Guide | What You Learn |
| :--- | :--- |
| [Getting Started](docs/hot-reload/getting-started.md) | 60-second live-dev loop (`init`, `serve`, `dev`, `reload`, `rollback`, `guide`) |
| [Mental Models](docs/hot-reload/mental-models.md) | Lifetime decoupling, 4-tier knob taxonomy, 5 hot-path invariants & update spectrum |
| [Hot Reload vs. Forking](docs/hot-reload/vs-forking.md) | Why `engine.lock.json` + 8-plane hooks beat maintaining an engine fork |
| [Agent Quickstart](docs/hot-reload/agent-quickstart.md) | `/v1/engine/schema`, 9 typed MCP tools, SSE telemetry & parity bands |
| [Deploy & Upgrades](docs/hot-reload/deploy-upgrades.md) | Persisting deltas, `trantor-engine upgrade`, packaging & Day-2 safety |
| [Human-Scale & Social](docs/hot-reload/human-scale-and-social.md) | Policy floors, honest receipts, calm narration & community presets |

## Measured on Real Silicon

![Trantor RTX 5080 hardware receipts](assets/trantor-hardware-receipts.jpg)

| Workload | Hardware & Config | Measured Result |
| :--- | :--- | :--- |
| **Single-stream HTTP (`C1_p512_d128`)** | RTX 5080 16 GB · `16K` ctx · `kv=f16` · Inkling-2-Mini `UD-Q3_K_XL` (matched same-window) | **`124.93 tok/s`** decode · **`110.35 tok/s`** E2E · **`135.1 ms`** TTFT (vs `117.70` / `98.55` / `210.5 ms` `realugbun/llama.cpp` and `105.85` / `90.07` / `212.3 ms` stock `llama.cpp`; `~1.0–1.2 GiB` less VRAM) |
| **128K resident context on 16 GB** | RTX 5080 16 GB · opt-in `nvfp4` KV · Inkling-2-Mini `UD-Q3_K_XL` | **`24/24`** expert layers resident (`0 GiB` host spill, `14.8 GiB` VRAM) · **`124.53 tok/s`** decode (`C1_p512_d128`) · **`97%`** turn-2 prefix reuse |
| **Live CUDA PTX kernel hot-swap** | RTX 5080 16 GB (`sm_120`) · in-process NVRTC | **`0 GiB`** weight re-upload · **`64/64`** exact greedy parity (`argmax_f32`, `14/14` probes) · **`~5.9 ms`** cold NVRTC · **`0.35 ms`** warm reload · **`0.084 ms`** rollback · **`0`** dropped requests under concurrent load (`2x` `Qwen3.8-27B`, `4x` `Inkling-2-Mini`) |
| **Tool-call policy floor (`trantor guard`)** | Apple M3 Pro / Ryzen 9 9950X · opt-in `--posture fail_closed` | **`362 ns`** allow-path overhead (M3 Pro) · **`0.55 ns/op`** zero-alloc registry lookup (9950X) |

## Own Your Engine Without Forking (`pkg/enginekit`)

![Trantor Engine Kit 8-plane architecture](assets/trantor-enginekit-architecture.jpg)

- **Live optimization handle (inner ratchet):** Your running engine exposes `/v1/engine/schema`, 9 typed MCP tools on `/v1/engine/mcp`, live SSE events on `/v1/engine/events?stream=1`, and a SHA-256 watcher on `engine/kernel.go`—so agents propose, gate, promote, or roll back with zero restarts.
- **Verified runtime upgrades (outer handle):** `engine.lock.json` tracks component pins and separates user-owned `engine/*.go` from generated runtime files, so you can preview (`--dry-run`), apply with a verification gate (`--verify`), and revert (`--rollback`) cleanly.

## Quickstart: Run Trantor Locally in 60 Seconds (`trantor`)

Install a single `trantor` binary via Go (`$(go env GOPATH)/bin`, or `%USERPROFILE%\go\bin` on Windows; keep one `trantor` on `PATH`), verify your backend, preview the hardware plan with zero downloads, and start serving:

```bash
go install firstfoundation.si/trantor/cmd/trantor@latest

# Check binary, backend, and guard defaults
trantor version           # prints build version & checks PATH hygiene
trantor doctor            # checks compute backend, PATH hygiene & guard defaults
trantor guard             # reports active guard posture (default: default_open)

# Preview plans with zero downloads, then start serving
trantor serve --dry-run   # prints memory probe & model plan, downloads nothing
trantor up --dry-run      # previews local serving + guard plan
trantor serve             # downloads model, serves OpenAI API on 127.0.0.1:8080
trantor up                # starts local serving + optional guard stack (default_open)
```

Or install a prebuilt release archive (Linux CUDA/Vulkan, macOS Apple Silicon, Windows):

```bash
curl -fsSL https://github.com/firstfoundation-labs/trantor/releases/latest/download/install.sh | sh
```

## Live-Optimize & Upgrade Your Own Engine (`trantor-engine`)

```bash
go install firstfoundation.si/trantor/cmd/trantor-engine@latest

# 1. Scaffold an 8-plane engine, verify policy floors offline, and run its live control plane + SHA-256 watcher
trantor-engine gallery list
trantor-engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
cd ./my-engine
go run ./cmd/engine --selfcheck --json
go run ./cmd/engine --serve --addr 127.0.0.1:8080 --watch

# 2. Drive the closed ratchet live (SSE + watcher, one-shot parity-gated reload, or instant rollback)
trantor-engine dev --url http://127.0.0.1:8080 --component decode-kernel --source ./engine/kernel.go --parity --rollback-on-regression
trantor-engine reload --url http://127.0.0.1:8080 --component decode-kernel --source ./engine/kernel.go --parity --rollback-on-regression --json
trantor-engine rollback --url http://127.0.0.1:8080 --json

# 3. Manage component pins and run verified, reversible runtime upgrades (preserves engine/*.go)
trantor-engine components list --dir .
trantor-engine upgrade --dir . --dry-run
trantor-engine upgrade --dir . --verify "go run ./cmd/engine --selfcheck --json"
trantor-engine upgrade --dir . --rollback
```

Pass `--toolchain nvcc-ptx` on `dev`/`reload` for live CUDA PTX kernel swaps, or point your agent directly at `GET /v1/engine/schema` and `POST /v1/engine/mcp` (or run `trantor-engine serve --addr 127.0.0.1:8081` for a ready-to-probe preset control plane).

## Current Scope & Roadmap

- **Production silicon today:** Single-node NVIDIA CUDA (`sm_80`–`sm_120`, Blackwell-tuned), with Apple Silicon Metal and CPU backends for local development.
- **Cluster fronting today:** Front existing vLLM or SGLang clusters under the same OpenAI API, policy floors, and receipts.
- **Active roadmap:** Multi-GPU tensor and pipeline parallelism, higher-concurrency (`C>=2`) aggregate batching scaling, and runtime shader hot-reload for Metal and Vulkan.

## Release Channels (`release` · `candidate` · `nightly` · `canary`)

| Channel | Cadence | How to Install |
| :--- | :--- | :--- |
| **Stable Milestones (`release`, default)** | Curated milestone releases (`v0.X.0` / `v1.X.0`) every 1–2 weeks + urgent patches | `go install firstfoundation.si/trantor/cmd/trantor@latest` |
| **Release Candidates (`v0.X.0-rc.N`)** | Pre-release cuts for soak validation before a stable milestone | Download from [GitHub Pre-Releases](https://github.com/firstfoundation-labs/trantor/releases) or `go install firstfoundation.si/trantor/cmd/trantor@v0.X.0-rc.N` |
| **Daily Nightly (`nightly`, optional)** | Rolling `nightly` branch + single clobbered GitHub Pre-Release (max 1x/day, 0 emails) | Download prebuilt assets from [GitHub Releases (`nightly`)](https://github.com/firstfoundation-labs/trantor/releases/tag/nightly) or `GOPROXY=direct go install firstfoundation.si/trantor/cmd/trantor@nightly` |
| **Canary (`:canary`, off-Git)** | Airlocked container image for automated test fleets (no Git commits or releases) | `docker pull ghcr.io/firstfoundation-labs/trantor:canary` |

External pull requests integrate on **`next`** (PRs opened against `release` or `nightly` are retargeted automatically). See `CONTRIBUTING.md`.

> **Airlock-only branches:** `release`, `nightly`, and `next` are published via automated release airlock. Do not force-push or commit directly to `release`.

## License

Apache-2.0. No CLA required — standard DCO (`git commit -s`) only.
