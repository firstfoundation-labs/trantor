# Trantor

**The perpetual live-dev inference platform. One zero-Python Go+CUDA binary your agents optimize in place for your workloads, without cold restarts or broken safety floors.**

![Trantor perpetual live-dev hot-reload loop](assets/trantor-hotreload-loop.jpg)

Static inference servers lock knobs behind startup flags and go stale the week a new model, quantization, or agent workload arrives. Trantor (`firstfoundation.si/trantor`) pairs a native Go+CUDA runtime with an 8-plane Engine Kit (`pkg/enginekit`) and configurable tool-call policy floors (`default_open` by default, with opt-in `--posture fail_closed` and pinned `policy.json` floors), so agents tune kernels, routing, and KV policies live while humans lock the invariants.

## Category-Defining Capabilities

- **Perpetual self-optimizing hot reload:** Swap CUDA PTX kernels (`rmsnorm`, `swiglu`, `add`, `argmax`, `rope`, `q4k_gemv`, `q8_0_gemv`, `flash_attention`, `gdn_decode`, `routed_expert_gemv`), scheduling policies, and routing rules inside a running server. Candidates compile in-process via NVRTC (`~6 ms`), pass device parity probes with `0 GiB` weight re-upload, and promote live with `0` dropped requests or auto-roll back in `<0.1 ms` on regression.
- **Engine Kit built for agents (`pkg/enginekit` + `trantor-engine`):** Compose custom engines across 8 Go planes (`hardware`, `model`, `kvmmu`, `scheduler`, `decoding`, `cybernetics`, `cyber`, `surface`) from 6 built-in presets. `engine.lock.json` separates your owned code (`engine/spec.go`, `engine/hooks.go`) from runtime upgrades. Agents read `/v1/engine/schema`, operate 9 typed MCP tools on `/v1/engine/mcp`, and stream live SSE telemetry with no restart.
- **Human-owned policy floors:** Autonomous tuning stays bounded by locked invariants. Trantor runs `default_open` by default for zero-friction local serving (with the compiled-in structural safety floor active). Pass `--posture fail_closed` or pin invariants (`zero_egress`, `quarantine`, `tenant_isolation`, `signed_receipts`) and numeric `ControlGuardrails` in `policy.json` or `engine.lock.json`. Any attempt to weaken a pinned floor returns `HTTP 403 policy_violation`.
- **One zero-Python binary from 16 GB GPUs to cluster fronting:** Ship a single compiled Go+CUDA binary with zero Python runtime or dependency sprawl. Keep a 128K context (`24/24` expert layers, `0 GiB` host spill) resident on a 16 GB Blackwell GPU via opt-in `nvfp4` KV cache, or front existing vLLM and SGLang clusters under the same OpenAI API, policy floors, and receipts.

![Trantor Engine Kit 8-plane architecture](assets/trantor-enginekit-architecture.jpg)

## Build & Live-Optimize Your Own Engine (`trantor-engine`)

```bash
go install firstfoundation.si/trantor/cmd/trantor-engine@latest

trantor-engine gallery list                              # browse 6 built-in 8-plane presets
trantor-engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
trantor-engine selfcheck --json                          # offline conformance & policy floor check
trantor-engine backends --json                           # inspect CUDA/HAL capability & graph-swap status
trantor-engine serve --addr 127.0.0.1:8081               # start live engine control plane
trantor-engine hot-reload --url http://127.0.0.1:8081    # trigger parity-gated reload epoch
```

Every optimization cycle runs as a closed ratchet:

1. **Propose:** An agent edits a CUDA kernel, routing rule, or KV policy through MCP or the SHA-256 file watcher.
2. **Gate:** Trantor compiles in-process, checks numerical parity against the active baseline, and enforces locked policy floors.
3. **Promote or auto-rollback:** Verified wins switch live with zero weight re-upload. Parity failures or regressions revert automatically in under `0.1 ms`.

## Quickstart (60 Seconds)

Install a single `trantor` binary via Go (`$(go env GOPATH)/bin`, or `%USERPROFILE%\go\bin` on Windows; keep one `trantor` on `PATH`), verify your backend, inspect the hardware plan with zero downloads, and start serving:

```bash
go install firstfoundation.si/trantor/cmd/trantor@latest

trantor serve --dry-run   # prints memory probe & model plan, downloads nothing
trantor serve             # downloads model, serves OpenAI API on 127.0.0.1:8080
trantor up                # starts local serving + optional guard stack (default_open)
trantor version           # prints build version & checks PATH hygiene
trantor doctor            # checks compute backend, PATH hygiene & guard defaults
trantor up --dry-run      # previews local serving + guard plan
trantor guard             # reports active guard posture (default: default_open)
```

Or install a prebuilt release archive (Linux CUDA/Vulkan, macOS Apple Silicon, Windows):

```bash
curl -fsSL https://github.com/firstfoundation-labs/trantor/releases/latest/download/install.sh | sh
```

## Measured on Real Silicon

![Trantor RTX 5080 hardware receipts](assets/trantor-hardware-receipts.jpg)

| Workload | Hardware & Config | Measured Result |
| :--- | :--- | :--- |
| **Single-stream HTTP (`C1_p512_d128`)** | RTX 5080 16 GB · `16K` ctx · `kv=f16` · Inkling-2-Mini `UD-Q3_K_XL` (matched same-window) | **`124.93 tok/s`** decode · **`110.35 tok/s`** E2E · **`135.1 ms`** TTFT (vs `117.70` / `98.55` / `210.5 ms` `realugbun/llama.cpp` and `105.85` / `90.07` / `212.3 ms` stock `llama.cpp`; `~1.0–1.2 GiB` less VRAM) |
| **128K resident context on 16 GB** | RTX 5080 16 GB · opt-in `nvfp4` KV · Inkling-2-Mini `UD-Q3_K_XL` | **`24/24`** expert layers resident (`0 GiB` host spill, `14.8 GiB` VRAM) · **`124.53 tok/s`** decode (`C1_p512_d128`) · **`97%`** turn-2 prefix reuse |
| **Live CUDA PTX kernel hot-swap** | RTX 5080 16 GB (`sm_120`) · in-process NVRTC | **`0 GiB`** weight re-upload · **`64/64`** exact greedy parity (`argmax_f32`, `14/14` probes) · **`~5.9 ms`** cold NVRTC · **`0.35 ms`** warm reload · **`0.084 ms`** rollback · **`0`** dropped requests under concurrent load (`2x` `Qwen3.8-27B`, `4x` `Inkling-2-Mini`) |
| **Tool-call policy floor (`trantor guard`)** | Apple M3 Pro / Ryzen 9 9950X · opt-in `--posture fail_closed` | **`362 ns`** allow-path overhead (M3 Pro) · **`0.55 ns/op`** zero-alloc registry lookup (9950X) |

## Current Scope & Roadmap

- **Production silicon today:** Single-node NVIDIA CUDA (`sm_80`–`sm_120`, Blackwell-tuned), with Apple Silicon Metal and CPU backends for local development.
- **Cluster fronting today:** Front existing vLLM or SGLang clusters under the same OpenAI API, policy floors, and receipts.
- **Active roadmap:** Multi-GPU tensor and pipeline parallelism, higher-concurrency (`C>=2`) aggregate batching scaling, and runtime shader hot-reload for Metal and Vulkan.

## Release Channels (`release` · `nightly` · `canary`)

| Channel | Cadence | How to Install |
| :--- | :--- | :--- |
| **Stable (`release`, default)** | Milestone releases (`v0.X.0` / `v1.X.0`) + urgent patches | `go install firstfoundation.si/trantor/cmd/trantor@latest` |
| **Nightly (`nightly`, optional)** | Daily rolling snapshot (`release + 1` commit) when tests pass | Download from [GitHub Releases (`nightly`)](https://github.com/firstfoundation-labs/trantor/releases/tag/nightly) or `GOPROXY=direct go install firstfoundation.si/trantor/cmd/trantor@nightly` |
| **Canary (`:canary`, optional)** | Airlocked container image for automated test fleets (no Git noise) | `docker pull ghcr.io/firstfoundation-labs/trantor:canary` |

External pull requests integrate on **`next`** (PRs opened against `release` or `nightly` are retargeted automatically). See `CONTRIBUTING.md`.

> **Airlock-only branches:** `release`, `nightly`, and `next` are published via automated release airlock. Do not force-push or commit directly to `release`.

## License

Apache-2.0. No CLA required — standard DCO (`git commit -s`) only.
