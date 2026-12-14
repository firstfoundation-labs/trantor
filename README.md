# Trantor

**Run local AI models on your own GPU or Apple Silicon with a single Go binary — zero Python stack required.**

Trantor (`firstfoundation.si/trantor`) is an Apache-2.0 Go+CUDA/Metal inference runtime and agent kernel with an optional tool-call policy guard (`default_open` by default, with opt-in `--posture fail_closed` and pinned `policy.json` floors) and regression-gated kernel hot reload.

> *Note: Looking for the multi-LLM crew router (`sashabogi/trantor`)? That is a separate project. First Foundation Labs' Trantor is a zero-Python local model runtime and OpenAI-compatible inference server.*

## Where Trantor loses (read this first)

We publish measured losses above the wins so you can pick the right engine in 30 seconds:

- **Single-stream short-context decode (`C1_p512_d128`)**: Trails the `realugbun` `llama.cpp` fork after the first token (`102.45` vs. `118.63 tok/s` over HTTP on RTX 5080).
- **16 GB VRAM FP16 KV ceiling**: `f16` KV cache hits an out-of-cache limit above `19,456` tokens on a 16 GB RTX 5080; longer contexts require `fp8` or `nvfp4` KV quantization (auto-selected above 16K).
- **Long-horizon 32K FP8 coding accuracy**: Scored `pass@1 = 4/14` on our 14-task 32K coding suite, hitting the 30-minute wall-clock cap.
- **Multi-GPU serving**: Tensor and pipeline parallelism across multiple GPUs are not shipped yet.

## Quickstart (60 seconds)

Install a single `trantor` binary via Go (`$(go env GOPATH)/bin`, e.g. `%USERPROFILE%\go\bin` on Windows — keep only one `trantor` on `PATH`), verify your install, inspect which model tier fits your hardware without downloading weights, then start a local OpenAI-compatible server (`trantor serve`) or the all-in-one local stack (`trantor up`, `default_open` by default):

```bash
go install firstfoundation.si/trantor/cmd/trantor@latest

trantor serve --dry-run   # prints memory probe & model plan, downloads nothing
trantor serve             # downloads model, serves OpenAI API on 127.0.0.1:8080
trantor up                # starts local serving + optional guard stack (default_open)
trantor version           # prints build version & checks for PATH binary collisions
trantor doctor            # checks runtime backend, PATH hygiene & guard defaults
trantor up --dry-run      # previews local serving + guard plan
trantor guard             # optional tool-call guard (default: default_open)
```

Or download a prebuilt release archive (Linux CUDA/Vulkan, macOS Apple Silicon, Windows):

```bash
curl -fsSL https://github.com/firstfoundation-labs/trantor/releases/latest/download/install.sh | sh
```

## Release Channels (`release` · `nightly` · `canary`)

| Channel | Cadence | How to Install |
| :--- | :--- | :--- |
| **Stable (`release`, default)** | Milestone releases (`v0.X.0` / `v1.X.0`) + urgent patches | `go install firstfoundation.si/trantor/cmd/trantor@latest` |
| **Nightly (`nightly`, optional)** | Daily rolling snapshot (`release + 1` commit) when tests pass | Download from [GitHub Releases (`nightly`)](https://github.com/firstfoundation-labs/trantor/releases/tag/nightly) or `GOPROXY=direct go install firstfoundation.si/trantor/cmd/trantor@nightly` |
| **Canary (`:canary`, optional)** | Airlocked container image for automated test fleets (no Git noise) | `docker pull ghcr.io/firstfoundation-labs/trantor:canary` |

External pull requests integrate on **`next`** (PRs opened against `release` or `nightly` are retargeted automatically). See `CONTRIBUTING.md`.

> **Airlock-only branches:** `release`, `nightly`, and `next` are published via automated release airlock. Do not force-push or commit directly to `release`.

## Where Trantor wins

- **128K context on one 16 GB GPU**: Opt-in `nvfp4` KV cache keeps a full 128K-token context resident on a 16 GB RTX 5080 with `0 GiB` host-memory spill (reproducible via `trantor serve` with `nvfp4` KV).
- **Configurable tool-call policy floors**: Runs `default_open` out of the box for zero-friction local serving (with the compiled-in structural safety floor always active); pass `--posture fail_closed` or pin invariants (`zero_egress`, `tenant_isolation`, tool allowlists) in `policy.json` when you want strict allowlist enforcement.
- **Regression-gated hot reload (`--experimental-live-dev`)**: Hot-swap engine components in-process with automatic rollback whenever token-parity or latency checks regress.

## License

Apache-2.0. No CLA required — standard DCO (`git commit -s`) only.
