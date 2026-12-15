# Changelog

All notable changes to Trantor are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [v0.1.6] - 2026-12-14

### Added
- `trantor-engine dev`, `reload`, `rollback`, `watch`, and live `components --url` CLI verbs plus full `/v1/engine/*` control-plane mounting on `trantor-engine serve` and automatic module-version pinning via build info.

### Changed
- Restructured public `README.md` to lead with the closed-ratchet loop, capabilities, and matched RTX 5080 silicon receipts before CLI commands, and aligned `trantor-engine` commands with the real live-dev watcher and `engine.lock.json` upgrade/rollback lifecycle.

## [v0.1.5] - 2026-12-14

### Changed
- Redesigned public `README.md` around Trantor's perpetual live-dev hot-reload platform, 8-plane `pkg/enginekit` architecture, and refreshed RTX 5080 hardware receipts with three visual diagrams (`assets/`).

## [v0.1.4] - 2026-12-14

### Added
- Live `trantor serve` and `trantor up` local inference runtime (shared hardware tier planner, verified model download and local GGUF cache reuse, in-kernel engine loading, OpenAI-compatible `/v1/models` and streaming/non-streaming `/v1/chat/completions`, `--mock` offline mode, `--policy` JSON loading, and `--stdio` MCP serving).
- Automated cross-platform release asset pipeline (`.github/workflows/release-assets.yml`) publishing `install.sh`, `SHA256SUMS`, and Linux/macOS/Windows archives on `v*` tag pushes.

### Fixed
- Restored `default_open` as the default posture per `POLICY.md` (`--posture fail_closed` and `policy.json` remain strictly opt-in secondary levers) with serving-first CLI help, aligned `README.md`/`SECURITY.md`, and single-binary `PATH` hygiene checks.

## [v0.1.3] - 2026-12-14

### Added
- `trantor serve --dry-run` and `trantor up --dry-run` hardware memory probe and model tier planner (zero weight downloads).

## [v0.1.2] - 2026-12-14

### Changed
- Added airlock-only release branch guidance to `CONTRIBUTING.md` and `README.md`.

## [v0.1.1] - 2026-12-14

### Fixed
- Scrubbed remaining internal companion repository references from public export strings.
- Fixed `pr-target-guard.yml` YAML block scalar indentation and `public-ci.yml` branch triggers (`release`, `next`, `nightly`).

## [v0.1.0] - 2026-12-14

### Added
- Single-binary Go+CUDA/Metal local inference runtime (`firstfoundation.si/trantor/cmd/trantor`).
- Fail-closed tool-call policy floors (`policy.json`).
- Measured benchmark suite and reproducible local hardware receipts.
