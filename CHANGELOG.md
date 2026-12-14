# Changelog

All notable changes to Trantor are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial public release preparation.

## [v0.1.3] - 2026-12-14

### Added
- Implemented `trantor serve --dry-run` and `trantor up --dry-run` hardware memory probe and turnkey model-tier planning (`--json`, `--memory-gib`, `--model`, `--context`, `--kv-precision`) with zero weight downloads.

## [v0.1.2] - 2026-12-14

### Fixed
- Updated `deploy/install.sh`, `deploy/Dockerfile`, `deploy/Dockerfile.cuda`, and `go.mod` comments to point exclusively at `firstfoundation-labs/trantor` and `firstfoundation-labs/tap`.
- Replaced the legacy Homebrew formula with `deploy/formula/trantor.rb` targeting `firstfoundation-labs/trantor` `v0.1.2`.
- Documented that `release` and `nightly` are airlock-only published branches.

## [v0.1.1] - 2026-12-14

### Fixed
- Scrubbed remaining internal companion repository references from public export strings.
- Fixed `pr-target-guard.yml` YAML block scalar indentation and `public-ci.yml` branch triggers (`release`, `next`, `nightly`).

## [v0.1.0] - 2026-12-14

### Added
- Single-binary Go+CUDA/Metal local inference runtime (`firstfoundation.si/trantor/cmd/trantor`).
- Fail-closed tool-call policy floors (`policy.json`).
- Measured benchmark suite and reproducible local hardware receipts.
