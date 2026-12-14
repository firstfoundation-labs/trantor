# Contributing to Trantor

Thank you for your interest in contributing to Trantor!

## License & DCO (No CLA)

Trantor is licensed under **Apache-2.0**. We do **not** require a Contributor License Agreement (CLA).

Every commit must include a Developer Certificate of Origin (DCO) sign-off line (`git commit -s`):

```text
Signed-off-by: Your Name <you@example.com>
```

## Release Branches (Airlock-Only)

> **Warning:** The **`release`** and **`nightly`** branches of `firstfoundation-labs/trantor` are published exclusively via automated release airlock. Never push directly to `release` or `nightly`; open all pull requests against **`next`**.

## Before Opening a Large PR

- **Open a GitHub Discussion first** before starting large features, architectural changes, or multi-package refactors. This saves your time and avoids surprise rejections.
- Target all pull requests against the **`next`** branch.

## Repro-First PR Gate

- **Bug fixes** must include a minimal failing reproduction (unit test or deterministic repro command) that passes with your change.
- **Performance changes** must include before/after measurements on the same hardware and workload, plus a quality-parity check.
- Run `go vet ./...` and `go test -short ./...` locally before opening a PR.

## AI-Assisted Engineering Note

Trantor is built with heavy AI-assisted engineering alongside human review and automated verification gates. AI-assisted contributions are welcome under the same bar as hand-written code: you are responsible for understanding, testing, and signing off (`git commit -s`) every line you submit.
