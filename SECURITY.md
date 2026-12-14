# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub Security Advisories (GHSA):

- Open a private report at `https://github.com/firstfoundation-labs/trantor/security/advisories/new`.
- Do **not** open a public GitHub issue or pull request for suspected security vulnerabilities.

## Response SLA (Solo-Maintainer / N=1)

Trantor is currently maintained by a solo maintainer:

- **Acknowledgement:** within 72 hours.
- **Initial triage & severity assessment:** within 7 days.
- **Fix target:** best-effort prioritized ahead of feature work; coordinated disclosure window defaults to 90 days (shorter for actively exploited issues).

## Supported Versions

Security fixes are applied to the latest milestone on the `release` branch (`v0.X.0` / `v1.X.0`).

## Scope

In-scope reports include:

- Policy floor bypasses (structural safety floor under `default_open`, opt-in `--posture fail_closed`, pinned `policy.json` invariants).
- Sandbox, filesystem, or network egress escapes in tool execution.
- Remote code execution or memory corruption in the inference server or GGUF/model loader.
