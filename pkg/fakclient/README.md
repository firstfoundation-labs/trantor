# fakclient — Go SDK for the trantor gateway

[![Go Reference](https://pkg.go.dev/badge/github.com/firstfoundation-labs/trantor/pkg/fakclient.svg)](https://pkg.go.dev/github.com/firstfoundation-labs/trantor/pkg/fakclient)

A small, stdlib-only Go client for the **trantor-native verdict surface** of `trantor serve`
— the `/v1/trantor/*` endpoints that adjudicate a tool call and return a verdict as a
value. Part of the SDK story for [F-007](https://github.com/firstfoundation-labs/trantor/issues/205).

```bash
go get github.com/firstfoundation-labs/trantor/pkg/fakclient
```

```go
c := fakclient.New("http://127.0.0.1:8080")

// Pre-execution gate: run your own tool only if trantor allows it.
resp, err := c.Adjudicate(ctx, fakclient.SyscallRequest{
    Tool:      "write_file",
    Arguments: json.RawMessage(`{"path":"report.csv"}`),
})
if err != nil {            // a real fault (400/401/5xx), never a refusal
    log.Fatal(err)
}
if !resp.Verdict.Allowed() {
    // A refusal is a successful 200 carried in the verdict — handle it as a value.
    log.Printf("refused: %s (%s)", resp.Verdict.Kind, resp.Verdict.Reason)
    return
}
```

When the gateway is booted with `--require-key-env`, pass the bearer token and an
optional tenant principal:

```go
c := fakclient.New(url,
    fakclient.WithAPIKey(os.Getenv("TRANTOR_KEY")),
    fakclient.WithPrincipal("tenant-7"))
```

## What it covers

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `Adjudicate` | `POST /v1/trantor/adjudicate` | Pre-execution verdict only |
| `Syscall` | `POST /v1/trantor/syscall` | Adjudicate **and** execute |
| `Admit` | `POST /v1/trantor/admit` | Contain a client-executed result |
| `Changes` | `GET /v1/trantor/changes` | Drain the cross-agent change feed |
| `Revoke` | `POST /v1/trantor/revoke` | Refute a world-state witness |
| `Models` / `Health` | `GET /v1/models`, `/healthz` | List the model, liveness |

The OpenAI / Anthropic / Gemini surfaces trantor fronts are **not** wrapped here on
purpose: a caller who already uses an official OpenAI, Anthropic, or google-genai
SDK adopts trantor by repointing that SDK's base URL at `trantor serve` (see
[`docs/integrations`](../../docs/integrations)). This package is only the
trantor-native surface, which has no off-the-shelf client.

## Source of truth & drift gate

Every request/response type mirrors the gateway's wire DTOs
(`internal/gateway/wire.go`), documented in the OpenAPI spec
[`docs/trantor/openapi.yaml`](../../docs/trantor/openapi.yaml). The agreement is gated:
`wireparity_test.go` round-trips the server's own types through these and fails
the build on any drift — the in-code companion to the route-drift gate in
`internal/gateway/openapi_spec_test.go`.

## The Python and TypeScript SDKs

The same OpenAPI spec is the generator input for the other two languages:

```bash
# Python
openapi-python-client generate --path docs/trantor/openapi.yaml

# TypeScript
npx @openapitools/openapi-generator-cli generate \
    -i docs/trantor/openapi.yaml -g typescript-fetch -o sdk/ts
```

Publishing the generated Python/TypeScript packages to PyPI / npm (and tagging
this Go module for pkg.go.dev) is a release-pipeline step that needs registry
credentials, so it is not done in-tree.
