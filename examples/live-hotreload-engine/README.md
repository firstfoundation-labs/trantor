# Live Hot-Reload Engine Starter

A minimal, zero-GPU Go engine built with `firstfoundation.si/trantor/pkg/enginekit` and the Go standard library.

## Run the 1-second live demo

```bash
go run ./examples/live-hotreload-engine
```

This starts an ephemeral localhost server and verifies four things live:
1. Serves an OpenAI-compatible `/v1/chat/completions` turn.
2. Enforces locked security floors (`zero_egress`, `quarantine`) with `HTTP 403`.
3. Blocks a parity-breaking decode hot-reload without restarting the server.
4. Promotes a verified 2x faster decode hook live to generation 2.

## Run as an interactive server

```bash
go run ./examples/live-hotreload-engine --serve --addr 127.0.0.1:8081
```

Endpoints exposed:
- `POST /v1/chat/completions` — OpenAI-compatible inference API
- `POST /v1/engine/mcp` — 9-tool MCP control plane
- `GET /v1/engine/schema` — Live engine schema
- `GET /v1/engine/events` — Server-Sent Events stream
