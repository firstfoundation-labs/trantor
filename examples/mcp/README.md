# Add trantor to your coding agent (MCP)

`trantor serve --stdio` is a Model Context Protocol (MCP) server: it speaks
newline-delimited JSON-RPC over stdin/stdout (the MCP stdio convention — no
listener, no auth surface) and exposes the kernel's adjudication verbs as MCP
tools. Your coding agent (Claude Code, Cursor, or any MCP client) can then route a
proposed tool call through the kernel **before** running it, run a tool *through*
the kernel, or screen a tool result it executed itself — each call adjudicated
against a reviewable capability floor.

```mermaid
flowchart LR
  Agent["Coding agent<br/>(Claude Code / Cursor / MCP client)"]
  Kernel["trantor MCP server<br/>trantor serve --stdio"]
  Tool["Tool"]

  Agent -->|"trantor_adjudicate: verdict only, before YOU run it"| Kernel
  Agent -->|"trantor_syscall: adjudicate AND execute"| Kernel
  Agent -->|"trantor_admit: screen a result you ran"| Kernel
  Kernel -->|"ALLOW / DENY / TRANSFORM / REQUIRE_WITNESS"| Agent
  Kernel -->|"trantor_syscall dispatches"| Tool
  Tool -->|"admitted result"| Kernel
```

*The MCP bridge: an agent routes a proposed call through the kernel before running it, runs a tool through the kernel, or screens a result it ran itself.*

## Prove it first (zero deps, no model/key/GPU)

Before wiring trantor into your editor, prove the MCP handshake works from a clean
checkout. [`verify.py`](verify.py) drives the **real stdio transport** end to end
and exits `0`/`1` (CI-usable) — it needs only the `trantor` binary (or a Go toolchain
to build it) and the Python standard library:

```bash
python examples/mcp/verify.py        # -> PASS / FAIL, exit 0 / 1
```

The whole proof **runs in a few seconds** and is **deterministic** — the same six
checks return the same verdicts on every run (no model, no network, no key).

### What you see

It spawns `trantor serve --stdio --policy examples/dev-agent-policy.json`, then runs four
checks (a `✓` means the check matched expectation):

| | Check | MCP method |
|---|---|---|
| **A** | the JSON-RPC handshake negotiates a protocol and names the server (`trantor-gateway`) | `initialize` |
| **B** | bootstrap discovery exposes the schema-light eager tools and keeps `trantor_admit` deferred | `tools/list` |
| **C** | on-demand discovery finds the deferred `trantor_admit` surface | `tools/call` → `trantor_tools_search` |
| **D** | a benign client-run result traverses admission: **DEFER / OK**, with IFC taint recorded | `tools/call` → `trantor_admit` |
| **E** | a shared-history mutation (`git_push`) is refused: **DENY / POLICY_BLOCK** | `tools/call` → `trantor_adjudicate` |
| **F** | a read (`git_status`) is permitted (not a blanket deny): **ALLOW** | `tools/call` → `trantor_adjudicate` |

A captured run, including the raw JSON-RPC frames, is in
[`EXAMPLE-OUTPUT.md`](EXAMPLE-OUTPUT.md).

## One-paste setup (Claude Code)

1. Get the binary onto your `PATH`: `go build -o trantor ./cmd/trantor` from `trantor/`, or a
   [release binary](../../GETTING-STARTED.md#1-get-the-binary).
2. Copy [`.mcp.json`](.mcp.json) to your **project root**. Claude Code discovers a
   project-level `.mcp.json` automatically and offers to enable the server.
3. Open Claude Code in that project — `trantor` appears under `/mcp`, and the
   `trantor_*` tools below are available.

The shipped [`.mcp.json`](.mcp.json) wires `trantor serve --stdio --policy
examples/dev-agent-policy.json` — adjust the policy path to your own floor (see
[`../../POLICY.md`](../../POLICY.md)) or drop `--policy` to run the raw
fail-closed kernel.

## Other agents

| Agent | How |
|---|---|
| **Claude Code** | project-root `.mcp.json` (above), or `claude mcp add trantor -- trantor serve --stdio` |
| **Cursor** | add the same `mcpServers` block to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global) |
| **Any MCP client** | run `trantor serve --stdio` as the server command; or, for HTTP transport, `trantor serve --addr 127.0.0.1:8080` and `POST /mcp` |

## The tools trantor exposes

| Tool | What it does | When your agent calls it |
|---|---|---|
| `trantor_adjudicate` | Verdict only (ALLOW / DENY / TRANSFORM / REQUIRE_WITNESS), no execution. A DENY carries a disposition (RETRYABLE / WAIT / ESCALATE / TERMINAL); a TRANSFORM carries the repaired canonical arguments. | **before** running a tool your own client executes — the production path |
| `trantor_syscall` | Adjudicate **and** execute through the kernel (dispatch + context-MMU result admission). Returns verdict + admitted result. | when trantor should run the tool for you |
| `trantor_read` | Read a file through the kernel. When you have read the file before and it has **not changed since** (a verified-fresh cache hit, proven by the per-path write-generation invalidator), trantor serves the cached bytes with **no disk read at all**; otherwise it reads the file. | instead of the built-in `Read` for any file you may read more than once in a session — the re-read is served from cache, not re-fetched |
| `trantor_admit` | Submit a result your client executed, to screen it through the result-side stack (context-MMU quarantine + IFC taint ledger) **before** it enters context. A poisoned/secret-shaped result comes back QUARANTINE with the bytes paged out; the session's taint high-water mark rises so a later egress is gated. | after you run a tool, before you trust its output — arms the exfil floor on the path where YOU run the tool |
| `trantor_changes` | Drain the cross-agent "what changed" feed (typed Mutations + Revocations since your cursor). | to re-plan or evict your cache when another agent changed shared data |
| `trantor_revoke` | Refute an external world-state witness (a commit / blob hash / lease epoch) found poisoned or stale; every entry admitted under it is evicted fleet-wide. | when you discover a witness you relied on is bad |

Schema-light bootstrap tools are in `tools/list`. Heavier deferred tools such as
`trantor_admit` stay discoverable with `trantor_tools_search` (ask for `detail_level: full`
when you need the input schema). Call-side tools take `{tool, arguments, read_only?,
trace_id?, witness?}`; `trantor_admit` takes `{tool, result, trace_id?, witness?}`.
`trantor serve` also exposes these over HTTP at
`POST /mcp`, alongside the OpenAI `/v1/chat/completions` and Anthropic
`/v1/messages` adjudication proxies.

## Scope — what `verify.py` proves and what it does not

`verify.py` exercises both sides of the MCP stdio seam: the JSON-RPC handshake,
schema-light bootstrap discovery (`tools/list`), deferred discovery
(`trantor_tools_search`), benign result admission (`trantor_admit` returns a typed
DEFER/OK envelope), and call-side verdicts (`trantor_adjudicate` returns
DENY/POLICY_BLOCK vs ALLOW). The call-side checks are the same layer as
[`../adjudication-demo`](../adjudication-demo/README.md) and
[`../wire-proof`](../wire-proof/README.md), driven over the transport an editor's MCP
client actually uses.

The benign admission proves the context-MMU/IFC entrypoint is discoverable and
routable; it does **not** claim that the deliberately non-load-bearing result detector
catches every poisoned payload. For the full, honest scope see
[`../../README.md`](../../README.md) and [`../../CLAIMS.md`](../../CLAIMS.md). The floor
asserted here is [`../dev-agent-policy.json`](../dev-agent-policy.json): `git_push` is
refused (POLICY_BLOCK), `git_status` is allowed.

## The other way: front your agent's model

MCP tools let your agent *ask* the kernel about a call. The complementary
deployment puts trantor **transparently in front of the model** so it adjudicates
every proposed call with no agent-side changes — point your agent's
`ANTHROPIC_BASE_URL` (or OpenAI base URL) at `trantor serve`. That path, witnessed
live on macOS + Windows with the real Claude Code CLI, is
[`../../DOGFOOD-CLAUDE.md`](../../DOGFOOD-CLAUDE.md).
