// Package registrations is the "built-in driver list" (the Linux defconfig). It
// blank-imports every leaf that ships enabled in v0.1 so their init() functions
// register against the frozen ABI before the kernel boots. Enabling or disabling
// an idea is exactly one import line here — the kernel itself never imports a
// leaf.
//
// Import order is irrelevant to correctness (the kernel folds by registered
// rank/tier, not import order); it is grouped by subsystem for readability.
package registrations

import (
	// Ref backend + MMU page-out codec (must be present so ActiveResolver works).
	_ "firstfoundation.si/trantor/internal/blob"
	_ "firstfoundation.si/trantor/internal/codetools"

	// Optional DURABLE, on-disk content-addressed store (inert unless TRANTOR_BLOB_DIR
	// is set). Registers a page-out codec under id "blobfs" so a quarantined/cold
	// result can spill to disk and survive a process restart; also the durable tier
	// the storedrv router composes.
	_ "firstfoundation.si/trantor/internal/blobfs"

	// Optional REMOTE, HTTP object-store content-addressed blob driver (inert
	// unless TRANTOR_BLOB_HTTP_URL is set). Registers a page-out codec under id
	// "blobhttp" — the disaggregated/cloud tier for content that must outlive a
	// single host; pure net/http, no vendor SDK.
	_ "firstfoundation.si/trantor/internal/blobhttp"

	// Pluggable storage-driver ROUTER: composes the blob/blobfs/blobhttp tiers into
	// one content-addressed namespace and (only when TRANTOR_STORE opts in) becomes the
	// abi RegionBackend so every Ref's bytes route to the tier that fits. Inert
	// unless TRANTOR_STORE is set — blob stays the live backend by default.
	_ "firstfoundation.si/trantor/internal/storedrv"

	// Cross-engine zero-copy KV co-residence arena (#448): a RegionBackend whose Resolver
	// hands out RefRegion handles into one arena where an EXTERNAL engine's KV and trantor's
	// tool args/results co-reside (Capability "zerocopy"), so the provable KV Evict/Clone
	// quarantine holds against an engine trantor does not itself run. Inert unless TRANTOR_XENGINE_KV
	// opts in — blob stays the live RegionBackend by default; imports blob for last-wins order.
	_ "firstfoundation.si/trantor/internal/xenginekv"

	// vDSO fast-path tiers.
	_ "firstfoundation.si/trantor/internal/vdso"

	// Opt-in audit journal (inert unless TRANTOR_AUDIT_JOURNAL is set).
	_ "firstfoundation.si/trantor/internal/journal"

	// Opt-in trajectory recorder (inert unless TRANTOR_TRAJECTORY is set): folds the
	// adjudication stream into per-turn analysis rows the `trantor traj` toolkit gardens.
	_ "firstfoundation.si/trantor/internal/trajectory"

	// Pre-flight rung ladder + grammar rung.
	_ "firstfoundation.si/trantor/internal/grammar"
	_ "firstfoundation.si/trantor/internal/preflight"
	_ "firstfoundation.si/trantor/internal/ratelimit"

	// The in-process DOS reference monitor (authoritative adjudicator).
	_ "firstfoundation.si/trantor/internal/adjudicator"

	// Context-MMU write-time result admission.
	_ "firstfoundation.si/trantor/internal/ctxmmu"

	// Local-model-on-the-wire semantic screen (rung 1 of the witnessed-lossy-proposer
	// spine). Registers an abi.SemanticScreen that the context-MMU consults AFTER its
	// regex floor — an ADDITIVE, recoverable quarantine of injection-shaped results the
	// literal-marker floor misses. INERT unless TRANTOR_WIRE_SCREEN selects a screener, so
	// the default build's abi.SemanticScreens() stays empty and the MMU is unchanged.
	_ "firstfoundation.si/trantor/internal/wirescreen"

	// On-discovery SECRET rung (rank 4, in front of normgate): classifies a
	// credential found in a tool result as a discovery event (ReasonSecretDiscovered),
	// quarantines it under refs/trantor/secrets/<nonce>, and records a structured Finding.
	// INERT unless TRANTOR_SECRETGATE opts in — the default keeps the normgate-only secret
	// path, so a registered-but-off rung is a no-op Defer in the fold.
	_ "firstfoundation.si/trantor/internal/secretgate"

	// Normalize-and-rescan admitter (rank 5, in front of ctxmmu): closes the
	// obfuscation-evasion gap + provenance-gates trusted-local false positives.
	_ "firstfoundation.si/trantor/internal/normgate"

	// Information-flow control (CaMeL/FIDES): source-stamps Ref.Taint (rank-20
	// ResultAdmitter) + refuses tainted-data->sensitive-sink flows (rank-30
	// Adjudicator). The provenance complement to the lexical detectors — blocks the
	// paraphrased injection no content gate can catch.
	_ "firstfoundation.si/trantor/internal/ifc"

	// Require-witness gate backend (in-process dos_verify): corroborates a claimed
	// effect from git evidence the agent did not author before a gated call runs.
	_ "firstfoundation.si/trantor/internal/witness"

	// Plan control-flow integrity: refuses a tool call that deviates from the
	// operator-approved plan (an injection-derailed gadget) and registers the
	// RequireApproval human-in-the-loop verdict. Inactive until a plan is declared.
	_ "firstfoundation.si/trantor/internal/plancfi"

	// Ship gate: holds a ship/release call behind the require-witness rung so a
	// claimed ship is git-corroborated (via the witness resolver) before it
	// dispatches. Inactive for non-ship tools (Defers).
	_ "firstfoundation.si/trantor/internal/shipgate"

	// Git gate: a structural git-shape prefilter (rank 35). Refuses the argv-
	// decidable git hazards in a shell command — force-push, commit --amend, add
	// -A, --no-verify, tag -f, rebase -i — BEFORE the doomed command runs, the in-
	// kernel dual of tools/githooks/*. Defers on non-git calls and on state-
	// dependent laws (OFF_TRUNK). Opt out with TRANTOR_GITGATE=off.
	_ "firstfoundation.si/trantor/internal/gitgate"

	// AgentDojo ASR steward: the dynamic, ASR-scored replacement for the static
	// poison.json fixture. Self-registers NewASRSteward() into abi.Stewards() so the
	// adaptive attack battery (seeds + generative paraphrases) gates a live build
	// through the full stack — abstains while full-stack ASR==0, fires with a
	// reproducible winning attack the moment a defense regression lets one through.
	// Without this line the leaf's init() never runs and the gate it ships stays dark.
	_ "firstfoundation.si/trantor/internal/agentdojo"

	// Inference engine drivers (mock = offline echo fallback; cassette/http selectable).
	_ "firstfoundation.si/trantor/internal/engine"

	// In-kernel model engine: dispatches an allowed tool call to the model fused
	// into the kernel (internal/model). This is now the DEFAULT engine (`--engine
	// inkernel` is implicit); pass `--engine mock` for the offline echo fallback.
	// Lazily built; a deterministic synthetic checkpoint unless TRANTOR_MODEL_DIR names
	// a real export.
	_ "firstfoundation.si/trantor/internal/modelengine"

	// Stewards (single-invariant validators).
	_ "firstfoundation.si/trantor/internal/steward"

	// Static tool linter: enrolls the "tool-surface-sound" steward (the booted tool
	// surface must carry no error-severity lint finding — a static answer that
	// swallows a write (TL003), a fast-path serve that bypasses a policy Deny
	// (TL008)). Dormant + abstaining on a clean surface; without this line the
	// invariant ships dark (the leaf's init() never runs). `trantor lint` is the same
	// rules run out of band.
	_ "firstfoundation.si/trantor/internal/a2achan"
	_ "firstfoundation.si/trantor/internal/guardcompile"
	_ "firstfoundation.si/trantor/internal/headroom"
	_ "firstfoundation.si/trantor/internal/kvquantmeta"
	_ "firstfoundation.si/trantor/internal/l3kv"
	_ "firstfoundation.si/trantor/internal/operatorquestion"
	_ "firstfoundation.si/trantor/internal/operatorresolve"
	_ "firstfoundation.si/trantor/internal/planresolve"
	_ "firstfoundation.si/trantor/internal/quantdetect"
	_ "firstfoundation.si/trantor/internal/quantmeta"
	_ "firstfoundation.si/trantor/internal/quantprov"
	_ "firstfoundation.si/trantor/internal/tokenprofile"
	_ "firstfoundation.si/trantor/internal/toolgrammar"
	_ "firstfoundation.si/trantor/internal/toollint"
	_ "firstfoundation.si/trantor/internal/toolprocgate"
	_ "firstfoundation.si/trantor/internal/vllmquant"
	_ "firstfoundation.si/trantor/internal/worktreewitness"
	_ "firstfoundation.si/trantor/pkg/harnesssidecar"
	_ "firstfoundation.si/trantor/pkg/managedharness"
)
