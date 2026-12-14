// Package workerworktree is the native Go port of tools/worker_worktree.py: the
// per-worker git worktree isolation primitive that the live dispatch spawn wires
// in for #3168.
//
// THE PROBLEM (#1334 / #1333)
// Every dispatch worker launches with cwd = repo root, so N concurrent workers
// share ONE working tree, ONE index, and ONE Go build cache on the trunk: a
// worker mid-edit leaves a half-built package that reds another's `go build`, two
// `git commit -- <paths>` race on the shared index, and a stalled worker's WIP
// entangles the next worker's diff. That is the dominant throughput killer past
// ~4 concurrent workers.
//
// THE RECONCILIATION with the trunk-only commit rule (OFF_TRUNK):
//  1. Each worker EDITS in its own throwaway worktree at a DETACHED HEAD pinned to
//     the current trunk SHA (`git worktree add --detach <dir> <sha>`). A detached
//     worktree is not on `main` (git does not refuse it) and not on a feature
//     branch (it can never trip OFF_TRUNK); build directories are private by
//     default, with an explicit shared Go cache option and always-private temp.
//  2. The change LANDS on the trunk through a serialized commit-to-trunk step
//     (Land): the worktree's diff-since-base is applied to the trunk worktree and
//     committed there as a normal stamped, signed-off commit ON `main`. Nothing
//     commits off-trunk; the lane lease the dispatcher already holds serializes
//     the apply so two workers never touch the same leaf tree at once.
//
// SAFETY STANCE: everything here is FAIL-OPEN and idempotent — a git error is
// reported in the returned Result, never surfaced as a wedge, so wiring the
// isolation in can only ADD isolation, never break a spawn or a sweep. The path
// and environment planners (DirName/Path/WorktreeEnv/IsWorkerWorktree) are tested
// without git; Prepare/Land/Reap take an injectable GitRunner so the whole
// acquire→edit→land→reap path is exercised against a fake. See
// tools/worker_worktree.py for the reference implementation this mirrors 1:1.
package workerworktree

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/computebuild/goenv"
	"firstfoundation.si/trantor/internal/strmatch"
	"firstfoundation.si/trantor/internal/windowgate"
)

const (
	// PrepareBudgetEnv overrides the default 2m prepare wall-clock budget.
	PrepareBudgetEnv = "TRANTOR_WORKER_PREPARE_BUDGET"
	// DefaultPrepareBudgetDuration is the default prepare wall-clock budget.
	DefaultPrepareBudgetDuration = 2 * time.Minute
	// WorktreeRootEnv overrides where per-worker worktrees are created.
	WorktreeRootEnv = "FLEET_WORKER_WORKTREE_ROOT"
	// WorktreeMarker is the dir-name segment that identifies OUR worktrees, so an
	// auditor (and Reap's guardrail) recognizes them without any worker's
	// self-report. Matches tools/worker_worktree.py and worktree_doctor.py.
	WorktreeMarker = "trantor-worker-wt"
	// WorktreeDirEnv is the child-side env naming the worktree the worker runs in
	// (distinct from the FLEET_WORKER_WORKTREE enable switch the cmd/trantor gate reads,
	// so the switch is never overloaded as a path). The Python module reuses
	// FLEET_WORKER_WORKTREE as the path marker; the Go wiring keeps them separate.
	WorktreeDirEnv = "FLEET_WORKER_WORKTREE_DIR"
	// SharedGoCacheEnv opts workers into an operator-owned absolute Go build cache.
	// Empty or invalid values retain the default worktree-local cache.
	SharedGoCacheEnv = "TRANTOR_SHARED_GOCACHE"
	// LandReadbackEnv makes Land re-read trunk HEAD after a path-scoped commit and
	// confirm it actually carries the worker's intended paths — turning the silent
	// shared-index-race false-success (#3547) into an honest LAND_READBACK_MISMATCH
	// refusal. DEFAULT ON since #3619 (the concurrent-land soak proved the layer-2
	// isolated path race-free; this layer-1 honest refusal rides on by default too);
	// set it to 0/false/off to force the pre-#3619 byte-for-byte baseline as an escape.
	LandReadbackEnv = "TRANTOR_LAND_READBACK_VERIFY"
	// IsolatedLandEnv makes Land stage+commit through a THROWAWAY index (GIT_INDEX_FILE)
	// and move the branch with a compare-and-swap ref update, so a worker's change is
	// never in the SHARED index for a concurrent commit to sweep — the race-free layer-2
	// fix for #3547 (layer 1 is LandReadbackEnv's honest refusal). DEFAULT ON since #3619
	// (TestConcurrentLandSoakIsolatedIsRaceFree witnesses it clean under -race while the
	// baseline soak reproduces the sweep); on ANY hiccup (detached HEAD, apply conflict,
	// lost CAS, unresolved identity, git error) it FALLS BACK to the baseline shared path,
	// so it can only ever REDUCE race exposure, never do worse. Set 0/false/off to force
	// the shared-index baseline as an escape.
	IsolatedLandEnv = "TRANTOR_LAND_ISOLATED_INDEX"
	// IsolatedLandRetryEnv bounds how many compare-and-swap attempts landIsolated
	// makes before giving up and falling back to the baseline shared path (#3570).
	// A lost CAS (a peer landed in the gap) re-resolves HEAD, re-seeds the throwaway
	// index from the new base, re-applies the captured diff and re-attempts the CAS
	// instead of dropping straight into the racy shared-index fallback — the fallback
	// #3547 exists to avoid, which under contention would fire on nearly every land.
	// Unset/invalid/<1 → defaultIsolatedLandRetry attempts.
	IsolatedLandRetryEnv = "TRANTOR_LAND_ISOLATED_RETRY"
	// defaultIsolatedLandRetry is the total CAS attempts (first try + retries) when
	// IsolatedLandRetryEnv is unset. Small: each retry means a peer is actively
	// landing, and the baseline fallback below still exists as the final resort.
	defaultIsolatedLandRetry = 5
	// LandReadbackMismatchToken is the structured refusal token landReadbackVerify
	// stamps on Result.Reason when a path-scoped commit does not carry the worker's
	// intended paths (the #3547 shared-index sweep). Exported so the dispatch land
	// seam routes exactly this transient race class into a bounded re-land (#3613)
	// instead of matching free text.
	LandReadbackMismatchToken = "LAND_READBACK_MISMATCH"
	// ReapTimeoutExitCode is returned by BoundedGitRunner when the shared reap
	// deadline expires. It is intentionally distinct from ordinary git failures so
	// the CLI can emit a stable refusal instead of free-text diagnosis.
	ReapTimeoutExitCode = 124

	ReapCodeDirtyWorktreeRefused   = "DIRTY_WORKTREE_REFUSED"
	ReapCodeProofRefused           = "REAP_PROOF_REFUSED"
	ReapCodeVerifiedWorktreeReaped = "VERIFIED_WORKTREE_REAPED"
	ReapCodeTimeout                = "REAP_TIMEOUT"
	ReapCodeRemoved                = "WORKTREE_REAPED"
	ReapCodeReleased               = "WORKTREE_RELEASED"
	// ReapCodeContentProven is the read-only preview result: the source's tracked and
	// nonignored content is proven. It is not writer, lease or publication clearance.
	ReapCodeContentProven = "REAP_CONTENT_PROVEN"
	// ReapCodeUnanchoredTip refuses a source whose detached HEAD is reachable from no
	// durable owner ref. Its unique commits would be orphaned by release (clean or dirty).
	ReapCodeUnanchoredTip = "REAP_UNANCHORED_TIP"
	// ReapCodeInterruptedResidueReaped is the closed receipt for the exact-path
	// interrupted-reap recovery: a managed worker whose .git marker and Git
	// registration are gone but whose owner and pool sidecars remain, with a dead
	// owner and a released lease. The residue is archived-or-removed and its exact
	// sidecars cleared; every other state is refused and preserved.
	ReapCodeInterruptedResidueReaped = "INTERRUPTED_RESIDUE_REAPED"

	PrepareCodeOrphanTargetRefused = "ORPHAN_TARGET_REFUSED"
	RecoveryActionOrphanTarget     = "adjudicate ownership/liveness of orphan target before managed reap and retry"
	keyHashLen                     = 12
)

// GitRunner runs one `git` subcommand under root and returns (rc, stdout). It
// never raises: an exec failure is reported as a non-zero rc so every caller
// fails open. Injectable so the whole path is testable against a fake.
type GitRunner func(root string, args []string) (int, string)

// IsolationBackend materializes and releases a worker's private writable tree.
// Materialize must preserve git linkage so `git diff <baseSHA>` run in the
// returned path observes the worker's complete patch; Release must remove only
// that materialization. The seam exists so follow-on backends can attack the
// roughly 450 MB per-worker cost of detached git worktrees tracked by #3165.
type IsolationBackend interface {
	Materialize(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result
	Release(root, wtPath string, git GitRunner) Result
}

// ownedIsolationBackend lets a backend persist the exact owner as part of an
// atomic lease reservation before it touches a pooled path. Backends that do not
// implement it retain the original Materialize contract and are stamped afterward.
type ownedIsolationBackend interface {
	MaterializeOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result
}

type gitWorktree struct{}

var defaultIsolationBackend IsolationBackend = nativeIsolationBackend()

// IsolationBackends returns all registered implementations for conformance tests.
func IsolationBackends() []IsolationBackend {
	backends := []IsolationBackend{gitWorktree{}}
	if _, ok := nativeIsolationBackend().(blockClone); ok {
		backends = append(backends, newBlockCloneBackend())
	}
	return backends
}

// Result is the fail-open outcome of a git-touching op. OK is the one bit callers
// branch on; the rest carries evidence for the record/log.
type Result struct {
	OK        bool   `json:"ok"`
	Code      string `json:"code,omitempty"`
	Backend   string `json:"backend,omitempty"`
	Path      string `json:"path,omitempty"`
	BaseSHA   string `json:"base_sha,omitempty"`
	Reused    bool   `json:"reused,omitempty"`
	Applied   bool   `json:"applied,omitempty"`
	Committed bool   `json:"committed,omitempty"`
	// CommitSHA is the exact commit accepted by the isolated-index CAS. A
	// committed result without this value is not enough to attribute work to a
	// particular queued attempt under concurrent same-issue landings.
	CommitSHA      string `json:"commit_sha,omitempty"`
	Removed        bool   `json:"removed,omitempty"`
	Preserved      bool   `json:"preserved,omitempty"`
	Reason         string `json:"reason,omitempty"`
	Detail         string `json:"detail,omitempty"`
	RecoveryAction string `json:"recovery_action,omitempty"`
	// SupersededBy is populated only after the named commit is proven to be on
	// current trunk ancestry and byte-equivalent to the managed worktree.
	SupersededBy string `json:"superseded_by,omitempty"`
	// DroppedOutOfLane is the number of changed worktree paths outside the
	// caller-declared lease tree. Path-scoped land commits omit those paths;
	// surfacing the count makes that otherwise-silent loss observable (#4599).
	DroppedOutOfLane int                      `json:"dropped_out_of_lane,omitempty"`
	Disambiguation   *DisambiguationWitnesses `json:"disambiguation,omitempty"`
	RecoveryRef      string                   `json:"recovery_ref,omitempty"`
	RemoteRecovery   *RemoteReadback          `json:"remote_recovery,omitempty"`
	// SharedSync is the post-CAS refresh of the shared root checkout for the
	// landed paths; a non-synced status comes with LandResultLandedSyncIncomplete.
	SharedSync *SharedSyncReceipt `json:"shared_sync,omitempty"`
	Cost       *LandCostReceipt   `json:"cost,omitempty"`
	// SymptomVerdict is the closed fix(*) symptom-witness token: SYMPTOM_CONFIRMED,
	// a SYMPTOM_ABSTAIN_* advisory (the land proceeds), or the refusal subtype
	// under Code SYMPTOM_UNWITNESSED. Empty when no symptom witness ran.
	SymptomVerdict   string                 `json:"symptom_verdict,omitempty"`
	SparseMode       string                 `json:"sparse_mode,omitempty"`
	SparseCone       []string               `json:"sparse_cone,omitempty"`
	SymptomAdvisory  string                 `json:"symptom_advisory,omitempty"`
	SymptomWitness   string                 `json:"symptom_witness,omitempty"`
	WitnessSnapshots []WitnessSnapshotEvent `json:"witness_snapshots,omitempty"`
	// pooled is internal lifecycle evidence: unlike generic same-key reuse, this
	// Prepare exclusively reserved an idle member and may safely destroy it if the
	// post-materialization owner/state write fails.
	pooled bool
}

// VerifyHook is a build/adjudication witness run IN the isolated worktree before
// anything is applied to the trunk. It receives the worktree path and returns
// (ok, detail); a non-ok result refuses the land. Nil skips the witness (the
// caller's downstream `commit-audit` is then the only arm) — the dispatcher
// passes nil initially, exactly as the Python CLI's default `--verify off`.
type VerifyHook func(wtPath string) (ok bool, detail string)

func neutralCaptureArgs(args ...string) []string {
	nullDev := "/dev/null"
	if runtime.GOOS == "windows" {
		nullDev = "NUL"
	}
	out := make([]string, 0, 10+len(args))
	out = append(out,
		"-c", "core.fsmonitor=false",
		"-c", "core.hooksPath="+nullDev,
		"-c", "diff.external=",
		"-c", "core.pager=cat",
		"-c", "color.ui=false",
	)
	return append(out, args...)
}

func isScrubbedGitEnvKey(key string) bool {
	upper := strings.ToUpper(key)
	switch upper {
	case "GIT_DIR",
		"GIT_WORK_TREE",
		"GIT_INDEX_FILE",
		"GIT_COMMON_DIR",
		"GIT_OBJECT_DIRECTORY",
		"GIT_ALTERNATE_OBJECT_DIRECTORIES",
		"GIT_PREFIX",
		"GIT_CONFIG_PARAMETERS",
		"GIT_CONFIG_COUNT",
		"GIT_EXTERNAL_DIFF",
		"GIT_PAGER":
		return true
	}
	return strings.HasPrefix(upper, "GIT_CONFIG_KEY_") || strings.HasPrefix(upper, "GIT_CONFIG_VALUE_")
}

func scrubbedGitEnv(environ []string, overlay map[string]string) []string {
	overlayKeys := make(map[string]struct{}, len(overlay))
	for k := range overlay {
		overlayKeys[strings.ToUpper(k)] = struct{}{}
	}
	out := make([]string, 0, len(environ)+len(overlay))
	for _, kv := range environ {
		k, _, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if isScrubbedGitEnvKey(k) {
			continue
		}
		if _, overridden := overlayKeys[strings.ToUpper(k)]; overridden {
			continue
		}
		out = append(out, kv)
	}
	for k, v := range overlay {
		out = append(out, k+"="+v)
	}
	return out
}

// defaultGit shells `git` under root with the no-window flag on Windows, mirroring
// tools/worker_worktree.py._git. Never raises: an exec failure is rc 127.
func defaultGit(root string, args []string) (int, string) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	cmd.Env = scrubbedGitEnv(os.Environ(), nil)
	windowgate.ConfigureBackgroundCommand(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	if err != nil {
		out := stdout.String() + stderr.String()
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode(), out
		}
		return 127, out
	}
	// Successful git commands may still emit advisory warnings on stderr (for
	// example core.autocrlf conversion notices). Machine-readable callers consume
	// stdout as names, SHAs, or patches, so mixing those warnings into success data
	// can corrupt a patch and invent paths. Preserve stderr only on failure.
	return 0, stdout.String()
}

// BoundedGitRunner binds every git subprocess to one caller-owned deadline. The
// shared context makes the whole checked reap bounded rather than granting each
// probe a fresh timeout. WaitDelay also closes inherited pipes after cancellation,
// so a stuck helper grandchild cannot keep CombinedOutput waiting indefinitely.
func BoundedGitRunner(ctx context.Context) GitRunner {
	return func(root string, args []string) (int, string) {
		if err := ctx.Err(); err != nil {
			return ReapTimeoutExitCode, err.Error()
		}
		cmd := exec.CommandContext(ctx, "git", args...)
		cmd.Dir = root
		cmd.Env = scrubbedGitEnv(os.Environ(), nil)
		cmd.WaitDelay = 100 * time.Millisecond
		windowgate.ConfigureBackgroundCommand(cmd)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err := cmd.Run()
		if ctx.Err() != nil {
			return ReapTimeoutExitCode, ctx.Err().Error()
		}
		if err != nil {
			out := stdout.String() + stderr.String()
			if ee, ok := err.(*exec.ExitError); ok {
				return ee.ExitCode(), out
			}
			return 127, out
		}
		return 0, stdout.String()
	}
}

func run(git GitRunner, root string, args []string) (int, string) {
	if git == nil {
		git = defaultGit
	}
	return git(root, args)
}

// GitEnvRunner is a GitRunner that also overlays environment variables. Only the
// opt-in isolated-index land path needs it — to set GIT_INDEX_FILE so staging lands
// in a throwaway index instead of the shared one. Kept as a separate type so every
// existing caller and the entire default land path stay byte-for-byte untouched.
type GitEnvRunner func(root string, env map[string]string, args []string) (int, string)

// defaultGitEnv is defaultGit plus KEY=VALUE overlays on the inherited environment.
func defaultGitEnv(root string, env map[string]string, args []string) (int, string) {
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	cmd.Env = scrubbedGitEnv(os.Environ(), env)
	windowgate.ConfigureBackgroundCommand(cmd)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	if err != nil {
		out := stdout.String() + stderr.String()
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode(), out
		}
		return 127, out
	}
	return 0, stdout.String()
}

func runEnv(genv GitEnvRunner, root string, env map[string]string, args []string) (int, string) {
	if genv == nil {
		genv = defaultGitEnv
	}
	return genv(root, env, args)
}

// isolatedGitEnv is the env-aware runner Land's opt-in layer-2 path uses. A package
// seam (not a Land parameter) so the exported Land signature and all its dispatch
// callers stay unchanged; tests swap it to drive the isolated path against a fake.
var isolatedGitEnv GitEnvRunner = defaultGitEnv

// --------------------------------------------------------------------------- //
// PURE planners — path / name / env composition. Unit-tested without git.
// --------------------------------------------------------------------------- //

// safeKey hashes an arbitrary worker key (issue number, wave id, pid) to a flat
// path-safe token, so a hostile/odd key ("/", "\\", "..") can never escape the
// worktree root or collide a sibling.
func safeKey(key string) string {
	if key == "" {
		key = "worker"
	}
	sum := sha1.Sum([]byte(key))
	return hex.EncodeToString(sum[:])[:keyHashLen]
}

// DirName is the flat directory name for one worker's worktree:
// <marker>-<lane>-<hashed-key>. lane is sanitized to [A-Za-z0-9_.-]; the key is
// hashed, so the result is always one safe path segment.
func DirName(lane, key string) string {
	if lane == "" {
		lane = "lane"
	}
	var b strings.Builder
	for _, c := range lane {
		if (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' {
			b.WriteRune(c)
		} else {
			b.WriteRune('-')
		}
	}
	safeLane := b.String()
	if safeLane == "" {
		safeLane = "lane"
	}
	return WorktreeMarker + "-" + safeLane + "-" + safeKey(key)
}

// DefaultRoot is the parent dir under which per-worker worktrees are created.
func DefaultRoot() string {
	return defaultRootForOS(runtime.GOOS, os.Getenv, os.TempDir)
}

func defaultRootForOS(goos string, getenv func(string) string, tempDir func() string) string {
	if override := strings.TrimSpace(getenv(WorktreeRootEnv)); override != "" {
		return override
	}
	if override := strings.TrimSpace(getenv("TRANTOR_WORKER_WORKTREE_ROOT")); override != "" {
		return override
	}
	if goos != "windows" {
		if xdg := strings.TrimSpace(getenv("XDG_CACHE_HOME")); xdg != "" {
			return filepath.Join(xdg, "trantor-wt")
		}
		if home := strings.TrimSpace(getenv("HOME")); home != "" {
			return filepath.Join(home, ".cache", "trantor-wt")
		}
		return filepath.Join(tempDir(), "Fleet", "worker-worktrees")
	}
	base := ""
	if v := getenv("LOCALAPPDATA"); v != "" {
		base = v
	}
	if base == "" {
		base = tempDir()
	}
	return filepath.Join(base, "Fleet", "worker-worktrees")
}

// Path is the absolute path one worker's isolated worktree will live at. An empty
// root uses DefaultRoot().
func Path(lane, key, root string) string {
	if root == "" {
		root = DefaultRoot()
	}
	return filepath.Join(root, DirName(lane, key))
}

// WorktreeEnv layers the managed worker's build environment over base without
// mutating it. The cache is worktree-local unless SharedGoCacheEnv selects an
// absolute path. Temporary files and workspace identity always remain private.
func WorktreeEnv(base map[string]string, wtDir string) map[string]string {
	env := make(map[string]string, len(base)+4)
	for k, v := range base {
		env[k] = v
	}
	env["DISPATCH_WORKSPACE"] = wtDir
	env[WorktreeDirEnv] = wtDir
	env["GOCACHE"] = filepath.Join(wtDir, ".gocache")
	// A caller's explicit key wins even when empty or invalid: it can disable an
	// ambient opt-in without inheriting a different shared directory by accident.
	sharedCache, explicit := base[SharedGoCacheEnv]
	if !explicit {
		sharedCache = os.Getenv(SharedGoCacheEnv)
	}
	sharedCache = strings.TrimSpace(sharedCache)
	if filepath.IsAbs(sharedCache) && !strings.ContainsRune(sharedCache, '\x00') {
		env["GOCACHE"] = sharedCache
	}
	env["GOTMPDIR"] = filepath.Join(wtDir, ".gotmp")
	// Each worker worktree is a fresh directory, so without -trimpath its
	// compiles land under action IDs no other worktree can reuse.
	lookup := func(key string) (string, bool) {
		if v, ok := base[key]; ok {
			return v, true
		}
		return os.LookupEnv(key)
	}
	inherited, _ := lookup("GOFLAGS")
	if flags := goenv.GoFlags(inherited, lookup); flags != inherited {
		env["GOFLAGS"] = flags
	}
	return env
}

// EnsureBuildDirs recreates the Go build directories selected for a managed
// worktree and returns the matching child environment. An opted-in external
// cache remains operator-owned. Reapers or disk maintenance may remove a
// selected directory while the source worktree remains valid, so callers must
// run this immediately before invoking Go rather than relying on prepare-time
// state. The worktree itself must already exist: refusing to recreate it keeps
// a reaped checkout from being resurrected as an empty directory.
func EnsureBuildDirs(wtDir string) (map[string]string, error) {
	info, err := os.Stat(wtDir)
	if err != nil {
		return nil, fmt.Errorf("stat managed worktree %q: %w", wtDir, err)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("managed worktree %q is not a directory", wtDir)
	}

	env := WorktreeEnv(nil, wtDir)
	for _, name := range []string{"GOCACHE", "GOTMPDIR"} {
		path := env[name]
		if err := os.MkdirAll(path, 0o755); err != nil {
			return nil, fmt.Errorf("create %s directory %q: %w", name, path, err)
		}
	}
	return env, nil
}

// parseWorktreePaths extracts the worktree paths from `git worktree list
// --porcelain` output — the pure half of the tracked-check and enumeration.
func parseWorktreePaths(porcelain string) []string {
	var out []string
	for _, line := range strings.Split(porcelain, "\n") {
		if strings.HasPrefix(line, "worktree ") {
			out = append(out, strings.TrimSpace(line[len("worktree "):]))
		}
	}
	return out
}

// IsWorkerWorktree is true when path is one of OUR per-worker worktrees (its
// basename carries the marker), so Reap only ever removes our worktrees and an
// auditor can enumerate the live wave without trusting a self-report.
func IsWorkerWorktree(path string) bool {
	name := filepath.Base(filepath.Clean(path))
	return name == WorktreeMarker || strings.HasPrefix(name, WorktreeMarker+"-")
}

func samePath(a, b string) bool {
	return strings.EqualFold(canonicalComparisonPath(a), canonicalComparisonPath(b))
}

func canonicalComparisonPath(path string) string {
	clean := filepath.Clean(path)
	if resolved, err := filepath.EvalSymlinks(clean); err == nil {
		return filepath.Clean(resolved)
	}
	return clean
}

// --------------------------------------------------------------------------- //
// Git-touching create / reap / land — fail-open, injectable git runner.
// --------------------------------------------------------------------------- //

// TrunkHeadSHA is the current trunk HEAD sha to pin a detached worktree to, or ""
// on any git error (caller fails open: no worktree, worker runs in the shared
// trunk exactly as before).
func TrunkHeadSHA(root string, git GitRunner) string {
	rc, out := run(git, root, []string{"rev-parse", "HEAD"})
	sha := strings.TrimSpace(out)
	if rc == 0 && sha != "" {
		return sha
	}
	return ""
}

// Count enumerates the live per-worker worktrees from `git worktree list` — the
// direct check of the done-condition, read from git not a self-report.
func Count(root string, git GitRunner) (int, []string) {
	rc, out := run(git, root, []string{"worktree", "list", "--porcelain"})
	if rc != 0 {
		return 0, nil
	}
	var ours []string
	for _, p := range parseWorktreePaths(out) {
		if IsWorkerWorktree(p) {
			ours = append(ours, p)
		}
	}
	return len(ours), ours
}

// tail clamps a git/gh transcript to its last n bytes for a Result.Detail field —
// the diagnosis is at the END of a failing command's output. strmatch.Tail owns the
// one definition; `trantor release status` carried a byte-identical private copy.
func tail(s string, n int) string { return strmatch.Tail(s, n) }

// LandOptions holds optional configuration for worker landing, including pathspec fencing.
type LandOptions struct {
	LeasedGlobs []string `json:"leased_globs,omitempty"`
}

// WithLandOptions configures Land with structured LandOptions.
func WithLandOptions(opts LandOptions) LandOption {
	return WithLeasedGlobs(opts.LeasedGlobs)
}

// LandChecked executes Land with pre-land audits and pathspec fencing.
func LandChecked(root, wtPath, baseSHA, commitMsgFile string, paths []string, verify VerifyHook, git GitRunner, opts ...LandOption) Result {
	return Land(root, wtPath, baseSHA, commitMsgFile, paths, verify, git, opts...)
}
