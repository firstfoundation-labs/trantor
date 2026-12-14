package workerworktree

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/worktreeprune"
)

// Prepare creates ONE worker's isolated, DETACHED worktree at baseSHA (or trunk
// HEAD when baseSHA is empty). On OK the worker should run with cwd = Result.Path
// and the env from WorktreeEnv; on failure the dispatcher FAILS OPEN — runs the
// worker in the shared trunk exactly as before, so a worktree-layer fault never
// wedges a spawn. Detached on purpose: pinned to a SHA, never a branch, so git
// does not refuse it and it can never trip OFF_TRUNK. Idempotent: a target path
// already tracked as this worktree is reported Reused rather than re-added.
//
// With the warm pool on (PoolCapEnv, a small default; 0 disables) a miss on that same-key reuse
// falls to a POOL lease first: an idle worktree of this lane, re-pointed at base, also
// reported Reused — so a NEW worker can inherit a materialized tree, which the same-key
// check alone never allowed (#3572). Result.Path is authoritative; a leased member does
// NOT sit at Path(lane, key, wtRoot).
func Prepare(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, defaultIsolationBackend, defaultOwnerStamp(lane))
}

// PrepareOwned is Prepare with an explicit owner stamp. Dispatch/CLI seams that know
// the exact lease identity use this form; older callers retain Prepare's conservative
// coarse-lane stamp.
func PrepareOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, defaultIsolationBackend, owner)
}

// DefaultPrepareBudget returns the configured prepare budget from
// TRANTOR_WORKER_PREPARE_BUDGET when valid and positive, else DefaultPrepareBudgetDuration.
func DefaultPrepareBudget() time.Duration {
	if raw := strings.TrimSpace(os.Getenv(PrepareBudgetEnv)); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			return d
		}
	}
	return DefaultPrepareBudgetDuration
}

// PrepareOwnedBounded is the launch-facing prepare path. One total budget bounds
// materialization and readiness checks, and metadata is withheld until the detached
// checkout is proven complete and clean.
func PrepareOwnedBounded(root, lane, key, baseSHA, wtRoot string, owner OwnerStamp, budget time.Duration) Result {
	if budget <= 0 {
		budget = DefaultPrepareBudget()
	}
	ctx, cancel := context.WithTimeout(context.Background(), budget)
	defer cancel()
	git := BoundedGitRunner(ctx)
	base := strings.TrimSpace(baseSHA)
	revision := "HEAD"
	if base != "" {
		revision = base + "^{commit}"
	}
	rc, out := run(git, root, []string{"rev-parse", revision})
	if rc == ReapTimeoutExitCode || ctx.Err() != nil {
		return prepareTimeoutResult(Path(lane, key, wtRoot), baseSHA, "resolving base", budget, ctx.Err())
	}
	if rc == 0 {
		base = strings.TrimSpace(out)
	}
	res := prepareOwnedLocked(ctx, root, lane, key, base, wtRoot, git, defaultIsolationBackend, owner, true)
	if ctx.Err() != nil && !res.OK && res.Code != PrepareCodeBusy {
		out := prepareTimeoutResult(res.Path, base, "materialization/readiness", budget, ctx.Err())
		out.Reused = res.Reused
		out.Preserved = res.Reused
		return out
	}
	return res
}

func prepareTimeoutResult(path, base, phase string, budget time.Duration, err error) Result {
	detail := "prepare deadline exceeded"
	if err != nil {
		detail = err.Error()
	}
	reason := "worker worktree prepare timed out during " + phase
	if budget > 0 {
		reason += " after " + budget.String()
	}
	reason += " - no ready receipt emitted"
	return Result{OK: false, Code: "PREPARE_TIMEOUT", Path: path, BaseSHA: base,
		Reason: reason,
		Detail: detail}
}

// PrepareWithBackend is the injectable form of Prepare.
func PrepareWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend) Result {
	return PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, backend, defaultOwnerStamp(lane))
}

// PrepareOwnedWithBackend combines the backend seam with an explicit owner stamp.
func PrepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp) Result {
	return prepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot, git, backend, owner, false)
}

func prepareOwnedWithBackend(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareOwnedLocked(nil, root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady)
}

// prepareOwnedLocked runs one prepare attempt while holding its target lock
// (prepare_lock.go). ctx is a bounded prepare's budget, nil when unbounded: it
// caps the lock wait and, once spent, lets the attempt remove a partial tree it
// created itself. That removal happens before the lock is released, so it can
// never delete a tree a later attempt has adopted.
func prepareOwnedLocked(ctx context.Context, root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareOwnedLockedWithOptions(ctx, root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, PrepareOptions{})
}

func prepareOwnedLockedWithOptions(ctx context.Context, root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool, opts PrepareOptions) Result {
	opts = resolvePrepareOptions(root, opts)
	target := Path(lane, key, wtRoot)
	if err := runPrepareCleanup(ctx, root, wtRoot, git); err != nil {
		return prepareTimeoutResult(target, baseSHA, "cleanup", 0, err)
	}
	opportunisticBirthReap(ctx, root, target, git)
	if backend == nil {
		backend = defaultIsolationBackend
	}
	owner = normalizeOwnerStamp(owner)
	wait := prepareLockWait()
	if ctx != nil {
		if deadline, ok := ctx.Deadline(); ok {
			wait = time.Until(deadline)
		}
	}
	var res Result
	lockErr := withPrepareTargetLock(target, wait, func() {
		res = prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, opts)
		if ctx != nil && !res.OK && res.Path != "" && !res.Reused && !res.Preserved &&
			(res.Code == "PREPARE_TIMEOUT" || ctx.Err() != nil) {
			// The bounded runner is spent; give removal of this attempt's own
			// partial tree a fresh budget.
			cleanupPartialPrepareBounded(root, res.Path)
			if _, statErr := os.Stat(res.Path); statErr == nil {
				writePartialPrepareMarker(res.Path, owner)
			}
		}
	})
	if lockErr == nil {
		return res
	}
	out := Result{OK: false, Code: PrepareCodeBusy, Path: target, BaseSHA: baseSHA, Preserved: true,
		Reason: "another prepare attempt holds this worker worktree target - nothing was touched; retry after it reports",
		Detail: lockErr.Error()}
	if !errors.Is(lockErr, errPrepareTargetBusy) {
		out.Code = ""
		out.Reason = "could not take the worker worktree prepare lock - fail open"
	}
	return out
}

// prepareTarget is one attempt's materialize → verify → stamp sequence. The
// caller holds the target lock.
func prepareTarget(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool) Result {
	return prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot, git, backend, owner, verifyReady, PrepareOptions{})
}

func prepareTargetWithOptions(root, lane, key, baseSHA, wtRoot string, git GitRunner, backend IsolationBackend, owner OwnerStamp, verifyReady bool, opts PrepareOptions) Result {
	opts = resolvePrepareOptions(root, opts)
	var res Result
	if opts.sparseEnabled() && isGitWorktreeBackend(backend) {
		res = gitWorktree{}.materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot, git, owner, opts)
	} else if owned, ok := backend.(ownedIsolationBackend); ok {
		res = owned.MaterializeOwned(root, lane, key, baseSHA, wtRoot, git, owner)
	} else {
		res = backend.Materialize(root, lane, key, baseSHA, wtRoot, git)
	}
	if !res.OK || res.Path == "" {
		if verifyReady && res.Path != "" && res.Code == "PREPARE_TIMEOUT" {
			if !res.Reused && !isGitWorktreeBackend(backend) {
				cleanupPartialPrepare(root, res.Path, git)
			}
			out := prepareTimeoutResult(res.Path, res.BaseSHA, "materialization", 0, fmt.Errorf("%s", res.Detail))
			out.Reused = res.Reused
			out.Preserved = res.Reused
			return out
		}
		return res
	}
	if verifyReady {
		if ready := verifyPreparedWorktreeWithOptions(res, git, opts); !ready.OK {
			if !res.Reused {
				cleanupPartialPrepare(root, res.Path, git)
			}
			return ready
		}
	}
	metadataErr := writeOwnerStamp(res.Path, owner)
	if metadataErr == nil {
		sessionID := owner.LeaseID
		if sessionID == "" {
			sessionID = strings.TrimSpace(os.Getenv("TRANTOR_SESSION_ID"))
		}
		if sessionID == "" {
			sessionID = lane + "-" + key
		}
		lease := WorkerLease{
			PID:         owner.PID,
			SessionID:   sessionID,
			CreatedAt:   owner.CreatedAt,
			HeartbeatTS: time.Now().UTC(),
		}
		if leaseErr := WriteWorkerLease(res.Path, lease); leaseErr != nil {
			metadataErr = leaseErr
		} else {
			ensureGitExclude(root, WorkerLeaseFileName)
		}
	}
	if metadataErr == nil && PoolCap() > 0 && isGitWorktreeBackend(backend) {
		metadataErr = recordPoolLease(res.Path, lane, owner)
	}
	if metadataErr != nil {
		// A newly-materialized worktree without its owner stamp is invisible to the
		// owner-dead GC, and a pooled tree without its leased state can be handed to a
		// second worker. Clean new or exclusively-reserved pool members at the source.
		// A generic same-key reuse may still carry live WIP, so fail toward keeping it.
		cleanupDetail := ""
		if !res.Reused || res.pooled {
			var cleanup Result
			if isGitWorktreeBackend(backend) {
				cleanup = ForceReap(root, res.Path, git)
			} else {
				cleanup = backend.Release(root, res.Path, git)
			}
			if !cleanup.Removed {
				cleanupDetail = "; cleanup failed: " + cleanup.Reason + " " + cleanup.Detail
			}
		}
		res.OK = false
		res.Reason = "could not persist worktree owner/pool metadata — fail open"
		res.Detail = metadataErr.Error() + cleanupDetail
		return res
	}
	if opts.sparseEnabled() {
		res.SparseMode = resolveSparseMode(opts)
		if len(opts.SparseCone) > 0 {
			res.SparseCone = append([]string(nil), opts.SparseCone...)
		}
	}
	if res.Reused && !res.pooled && isGitWorktreeBackend(backend) {
		return confirmReusedWorktree(root, res, git)
	}
	return res
}

// confirmReusedWorktree re-reads a same-key reuse after it was stamped, so a
// receipt never names a tree that a deleter outside the target lock (an orphaned
// git child of a killed command, a manual reap) removed while prepare ran.
func confirmReusedWorktree(root string, res Result, git GitRunner) Result {
	live, listOK := liveWorktreeRegistration(root, res.Path, git)
	if live {
		return res
	}
	out := Result{OK: false, Path: res.Path, BaseSHA: res.BaseSHA, Reused: true}
	if !listOK {
		out.Code = "PREPARE_NOT_READY"
		out.Preserved = true
		out.Reason = "reused worker worktree registration could not be read back - no ready receipt emitted"
		return out
	}
	out.Code = PrepareCodeReuseLost
	out.Reason = "reused worker worktree lost its checkout or git registration during prepare - no ready receipt emitted"
	out.Preserved = discardReuseMetadata(res.Path)
	return out
}

// discardReuseMetadata withdraws the lease, owner and pool records written for a
// reuse that could not be confirmed. WriteWorkerLease re-creates a vanished
// directory to hold lease.json, so a directory left empty is removed as well; any
// other remaining content is kept for orphan adjudication.
func discardReuseMetadata(wtPath string) (preserved bool) {
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName))
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName+".tmp"))
	removeOwnerStamp(wtPath)
	removePoolMemberState(wtPath)
	_ = os.Remove(wtPath)
	_, err := os.Stat(wtPath)
	return err == nil
}

func verifyPreparedWorktree(res Result, git GitRunner) Result {
	return verifyPreparedWorktreeWithOptions(res, git, PrepareOptions{})
}

// verifyPreparedWorktreeWithOptions fails closed. Beyond HEAD, clean status and
// the index lock, it requires a non-empty index that matches HEAD's tracked
// entry count, a materialized go.mod when HEAD tracks one, and every tracked
// entry under a sparse-cone directory to be materialized. Git reports a
// zero-entry or half-written index as clean, which is how a broken tree once
// verified ready.
func verifyPreparedWorktreeWithOptions(res Result, git GitRunner, opts PrepareOptions) Result {
	fail := func(code, reason, detail string) Result {
		return Result{OK: false, Code: code, Path: res.Path, BaseSHA: res.BaseSHA,
			Reused: res.Reused, Preserved: res.Reused,
			Reason: reason + " - no ready receipt emitted", Detail: detail}
	}
	if fi, err := os.Stat(res.Path); err != nil || !fi.IsDir() {
		return fail(PrepareCodeIncomplete, "worker worktree directory is missing after prepare", errString(err))
	}
	rc, out := run(git, res.Path, []string{"rev-parse", "HEAD"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during HEAD verification", tail(out, 500))
	}
	if rc != 0 || strings.TrimSpace(out) != strings.TrimSpace(res.BaseSHA) {
		return fail("PREPARE_NOT_READY", "worker worktree HEAD does not match requested base", tail(out, 500))
	}
	rc, out = run(git, res.Path, []string{"status", "--porcelain"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during clean-index verification", tail(out, 500))
	}
	if rc != 0 || strings.TrimSpace(out) != "" {
		return fail("PREPARE_NOT_READY", "worker worktree index or checkout is not clean", tail(out, 500))
	}
	rc, gitDir := run(git, res.Path, []string{"rev-parse", "--git-dir"})
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "worker worktree git directory could not be resolved", tail(gitDir, 500))
	}
	gitDir = strings.TrimSpace(gitDir)
	if !filepath.IsAbs(gitDir) {
		gitDir = filepath.Join(res.Path, gitDir)
	}
	lock := filepath.Join(gitDir, "index.lock")
	var lockErr error
	if _, lockErr = os.Stat(lock); lockErr == nil || !os.IsNotExist(lockErr) {
		for attempt := 0; attempt < 5; attempt++ {
			time.Sleep(50 * time.Millisecond)
			if _, lockErr = os.Stat(lock); os.IsNotExist(lockErr) {
				break
			}
		}
	}
	if lockErr == nil {
		return fail("PREPARE_NOT_READY", "worker worktree index lock is still present", lock)
	} else if !os.IsNotExist(lockErr) {
		return fail("PREPARE_NOT_READY", "worker worktree index lock state is unknown", lockErr.Error())
	}
	// Completeness: one `ls-files -t` read gives every index entry and its
	// skip-worktree tag (S = intentionally not materialized by sparse checkout).
	rc, listing := run(git, res.Path, []string{"ls-files", "-t"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out during index completeness verification", tail(listing, 500))
	}
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "worker worktree index could not be listed", tail(listing, 500))
	}
	tags := map[string]byte{}
	for _, line := range strings.Split(listing, "\n") {
		line = strings.TrimRight(line, "\r")
		if len(line) < 3 {
			continue
		}
		tags[line[2:]] = line[0]
	}
	if len(tags) == 0 {
		return fail(PrepareCodeIncomplete, "index tracks 0 entries; tracked-entry count must be greater than 0", "")
	}
	rc, treeListing := run(git, res.Path, []string{"ls-tree", "-r", "--name-only", "HEAD"})
	if rc == ReapTimeoutExitCode {
		return fail("PREPARE_TIMEOUT", "worker worktree prepare timed out listing HEAD for completeness", tail(treeListing, 500))
	}
	if rc != 0 {
		return fail("PREPARE_NOT_READY", "HEAD tree could not be listed for completeness", tail(treeListing, 500))
	}
	var treePaths []string
	for _, line := range strings.Split(treeListing, "\n") {
		if p := strings.TrimRight(line, "\r"); p != "" {
			treePaths = append(treePaths, p)
		}
	}
	if len(tags) != len(treePaths) {
		return fail(PrepareCodeIncomplete,
			fmt.Sprintf("index tracks %d entries but HEAD tracks %d - incomplete checkout", len(tags), len(treePaths)), "")
	}
	headHasGoMod := false
	for _, p := range treePaths {
		if p == "go.mod" {
			headHasGoMod = true
			break
		}
	}
	if headHasGoMod {
		if _, err := os.Stat(filepath.Join(res.Path, "go.mod")); err != nil {
			return fail(PrepareCodeIncomplete, "go.mod is tracked at HEAD but not materialized in the worktree", errString(err))
		}
	}
	for _, dir := range opts.SparseCone {
		d := strings.Trim(strings.TrimSpace(dir), "/")
		if d == "" {
			continue
		}
		prefix := d + "/"
		tracked, materialized := false, false
		for p, tag := range tags {
			if strings.HasPrefix(p, prefix) {
				tracked = true
				if tag != 'S' {
					materialized = true
				}
			}
		}
		if !tracked {
			continue
		}
		if fi, err := os.Stat(filepath.Join(res.Path, filepath.FromSlash(d))); err != nil || !fi.IsDir() || !materialized {
			return fail(PrepareCodeIncomplete, "sparse-cone path "+d+" is tracked at HEAD but not materialized", errString(err))
		}
	}
	res.OK = true
	return res
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// cleanupPartialPrepare names only the path derived for this prepare attempt.
// It never scans or reaps neighboring worker trees.
func cleanupPartialPrepareBounded(root, path string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cleanupPartialPrepare(root, path, BoundedGitRunner(ctx))
}

func cleanupPartialPrepare(root, path string, git GitRunner) {
	if path == "" || !IsWorkerWorktree(path) {
		return
	}
	common := commonGitDirFor(root)
	_, _ = worktreeprune.UnlockInitializingForWorktree(common, path)
	unlockDeadInitializingWorktree(path)
	_, _ = run(git, root, []string{"worktree", "remove", "--force", path})
	if _, err := os.Stat(path); err == nil {
		_ = safeRemoveAll(path)
	}
	// Never broad-prune while an unverifiable foreign-platform registration is
	// present: it could remove that registration's shared admin dir (#11813).
	if !hasForeignPlatformRegistration(common) {
		_, _ = run(git, root, []string{"worktree", "prune"})
	} else if _, err := os.Stat(path); os.IsNotExist(err) {
		_, _ = worktreeprune.CleanupOwn(root, path)
	}
}

func partialPrepareMarkerPath(wtPath string) string {
	return OwnerStampPath(wtPath) + ".partial"
}

func writePartialPrepareMarker(wtPath string, owner OwnerStamp) {
	if wtPath == "" || !IsWorkerWorktree(wtPath) {
		return
	}
	p := partialPrepareMarkerPath(wtPath)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return
	}
	b, err := json.Marshal(normalizeOwnerStamp(owner))
	if err != nil {
		return
	}
	_ = os.WriteFile(p, append(b, '\n'), 0o600)
}

func isOwnedTimedOutPartial(wtPath string, owner OwnerStamp) bool {
	if wtPath == "" || !IsWorkerWorktree(wtPath) {
		return false
	}
	b, err := os.ReadFile(partialPrepareMarkerPath(wtPath))
	if err != nil {
		return false
	}
	var marked OwnerStamp
	if err := json.Unmarshal(b, &marked); err != nil {
		return false
	}
	norm := normalizeOwnerStamp(owner)
	if norm.LeaseID != "" && marked.LeaseID != "" {
		return norm.LeaseID == marked.LeaseID
	}
	return norm.PID > 0 && marked.PID == norm.PID
}

func isGitWorktreeBackend(backend IsolationBackend) bool {
	switch backend.(type) {
	case gitWorktree, *gitWorktree, blockClone, *blockClone:
		return true
	default:
		return false
	}
}

func (gitWorktree) Materialize(root, lane, key, baseSHA, wtRoot string, git GitRunner) Result {
	return gitWorktree{}.MaterializeOwned(root, lane, key, baseSHA, wtRoot, git, defaultOwnerStamp(lane))
}

func (gitWorktree) MaterializeOwned(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp) Result {
	return gitWorktree{}.materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot, git, owner, PrepareOptions{})
}

func (gitWorktree) materializeOwnedWithOptions(root, lane, key, baseSHA, wtRoot string, git GitRunner, owner OwnerStamp, opts PrepareOptions) Result {
	base := baseSHA
	if base == "" {
		base = TrunkHeadSHA(root, git)
	}
	if base == "" {
		return Result{OK: false, Reason: "could not resolve trunk HEAD (git error) — fail open"}
	}
	wt := Path(lane, key, wtRoot)
	if _, err := os.Stat(wt); err == nil {
		// Already prepared (a retry / re-dispatch). Reuse only if git still tracks
		// it as a live checkout, rather than erroring on `worktree add` over an
		// existing dir. A listed-but-prunable registration is a gutted tree, not a
		// reusable one.
		if live, _ := liveWorktreeRegistration(root, wt, git); live {
			if PoolCap() > 0 {
				// An idle member at the same derived path is a NEW lease, not
				// the historical retry case: reserve and sanitize it first.
				if meta, err := readPoolMember(wt); err == nil && meta.State == poolStateIdle {
					if res, ok := leaseSpecificPooled(root, wt, base, git, owner); ok {
						return res
					}
					return Result{OK: false, Path: wt, BaseSHA: base,
						Reason: "same-key idle pool member could not be leased — fail open"}
				}
			}
			return Result{OK: true, Path: wt, BaseSHA: base, Reused: true}
		}
		if isOwnedTimedOutPartial(wt, owner) {
			ForceReap(root, wt, git)
			_ = safeRemoveAll(wt)
			_ = os.Remove(partialPrepareMarkerPath(wt))
		} else {
			return Result{
				OK:             false,
				Code:           PrepareCodeOrphanTargetRefused,
				Path:           wt,
				BaseSHA:        base,
				Preserved:      true,
				Reason:         "orphan target refused: target exists on disk but is not registered in git worktree list",
				Detail:         "managed ownership/liveness adjudication required before reap and retry; common git state preserved without mutation",
				RecoveryAction: RecoveryActionOrphanTarget,
			}
		}
	}
	// #3572 warm pool: hand this worker an ALREADY-materialized idle worktree of its
	// lane (a fast reset to the new base) instead of paying `worktree add`'s full
	// checkout. Runs AFTER the same-lane+key reuse check above, which is the cheaper
	// hit, and falls straight through to the create path below on any miss. Setting
	// PoolCapEnv=0 preserves the old create path without pool state or reset/clean.
	if k := PoolCap(); k > 0 {
		if res, ok := leasePooled(root, lane, base, wtRoot, git, owner); ok {
			return res
		}
	}
	if err := os.MkdirAll(filepath.Dir(wt), 0o755); err != nil {
		return Result{OK: false, Path: wt, BaseSHA: base,
			Reason: "could not create worktree root: " + err.Error() + " — fail open"}
	}
	if opts.sparseEnabled() {
		rc, out := run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
		if rc != 0 && isIndexFailure(out) {
			for attempt := 0; attempt < 3; attempt++ {
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				time.Sleep(time.Duration(50+rand.Intn(51)) * time.Millisecond)
				rc, out = run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
				if rc == 0 || !isIndexFailure(out) {
					break
				}
			}
		}
		if rc == 0 {
			// No silent full-tree fallback: a failed sparse checkout used to run
			// `checkout --force` + `reset --hard` under the same budget, which both
			// stalled the prepare and could leave a half-written tree. Fail typed,
			// and remove the partial tree this attempt created.
			if code, detail := applySparseCheckout(wt, root, base, git, opts); code != "" {
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
					Reason: "sparse checkout could not be applied - no full-tree fallback; pass --no-sparse to prepare an explicit full checkout",
					Detail: tail(detail, 500)}
			}
			return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
		}
		ForceReap(root, wt, git)
		_ = os.RemoveAll(wt)
		code := ""
		if rc == ReapTimeoutExitCode {
			code = "PREPARE_TIMEOUT"
		}
		return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
			Reason: "git worktree add (--no-checkout) failed - fail open", Detail: tail(out, 500)}
	}
	rc, out := run(git, root, []string{"-c", "core.longpaths=true", "-c", "core.eol=lf", "-c", "core.autocrlf=false", "worktree", "add", "--detach", wt, base})
	if rc != 0 && isIndexFailure(out) {
		for attempt := 0; attempt < 3; attempt++ {
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			time.Sleep(time.Duration(50+rand.Intn(51)) * time.Millisecond)
			rc, out = run(git, root, []string{"-c", "core.longpaths=true", "-c", "core.eol=lf", "-c", "core.autocrlf=false", "worktree", "add", "--detach", wt, base})
			if rc == 0 || !isIndexFailure(out) {
				break
			}
		}
	}
	if rc != 0 {
		if isIndexFailure(out) {
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			rc2, out2 := run(git, root, []string{"-c", "core.longpaths=true", "worktree", "add", "--detach", "--no-checkout", wt, base})
			if rc2 == 0 {
				pinWorktreeLFCheckout(git, root, wt)
				rc3, out3 := run(git, wt, []string{"-c", "core.longpaths=true", "checkout", "--force", base})
				rc4, out4 := run(git, wt, []string{"-c", "core.longpaths=true", "reset", "--hard", base})
				if rc3 == 0 && rc4 == 0 {
					return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
				}
				ForceReap(root, wt, git)
				_ = os.RemoveAll(wt)
				code := ""
				if rc3 == ReapTimeoutExitCode || rc4 == ReapTimeoutExitCode {
					code = "PREPARE_TIMEOUT"
				}
				detail := out3
				if out4 != "" {
					if detail != "" {
						detail += "\n"
					}
					detail += out4
				}
				return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
					Reason: "git checkout/reset failed after decoupled worktree add - fail open",
					Detail: tail(detail, 500)}
			}
			ForceReap(root, wt, git)
			_ = os.RemoveAll(wt)
			code := ""
			if rc2 == ReapTimeoutExitCode {
				code = "PREPARE_TIMEOUT"
			}
			return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
				Reason: "git worktree add (--no-checkout) failed - fail open", Detail: tail(out2, 500)}
		}
		cleanupPartialPrepare(root, wt, git)
		code := ""
		if rc == ReapTimeoutExitCode {
			code = "PREPARE_TIMEOUT"
		}
		return Result{OK: false, Code: code, Path: wt, BaseSHA: base,
			Reason: "git worktree add failed - fail open", Detail: tail(out, 500)}
	}
	pinWorktreeLFCheckout(git, root, wt)
	return Result{OK: true, Path: wt, BaseSHA: base, Reused: false}
}

func isIndexFailure(out string) bool {
	lower := strings.ToLower(out)
	return strings.Contains(out, "Could not reset index file") ||
		strings.Contains(lower, "could not reset index") ||
		strings.Contains(lower, "index file") ||
		strings.Contains(lower, "reset index") ||
		strings.Contains(lower, "index.lock")
}
