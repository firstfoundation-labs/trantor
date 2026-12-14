package workerworktree

import (
	"os"
	"path/filepath"
	"strings"
	"time"

	"firstfoundation.si/trantor/internal/gitbroker"
	"firstfoundation.si/trantor/internal/processalive"
	"firstfoundation.si/trantor/internal/worktreeprune"
)

// Reap force-removes ONE worker's worktree after its change has LANDED (or it
// crashed). --force is honest: the worktree is throwaway editing space and its
// only durable output is the commit Land already placed on the trunk. Best-effort:
// a removal failure is reported, never raised, and a trailing `worktree prune`
// clears the admin record. Refuses any non-marker path as a guardrail.
//
// With the warm pool on (PoolCapEnv, small by default; 0 disables) the worktree is instead RETURNED
// to its lane's idle set while that lane is under the cap — reset clean and marked
// idle, so the next Prepare leases it rather than re-adding one (#3572). A return
// reports OK with Removed=false; overflow and every failure path force-remove as above.
func Reap(root, wtPath string, git GitRunner) Result {
	return ReapWithBackend(root, wtPath, git, defaultIsolationBackend)
}

func cleanStatusWithoutLease(status string) string {
	var clean []string
	for _, line := range strings.Split(status, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed != "" &&
			!strings.HasSuffix(trimmed, WorkerLeaseFileName) &&
			!strings.HasSuffix(trimmed, WorkerLeaseFileName+".tmp") &&
			!strings.HasSuffix(trimmed, `"`+WorkerLeaseFileName+`"`) &&
			!strings.HasSuffix(trimmed, `"`+WorkerLeaseFileName+`.tmp"`) {
			clean = append(clean, line)
		}
	}
	return strings.Join(clean, "\n")
}

// ReapChecked is the path-local safety gate for the single-worktree CLI. A dirty
// worktree is preserved unless the caller names a commit that is independently
// proven to be on current trunk ancestry and to contain the exact checkout state.
// The caller supplies BoundedGitRunner when it needs a wall-clock deadline.
// Every source is re-proven immediately before release or removal.
func ReapChecked(root, wtPath, supersededBy string, git GitRunner) Result {
	proof, clean := proveReap(root, wtPath, supersededBy, git)
	if !proof.OK {
		return proof
	}
	wtPath = proof.Path
	if clean {
		res := Reap(root, wtPath, git)
		if res.Code == "" {
			switch {
			case res.OK && res.Removed:
				res.Code = ReapCodeRemoved
			case res.OK:
				res.Code = ReapCodeReleased
			default:
				res.Code = "REAP_FAILED"
			}
		}
		if !res.OK && !res.Removed {
			res.Preserved = true
		}
		return res
	}

	res := ForceReap(root, wtPath, git)
	if !res.OK {
		if res.Code == "" {
			res.Code = "REAP_FAILED"
		}
		res.Preserved = !res.Removed
		return res
	}
	res.Code = ReapCodeVerifiedWorktreeReaped
	res.SupersededBy = proof.SupersededBy
	return res
}

// InspectReap is the read-only preview of ReapChecked. It runs the identical proof
// and refusals but never calls a release, pool-return or removal primitive. It
// returns ReapCodeContentProven only when the source's content is proven; Preserved
// is always true and Removed is always false. Content proof is not writer, lease,
// consumer or publication clearance, which the apply route still requires.
func InspectReap(root, wtPath, supersededBy string, git GitRunner) Result {
	proof, _ := proveReap(root, wtPath, supersededBy, git)
	proof.Removed = false
	proof.Preserved = true
	if proof.OK {
		proof.Reason = "preview only: source preserved; content proof is not lease or publication clearance"
	}
	return proof
}

// proveReap is the shared read-only proof behind ReapChecked and InspectReap. It
// reports clean=true for a source with no tracked or untracked changes (release
// path) and clean=false for a dirty source proven by trunk supersession (force path).
// On success the returned Result has OK, ReapCodeContentProven, Path and Preserved
// set, plus SupersededBy for the dirty path.
func proveReap(root, wtPath, supersededBy string, git GitRunner) (Result, bool) {
	wtPath = filepath.Clean(strings.TrimSpace(wtPath))
	refuse := func(code, reason, detail string) (Result, bool) {
		return Result{
			OK: false, Code: code, Path: wtPath, Preserved: true,
			Reason: reason, Detail: strings.TrimSpace(detail),
		}, false
	}
	gitFailure := func(reason string, rc int, detail string) (Result, bool) {
		if rc == ReapTimeoutExitCode {
			return refuse(ReapCodeTimeout, "single-worktree reap deadline exceeded", detail)
		}
		return refuse(ReapCodeProofRefused, reason, detail)
	}
	if !IsWorkerWorktree(wtPath) {
		return refuse("REAP_PATH_REFUSED", "refusing to reap a non-worker worktree", "")
	}
	rc, status := run(git, wtPath, []string{"status", "--porcelain=v1", "--untracked-files=all"})
	if rc != 0 {
		return gitFailure("cannot inspect worktree status", rc, status)
	}
	// A detached tip reachable from no durable ref is the only anchor of its unique
	// commits. Refuse it for both clean and dirty sources before any release call.
	// The probe runs after the status read so a dirty source without supersession keeps
	// its cheaper refusal path inside the caller's shared deadline.
	if strings.TrimSpace(cleanStatusWithoutLease(status)) == "" {
		if !TipIsAnchored(git, root, wtPath) {
			return refuse(ReapCodeUnanchoredTip,
				"worktree HEAD is not reachable from a durable owner ref; unique commits would be orphaned", "")
		}
		return Result{OK: true, Code: ReapCodeContentProven, Path: wtPath, Preserved: true}, true
	}

	supersededBy = strings.TrimSpace(supersededBy)
	if supersededBy == "" {
		return refuse(ReapCodeDirtyWorktreeRefused,
			"dirty worktree preserved; pass --superseded-by only after its effect is independently present on trunk", "")
	}
	if !TipIsAnchored(git, root, wtPath) {
		return refuse(ReapCodeUnanchoredTip,
			"dirty worktree HEAD is not reachable from a durable owner ref; unique commits would be orphaned", "")
	}
	rc, resolved := run(git, root, []string{"rev-parse", "--verify", "--end-of-options", supersededBy + "^{commit}"})
	if rc != 0 {
		return gitFailure("supersession commit cannot be resolved", rc, resolved)
	}
	resolved = strings.TrimSpace(resolved)
	rc, detail := run(git, root, []string{"merge-base", "--is-ancestor", resolved, "HEAD"})
	if rc != 0 {
		if rc == ReapTimeoutExitCode {
			return gitFailure("supersession ancestry check timed out", rc, detail)
		}
		return refuse(ReapCodeProofRefused,
			"supersession commit is not on current trunk ancestry", detail)
	}
	rc, untracked := run(git, wtPath, []string{"ls-files", "--others", "--exclude-standard", "-z"})
	if rc != 0 {
		return gitFailure("cannot inspect untracked worktree paths", rc, untracked)
	}
	if rc, detail := proveReapUntracked(root, wtPath, resolved, untracked, git); rc != 0 {
		return gitFailure("untracked supersession proof refused", rc, detail)
	}
	// Compare only paths changed from this worker's pinned HEAD. The rest of its
	// checkout is intentionally stale and may differ from newer, unrelated trunk
	// commits. Keep rename detection off so a rename contributes both its deletion
	// and addition to the proof instead of hiding one side behind a similarity guess.
	rc, dirtyOutput := run(git, wtPath, []string{
		"diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "HEAD", "--",
	})
	if rc != 0 {
		return gitFailure("cannot identify tracked dirty worktree paths", rc, dirtyOutput)
	}
	dirtyPaths := splitNULPaths(dirtyOutput)
	if len(dirtyPaths) == 0 && len(untracked) == 0 {
		return refuse(ReapCodeProofRefused,
			"dirty worktree has no provable tracked path set", "")
	}
	compareArgs := []string{"diff", "--no-ext-diff", "--quiet", resolved, "--"}
	for _, path := range dirtyPaths {
		// Git still interprets pathspec magic after `--`; force every status-derived
		// name literal so a hostile filename cannot exclude another dirty path.
		compareArgs = append(compareArgs, ":(literal)"+path)
	}
	rc, detail = 0, ""
	if len(dirtyPaths) != 0 {
		rc, detail = run(git, wtPath, compareArgs)
	}
	if rc != 0 {
		if rc == ReapTimeoutExitCode {
			return gitFailure("supersession content check timed out", rc, detail)
		}
		if rc == 1 {
			return refuse(ReapCodeProofRefused,
				"worktree bytes differ from the supersession commit", "")
		}
		return refuse(ReapCodeProofRefused,
			"cannot compare worktree bytes to the supersession commit", detail)
	}

	// Repeat the path inventories and raw-content proof immediately before removal.
	// This is a point-in-time check, not an atomic filesystem lock: ownership must
	// already be quiescent under the caller's lifecycle admission.
	rc, again := run(git, wtPath, []string{"ls-files", "--others", "--exclude-standard", "-z"})
	if rc != 0 || again != untracked {
		return gitFailure("untracked inventory changed during proof", rcOrRefusal(rc), again)
	}
	if rc, detail := proveReapUntracked(root, wtPath, resolved, again, git); rc != 0 {
		return gitFailure("untracked supersession recheck refused", rc, detail)
	}
	rc, again = run(git, wtPath, []string{"diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "HEAD", "--"})
	if rc != 0 || again != dirtyOutput {
		return gitFailure("tracked inventory changed during proof", rcOrRefusal(rc), again)
	}
	if len(dirtyPaths) != 0 {
		if rc, detail := run(git, wtPath, compareArgs); rc != 0 {
			return gitFailure("tracked supersession recheck refused", rc, detail)
		}
	}

	return Result{OK: true, Code: ReapCodeContentProven, Path: wtPath, Preserved: true, SupersededBy: resolved}, false
}

func rcOrRefusal(rc int) int {
	if rc == 0 {
		return 1
	}
	return rc
}

// proveReapUntracked never stages files or applies clean filters. Only raw regular
// file bytes and their Git executable mode may be covered by the accepted commit.
func proveReapUntracked(root, wtPath, commit, inventory string, git GitRunner) (int, string) {
	rc, ignored := run(git, wtPath, []string{"ls-files", "--others", "--ignored", "--exclude-standard", "-z"})
	if rc != 0 {
		return rc, ignored
	}
	for _, path := range splitNULPaths(ignored) {
		if path != WorkerLeaseFileName {
			return 1, "unproven ignored path: " + path
		}
	}
	for _, path := range splitNULPaths(inventory) {
		if path == "" || filepath.IsAbs(path) || filepath.ToSlash(filepath.Clean(path)) != path || path == ".." || strings.HasPrefix(path, "../") || strings.Contains(path, "\\") {
			return 1, "unsafe untracked path"
		}
		full := wtPath
		parts := strings.Split(path, "/")
		var info os.FileInfo
		for i, part := range parts {
			full = filepath.Join(full, part)
			var err error
			info, err = os.Lstat(full)
			if err != nil || info.Mode()&os.ModeSymlink != 0 || (i < len(parts)-1 && !info.IsDir()) {
				return 1, "untracked path is missing or has a non-directory/symlink ancestor: " + path
			}
		}
		if !info.Mode().IsRegular() {
			return 1, "untracked path is not a regular file: " + path
		}
		mode := "100644"
		if info.Mode().Perm()&0o100 != 0 {
			mode = "100755"
		}
		rc, tree := run(git, root, []string{"ls-tree", "--full-tree", "-z", commit, "--", ":(literal)" + path})
		if rc != 0 {
			return rc, tree
		}
		entries := splitNULPaths(tree)
		if len(entries) != 1 {
			return 1, "untracked path absent or ambiguous in supersession: " + path
		}
		header, name, ok := strings.Cut(entries[0], "\t")
		fields := strings.Fields(header)
		if !ok || name != path || len(fields) != 3 || fields[0] != mode || fields[1] != "blob" {
			return 1, "untracked path type/mode differs from supersession: " + path
		}
		rc, hash := run(git, wtPath, []string{"hash-object", "--no-filters", "--", path})
		if rc != 0 {
			return rc, hash
		}
		if strings.TrimSpace(hash) != fields[2] {
			return 1, "untracked bytes differ from supersession: " + path
		}
		after, err := os.Lstat(full)
		if err != nil || !os.SameFile(info, after) || after.Mode() != info.Mode() || after.Size() != info.Size() || !after.ModTime().Equal(info.ModTime()) {
			return 1, "untracked file changed during proof: " + path
		}
	}
	return 0, ""
}

func splitNULPaths(output string) []string {
	fields := strings.Split(output, "\x00")
	paths := make([]string, 0, len(fields))
	for _, path := range fields {
		if path != "" {
			paths = append(paths, path)
		}
	}
	return paths
}

// ReapWithBackend is the injectable form of Reap.
func ReapWithBackend(root, wtPath string, git GitRunner, backend IsolationBackend) Result {
	if backend == nil {
		backend = defaultIsolationBackend
	}
	res := backend.Release(root, wtPath, git)
	if res.Removed {
		removeOwnerStamp(wtPath)
	}
	return res
}

func (gitWorktree) Release(root, wtPath string, git GitRunner) Result {
	if !IsWorkerWorktree(wtPath) {
		return Result{OK: false, Path: wtPath, Removed: false,
			Reason: "refusing to reap a non-worker worktree"}
	}
	// #3572 warm pool: RETURN the worktree to its lane's idle set instead of destroying
	// it, up to the cap; past the cap (or on any hiccup) it force-removes exactly as
	// below. Removed stays false for a return — the worktree really is still there, and
	// a caller counting reclaimed dirs must not be told otherwise.
	if k := PoolCap(); k > 0 {
		if res, ok, fallback := returnPooled(root, wtPath, k, git); ok {
			return res
		} else if fallback != "" {
			res := ForceReap(root, wtPath, git)
			if res.OK {
				res.Reason = "pool return skipped (" + fallback + "); force-removed"
			}
			return res
		}
	}
	return ForceReap(root, wtPath, git)
}

// ForceReap destroys one worker worktree even when the warm pool is enabled. Normal
//
// The .git pointer is removed LAST. If any earlier removal fails, the worktree
// keeps its .git marker and stays registered with Git, so a partial failure is
// reapable by a later pass instead of leaving an unregistered empty husk.
func safeRemoveAll(path string) error {
	return removeTreeGitLast(path, removeAllWithRetry)
}

// removeTreeGitLast removes the children of path (except a top-level .git) with
// remove, then removes .git, then the directory itself. The first failure stops
// the walk and is returned with the .git marker still in place.
func removeTreeGitLast(path string, remove func(string) error) error {
	entries, err := os.ReadDir(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	hasGit := false
	for _, e := range entries {
		if e.Name() == ".git" {
			hasGit = true
			continue
		}
		if err := remove(filepath.Join(path, e.Name())); err != nil {
			return err
		}
	}
	if hasGit {
		if err := remove(filepath.Join(path, ".git")); err != nil {
			return err
		}
	}
	return remove(path)
}

// removeAllWithRetry clears read-only bits under p and retries os.RemoveAll,
// which is flaky on Windows while antivirus or a handle holds a file open.
func removeAllWithRetry(p string) error {
	var err error
	for i := 0; i < 6; i++ {
		_ = filepath.Walk(p, func(q string, info os.FileInfo, err error) error {
			if err == nil {
				// Clear Windows read-only bits. Directories keep the owner
				// search bit: a 0666 directory cannot be opened on Unix, so
				// RemoveAll would fail with permission denied.
				mode := os.FileMode(0o666)
				if info.IsDir() {
					mode = 0o755
				}
				_ = os.Chmod(q, mode)
			}
			return nil
		})
		err = os.RemoveAll(p)
		if err == nil {
			return nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return err
}

// Reap preserves the pool's return-on-release behavior; owner-stamped GC uses this
// explicit destructive path because its selected member is old, owner-dead,
// lease-released, and clean. It also clears pool/owner sidecars after a successful
// removal so a collected member cannot remain advertised as reusable.
// unlockDeadInitializingWorktree removes a stale git "initializing" lock
// (<adminDir>/locked containing "initializing") when no live owner process holds
// the worktree, so `git worktree remove --force` can collect a worktree whose
// `git worktree add` died mid-checkout.
func unlockDeadInitializingWorktree(wtPath string) {
	b, err := os.ReadFile(filepath.Join(wtPath, ".git"))
	if err != nil {
		return
	}
	admin, found := strings.CutPrefix(strings.TrimSpace(string(b)), "gitdir:")
	if !found {
		return
	}
	admin = filepath.Clean(strings.TrimSpace(admin))
	if !filepath.IsAbs(admin) {
		admin = filepath.Join(wtPath, admin)
	}
	lockPath := filepath.Join(admin, "locked")
	lockBody, err := os.ReadFile(lockPath)
	if err != nil || strings.TrimSpace(string(lockBody)) != "initializing" {
		return
	}
	if live, ok := OwnerProcessLive(wtPath, processalive.Check); ok && live {
		return
	}
	_ = os.Remove(lockPath)
}

func ForceReap(root, wtPath string, git GitRunner) Result {
	if !IsWorkerWorktree(wtPath) {
		return Result{OK: false, Path: wtPath, Removed: false,
			Reason: "refusing to reap a non-worker worktree"}
	}
	_ = gitbroker.CloseAll()
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName))
	_ = os.Remove(filepath.Join(wtPath, WorkerLeaseFileName+".tmp"))
	common := commonGitDirFor(root)
	_, _ = worktreeprune.UnlockInitializingForWorktree(common, wtPath)
	unlockDeadInitializingWorktree(wtPath)
	rc, out := run(git, root, []string{"worktree", "remove", "--force", wtPath})
	removed := rc == 0
	if !removed {
		_ = gitbroker.CloseAll()
		// On Windows, git worktree remove can fail with Permission denied if files
		// are marked read-only. Remove them directly and prune.
		_ = safeRemoveAll(wtPath)
		if _, statErr := os.Stat(wtPath); os.IsNotExist(statErr) {
			if !hasForeignPlatformRegistration(common) {
				run(git, root, []string{"worktree", "prune", "--expire", "now"})
			} else {
				_, _ = worktreeprune.CleanupOwn(root, wtPath)
			}
			removed = true
		}
	} else if !hasForeignPlatformRegistration(common) {
		run(git, root, []string{"worktree", "prune"})
	}
	res := Result{OK: removed, Path: wtPath, Removed: removed}
	if !removed {
		_, statErr := os.Stat(wtPath)
		res.Preserved = statErr == nil || !os.IsNotExist(statErr)
		if rc == ReapTimeoutExitCode {
			res.Code = ReapCodeTimeout
			res.Reason = "single-worktree reap deadline exceeded"
		}
		res.Detail = tail(out, 300)
		return res
	}
	removePoolMemberState(wtPath)
	removeOwnerStamp(wtPath)
	return res
}

func normalizeSlash(p string) string { return strings.ReplaceAll(p, "\\", "/") }

func shortSHA(s string) string {
	if len(s) > 12 {
		return s[:12]
	}
	return s
}
