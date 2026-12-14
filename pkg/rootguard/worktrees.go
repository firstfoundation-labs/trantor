package rootguard

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	KindRoot         = "root"
	KindFlowTicket   = "flow_ticket"
	KindPoolSpare    = "pool_spare"
	KindFleetWorker  = "fleet_worker"
	KindAgySwarm     = "agy_swarm"
	KindPrepush      = "prepush"
	KindPoolTemp     = "pool_temp"
	KindForeignCodex = "foreign_codex"
	KindOther        = "other"
)

type WorktreeEntry struct {
	Path      string    `json:"path"`
	Kind      string    `json:"kind"`
	Head      string    `json:"head,omitempty"`
	Branch    string    `json:"branch,omitempty"`
	Locked    bool      `json:"locked,omitempty"`
	Prunable  bool      `json:"prunable,omitempty"`
	Protected bool      `json:"protected,omitempty"`
	Dirty     bool      `json:"dirty,omitempty"`
	ModTime   time.Time `json:"mod_time,omitempty"`
}

type ReapOptions struct {
	Apply    bool
	Force    bool
	AgeFloor time.Duration
	Now      time.Time
}

type ReapResult struct {
	Path       string `json:"path"`
	Kind       string `json:"kind"`
	Action     string `json:"action"`
	ArchiveRef string `json:"archive_ref,omitempty"`
	Reason     string `json:"reason,omitempty"`
}

type LockRefGCResult struct {
	PrunedLockRefs []string `json:"pruned_lock_refs,omitempty"`
	PrunedBranches []string `json:"pruned_branches,omitempty"`
	Skipped        []string `json:"skipped,omitempty"`
	Applied        bool     `json:"applied"`
}

func ScanWorktrees(repoRoot string) ([]WorktreeEntry, error) {
	ctx, err := ResolveRepoRoot(repoRoot)
	if err != nil {
		return nil, err
	}
	out, err := runGit(ctx.RepoRoot, "worktree", "list", "--porcelain")
	if err != nil {
		return nil, fmt.Errorf("git worktree list: %w", err)
	}

	entries := parseWorktreePorcelain(out, ctx.RepoRoot)
	for i := range entries {
		e := &entries[i]
		if e.Kind == KindRoot || e.Kind == KindForeignCodex {
			e.Protected = true
		}
		if st, err := os.Stat(e.Path); err == nil {
			e.ModTime = newestModTime(e.Path, st.ModTime())
			if !e.Prunable && e.Kind != KindRoot {
				if stOut, stErr := runGit(e.Path, "status", "--porcelain=v1"); stErr == nil {
					e.Dirty = strings.TrimSpace(stOut) != ""
				}
			}
		}
	}
	return entries, nil
}

func parseWorktreePorcelain(out, repoRoot string) []WorktreeEntry {
	var entries []WorktreeEntry
	var cur *WorktreeEntry
	flush := func() {
		if cur != nil {
			cur.Kind = classifyWorktree(cur.Path, repoRoot, len(entries) == 0)
			entries = append(entries, *cur)
			cur = nil
		}
	}
	for _, rawLine := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			flush()
			continue
		}
		if strings.HasPrefix(line, "worktree ") {
			flush()
			p := filepath.Clean(normalizeNativePath(strings.TrimPrefix(line, "worktree ")))
			cur = &WorktreeEntry{Path: p}
			continue
		}
		if cur == nil {
			continue
		}
		switch {
		case strings.HasPrefix(line, "HEAD "):
			cur.Head = strings.TrimSpace(strings.TrimPrefix(line, "HEAD "))
		case strings.HasPrefix(line, "branch "):
			b := strings.TrimSpace(strings.TrimPrefix(line, "branch "))
			cur.Branch = strings.TrimPrefix(b, "refs/heads/")
		case line == "locked" || strings.HasPrefix(line, "locked "):
			cur.Locked = true
		case line == "prunable" || strings.HasPrefix(line, "prunable "):
			cur.Prunable = true
		}
	}
	flush()
	return entries
}

func classifyWorktree(wtPath, repoRoot string, isFirst bool) string {
	cleanWT := strings.ToLower(filepath.ToSlash(filepath.Clean(wtPath)))
	cleanRoot := strings.ToLower(filepath.ToSlash(filepath.Clean(repoRoot)))
	base := strings.ToLower(filepath.Base(cleanWT))

	if isFirst || cleanWT == cleanRoot {
		return KindRoot
	}
	if strings.Contains(cleanWT, "/.codex/") || strings.HasPrefix(base, "codex-") || strings.Contains(base, "foreign_codex") || strings.Contains(base, "codex-wt") {
		return KindForeignCodex
	}
	if strings.Contains(cleanWT, "/.worktrees/ticket-") {
		return KindFlowTicket
	}
	if strings.Contains(base, "pool-spare") || strings.Contains(cleanWT, "/.trantor-cand-pool-spare") {
		return KindPoolSpare
	}
	if strings.HasPrefix(base, "trantor-worker-wt-") {
		return KindFleetWorker
	}
	if strings.Contains(cleanWT, "/.gemini/antigravity") || strings.Contains(cleanWT, "agy-swarm") || strings.Contains(base, "agy-") {
		return KindAgySwarm
	}
	if strings.Contains(cleanWT, "/.trantor/prepush/") || strings.Contains(cleanWT, "/.trantor/prepush") {
		return KindPrepush
	}
	if strings.Contains(base, ".trantor-cand-pool-") || strings.Contains(base, "pool-temp") {
		return KindPoolTemp
	}
	return KindOther
}

func newestModTime(dir string, fallback time.Time) time.Time {
	newest := fallback
	entries, err := os.ReadDir(dir)
	if err != nil {
		return newest
	}
	for _, ent := range entries {
		if ent.Name() == ".git" {
			continue
		}
		if info, err := ent.Info(); err == nil {
			if info.ModTime().After(newest) {
				newest = info.ModTime()
			}
		}
	}
	return newest
}

func ArchiveAndReap(repoRoot string, entry WorktreeEntry, opts ReapOptions) (ReapResult, error) {
	res := ReapResult{
		Path: entry.Path,
		Kind: entry.Kind,
	}
	if entry.Protected || entry.Kind == KindRoot || entry.Kind == KindForeignCodex {
		res.Action = "skipped"
		res.Reason = "protected worktree"
		return res, nil
	}
	if entry.Locked && !opts.Force {
		res.Action = "skipped"
		res.Reason = "locked worktree"
		return res, nil
	}
	now := nonZeroNow(opts.Now)
	if opts.AgeFloor > 0 && !entry.ModTime.IsZero() && now.Sub(entry.ModTime) < opts.AgeFloor {
		res.Action = "skipped"
		res.Reason = "below age floor"
		return res, nil
	}

	needArchive := entry.Dirty || isUnmergedBranch(repoRoot, entry)
	slug := sanitizeSlug(filepath.Base(entry.Path))
	ts := now.UTC().Format("20060102T150405Z")
	archiveRef := ""
	if needArchive {
		archiveRef = fmt.Sprintf("refs/trantor/orphaned/%s-%s", slug, ts)
	}

	if !opts.Apply {
		res.Action = "would_reap"
		res.ArchiveRef = archiveRef
		return res, nil
	}

	if needArchive {
		if _, err := os.Stat(entry.Path); err == nil {
			if err := snapshotWorktreeToRef(repoRoot, entry, archiveRef); err != nil {
				return res, fmt.Errorf("archive worktree: %w", err)
			}
			res.ArchiveRef = archiveRef
		}
	}

	if _, err := os.Stat(entry.Path); err == nil {
		args := []string{"worktree", "remove"}
		if opts.Force || entry.Dirty {
			args = append(args, "--force")
		}
		args = append(args, entry.Path)
		if _, err := runGit(repoRoot, args...); err != nil {
			return res, fmt.Errorf("git worktree remove: %w", err)
		}
	}
	if _, err := runGit(repoRoot, "worktree", "prune"); err != nil {
		return res, fmt.Errorf("git worktree prune: %w", err)
	}

	res.Action = "reaped"
	return res, nil
}

func isUnmergedBranch(repoRoot string, entry WorktreeEntry) bool {
	if entry.Head == "" {
		return false
	}
	_, err := runGit(repoRoot, "merge-base", "--is-ancestor", entry.Head, "HEAD")
	return err != nil
}

func snapshotWorktreeToRef(repoRoot string, entry WorktreeEntry, ref string) error {
	tmpFile, err := os.CreateTemp("", "trantor-idx-*")
	if err != nil {
		return err
	}
	tmpIdx := tmpFile.Name()
	_ = tmpFile.Close()
	_ = os.Remove(tmpIdx)
	defer os.Remove(tmpIdx)

	env := append(os.Environ(), "GIT_INDEX_FILE="+tmpIdx)
	if _, err := runGitEnv(entry.Path, env, "add", "-A"); err != nil {
		return err
	}
	treeOut, err := runGitEnv(entry.Path, env, "write-tree")
	if err != nil {
		return err
	}
	treeSHA := strings.TrimSpace(treeOut)

	commitArgs := []string{"commit-tree", treeSHA, "-m", "trantor rootguard orphan archive: " + entry.Path}
	if entry.Head != "" {
		commitArgs = []string{"commit-tree", treeSHA, "-p", entry.Head, "-m", "trantor rootguard orphan archive: " + entry.Path}
	}
	commitOut, err := runGit(repoRoot, commitArgs...)
	if err != nil {
		return err
	}
	commitSHA := strings.TrimSpace(commitOut)
	if _, err := runGit(repoRoot, "update-ref", ref, commitSHA); err != nil {
		return err
	}
	return nil
}

func PruneStaleLockRefs(repoRoot string, maxAge time.Duration, apply bool) (LockRefGCResult, error) {
	ctx, err := ResolveRepoRoot(repoRoot)
	if err != nil {
		return LockRefGCResult{}, err
	}
	res := LockRefGCResult{Applied: apply}
	now := time.Now().UTC()

	out, err := runGit(ctx.RepoRoot, "for-each-ref", "--format=%(refname)\t%(objectname)\t%(committerdate:unix)", "refs/trantor/locks/")
	if err == nil {
		for _, line := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			parts := strings.Split(line, "\t")
			if len(parts) < 3 {
				continue
			}
			ref := parts[0]
			unixSec, _ := strconv.ParseInt(parts[2], 10, 64)
			refTime := time.Unix(unixSec, 0).UTC()
			if maxAge > 0 && unixSec > 0 && now.Sub(refTime) < maxAge {
				res.Skipped = append(res.Skipped, ref)
				continue
			}
			if apply {
				if _, delErr := runGit(ctx.RepoRoot, "update-ref", "-d", ref); delErr != nil {
					res.Skipped = append(res.Skipped, ref)
					continue
				}
			}
			res.PrunedLockRefs = append(res.PrunedLockRefs, ref)
		}
	}

	activeBranches := map[string]bool{}
	if wts, wtErr := ScanWorktrees(ctx.RepoRoot); wtErr == nil {
		for _, wt := range wts {
			if wt.Branch != "" {
				activeBranches[wt.Branch] = true
			}
		}
	}

	brOut, err := runGit(ctx.RepoRoot, "branch", "--merged", "HEAD", "--list", "trantor/ticket-*")
	if err == nil {
		for _, line := range strings.Split(strings.ReplaceAll(brOut, "\r\n", "\n"), "\n") {
			b := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(line), "* "))
			b = strings.TrimSpace(strings.TrimPrefix(b, "+ "))
			if b == "" {
				continue
			}
			if activeBranches[b] {
				res.Skipped = append(res.Skipped, b)
				continue
			}
			if apply {
				if _, delErr := runGit(ctx.RepoRoot, "branch", "-d", b); delErr != nil {
					res.Skipped = append(res.Skipped, b)
					continue
				}
			}
			res.PrunedBranches = append(res.PrunedBranches, b)
		}
	}
	return res, nil
}

func sanitizeSlug(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "worktree"
	}
	return out
}

func runGit(dir string, args ...string) (string, error) {
	return runGitEnv(dir, nil, args...)
}

func runGitEnv(dir string, env []string, args ...string) (string, error) {
	cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
	if len(env) > 0 {
		cmd.Env = env
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return stdout.String(), fmt.Errorf("%s: %s", strings.Join(args, " "), msg)
	}
	return stdout.String(), nil
}
