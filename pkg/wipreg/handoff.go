package wipreg

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"firstfoundation.si/trantor/pkg/fsatomic"
)

const DefaultClaimTTL = 15 * time.Minute

type MaterializeMode string

const (
	ModePatch    MaterializeMode = "patch"
	ModeIntoDir  MaterializeMode = "into_dir"
	ModeWorktree MaterializeMode = "worktree"
)

type MaterializeOpts struct {
	Ref            string
	RepoDir        string
	TargetDir      string
	Mode           MaterializeMode
	Peers          []*HTTPPeerClient
	Remote         string
	RegistryOnly   bool
	ClaimByMachine string
	ClaimByHarness string
	ClaimBySession string
	ClaimTTL       time.Duration
	SkipClaim      bool
}

type MaterializeResult struct {
	Record    Record       `json:"record"`
	TargetDir string       `json:"target_dir,omitempty"`
	PatchPath string       `json:"patch_path,omitempty"`
	Claim     HandoffClaim `json:"claim,omitempty"`
	Source    string       `json:"source"`
}

func captureWorkingTreePatch(ctx context.Context, repoDir string) ([]byte, []string, error) {
	tmpIndexDir, err := os.MkdirTemp("", "wipreg-idx-*")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(tmpIndexDir)
	tmpIndex := filepath.Join(tmpIndexDir, "index")

	if realIdx, err := runGit(ctx, repoDir, "rev-parse", "--git-path", "index"); err == nil {
		p := strings.TrimSpace(realIdx)
		if !filepath.IsAbs(p) {
			p = filepath.Join(repoDir, p)
		}
		if b, err := os.ReadFile(p); err == nil {
			_ = os.WriteFile(tmpIndex, b, 0o600)
		}
	}

	env := append(os.Environ(), "GIT_INDEX_FILE="+tmpIndex)
	addCmd := exec.CommandContext(ctx, "git", "-C", repoDir, "add", "-A")
	addCmd.Env = env
	if out, err := addCmd.CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("git add -A (temp index): %s: %w", strings.TrimSpace(string(out)), err)
	}

	hasHead := true
	base := "HEAD"
	if _, err := runGit(ctx, repoDir, "rev-parse", "--verify", "HEAD"); err != nil {
		hasHead = false
		base = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
	}

	namesCmd := exec.CommandContext(ctx, "git", "-C", repoDir, "diff", "--cached", "--no-renames", "--name-only", "-z", base)
	namesCmd.Env = env
	var namesOut, namesErr bytes.Buffer
	namesCmd.Stdout = &namesOut
	namesCmd.Stderr = &namesErr
	if err := namesCmd.Run(); err != nil {
		return nil, nil, fmt.Errorf("git diff --name-only: %s: %w", strings.TrimSpace(namesErr.String()), err)
	}

	secretSet := make(map[string]struct{})
	for _, p := range strings.Split(namesOut.String(), "\x00") {
		if p != "" && IsSecretPath(p) {
			secretSet[p] = struct{}{}
		}
	}
	var secretPaths []string
	for p := range secretSet {
		secretPaths = append(secretPaths, p)
	}
	sort.Strings(secretPaths)

	const batchSize = 64
	for i := 0; i < len(secretPaths); i += batchSize {
		end := i + batchSize
		if end > len(secretPaths) {
			end = len(secretPaths)
		}
		batch := secretPaths[i:end]
		if hasHead {
			args := append([]string{"--literal-pathspecs", "-C", repoDir, "reset", "-q", "HEAD", "--"}, batch...)
			cmd := exec.CommandContext(ctx, "git", args...)
			cmd.Env = env
			if out, err := cmd.CombinedOutput(); err != nil {
				rmArgs := append([]string{"--literal-pathspecs", "-C", repoDir, "rm", "--cached", "--ignore-unmatch", "-q", "--"}, batch...)
				rmCmd := exec.CommandContext(ctx, "git", rmArgs...)
				rmCmd.Env = env
				if rmOut, rmErr := rmCmd.CombinedOutput(); rmErr != nil {
					return nil, nil, fmt.Errorf("exclude secret paths from temp index: %s / %s: %w", strings.TrimSpace(string(out)), strings.TrimSpace(string(rmOut)), rmErr)
				}
			}
		} else {
			args := append([]string{"--literal-pathspecs", "-C", repoDir, "rm", "--cached", "--ignore-unmatch", "-q", "--"}, batch...)
			cmd := exec.CommandContext(ctx, "git", args...)
			cmd.Env = env
			if out, err := cmd.CombinedOutput(); err != nil {
				return nil, nil, fmt.Errorf("exclude secret paths from temp index: %s: %w", strings.TrimSpace(string(out)), err)
			}
		}
	}

	diffCmd := exec.CommandContext(ctx, "git", "-C", repoDir, "diff", "--cached", "--binary", base)
	diffCmd.Env = env
	var stdout, stderr bytes.Buffer
	diffCmd.Stdout = &stdout
	diffCmd.Stderr = &stderr
	if err := diffCmd.Run(); err != nil {
		return nil, nil, fmt.Errorf("git diff: %s: %w", strings.TrimSpace(stderr.String()), err)
	}
	return stdout.Bytes(), secretPaths, nil
}

func appendUniqueString(slice []string, item string) []string {
	for _, s := range slice {
		if s == item {
			return slice
		}
	}
	return append(slice, item)
}

func CaptureDelta(ctx context.Context, store *Store, opts AnalyzeOpts) (Record, error) {
	rec, err := Analyze(ctx, opts)
	if err != nil {
		return Record{}, err
	}
	patchBytes, secretPaths, err := captureWorkingTreePatch(ctx, rec.Repo.WorktreePath)
	if err != nil {
		return Record{}, err
	}
	if len(secretPaths) > 0 {
		rec.RedactedPaths = secretPaths
		rec.Understanding.RiskFlags = appendUniqueString(rec.Understanding.RiskFlags, "secret_path_touched")
	}
	if len(patchBytes) > 0 {
		if len(patchBytes) > MaxBlobBytes {
			rec.Artifact.MetadataOnly = true
		} else if store != nil {
			shaHex, err := store.PutBlob(patchBytes)
			if err != nil {
				return Record{}, err
			}
			rec.Artifact.PatchSHA256 = shaHex
			rec.Artifact.BundleBytes = int64(len(patchBytes))
		}
	}
	if strings.TrimSpace(opts.State) == "" {
		rec.State = StateCheckpointed
	}
	if store != nil {
		stored, err := store.UpsertNext(rec)
		if err != nil {
			return Record{}, err
		}
		return stored, nil
	}
	rec = RedactRecord(rec)
	rec.Normalize()
	return rec, nil
}

func resolveRecord(ctx context.Context, store *Store, opts MaterializeOpts) (Record, string, error) {
	ref := strings.TrimSpace(opts.Ref)
	if ref == "" {
		return Record{}, "", ErrNotFound
	}

	if id, err := ParseWIPID(ref); err == nil {
		if store != nil {
			if rec, err := store.Get(id); err == nil {
				return rec, "store", nil
			}
		}
		if opts.RegistryOnly {
			return Record{}, "", ErrNotFound
		}
		for _, peer := range opts.Peers {
			recs, err := peer.ListRecords(ctx, QueryFilter{IncludeTombstones: true})
			if err != nil {
				continue
			}
			for _, r := range recs {
				if r.ID == id {
					clean := RedactRecord(r)
					clean.Normalize()
					if store != nil {
						_, _, _ = store.Upsert(clean)
					}
					return clean, "peer", nil
				}
			}
		}
		return Record{}, "", ErrNotFound
	}

	matchSession := func(r Record) bool {
		if r.Harness.SessionID == ref || r.Repo.WorktreeKey == ref {
			return true
		}
		if r.Artifact.CheckpointRef != "" && strings.HasSuffix(r.Artifact.CheckpointRef, "/"+ref) {
			return true
		}
		return false
	}

	if store != nil {
		if recs, err := store.Query(QueryFilter{IncludeTombstones: false}); err == nil {
			for _, r := range recs {
				if matchSession(r) {
					return r, "store", nil
				}
			}
		}
	}

	if opts.RegistryOnly {
		return Record{}, "", ErrNotFound
	}

	if opts.RepoDir != "" {
		if recs, err := IngestLegacyWipRefs(ctx, opts.RepoDir, opts.Remote, store); err == nil {
			for _, r := range recs {
				if matchSession(r) {
					return r, "legacy_git_ref", nil
				}
			}
		}
	}

	for _, peer := range opts.Peers {
		recs, err := peer.ListRecords(ctx, QueryFilter{})
		if err != nil {
			continue
		}
		for _, r := range recs {
			if matchSession(r) {
				clean := RedactRecord(r)
				clean.Normalize()
				if store != nil {
					_, _, _ = store.Upsert(clean)
				}
				return clean, "peer", nil
			}
		}
	}
	return Record{}, "", ErrNotFound
}

func applyGitPatch(ctx context.Context, dir string, patch []byte) error {
	if len(bytes.TrimSpace(patch)) == 0 {
		return nil
	}
	cmd := exec.CommandContext(ctx, "git", "-C", dir, "apply", "--whitespace=nowarn", "-")
	cmd.Stdin = bytes.NewReader(patch)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("git apply: %s: %w", strings.TrimSpace(stderr.String()), err)
	}
	return nil
}

func Materialize(ctx context.Context, store *Store, opts MaterializeOpts) (res MaterializeResult, retErr error) {
	if opts.Mode == "" {
		opts.Mode = ModePatch
	}
	switch opts.Mode {
	case ModePatch:
	case ModeIntoDir:
		if strings.TrimSpace(opts.TargetDir) == "" {
			return MaterializeResult{}, fmt.Errorf("ModeIntoDir requires TargetDir")
		}
	case ModeWorktree:
		if strings.TrimSpace(opts.RepoDir) == "" || strings.TrimSpace(opts.TargetDir) == "" {
			return MaterializeResult{}, fmt.Errorf("ModeWorktree requires RepoDir and TargetDir")
		}
	default:
		return MaterializeResult{}, fmt.Errorf("unsupported materialize mode %q", opts.Mode)
	}

	rec, source, err := resolveRecord(ctx, store, opts)
	if err != nil {
		return MaterializeResult{}, err
	}

	var claim HandoffClaim
	claimAcquired := false
	if !opts.SkipClaim && store != nil {
		machine := opts.ClaimByMachine
		if machine == "" {
			machine = DetectMachine().ID
		}
		ttl := opts.ClaimTTL
		if ttl <= 0 {
			ttl = DefaultClaimTTL
		}
		now := time.Now().UTC()
		claim = HandoffClaim{
			Schema:           ClaimSchema,
			WIPID:            rec.ID,
			ClaimedByMachine: machine,
			ClaimedByHarness: opts.ClaimByHarness,
			ClaimedBySession: opts.ClaimBySession,
			ClaimedAt:        now,
			ExpiresAt:        now.Add(ttl),
			Mode:             string(opts.Mode),
		}
		if err := store.AcquireClaim(claim); err != nil {
			return MaterializeResult{}, err
		}
		claimAcquired = true
		defer func() {
			if retErr != nil && claimAcquired {
				_ = store.ReleaseClaim(rec.ID)
			}
		}()
	}

	var patchData []byte
	if rec.Artifact.PatchSHA256 != "" {
		if store != nil {
			patchData, err = store.ReadBlob(rec.Artifact.PatchSHA256)
		} else {
			err = ErrNotFound
		}
		if err != nil {
			for _, peer := range opts.Peers {
				data, derr := peer.DownloadBlob(ctx, rec.Artifact.PatchSHA256)
				if derr == nil {
					patchData = data
					if store != nil {
						_, _ = store.PutBlob(data)
					}
					err = nil
					break
				}
			}
		}
		if err != nil {
			return MaterializeResult{}, fmt.Errorf("fetch patch blob %s: %w", rec.Artifact.PatchSHA256, err)
		}
	} else if rec.Artifact.CheckpointOID != "" {
		gitDir := resolveCheckpointGitDir(ctx, opts.RepoDir, rec)
		if gitDir == "" {
			return MaterializeResult{}, fmt.Errorf("record %s references checkpoint %s but no matching local git repo directory is available", rec.ID, rec.Artifact.CheckpointOID)
		}
		out, derr := runGit(ctx, gitDir, "show", "--format=", "--binary", rec.Artifact.CheckpointOID)
		if derr != nil {
			return MaterializeResult{}, fmt.Errorf("git show checkpoint %s: %w", rec.Artifact.CheckpointOID, derr)
		}
		patchData = []byte(out)
	} else if rec.Artifact.MetadataOnly {
		return MaterializeResult{}, fmt.Errorf("record %s is metadata-only and has no patch payload", rec.ID)
	} else {
		return MaterializeResult{}, fmt.Errorf("record %s has no patch blob or checkpoint object to materialize", rec.ID)
	}

	if len(bytes.TrimSpace(patchData)) == 0 {
		return MaterializeResult{}, fmt.Errorf("record %s resolved to an empty patch payload", rec.ID)
	}

	res = MaterializeResult{
		Record:    rec,
		TargetDir: opts.TargetDir,
		Claim:     claim,
		Source:    source,
	}

	switch opts.Mode {
	case ModePatch:
		targetDir := opts.TargetDir
		if targetDir == "" {
			targetDir = os.TempDir()
		}
		patchPath := filepath.Join(targetDir, rec.ID.Hex()+".patch")
		if err := fsatomic.WriteFileAtomic(patchPath, patchData, 0o600); err != nil {
			return MaterializeResult{}, err
		}
		res.TargetDir = targetDir
		res.PatchPath = patchPath
	case ModeIntoDir:
		if err := applyGitPatch(ctx, opts.TargetDir, patchData); err != nil {
			return MaterializeResult{}, err
		}
	case ModeWorktree:
		args := []string{"worktree", "add", "--detach", opts.TargetDir}
		if rec.Artifact.BaseSHA != "" {
			args = append(args, rec.Artifact.BaseSHA)
		}
		if _, err := runGit(ctx, opts.RepoDir, args...); err != nil {
			return MaterializeResult{}, err
		}
		if err := applyGitPatch(ctx, opts.TargetDir, patchData); err != nil {
			return MaterializeResult{}, err
		}
	}

	return res, nil
}

func resolveCheckpointGitDir(ctx context.Context, optRepoDir string, rec Record) string {
	candidates := []string{strings.TrimSpace(optRepoDir), strings.TrimSpace(rec.Repo.WorktreePath)}
	for _, cand := range candidates {
		if cand == "" {
			continue
		}
		info, err := os.Stat(cand)
		if err != nil || !info.IsDir() {
			continue
		}
		if rec.Repo.Fingerprint == "" {
			return cand
		}
		if ResolveRepoIdentity(ctx, cand).Fingerprint == rec.Repo.Fingerprint {
			return cand
		}
	}
	return ""
}

func RenderResumePrompt(r Record) string {
	var b strings.Builder
	fmt.Fprintf(&b, "WIP %s (%s / %s)\n", r.ID, r.State, r.Liveness)
	if r.Repo.Name != "" || r.Repo.Branch != "" {
		fmt.Fprintf(&b, "Repo: %s @ %s\n", r.Repo.Name, r.Repo.Branch)
	}
	if r.Understanding.TicketRef != "" {
		fmt.Fprintf(&b, "Ticket: %s\n", r.Understanding.TicketRef)
	}
	if r.Understanding.Objective != "" {
		fmt.Fprintf(&b, "Objective: %s\n", r.Understanding.Objective)
	}
	fmt.Fprintf(&b, "Diff: %d files (+%d/-%d), base drift %d commits\n",
		r.Understanding.DiffStats.Files,
		r.Understanding.DiffStats.AddedLines,
		r.Understanding.DiffStats.DeletedLines,
		r.Understanding.BaseDriftCommits)
	if len(r.Understanding.RiskFlags) > 0 {
		fmt.Fprintf(&b, "Risks: %s\n", strings.Join(r.Understanding.RiskFlags, ", "))
	}
	if r.Understanding.Blocker != "" {
		fmt.Fprintf(&b, "Blocker: %s\n", r.Understanding.Blocker)
	}
	if r.Understanding.NextAction != "" {
		fmt.Fprintf(&b, "Next: %s\n", r.Understanding.NextAction)
	}
	if r.Understanding.ResumeBrief != "" {
		fmt.Fprintf(&b, "Brief: %s\n", r.Understanding.ResumeBrief)
	}
	return b.String()
}
