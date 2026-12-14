package wipreg

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type AnalyzeOpts struct {
	RepoPath       string
	Title          string
	Objective      string
	TicketRef      string
	ClaimedPaths   []string
	Witness        string
	Blocker        string
	NextAction     string
	State          string
	WorkspaceGroup string
	SourceSurface  string
	BaseRef        string
	Harness        *HarnessIdentity
	Machine        *MachineIdentity
}

type CollisionOpts struct {
	IncludeSameMachine bool
	IncludeInactive    bool
}

type Collision struct {
	Path            string `json:"path"`
	RecordA         WIPID  `json:"record_a"`
	RecordB         WIPID  `json:"record_b"`
	RepoFingerprint string `json:"repo_fingerprint"`
	Severity        string `json:"severity"`
}

func runGit(ctx context.Context, dir string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", dir}, args...)...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return "", fmt.Errorf("git %s: %s: %w", strings.Join(args, " "), msg, err)
	}
	return stdout.String(), nil
}

func NormalizeRemoteURL(raw string) string {
	u := strings.TrimSpace(raw)
	if u == "" {
		return ""
	}
	u = urlCredsRE.ReplaceAllString(u, "$1://")
	if scheme, rest, ok := strings.Cut(u, "://"); ok {
		host, path, _ := strings.Cut(rest, "/")
		if at := strings.LastIndexByte(host, '@'); at >= 0 {
			host = host[at+1:]
		}
		host = strings.ToLower(host)
		path = strings.TrimSuffix(strings.Trim(path, "/"), ".git")
		if strings.EqualFold(scheme, "file") {
			return "file://" + strings.TrimSuffix(rest, ".git")
		}
		return host + "/" + path
	}
	if colon := strings.IndexByte(u, ':'); colon > 1 && !strings.ContainsAny(u[:colon], `/\`) {
		host := u[:colon]
		if at := strings.LastIndexByte(host, '@'); at >= 0 {
			host = host[at+1:]
		}
		path := strings.TrimSuffix(strings.Trim(u[colon+1:], "/"), ".git")
		return strings.ToLower(host) + "/" + path
	}
	return strings.TrimSuffix(filepath.ToSlash(u), ".git")
}

func computeRepoFingerprint(normRemote, rootCommit, worktreePath string) string {
	seed := normRemote + "\x00" + rootCommit
	if normRemote == "" && rootCommit == "" {
		seed = filepath.ToSlash(worktreePath)
	}
	sum := sha256.Sum256([]byte(seed))
	return hex.EncodeToString(sum[:8])
}

func langForExt(ext string) string {
	switch strings.ToLower(ext) {
	case ".go":
		return "go"
	case ".py":
		return "python"
	case ".ts", ".tsx":
		return "typescript"
	case ".js", ".jsx":
		return "javascript"
	case ".rs":
		return "rust"
	case ".c", ".h":
		return "c"
	case ".cpp", ".cc", ".hpp", ".cu", ".cuh":
		return "cpp"
	case ".md":
		return "markdown"
	case ".json":
		return "json"
	case ".yaml", ".yml":
		return "yaml"
	default:
		return ""
	}
}

func gitPathExists(ctx context.Context, dir, rel string) bool {
	out, err := runGit(ctx, dir, "rev-parse", "--git-path", rel)
	if err != nil {
		return false
	}
	p := strings.TrimSpace(out)
	if !filepath.IsAbs(p) {
		p = filepath.Join(dir, p)
	}
	_, err = os.Stat(p)
	return err == nil
}

func ResolveRepoIdentity(ctx context.Context, dir string) RepoIdentity {
	if ctx == nil {
		ctx = context.Background()
	}
	if strings.TrimSpace(dir) == "" {
		wd, err := os.Getwd()
		if err != nil {
			return RepoIdentity{}
		}
		dir = wd
	}
	top := ""
	gitDir := ""
	if topOut, err := runGit(ctx, dir, "rev-parse", "--show-toplevel"); err == nil {
		top = filepath.Clean(strings.TrimSpace(topOut))
		gitDir = top
	} else if _, gerr := runGit(ctx, dir, "rev-parse", "--git-dir"); gerr == nil {
		if abs, aerr := filepath.Abs(dir); aerr == nil {
			gitDir = filepath.Clean(abs)
		} else {
			gitDir = filepath.Clean(dir)
		}
	} else {
		return RepoIdentity{}
	}

	remoteURL := ""
	if out, err := runGit(ctx, gitDir, "remote", "get-url", "origin"); err == nil {
		remoteURL = strings.TrimSpace(out)
	}
	rootCommit := ""
	if out, err := runGit(ctx, gitDir, "rev-list", "--max-parents=0", "HEAD"); err == nil {
		lines := strings.Fields(strings.TrimSpace(out))
		if len(lines) > 0 {
			rootCommit = lines[0]
		}
	}

	commonDir := ""
	if commonOut, cerr := runGit(ctx, gitDir, "rev-parse", "--git-common-dir"); cerr == nil {
		c := strings.TrimSpace(commonOut)
		if !filepath.IsAbs(c) {
			c = filepath.Join(gitDir, c)
		}
		commonDir = filepath.Clean(c)
	}

	normRemote := NormalizeRemoteURL(remoteURL)
	fpSeedDir := gitDir
	if normRemote == "" && rootCommit == "" && commonDir != "" {
		fpSeedDir = commonDir
	}
	fp := computeRepoFingerprint(normRemote, rootCommit, fpSeedDir)

	repoName := filepath.Base(gitDir)
	if commonDir != "" && filepath.Base(commonDir) == ".git" {
		if parent := filepath.Base(filepath.Dir(commonDir)); parent != "" && parent != "." && parent != "/" {
			repoName = parent
		}
	}
	if normRemote != "" {
		if base := filepath.Base(normRemote); base != "" && base != "." && base != "/" {
			repoName = base
		}
	}

	wtKey := ""
	if top != "" {
		wtSum := sha256.Sum256([]byte(filepath.ToSlash(top)))
		wtKey = hex.EncodeToString(wtSum[:6])
	}
	return RepoIdentity{
		Fingerprint:  fp,
		RemoteURL:    RedactText(remoteURL),
		RootCommit:   rootCommit,
		Name:         repoName,
		WorktreePath: top,
		WorktreeKey:  wtKey,
	}
}

func Analyze(ctx context.Context, opts AnalyzeOpts) (Record, error) {
	dir := opts.RepoPath
	if dir == "" {
		wd, err := os.Getwd()
		if err != nil {
			return Record{}, err
		}
		dir = wd
	}
	repoID := ResolveRepoIdentity(ctx, dir)
	if repoID.WorktreePath == "" {
		if _, err := runGit(ctx, dir, "rev-parse", "--show-toplevel"); err != nil {
			return Record{}, err
		}
		return Record{}, fmt.Errorf("not a git working tree: %s", dir)
	}
	top := repoID.WorktreePath
	fp := repoID.Fingerprint
	repoName := repoID.Name
	wtKey := repoID.WorktreeKey

	statusOut, err := runGit(ctx, top, "status", "--porcelain=v2", "--branch", "-uall", "-z")
	if err != nil {
		return Record{}, err
	}

	var branch, headOID string
	var observed ObservedFiles
	allPaths := make(map[string]struct{})
	secretTouched := false
	hasUnmerged := false
	tokens := strings.Split(statusOut, "\x00")
	for i := 0; i < len(tokens); i++ {
		tok := tokens[i]
		if tok == "" {
			continue
		}
		switch {
		case strings.HasPrefix(tok, "# branch.head "):
			branch = strings.TrimPrefix(tok, "# branch.head ")
		case strings.HasPrefix(tok, "# branch.oid "):
			headOID = strings.TrimPrefix(tok, "# branch.oid ")
			if headOID == "(initial)" {
				headOID = ""
			}
		case strings.HasPrefix(tok, "? "):
			p := tok[2:]
			observed.Untracked = append(observed.Untracked, p)
			allPaths[p] = struct{}{}
		case strings.HasPrefix(tok, "1 "):
			parts := strings.SplitN(tok, " ", 9)
			if len(parts) < 9 {
				continue
			}
			xy := parts[1]
			p := parts[8]
			allPaths[p] = struct{}{}
			recordObservedXY(&observed, xy, p)
		case strings.HasPrefix(tok, "2 "):
			parts := strings.SplitN(tok, " ", 10)
			if len(parts) < 10 {
				if i+1 < len(tokens) {
					i++
				}
				continue
			}
			xy := parts[1]
			p := parts[9]
			if i+1 < len(tokens) {
				i++
				if IsSecretPath(tokens[i]) {
					secretTouched = true
				}
			}
			allPaths[p] = struct{}{}
			recordObservedXY(&observed, xy, p)
		case strings.HasPrefix(tok, "u "):
			parts := strings.SplitN(tok, " ", 11)
			if len(parts) < 11 {
				continue
			}
			p := parts[10]
			allPaths[p] = struct{}{}
			observed.Modified = append(observed.Modified, p)
			hasUnmerged = true
		}
	}

	var stats DiffStats
	pkgSet := make(map[string]struct{})
	langSet := make(map[string]struct{})
	for _, args := range [][]string{{"diff", "--numstat", "-z"}, {"diff", "--cached", "--numstat", "-z"}} {
		out, _ := runGit(ctx, top, args...)
		dtokens := strings.Split(out, "\x00")
		for i := 0; i < len(dtokens); i++ {
			tok := dtokens[i]
			if tok == "" {
				continue
			}
			parts := strings.SplitN(tok, "\t", 3)
			if len(parts) != 3 {
				continue
			}
			if a, err := strconv.Atoi(parts[0]); err == nil {
				stats.AddedLines += a
			}
			if d, err := strconv.Atoi(parts[1]); err == nil {
				stats.DeletedLines += d
			}
			p := parts[2]
			if p == "" {
				if i+2 < len(dtokens) {
					if IsSecretPath(dtokens[i+1]) {
						secretTouched = true
					}
					p = dtokens[i+2]
					i += 2
				} else {
					continue
				}
			}
			if p != "" {
				allPaths[p] = struct{}{}
			}
		}
	}
	stats.Files = len(allPaths)
	for p := range allPaths {
		pkg := filepath.ToSlash(filepath.Dir(p))
		if pkg != "" && pkg != "." {
			pkgSet[pkg] = struct{}{}
		}
		if lang := langForExt(filepath.Ext(p)); lang != "" {
			langSet[lang] = struct{}{}
		}
	}
	for k := range pkgSet {
		stats.TouchedPackages = append(stats.TouchedPackages, k)
	}
	sort.Strings(stats.TouchedPackages)
	for k := range langSet {
		stats.Languages = append(stats.Languages, k)
	}
	sort.Strings(stats.Languages)

	var riskFlags []string
	mergeInProgress := gitPathExists(ctx, top, "MERGE_HEAD")
	if mergeInProgress {
		riskFlags = append(riskFlags, "merge_in_progress")
	}
	if hasUnmerged && !mergeInProgress {
		riskFlags = append(riskFlags, "unmerged_paths")
	}
	if gitPathExists(ctx, top, "REBASE_HEAD") || gitPathExists(ctx, top, "rebase-merge") || gitPathExists(ctx, top, "rebase-apply") {
		riskFlags = append(riskFlags, "rebase_in_progress")
	}
	if gitPathExists(ctx, top, "CHERRY_PICK_HEAD") {
		riskFlags = append(riskFlags, "cherry_pick_in_progress")
	}
	if !secretTouched {
		for p := range allPaths {
			if IsSecretPath(p) {
				secretTouched = true
				break
			}
		}
	}
	if secretTouched {
		riskFlags = append(riskFlags, "secret_path_touched")
	}
	if stats.Files > 50 {
		riskFlags = append(riskFlags, "large_diff")
	}

	baseDrift := 0
	baseRef := opts.BaseRef
	if baseRef == "" {
		if out, err := runGit(ctx, top, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"); err == nil {
			baseRef = strings.TrimSpace(out)
		} else if _, err := runGit(ctx, top, "rev-parse", "--verify", "origin/main"); err == nil {
			baseRef = "origin/main"
		} else if _, err := runGit(ctx, top, "rev-parse", "--verify", "main"); err == nil {
			baseRef = "main"
		}
	}
	if baseRef != "" && headOID != "" {
		if out, err := runGit(ctx, top, "rev-list", "--count", "HEAD.."+baseRef); err == nil {
			if n, err := strconv.Atoi(strings.TrimSpace(out)); err == nil {
				baseDrift = n
			}
		}
	}
	if baseDrift > 10 {
		riskFlags = append(riskFlags, "stale_base")
	}

	confidence := 1.0
	if len(opts.ClaimedPaths) > 0 && len(allPaths) > 0 {
		matched := 0
		for p := range allPaths {
			normP := filepath.ToSlash(p)
			for _, c := range opts.ClaimedPaths {
				normC := strings.TrimSuffix(filepath.ToSlash(c), "/")
				if normP == normC || strings.HasPrefix(normP, normC+"/") {
					matched++
					break
				}
			}
		}
		confidence = float64(matched) / float64(len(allPaths))
	}

	harness := DetectHarness(nil, top)
	if opts.Harness != nil {
		harness = *opts.Harness
	}
	machine := DetectMachine()
	if opts.Machine != nil {
		machine = *opts.Machine
	}

	state := StateParked
	if opts.Blocker != "" || hasUnmerged || mergeInProgress || gitPathExists(ctx, top, "REBASE_HEAD") {
		state = StateBlocked
	} else if stats.Files > 0 || harness.Kind != "human" {
		state = StateActive
	}
	if s := strings.TrimSpace(opts.State); s != "" {
		state = s
	}

	nextAction := "inspect diff and run targeted tests"
	switch {
	case strings.TrimSpace(opts.NextAction) != "":
		nextAction = strings.TrimSpace(opts.NextAction)
	case opts.Blocker != "":
		nextAction = "resolve blocker: " + opts.Blocker
	case len(riskFlags) > 0 && (riskFlags[0] == "merge_in_progress" || riskFlags[0] == "rebase_in_progress"):
		nextAction = "finish or abort git " + strings.TrimSuffix(riskFlags[0], "_in_progress")
	case hasUnmerged:
		nextAction = "resolve unmerged conflict paths"
	case stats.Files == 0:
		nextAction = "start work or clean up idle worktree"
	case baseDrift > 10:
		nextAction = "rebase onto " + baseRef + " and re-verify"
	}

	brief := fmt.Sprintf("repo=%s branch=%s files=%d (+%d/-%d) drift=%d next=%s",
		repoName, branch, stats.Files, stats.AddedLines, stats.DeletedLines, baseDrift, nextAction)
	if opts.Objective != "" {
		brief = fmt.Sprintf("objective=%s | %s", opts.Objective, brief)
	}
	brief = RedactText(brief)
	if len(brief) > 2048 {
		brief = brief[:2048]
	}

	repoID.Branch = branch
	repoID.WorkspaceGroup = opts.WorkspaceGroup

	now := time.Now().UTC()
	rec := Record{
		Schema:    RecordSchema,
		ID:        DeterministicWIPID(fp, machine.ID, harness.Kind, harness.SessionID, wtKey),
		Rev:       1,
		CreatedAt: now,
		UpdatedAt: now,
		Machine:   machine,
		Repo:      repoID,
		Harness:   harness,
		State:     state,
		Liveness:  LivenessLive,
		Understanding: Understanding{
			Title:               opts.Title,
			Objective:           opts.Objective,
			TicketRef:           opts.TicketRef,
			ClaimedPaths:        opts.ClaimedPaths,
			Observed:            observed,
			OwnershipConfidence: confidence,
			DiffStats:           stats,
			BaseDriftCommits:    baseDrift,
			RiskFlags:           riskFlags,
			Witness:             opts.Witness,
			Blocker:             opts.Blocker,
			NextAction:          nextAction,
			ResumeBrief:         brief,
		},
		Artifact: Artifact{
			BaseSHA: headOID,
			HeadSHA: headOID,
		},
		SourceSurface: opts.SourceSurface,
	}
	rec = RedactRecord(rec)
	rec.Normalize()
	return rec, nil
}

func recordObservedXY(observed *ObservedFiles, xy, p string) {
	if len(xy) < 2 {
		return
	}
	if xy[0] != '.' {
		observed.Staged = append(observed.Staged, p)
	}
	if xy[1] == 'D' || xy[0] == 'D' {
		observed.Deleted = append(observed.Deleted, p)
	} else if xy[1] != '.' {
		observed.Modified = append(observed.Modified, p)
	}
}

func recordTouchedPaths(r Record) []string {
	seen := make(map[string]struct{})
	for _, list := range [][]string{
		r.Understanding.ClaimedPaths,
		r.Understanding.Observed.Modified,
		r.Understanding.Observed.Staged,
		r.Understanding.Observed.Untracked,
		r.Understanding.Observed.Deleted,
	} {
		for _, p := range list {
			norm := filepath.ToSlash(strings.TrimSpace(p))
			if norm != "" {
				seen[norm] = struct{}{}
			}
		}
	}
	out := make([]string, 0, len(seen))
	for p := range seen {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func isInactiveRecord(r Record) bool {
	if r.Tombstone {
		return true
	}
	switch r.State {
	case StateLanded, StateAbandoned:
		return true
	}
	return false
}

func DetectCollisions(records []Record, opts CollisionOpts) []Collision {
	type key struct {
		fp   string
		path string
	}
	byPath := make(map[key][]Record)
	for _, r := range records {
		if !opts.IncludeInactive && isInactiveRecord(r) {
			continue
		}
		for _, p := range recordTouchedPaths(r) {
			k := key{fp: r.Repo.Fingerprint, path: p}
			byPath[k] = append(byPath[k], r)
		}
	}

	var collisions []Collision
	for k, group := range byPath {
		if len(group) < 2 {
			continue
		}
		sort.Slice(group, func(i, j int) bool { return group[i].ID < group[j].ID })
		for i := 0; i < len(group); i++ {
			for j := i + 1; j < len(group); j++ {
				a, b := group[i], group[j]
				if a.ID == b.ID {
					continue
				}
				if !opts.IncludeSameMachine && a.Machine.ID != "" && a.Machine.ID == b.Machine.ID && a.Repo.WorktreeKey == b.Repo.WorktreeKey {
					continue
				}
				sev := "medium"
				if a.State == StateActive && b.State == StateActive && a.Liveness == LivenessLive && b.Liveness == LivenessLive {
					sev = "high"
				}
				collisions = append(collisions, Collision{
					Path:            k.path,
					RecordA:         a.ID,
					RecordB:         b.ID,
					RepoFingerprint: k.fp,
					Severity:        sev,
				})
			}
		}
	}
	sort.Slice(collisions, func(i, j int) bool {
		if collisions[i].RepoFingerprint != collisions[j].RepoFingerprint {
			return collisions[i].RepoFingerprint < collisions[j].RepoFingerprint
		}
		if collisions[i].Path != collisions[j].Path {
			return collisions[i].Path < collisions[j].Path
		}
		if collisions[i].RecordA != collisions[j].RecordA {
			return collisions[i].RecordA < collisions[j].RecordA
		}
		return collisions[i].RecordB < collisions[j].RecordB
	})
	return collisions
}
