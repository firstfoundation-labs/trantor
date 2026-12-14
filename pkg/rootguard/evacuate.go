package rootguard

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	SpillHot             = "HOT"
	SpillStaleSuperseded = "STALE_SUPERSEDED"
	SpillStaleNovel      = "STALE_NOVEL"
)

type CensusOptions struct {
	StaleAge time.Duration
	Now      time.Time
}

type SpillFile struct {
	Path      string    `json:"path"`
	Status    string    `json:"status"`
	Class     string    `json:"class"`
	Untracked bool      `json:"untracked"`
	ModTime   time.Time `json:"mod_time,omitempty"`
	SHA256    string    `json:"sha256,omitempty"`
	Actor     string    `json:"actor,omitempty"`
	Reason    string    `json:"reason,omitempty"`
}

type SpillCluster struct {
	Name       string      `json:"name"`
	Slug       string      `json:"slug"`
	Class      string      `json:"class"`
	HasHot     bool        `json:"has_hot"`
	Files      []SpillFile `json:"files"`
	NewestTime time.Time   `json:"newest_time,omitempty"`
}

type SpillCensus struct {
	RepoRoot string         `json:"repo_root"`
	StaleAge string         `json:"stale_age"`
	Clusters []SpillCluster `json:"clusters"`
	Total    int            `json:"total"`
}

type EvacuateOptions struct {
	Apply      bool
	IncludeHot bool
	Ticket     string
	Now        time.Time
}

type EvacuateResult struct {
	Cluster      string   `json:"cluster"`
	Action       string   `json:"action"`
	SnapshotRef  string   `json:"snapshot_ref,omitempty"`
	WorktreePath string   `json:"worktree_path,omitempty"`
	Branch       string   `json:"branch,omitempty"`
	CommitSHA    string   `json:"commit_sha,omitempty"`
	FilesMoved   int      `json:"files_moved"`
	VerifiedSHA  bool     `json:"verified_sha"`
	Errors       []string `json:"errors,omitempty"`
}

func CensusRootSpills(repoRoot string, opts CensusOptions) (SpillCensus, error) {
	ctx, err := ResolveRepoRoot(repoRoot)
	if err != nil {
		return SpillCensus{}, err
	}
	staleAge := opts.StaleAge
	if staleAge <= 0 {
		staleAge = 2 * time.Hour
	}
	now := nonZeroNow(opts.Now)

	out, err := runGit(ctx.RepoRoot, "status", "--porcelain=v1", "--untracked-files=normal")
	if err != nil {
		return SpillCensus{}, fmt.Errorf("git status: %w", err)
	}

	records, _ := ReadActiveWriteRecords(ctx.CommonDir, 0)
	attrByPath := map[string]WriteRecord{}
	for _, rec := range records {
		p := filepath.ToSlash(rec.Path)
		attrByPath[p] = rec
	}

	clusterMap := map[string]*SpillCluster{}
	total := 0

	for _, line := range strings.Split(strings.ReplaceAll(out, "\r\n", "\n"), "\n") {
		if len(line) < 4 {
			continue
		}
		xy := line[:2]
		rawPath := strings.TrimSpace(line[3:])
		if idx := strings.Index(rawPath, " -> "); idx >= 0 {
			rawPath = rawPath[idx+4:]
		}
		rawPath = strings.Trim(rawPath, `"`)
		relSlash := filepath.ToSlash(rawPath)
		if relSlash == "" || isExemptRel(relSlash) {
			continue
		}

		absPath := filepath.Join(ctx.RepoRoot, filepath.FromSlash(relSlash))
		untracked := xy == "??"
		st, statErr := os.Stat(absPath)
		var fileRels []string
		if statErr == nil && st.IsDir() {
			_ = filepath.WalkDir(absPath, func(p string, d os.DirEntry, walkErr error) error {
				if walkErr != nil || d.IsDir() {
					return nil
				}
				if r, rErr := filepath.Rel(ctx.RepoRoot, p); rErr == nil {
					rs := filepath.ToSlash(r)
					if !isExemptRel(rs) {
						fileRels = append(fileRels, rs)
					}
				}
				return nil
			})
		} else {
			fileRels = []string{relSlash}
		}

		for _, fRel := range fileRels {
			fAbs := filepath.Join(ctx.RepoRoot, filepath.FromSlash(fRel))
			var mtime time.Time
			var sha string
			if fSt, fErr := os.Stat(fAbs); fErr == nil && !fSt.IsDir() {
				mtime = fSt.ModTime().UTC()
				sha, _ = fileSHA256(fAbs)
			}

			class := classifySpillFile(ctx.RepoRoot, fRel, mtime, now, staleAge)
			sf := SpillFile{
				Path:      fRel,
				Status:    strings.TrimSpace(xy),
				Class:     class,
				Untracked: untracked,
				ModTime:   mtime,
				SHA256:    sha,
			}
			if rec, ok := attrByPath[fRel]; ok {
				sf.Actor = rec.Actor
				sf.Reason = rec.Reason
			}

			cname := clusterNameForPath(fRel)
			cl, ok := clusterMap[cname]
			if !ok {
				cl = &SpillCluster{
					Name:  cname,
					Slug:  sanitizeSlug(cname),
					Class: SpillStaleSuperseded,
				}
				clusterMap[cname] = cl
			}
			cl.Files = append(cl.Files, sf)
			if class == SpillHot {
				cl.HasHot = true
				cl.Class = SpillHot
			} else if class == SpillStaleNovel && cl.Class != SpillHot {
				cl.Class = SpillStaleNovel
			}
			if mtime.After(cl.NewestTime) {
				cl.NewestTime = mtime
			}
			total++
		}
	}

	var clusters []SpillCluster
	for _, cl := range clusterMap {
		sort.Slice(cl.Files, func(i, j int) bool {
			return cl.Files[i].Path < cl.Files[j].Path
		})
		clusters = append(clusters, *cl)
	}
	sort.Slice(clusters, func(i, j int) bool {
		return clusters[i].Name < clusters[j].Name
	})

	return SpillCensus{
		RepoRoot: ctx.RepoRoot,
		StaleAge: staleAge.String(),
		Clusters: clusters,
		Total:    total,
	}, nil
}

func isExemptRel(relSlash string) bool {
	lower := strings.ToLower(relSlash)
	for _, pfx := range []string{".worktrees/", ".git/", "_scratch/", ".trantor/runs/"} {
		if strings.HasPrefix(lower, pfx) || lower == strings.TrimSuffix(pfx, "/") {
			return true
		}
	}
	return false
}

func clusterNameForPath(relSlash string) string {
	parts := strings.Split(relSlash, "/")
	if len(parts) <= 1 {
		return "root"
	}
	if len(parts) == 2 {
		return parts[0]
	}
	return parts[0] + "/" + parts[1]
}

func classifySpillFile(repoRoot, relSlash string, mtime, now time.Time, staleAge time.Duration) string {
	if !mtime.IsZero() && now.Sub(mtime) < staleAge {
		return SpillHot
	}
	absPath := filepath.Join(repoRoot, filepath.FromSlash(relSlash))
	wtBytes, wtErr := os.ReadFile(absPath)
	headOut, headErr := runGit(repoRoot, "show", "HEAD:"+relSlash)
	if wtErr == nil && headErr == nil && string(wtBytes) == headOut {
		return SpillStaleSuperseded
	}
	return SpillStaleNovel
}

func EvacuateCluster(repoRoot string, cluster SpillCluster, opts EvacuateOptions) (EvacuateResult, error) {
	ctx, err := ResolveRepoRoot(repoRoot)
	if err != nil {
		return EvacuateResult{}, err
	}
	res := EvacuateResult{
		Cluster: cluster.Name,
	}
	if len(cluster.Files) == 0 {
		res.Action = "skipped"
		return res, nil
	}
	if cluster.HasHot && !opts.IncludeHot {
		res.Action = "refused_hot"
		return res, fmt.Errorf("cluster %q contains HOT files (< stale-age); pass IncludeHot to evacuate", cluster.Name)
	}

	now := nonZeroNow(opts.Now)
	repoBase := sanitizeSlug(filepath.Base(ctx.RepoRoot))
	slug := cluster.Slug
	if slug == "" {
		slug = sanitizeSlug(cluster.Name)
	}
	ts := now.UTC().Format("20060102T150405Z")
	dateTag := now.UTC().Format("20060102")

	snapshotRef := fmt.Sprintf("refs/trantor/root-spill/%s-%s-%s", repoBase, slug, ts)
	baseWtDirName := fmt.Sprintf("ticket-root-evac-%s-%s", slug, dateTag)
	if t := strings.TrimSpace(opts.Ticket); t != "" {
		tslug := sanitizeSlug(t)
		if strings.HasPrefix(tslug, "ticket-") {
			baseWtDirName = tslug
		} else {
			baseWtDirName = "ticket-" + tslug
		}
	}
	wtDirName, wtPath, branch := resolveUniqueEvacTarget(ctx.RepoRoot, baseWtDirName)

	res.SnapshotRef = snapshotRef
	res.WorktreePath = wtPath
	res.Branch = branch

	if !opts.Apply {
		res.Action = "dry_run"
		res.FilesMoved = len(cluster.Files)
		return res, nil
	}

	if err := snapshotClusterToRef(ctx.RepoRoot, cluster, snapshotRef); err != nil {
		return res, fmt.Errorf("snapshot cluster: %w", err)
	}

	if err := os.MkdirAll(filepath.Dir(wtPath), 0o755); err != nil {
		return res, err
	}
	if _, err := runGit(ctx.RepoRoot, "worktree", "add", "-b", branch, wtPath, "HEAD"); err != nil {
		return res, fmt.Errorf("create evacuation worktree: %w", err)
	}

	var trackedPaths []string
	var indexAddedPaths []string
	var untrackedPaths []string
	var addPaths []string

	for _, f := range cluster.Files {
		src := filepath.Join(ctx.RepoRoot, filepath.FromSlash(f.Path))
		dst := filepath.Join(wtPath, filepath.FromSlash(f.Path))

		if strings.Contains(f.Status, "D") {
			_ = os.Remove(dst)
			trackedPaths = append(trackedPaths, f.Path)
			addPaths = append(addPaths, f.Path)
			continue
		}

		srcSHA, err := fileSHA256(src)
		if err != nil {
			return res, fmt.Errorf("hash source %s: %w", f.Path, err)
		}
		if err := copyFileExact(src, dst); err != nil {
			return res, fmt.Errorf("copy %s: %w", f.Path, err)
		}
		dstSHA, err := fileSHA256(dst)
		if err != nil || dstSHA != srcSHA {
			return res, fmt.Errorf("sha256 parity mismatch for %s (src=%s dst=%s)", f.Path, srcSHA, dstSHA)
		}
		addPaths = append(addPaths, f.Path)
		if f.Untracked {
			untrackedPaths = append(untrackedPaths, f.Path)
		} else if strings.HasPrefix(f.Status, "A") {
			indexAddedPaths = append(indexAddedPaths, f.Path)
		} else {
			trackedPaths = append(trackedPaths, f.Path)
		}
	}
	res.VerifiedSHA = true
	res.FilesMoved = len(cluster.Files)

	meta := map[string]any{
		"ticket":     wtDirName,
		"branch":     branch,
		"created_at": now.UTC().Format(time.RFC3339),
		"source":     "rootguard-evacuate",
	}
	if err := writeJSONFile(filepath.Join(wtPath, ".flow_meta.json"), meta); err != nil {
		return res, err
	}
	receipt := map[string]any{
		"schema":       "trantor-evac-receipt/1",
		"cluster":      cluster.Name,
		"snapshot_ref": snapshotRef,
		"branch":       branch,
		"files":        cluster.Files,
		"verified_sha": true,
		"evacuated_at": now.UTC().Format(time.RFC3339),
	}
	if err := writeJSONFile(filepath.Join(wtPath, ".trantor-evac-receipt.json"), receipt); err != nil {
		return res, err
	}

	if len(addPaths) > 0 {
		addArgs := append([]string{"add", "-A", "--"}, addPaths...)
		if _, err := runGit(wtPath, addArgs...); err != nil {
			return res, fmt.Errorf("stage evacuated files: %w", err)
		}
	}
	if _, err := runGit(wtPath, "-c", "user.name=trantor-rootguard", "-c", "user.email=rootguard@trantor.local", "commit", "--no-verify", "-m", fmt.Sprintf("wip(evac): evacuate root spill %s", cluster.Name)); err != nil {
		return res, fmt.Errorf("commit evacuation checkpoint: %w", err)
	}
	if headOut, err := runGit(wtPath, "rev-parse", "HEAD"); err == nil {
		res.CommitSHA = strings.TrimSpace(headOut)
	}

	if len(trackedPaths) > 0 {
		checkoutArgs := append([]string{"checkout", "HEAD", "--"}, trackedPaths...)
		if _, err := runGit(ctx.RepoRoot, checkoutArgs...); err != nil {
			return res, fmt.Errorf("restore tracked root paths: %w", err)
		}
	}
	if len(indexAddedPaths) > 0 {
		resetArgs := append([]string{"reset", "HEAD", "--"}, indexAddedPaths...)
		if _, err := runGit(ctx.RepoRoot, resetArgs...); err != nil {
			return res, fmt.Errorf("unstage index-added root paths: %w", err)
		}
		for _, a := range indexAddedPaths {
			p := filepath.Join(ctx.RepoRoot, filepath.FromSlash(a))
			_ = os.Remove(p)
			pruneEmptyParentDirs(ctx.RepoRoot, filepath.Dir(p))
		}
	}
	for _, u := range untrackedPaths {
		p := filepath.Join(ctx.RepoRoot, filepath.FromSlash(u))
		_ = os.Remove(p)
		pruneEmptyParentDirs(ctx.RepoRoot, filepath.Dir(p))
	}

	res.Action = "evacuated"
	return res, nil
}

func pruneEmptyParentDirs(repoRoot, dir string) {
	rootClean := filepath.Clean(repoRoot)
	cur := filepath.Clean(dir)
	for cur != rootClean && strings.HasPrefix(strings.ToLower(cur), strings.ToLower(rootClean)+string(filepath.Separator)) {
		entries, err := os.ReadDir(cur)
		if err != nil || len(entries) > 0 {
			break
		}
		if err := os.Remove(cur); err != nil {
			break
		}
		cur = filepath.Dir(cur)
	}
}

func resolveUniqueEvacTarget(repoRoot, baseName string) (wtDirName, wtPath, branch string) {
	for i := 0; i < 1000; i++ {
		candidate := baseName
		if i > 0 {
			candidate = fmt.Sprintf("%s-%d", baseName, i+1)
		}
		p := filepath.Join(repoRoot, ".worktrees", candidate)
		b := "trantor/" + candidate
		_, statErr := os.Stat(p)
		pathExists := statErr == nil
		_, refErr := runGit(repoRoot, "show-ref", "--verify", "--quiet", "refs/heads/"+b)
		branchExists := refErr == nil
		if !pathExists && !branchExists {
			return candidate, p, b
		}
	}
	candidate := fmt.Sprintf("%s-%d", baseName, time.Now().UTC().UnixNano())
	return candidate, filepath.Join(repoRoot, ".worktrees", candidate), "trantor/" + candidate
}

func snapshotClusterToRef(repoRoot string, cluster SpillCluster, ref string) error {
	tmpFile, err := os.CreateTemp("", "trantor-evac-idx-*")
	if err != nil {
		return err
	}
	tmpIdx := tmpFile.Name()
	_ = tmpFile.Close()
	_ = os.Remove(tmpIdx)
	defer os.Remove(tmpIdx)

	env := append(os.Environ(), "GIT_INDEX_FILE="+tmpIdx)
	_, _ = runGitEnv(repoRoot, env, "read-tree", "HEAD")

	var paths []string
	for _, f := range cluster.Files {
		paths = append(paths, f.Path)
	}
	if len(paths) > 0 {
		args := append([]string{"add", "-A", "--"}, paths...)
		if _, err := runGitEnv(repoRoot, env, args...); err != nil {
			return err
		}
	}
	treeOut, err := runGitEnv(repoRoot, env, "write-tree")
	if err != nil {
		return err
	}
	treeSHA := strings.TrimSpace(treeOut)
	commitArgs := []string{"commit-tree", treeSHA, "-m", "trantor rootguard spill snapshot: " + cluster.Name}
	if headOut, hErr := runGit(repoRoot, "rev-parse", "HEAD"); hErr == nil && strings.TrimSpace(headOut) != "" {
		commitArgs = []string{"commit-tree", treeSHA, "-p", strings.TrimSpace(headOut), "-m", "trantor rootguard spill snapshot: " + cluster.Name}
	}
	commitOut, err := runGit(repoRoot, commitArgs...)
	if err != nil {
		return err
	}
	_, err = runGit(repoRoot, "update-ref", ref, strings.TrimSpace(commitOut))
	return err
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func copyFileExact(src, dst string) error {
	st, err := os.Stat(src)
	if err != nil {
		return err
	}
	if st.IsDir() {
		return errors.New("cannot copy directory as file")
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, st.Mode().Perm())
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	return out.Close()
}

func writeJSONFile(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}
