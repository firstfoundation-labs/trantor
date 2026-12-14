package committedtree

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"firstfoundation.si/trantor/internal/flock"
)

const (
	committedBaseDirName   = "trantor-committed-base"
	baseLockAcquireTimeout = 15 * time.Second
	baseTreeMaxIdleAge     = 24 * time.Hour
	baseReapInterval       = 10 * time.Minute
	baseReapMaxDirs        = 8
	baseReapBudget         = 150 * time.Millisecond
)

var (
	baseReapMu     sync.Mutex
	lastBaseReapAt time.Time
)

type TreeDeltaEntry struct {
	Status  string
	GitMode string
	OID     string
	Path    string
}

type BaseTreeLease struct {
	Dir     string
	TreeOID string
	release func()
}

func (l *BaseTreeLease) Close() {
	if l != nil && l.release != nil {
		l.release()
		l.release = nil
	}
}

type baseTreeState struct {
	RepoPath  string `json:"repo_path"`
	TreeOID   string `json:"tree_oid"`
	FilterKey string `json:"filter_key"`
	UpdatedAt int64  `json:"updated_at"`
}

func DiffTree(ctx context.Context, repo, baseTree, targetTree string) ([]TreeDeltaEntry, error) {
	if baseTree == targetTree {
		return nil, nil
	}
	opCtx, cancel := operationContext(ctx)
	defer cancel()

	cmd := gitCommand(opCtx, repo, "diff-tree", "-r", "-z", "--no-commit-id", "--no-renames", "--full-index", baseTree, targetTree)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("git diff-tree stdout: %w", err)
	}
	var stderr cappedBuffer
	cmd.Stderr = &stderr
	proc := &ownedGitCommand{cmd: cmd, stdout: stdout}
	if err := proc.start(opCtx); err != nil {
		_ = stdout.Close()
		return nil, commandError(opCtx, "git diff-tree start", err)
	}

	entries, readErr := readDiffTreeEntries(opCtx, bufio.NewReaderSize(stdout, gitPipeBufferSize))
	if readErr != nil {
		if opCtx.Err() != nil {
			readErr = extractionStopError(opCtx)
		}
		proc.finish(true)
		return nil, readErr
	}
	waitErr := proc.wait()
	if opCtx.Err() != nil {
		return nil, extractionStopError(opCtx)
	}
	if waitErr != nil {
		return nil, fmt.Errorf("git diff-tree: %w (%s)", waitErr, stderr.String())
	}
	return entries, nil
}

func readDiffTreeEntries(ctx context.Context, r *bufio.Reader) ([]TreeDeltaEntry, error) {
	var entries []TreeDeltaEntry
	for {
		metaRec, err := r.ReadSlice(0)
		if err == io.EOF && len(metaRec) == 0 {
			return entries, nil
		}
		if err != nil {
			if errors.Is(err, bufio.ErrBufferFull) {
				return nil, fmt.Errorf("git diff-tree record exceeds %d bytes", maxGitRecordSize)
			}
			return nil, commandError(ctx, "read git diff-tree", err)
		}
		meta := strings.TrimPrefix(string(metaRec[:len(metaRec)-1]), ":")
		fields := strings.Fields(meta)
		if len(fields) != 5 {
			return nil, fmt.Errorf("malformed git diff-tree metadata %q", meta)
		}
		pathRec, err := r.ReadSlice(0)
		if err != nil {
			if errors.Is(err, bufio.ErrBufferFull) {
				return nil, fmt.Errorf("git diff-tree path exceeds %d bytes", maxGitRecordSize)
			}
			return nil, commandError(ctx, "read git diff-tree path", err)
		}
		rel := string(pathRec[:len(pathRec)-1])
		if _, err := safeJoin(".", rel); err != nil {
			return nil, err
		}
		entries = append(entries, TreeDeltaEntry{
			Status:  fields[4],
			GitMode: fields[1],
			OID:     fields[3],
			Path:    filepath.ToSlash(rel),
		})
	}
}

func TreeDirsExist(ctx context.Context, repo, object string, dirs []string) (map[string]bool, error) {
	result := make(map[string]bool, len(dirs))
	if len(dirs) == 0 {
		return result, nil
	}
	opCtx, cancel := operationContext(ctx)
	defer cancel()

	specs := make([]string, len(dirs))
	norm := make([]string, len(dirs))
	for i, d := range dirs {
		clean := strings.TrimPrefix(path.Clean(filepath.ToSlash(strings.TrimSpace(d))), "./")
		norm[i] = clean
		if clean == "" || clean == "." {
			norm[i] = "."
			specs[i] = object + "^{tree}"
		} else {
			specs[i] = object + ":" + clean
		}
	}

	types, err := batchCheckObjectTypes(opCtx, repo, specs)
	if err != nil {
		return nil, err
	}
	for i, d := range norm {
		if types[i] == "tree" {
			result[d] = true
		}
	}
	return result, nil
}

func batchCheckObjectTypes(ctx context.Context, repo string, specs []string) ([]string, error) {
	if len(specs) == 0 {
		return nil, nil
	}
	cmd := gitCommand(ctx, repo, "cat-file", "--batch-check")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("git cat-file --batch-check stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("git cat-file --batch-check stdout: %w", err)
	}
	var stderr cappedBuffer
	cmd.Stderr = &stderr
	proc := &ownedGitCommand{cmd: cmd, stdin: stdin, stdout: stdout}
	if err := proc.start(ctx); err != nil {
		return nil, commandError(ctx, "git cat-file --batch-check start", err)
	}

	writeDone := make(chan error, 1)
	go func() {
		w := bufio.NewWriterSize(stdin, gitPipeBufferSize)
		var writeErr error
		for _, spec := range specs {
			if _, writeErr = w.WriteString(spec + "\n"); writeErr != nil {
				break
			}
		}
		if writeErr == nil {
			writeErr = w.Flush()
		}
		if closeErr := stdin.Close(); writeErr == nil && closeErr != nil {
			writeErr = closeErr
		}
		writeDone <- writeErr
	}()

	types := make([]string, len(specs))
	reader := bufio.NewReaderSize(stdout, gitPipeBufferSize)
	readErr := func() error {
		for i := range specs {
			line, err := reader.ReadString('\n')
			if err != nil {
				return err
			}
			fields := strings.Fields(line)
			if len(fields) >= 2 && fields[1] != "missing" {
				types[i] = fields[1]
			}
		}
		return nil
	}()
	if readErr != nil {
		if ctx.Err() != nil {
			readErr = extractionStopError(ctx)
		}
		proc.finish(true)
		<-writeDone
		return nil, readErr
	}
	waitErr := proc.wait()
	writeErr := <-writeDone
	if ctx.Err() != nil {
		return nil, extractionStopError(ctx)
	}
	if waitErr != nil {
		return nil, fmt.Errorf("git cat-file --batch-check: %w (%s)", waitErr, stderr.String())
	}
	if writeErr != nil {
		return nil, commandError(ctx, "write git cat-file --batch-check", writeErr)
	}
	return types, nil
}

func WriteDeltaFiles(ctx context.Context, repo string, entries []TreeDeltaEntry, destDir string) error {
	opCtx, cancel := operationContext(ctx)
	defer cancel()

	var files []archiveEntry
	var targets []string
	seenDirs := make(map[string]struct{}, len(entries))
	for _, entry := range entries {
		if entry.Status == "D" || entry.GitMode == symlinkMode || entry.GitMode == gitlinkMode || !validObjectID(entry.OID) {
			continue
		}
		target, err := safeJoin(destDir, entry.Path)
		if err != nil {
			return err
		}
		parent := filepath.Dir(target)
		if parent != destDir {
			if _, ok := seenDirs[parent]; !ok {
				if err := os.MkdirAll(parent, 0o755); err != nil {
					return err
				}
				seenDirs[parent] = struct{}{}
			}
		}
		files = append(files, archiveEntry{gitMode: entry.GitMode, oid: entry.OID, path: entry.Path})
		targets = append(targets, target)
	}
	if len(files) == 0 {
		return nil
	}
	return forEachBlob(opCtx, repo, files, gitCommand, func(i int, data []byte) error {
		return writeBlobOnly(targets[i], files[i].gitMode, data)
	})
}

func WriteTreeBlobsToDir(ctx context.Context, repo, object, destDir string, paths []string, include func(string) bool) ([]string, error) {
	cleaned, err := normalizePathPrefixes(paths)
	if err != nil {
		return nil, err
	}
	opCtx, cancel := operationContext(ctx)
	defer cancel()

	files, targets, err := prepareFilteredTreeTargets(opCtx, repo, object, destDir, cleaned, include, gitCommand)
	if err != nil || len(files) == 0 {
		return nil, err
	}
	if err := forEachBlob(opCtx, repo, files, gitCommand, func(i int, data []byte) error {
		return writeBlobOnly(targets[i], files[i].gitMode, data)
	}); err != nil {
		return nil, err
	}
	written := make([]string, len(files))
	for i, f := range files {
		written[i] = f.path
	}
	return written, nil
}

func AcquireBaseTree(ctx context.Context, repo, treeOID, filterKey string, include func(string) bool) (*BaseTreeLease, error) {
	return acquireBaseTreeInParent(ctx, repo, treeOID, filterKey, "", include)
}

func acquireBaseTreeInParent(ctx context.Context, repo, treeOID, filterKey, tempParent string, include func(string) bool) (*BaseTreeLease, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if tempParent == "" {
		tempParent = os.TempDir()
	}
	maybeOpportunisticReapBaseTrees(tempParent)

	absRepo, err := filepath.Abs(repo)
	if err != nil {
		return nil, err
	}
	if resolved, evalErr := filepath.EvalSymlinks(absRepo); evalErr == nil {
		absRepo = resolved
	}
	slotDir := filepath.Join(tempParent, committedBaseDirName, baseSlotKey(absRepo, filterKey))
	if err := os.MkdirAll(slotDir, 0o755); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(slotDir, "base.lock")
	statePath := filepath.Join(slotDir, "state.json")
	treeDir := filepath.Join(slotDir, "tree")

	for attempt := 0; attempt < 3; attempt++ {
		f, err := acquireLockWithTimeout(ctx, lockPath, false)
		if err != nil {
			return nil, err
		}
		state, ok := readBaseTreeState(statePath)
		if ok && state.TreeOID == treeOID && state.FilterKey == filterKey && dirExists(treeDir) {
			resolvedDir := resolveEvalPath(treeDir)
			return &BaseTreeLease{
				Dir:     resolvedDir,
				TreeOID: treeOID,
				release: func() {
					_ = flock.Unlock(f)
					_ = f.Close()
				},
			}, nil
		}
		_ = flock.Unlock(f)
		_ = f.Close()

		wf, err := acquireLockWithTimeout(ctx, lockPath, true)
		if err != nil {
			return nil, err
		}
		syncErr := syncBaseTreeLocked(ctx, repo, absRepo, treeOID, filterKey, statePath, treeDir, tempParent, include)
		_ = flock.Unlock(wf)
		_ = wf.Close()
		if syncErr != nil {
			return nil, syncErr
		}
	}
	return nil, fmt.Errorf("committed base tree %s could not stabilize under concurrent updates", treeOID)
}

func syncBaseTreeLocked(ctx context.Context, repo, absRepo, treeOID, filterKey, statePath, treeDir, tempParent string, include func(string) bool) error {
	state, ok := readBaseTreeState(statePath)
	if ok && state.TreeOID == treeOID && state.FilterKey == filterKey && dirExists(treeDir) {
		return nil
	}

	opCtx, cancel := operationContext(ctx)
	defer cancel()

	if ok && state.TreeOID != "" && state.FilterKey == filterKey && dirExists(treeDir) {
		if err := incrementalSyncBaseTree(opCtx, repo, state.TreeOID, treeOID, treeDir, include); err == nil {
			return writeBaseTreeState(statePath, baseTreeState{
				RepoPath:  absRepo,
				TreeOID:   treeOID,
				FilterKey: filterKey,
				UpdatedAt: time.Now().Unix(),
			})
		}
	}

	_ = os.Remove(statePath)
	_ = removeTreeWritable(treeDir)
	if err := os.MkdirAll(treeDir, 0o755); err != nil {
		return err
	}
	if err := extractWithGitFilteredPaths(opCtx, repo, treeOID, treeDir, nil, include, gitCommand); err != nil {
		_ = removeTreeWritable(treeDir)
		return err
	}
	return writeBaseTreeState(statePath, baseTreeState{
		RepoPath:  absRepo,
		TreeOID:   treeOID,
		FilterKey: filterKey,
		UpdatedAt: time.Now().Unix(),
	})
}

func incrementalSyncBaseTree(ctx context.Context, repo, oldTree, newTree, treeDir string, include func(string) bool) error {
	deltas, err := DiffTree(ctx, repo, oldTree, newTree)
	if err != nil {
		return err
	}
	var toWrite []TreeDeltaEntry
	for _, d := range deltas {
		keep := d.Status != "D" && d.GitMode != symlinkMode && d.GitMode != gitlinkMode && (include == nil || include(d.Path))
		if !keep {
			target, err := safeJoin(treeDir, d.Path)
			if err != nil {
				return err
			}
			if removeErr := os.Remove(target); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
				return removeErr
			}
			pruneEmptyParentDirs(treeDir, filepath.Dir(target))
			continue
		}
		toWrite = append(toWrite, d)
	}
	if len(toWrite) == 0 {
		return nil
	}
	return WriteDeltaFiles(ctx, repo, toWrite, treeDir)
}

func pruneEmptyParentDirs(root, dir string) {
	cleanRoot := filepath.Clean(root)
	for cur := filepath.Clean(dir); cur != cleanRoot && strings.HasPrefix(cur, cleanRoot+string(os.PathSeparator)); cur = filepath.Dir(cur) {
		if err := os.Remove(cur); err != nil {
			return
		}
	}
}

func acquireLockWithTimeout(ctx context.Context, lockPath string, exclusive bool) (*os.File, error) {
	deadline := time.Now().Add(baseLockAcquireTimeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	for {
		f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
		if err == nil {
			if exclusive {
				err = flock.TryLock(f)
			} else {
				err = flock.TryLockShared(f)
			}
			if err == nil {
				return f, nil
			}
			_ = f.Close()
			if !errors.Is(err, flock.ErrLockBusy) {
				return nil, err
			}
		} else if !errors.Is(err, os.ErrPermission) {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("committed base tree lock busy on %s", filepath.Base(filepath.Dir(lockPath)))
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(25 * time.Millisecond):
		}
	}
}

func baseSlotKey(absRepo, filterKey string) string {
	sum := sha256.Sum256([]byte(absRepo + "\x00" + filterKey))
	return hex.EncodeToString(sum[:8])
}

func readBaseTreeState(statePath string) (baseTreeState, bool) {
	raw, err := os.ReadFile(statePath)
	if err != nil {
		return baseTreeState{}, false
	}
	var st baseTreeState
	if err := json.Unmarshal(raw, &st); err != nil || st.TreeOID == "" {
		return baseTreeState{}, false
	}
	return st, true
}

func writeBaseTreeState(statePath string, st baseTreeState) error {
	data, err := json.Marshal(st)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(statePath), "state-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	_ = os.Remove(statePath)
	if err := os.Rename(tmpName, statePath); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func dirExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func resolveEvalPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		abs = p
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	return abs
}

func maybeOpportunisticReapBaseTrees(tempParent string) {
	baseReapMu.Lock()
	now := time.Now()
	if now.Sub(lastBaseReapAt) < baseReapInterval {
		baseReapMu.Unlock()
		return
	}
	lastBaseReapAt = now
	baseReapMu.Unlock()

	baseRoot := filepath.Join(tempParent, committedBaseDirName)
	entries, err := os.ReadDir(baseRoot)
	if err != nil {
		return
	}
	start := time.Now()
	reaped := 0
	for _, entry := range entries {
		if time.Since(start) >= baseReapBudget || reaped >= baseReapMaxDirs {
			break
		}
		if !entry.IsDir() {
			continue
		}
		slotDir := filepath.Join(baseRoot, entry.Name())
		state, ok := readBaseTreeState(filepath.Join(slotDir, "state.json"))
		stale := false
		if ok && state.RepoPath != "" {
			if _, statErr := os.Stat(state.RepoPath); errors.Is(statErr, os.ErrNotExist) {
				stale = true
			} else if state.UpdatedAt > 0 && now.Sub(time.Unix(state.UpdatedAt, 0)) >= baseTreeMaxIdleAge {
				stale = true
			}
		} else if info, infoErr := entry.Info(); infoErr == nil && now.Sub(info.ModTime()) >= baseTreeMaxIdleAge {
			stale = true
		}
		if !stale {
			continue
		}
		lockPath := filepath.Join(slotDir, "base.lock")
		f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
		if err != nil {
			continue
		}
		lockErr := flock.TryLock(f)
		if lockErr != nil {
			_ = f.Close()
			continue
		}
		_ = flock.Unlock(f)
		_ = f.Close()
		if removeErr := removeTreeWritable(slotDir); removeErr == nil {
			reaped++
		}
	}
}

func ResolveGoImportClosureDirs(ctx context.Context, repo, treeOID string, seedDirs []string) ([]string, bool) {
	if len(seedDirs) == 0 {
		return nil, false
	}
	opCtx, cancel := operationContext(ctx)
	defer cancel()

	specs := []string{treeOID + ":go.mod", treeOID + ":go.sum", treeOID + ":go.work", treeOID + ":vendor"}
	types, err := batchCheckObjectTypes(opCtx, repo, specs)
	if err != nil || types[0] != "blob" || types[2] == "blob" || types[3] == "tree" {
		return nil, false
	}

	modOID, err := resolveBlobOID(opCtx, repo, treeOID+":go.mod")
	if err != nil {
		return nil, false
	}
	var modData []byte
	if err := forEachBlob(opCtx, repo, []archiveEntry{{gitMode: regularFileMode, oid: modOID, path: "go.mod"}}, gitCommand, func(_ int, data []byte) error {
		modData = data
		return nil
	}); err != nil {
		return nil, false
	}
	modPath, hasLocalReplace := parseGoModSummary(modData)
	if modPath == "" || hasLocalReplace {
		return nil, false
	}

	visited := make(map[string]bool, len(seedDirs)*4)
	queue := make([]string, 0, len(seedDirs)*4)
	enqueue := func(dir string) {
		clean := strings.TrimPrefix(path.Clean(filepath.ToSlash(strings.TrimSpace(dir))), "./")
		if clean == "" {
			clean = "."
		}
		if !visited[clean] {
			visited[clean] = true
			queue = append(queue, clean)
		}
	}
	for _, d := range seedDirs {
		enqueue(d)
	}

	fset := token.NewFileSet()
	for len(queue) > 0 {
		dir := queue[0]
		queue = queue[1:]
		goEntries, err := listDirectGoEntries(opCtx, repo, treeOID, dir)
		if err != nil {
			return nil, false
		}
		if len(goEntries) == 0 {
			continue
		}
		parseFailed := false
		if err := forEachBlob(opCtx, repo, goEntries, gitCommand, func(i int, data []byte) error {
			f, pErr := parser.ParseFile(fset, goEntries[i].path, data, parser.ImportsOnly)
			if pErr != nil || f == nil {
				parseFailed = true
				return nil
			}
			for _, imp := range f.Imports {
				val, uErr := strconv.Unquote(imp.Path.Value)
				if uErr != nil {
					continue
				}
				if val == modPath {
					enqueue(".")
				} else if strings.HasPrefix(val, modPath+"/") {
					enqueue(strings.TrimPrefix(val, modPath+"/"))
				}
			}
			return nil
		}); err != nil || parseFailed {
			return nil, false
		}
	}

	prefixes := make([]string, 0, len(visited)+2)
	prefixes = append(prefixes, "go.mod")
	if types[1] == "blob" {
		prefixes = append(prefixes, "go.sum")
	}
	hasRoot := visited["."]
	for dir := range visited {
		if dir == "." {
			continue
		}
		prefixes = append(prefixes, dir)
	}
	if hasRoot {
		rootFiles, err := listDirectRootBuildEntries(opCtx, repo, treeOID)
		if err != nil {
			return nil, false
		}
		prefixes = append(prefixes, rootFiles...)
	}
	sort.Strings(prefixes)
	return prefixes, true
}

func resolveBlobOID(ctx context.Context, repo, spec string) (string, error) {
	cmd := gitCommand(ctx, repo, "rev-parse", "--verify", spec)
	out, err := cmd.Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func parseGoModSummary(data []byte) (modPath string, hasLocalReplace bool) {
	for _, rawLine := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(rawLine)
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "module" && modPath == "" {
			modPath = strings.Trim(fields[1], `"`)
		}
		if strings.Contains(line, "=>") {
			_, rhs, _ := strings.Cut(line, "=>")
			rhsFields := strings.Fields(strings.TrimSpace(rhs))
			if len(rhsFields) > 0 {
				target := strings.Trim(rhsFields[0], `"`)
				if strings.HasPrefix(target, ".") || strings.HasPrefix(target, "/") || filepath.IsAbs(target) {
					hasLocalReplace = true
				}
			}
		}
	}
	return modPath, hasLocalReplace
}

func listDirectGoEntries(ctx context.Context, repo, object, dir string) ([]archiveEntry, error) {
	entries, err := listDirectDirEntries(ctx, repo, object, dir)
	if err != nil {
		return nil, err
	}
	var out []archiveEntry
	for _, e := range entries {
		if e.gitMode == symlinkMode {
			continue
		}
		if strings.HasSuffix(e.path, ".go") && !strings.HasSuffix(e.path, "_test.go") {
			out = append(out, e)
		}
	}
	return out, nil
}

func listDirectRootBuildEntries(ctx context.Context, repo, object string) ([]string, error) {
	entries, err := listDirectDirEntries(ctx, repo, object, ".")
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.gitMode == symlinkMode || strings.HasSuffix(e.path, "_test.go") {
			continue
		}
		out = append(out, e.path)
	}
	return out, nil
}

func listDirectDirEntries(ctx context.Context, repo, object, dir string) ([]archiveEntry, error) {
	args := []string{"ls-tree", "-z", object}
	if dir != "" && dir != "." {
		args = append(args, dir+"/")
	}
	cmd := gitCommand(ctx, repo, args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	var stderr cappedBuffer
	cmd.Stderr = &stderr
	proc := &ownedGitCommand{cmd: cmd, stdout: stdout}
	if err := proc.start(ctx); err != nil {
		_ = stdout.Close()
		return nil, commandError(ctx, "git ls-tree dir start", err)
	}
	r := bufio.NewReaderSize(stdout, gitPipeBufferSize)
	var entries []archiveEntry
	for {
		rec, rErr := r.ReadSlice(0)
		if rErr == io.EOF && len(rec) == 0 {
			break
		}
		if rErr != nil {
			proc.finish(true)
			return nil, commandError(ctx, "read git ls-tree dir", rErr)
		}
		raw := rec[:len(rec)-1]
		tab := bytes.IndexByte(raw, '\t')
		if tab < 0 {
			continue
		}
		header := strings.Fields(string(raw[:tab]))
		if len(header) != 3 || header[1] != "blob" {
			continue
		}
		entry, ok, pErr := parseArchiveRecord(raw)
		if pErr != nil {
			proc.finish(true)
			return nil, pErr
		}
		if ok {
			entries = append(entries, entry)
		}
	}
	if waitErr := proc.wait(); waitErr != nil {
		return nil, fmt.Errorf("git ls-tree dir: %w (%s)", waitErr, stderr.String())
	}
	return entries, nil
}
