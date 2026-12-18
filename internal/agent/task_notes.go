package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"firstfoundation.si/trantor/internal/abi"
)

const (
	ToolTaskNotes     = "task_notes"
	EngineTaskNotes   = "agent.task_notes"
	RungNameTaskNotes = "tasknotes"
	taskNotesToolRank = 24

	MaxNotesSectionChars      = 1200
	maxWrittenProvenanceNotes = 4
	maxReadProvenanceNotes    = 3

	defaultTaskNotesReadLimit   = 200
	maxTaskNotesReadLimit       = 500
	defaultTaskNotesSearchLimit = 20
	maxTaskNotesSearchLimit     = 100
	maxTaskNotesSnippetChars    = 300

	taskNotesManifestVersion = 1
	taskNotesForksDirName    = ".forks"
	taskNotesStagingPrefix   = ".staging-"
	taskNotesManifestFile    = "manifest.json"
	taskNotesGitSubdir       = "trantor-notes"
)

type NoteProofKind string

const (
	NoteProofFull       NoteProofKind = "full"
	NoteProofFullRead   NoteProofKind = "full-read"
	NoteProofPartial    NoteProofKind = "partial"
	NoteProofCompacted  NoteProofKind = "compacted"
	NoteProofEffectOnly NoteProofKind = "effect-only"
)

type TaskNotesOwner struct {
	ID        string `json:"id"`
	Timestamp string `json:"timestamp"`
}

type TaskNotesScope struct {
	Root  string `json:"root"`
	Scope string `json:"scope"`
}

type TaskNotesAddress struct {
	Root  string `json:"root"`
	Scope string `json:"scope"`
	Path  string `json:"path"`
}

type TaskNotesFileIdentity struct {
	Size            int64 `json:"size"`
	ModTimeUnixNano int64 `json:"mtime_ns"`
}

type TaskNotesSeed struct {
	Path     string                `json:"path"`
	Source   TaskNotesAddress      `json:"source"`
	Lineage  TaskNotesAddress      `json:"lineage"`
	SHA256   string                `json:"sha256"`
	Identity TaskNotesFileIdentity `json:"identity"`
}

type TaskNotesManifest struct {
	Version int             `json:"version"`
	Kind    string          `json:"kind"`
	Owner   TaskNotesOwner  `json:"owner"`
	Root    string          `json:"root"`
	Scope   string          `json:"scope"`
	Source  *TaskNotesScope `json:"source,omitempty"`
	Seeds   []TaskNotesSeed `json:"seeds"`
	Absent  []string        `json:"absent,omitempty"`
}

type TaskNotesAccess struct {
	Kind      string
	Inherited bool
	Scope     TaskNotesScope
	RelPath   string
	AbsPath   string
}

type TaskNoteEntry struct {
	Path      string `json:"path"`
	AbsPath   string `json:"abs_path"`
	Scope     string `json:"scope"`
	Inherited bool   `json:"inherited"`
	Bytes     int64  `json:"bytes"`
	SHA256    string `json:"sha256,omitempty"`
}

type TaskNoteReadResult struct {
	Path       string `json:"path"`
	AbsPath    string `json:"abs_path"`
	Scope      string `json:"scope"`
	Inherited  bool   `json:"inherited"`
	Offset     int    `json:"offset"`
	Limit      int    `json:"limit"`
	TotalLines int    `json:"total_lines"`
	Truncated  bool   `json:"truncated"`
	FullRead   bool   `json:"full_read"`
	SHA256     string `json:"sha256"`
	Content    string `json:"content"`
}

type TaskNoteWriteResult struct {
	Status    string `json:"status"`
	Op        string `json:"op"`
	Path      string `json:"path"`
	AbsPath   string `json:"abs_path"`
	Scope     string `json:"scope"`
	Adopted   bool   `json:"adopted"`
	Bytes     int64  `json:"bytes"`
	SHA256    string `json:"sha256"`
	CreatedAt string `json:"updated_at"`
}

type TaskNoteSearchMatch struct {
	Path      string `json:"path"`
	AbsPath   string `json:"abs_path"`
	Scope     string `json:"scope"`
	Inherited bool   `json:"inherited"`
	Score     int    `json:"score"`
	Line      int    `json:"line"`
	Snippet   string `json:"snippet"`
}

type TaskNotesTouch struct {
	Op         string
	RelPath    string
	AbsPath    string
	Scope      TaskNotesScope
	EntryID    string
	FullRead   bool
	InRetained bool
}

type TaskNotesStoreConfig struct {
	WorkDir      string
	RootOverride string
	Owner        TaskNotesOwner
	Fork         bool
	ParentScope  *TaskNotesScope
}

type TaskNotesStore struct {
	mu       sync.RWMutex
	binding  TaskNotesManifest
	owned    map[string]struct{}
	touches  []TaskNotesTouch
	nowFunc  func() time.Time
	touchSeq int
}

func ResolveTaskNotesRoot(workDir string) (string, error) {
	if strings.TrimSpace(workDir) == "" {
		wd, err := os.Getwd()
		if err != nil {
			return "", err
		}
		workDir = wd
	}
	absDir, err := filepath.Abs(workDir)
	if err != nil {
		return "", err
	}
	absDir = canonicalTaskNotesPath(absDir)
	if commonDir, ok := resolveGitCommonDir(absDir); ok {
		return filepath.Join(canonicalTaskNotesPath(commonDir), taskNotesGitSubdir), nil
	}
	return filepath.Join(absDir, ".trantor", "notes"), nil
}

func resolveGitCommonDir(startDir string) (string, bool) {
	cur := startDir
	for {
		dotGit := filepath.Join(cur, ".git")
		info, err := os.Stat(dotGit)
		if err == nil {
			if info.IsDir() {
				return dotGit, true
			}
			gitDir, ok := parseGitDirFile(cur, dotGit)
			if !ok {
				return "", false
			}
			commonFile := filepath.Join(gitDir, "commondir")
			if rawCommon, err := os.ReadFile(commonFile); err == nil {
				rel := strings.TrimSpace(string(rawCommon))
				if rel != "" {
					if filepath.IsAbs(rel) {
						return filepath.Clean(rel), true
					}
					return filepath.Clean(filepath.Join(gitDir, rel)), true
				}
			}
			return gitDir, true
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", false
		}
		cur = parent
	}
}

func parseGitDirFile(repoDir, dotGitPath string) (string, bool) {
	raw, err := os.ReadFile(dotGitPath)
	if err != nil {
		return "", false
	}
	line := strings.TrimSpace(string(raw))
	const prefix = "gitdir:"
	if len(line) < len(prefix) || !strings.EqualFold(line[:len(prefix)], prefix) {
		return "", false
	}
	target := strings.TrimSpace(line[len(prefix):])
	if target == "" {
		return "", false
	}
	if filepath.IsAbs(target) {
		return filepath.Clean(target), true
	}
	return filepath.Clean(filepath.Join(repoDir, target)), true
}

func canonicalTaskNotesPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		return filepath.Clean(p)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	parent := filepath.Dir(abs)
	if parent == abs {
		return abs
	}
	return filepath.Join(canonicalTaskNotesPath(parent), filepath.Base(abs))
}

func ForkScopePath(owner TaskNotesOwner) string {
	ts := strings.TrimSpace(owner.Timestamp)
	if parsed, err := time.Parse(time.RFC3339Nano, ts); err == nil {
		ts = parsed.UTC().Format("2006-01-02T15-04-05-000Z")
	} else {
		ts = strings.NewReplacer(":", "-", ".", "-").Replace(ts)
	}
	id := url.PathEscape(strings.TrimSpace(owner.ID))
	if id == "" {
		id = "fork"
	}
	return path.Join(taskNotesForksDirName, ts+"_"+id, "notes")
}

func ScopeDirectory(scope TaskNotesScope) string {
	if scope.Scope == "" {
		return filepath.Clean(scope.Root)
	}
	return filepath.Join(scope.Root, filepath.FromSlash(scope.Scope))
}

func ForkContainerDirectory(scope TaskNotesScope) string {
	return filepath.Dir(ScopeDirectory(scope))
}

func NormalizeNoteRelativePath(raw string) (string, error) {
	if raw == "" || strings.ContainsRune(raw, '\x00') {
		return "", fmt.Errorf("invalid note path %q: must be a non-empty relative path", raw)
	}
	if filepath.IsAbs(raw) || strings.HasPrefix(raw, "/") || strings.HasPrefix(raw, `\`) || hasWindowsDrive(raw) {
		return "", fmt.Errorf("invalid note path %q: absolute paths are not allowed", raw)
	}
	for _, seg := range strings.FieldsFunc(raw, func(r rune) bool { return r == '/' || r == '\\' }) {
		if seg == ".." {
			return "", fmt.Errorf("invalid note path %q: path traversal is not allowed", raw)
		}
	}
	cleaned := path.Clean(strings.ReplaceAll(raw, `\`, "/"))
	cleaned = strings.TrimPrefix(cleaned, "./")
	if cleaned == "" || cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return "", fmt.Errorf("invalid note path %q: must stay inside notes scope", raw)
	}
	if isManagedForksSegment(cleaned) {
		return "", fmt.Errorf("invalid note path %q: must stay outside managed .forks paths", raw)
	}
	return cleaned, nil
}

func hasWindowsDrive(p string) bool {
	if len(p) < 2 {
		return false
	}
	c := p[0]
	return ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) && p[1] == ':'
}

func isManagedForksSegment(cleanSlash string) bool {
	first := cleanSlash
	if idx := strings.IndexByte(cleanSlash, '/'); idx >= 0 {
		first = cleanSlash[:idx]
	}
	if runtime.GOOS == "windows" {
		return strings.EqualFold(first, taskNotesForksDirName)
	}
	return first == taskNotesForksDirName
}

func pathInsideDir(dir, target string) bool {
	rel, err := filepath.Rel(dir, target)
	if err != nil {
		return false
	}
	if rel == "." || rel == "" {
		return true
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return false
	}
	return true
}

func resolveNotePathInScope(scope TaskNotesScope, rel string) (string, error) {
	norm, err := NormalizeNoteRelativePath(rel)
	if err != nil {
		return "", err
	}
	dir := ScopeDirectory(scope)
	target := filepath.Join(dir, filepath.FromSlash(norm))
	canonDir := canonicalTaskNotesPath(dir)
	canonTarget := canonicalTaskNotesPath(target)
	if !pathInsideDir(canonDir, canonTarget) {
		return "", fmt.Errorf("note path %q escapes scope %q", rel, dir)
	}
	if scope.Scope == "" {
		forksCanon := canonicalTaskNotesPath(filepath.Join(scope.Root, taskNotesForksDirName))
		if pathInsideDir(forksCanon, canonTarget) {
			return "", fmt.Errorf("note path %q enters managed .forks directory", rel)
		}
	}
	return target, nil
}

func noteLookupKey(rel string) string {
	if runtime.GOOS == "windows" {
		return strings.ToLower(rel)
	}
	return rel
}

func fileIdentityFromInfo(info os.FileInfo) TaskNotesFileIdentity {
	return TaskNotesFileIdentity{
		Size:            info.Size(),
		ModTimeUnixNano: info.ModTime().UnixNano(),
	}
}

func fileSHA256(p string) (string, error) {
	f, err := os.Open(p)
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

func ReadTaskNotesManifest(scopeDir string) (*TaskNotesManifest, error) {
	manifestPath := filepath.Join(filepath.Dir(scopeDir), taskNotesManifestFile)
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var m TaskNotesManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	if m.Version != taskNotesManifestVersion || m.Kind != "fork" || strings.TrimSpace(m.Owner.ID) == "" {
		return nil, fmt.Errorf("invalid fork manifest at %s", manifestPath)
	}
	return &m, nil
}

func NewTaskNotesStore(cfg TaskNotesStoreConfig) (*TaskNotesStore, error) {
	root := strings.TrimSpace(cfg.RootOverride)
	if root == "" {
		resolved, err := ResolveTaskNotesRoot(cfg.WorkDir)
		if err != nil {
			return nil, err
		}
		root = resolved
	} else {
		root = canonicalTaskNotesPath(root)
	}

	owner := cfg.Owner
	if strings.TrimSpace(owner.ID) == "" {
		owner.ID = "default"
	}
	if strings.TrimSpace(owner.Timestamp) == "" {
		owner.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}

	binding := TaskNotesManifest{
		Version: taskNotesManifestVersion,
		Kind:    "project",
		Owner:   owner,
		Root:    root,
		Scope:   "",
		Seeds:   []TaskNotesSeed{},
	}

	if cfg.Fork {
		parent := cfg.ParentScope
		if parent == nil {
			parent = &TaskNotesScope{Root: root, Scope: ""}
		}
		binding.Kind = "fork"
		binding.Scope = ForkScopePath(owner)
		binding.Source = &TaskNotesScope{Root: parent.Root, Scope: parent.Scope}
	}

	owned := make(map[string]struct{})
	if binding.Kind == "fork" {
		if existing, err := ReadTaskNotesManifest(ScopeDirectory(TaskNotesScope{Root: binding.Root, Scope: binding.Scope})); err == nil && existing != nil {
			if existing.Owner == binding.Owner {
				binding = *existing
				for _, seed := range existing.Seeds {
					owned[noteLookupKey(seed.Path)] = struct{}{}
				}
			}
		}
	}

	return &TaskNotesStore{
		binding: binding,
		owned:   owned,
		nowFunc: func() time.Time { return time.Now().UTC() },
	}, nil
}

func (s *TaskNotesStore) Fork(owner TaskNotesOwner) (*TaskNotesStore, error) {
	s.mu.RLock()
	parentScope := TaskNotesScope{Root: s.binding.Root, Scope: s.binding.Scope}
	root := s.binding.Root
	s.mu.RUnlock()
	return NewTaskNotesStore(TaskNotesStoreConfig{
		RootOverride: root,
		Owner:        owner,
		Fork:         true,
		ParentScope:  &parentScope,
	})
}

func (s *TaskNotesStore) Root() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.binding.Root
}

func (s *TaskNotesStore) Scope() TaskNotesScope {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return TaskNotesScope{Root: s.binding.Root, Scope: s.binding.Scope}
}

func (s *TaskNotesStore) Directory() string {
	return ScopeDirectory(s.Scope())
}

func (s *TaskNotesStore) Binding() TaskNotesManifest {
	s.mu.RLock()
	defer s.mu.RUnlock()
	cp := s.binding
	cp.Seeds = append([]TaskNotesSeed(nil), s.binding.Seeds...)
	cp.Absent = append([]string(nil), s.binding.Absent...)
	if s.binding.Source != nil {
		src := *s.binding.Source
		cp.Source = &src
	}
	return cp
}

func (s *TaskNotesStore) Touches() []TaskNotesTouch {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]TaskNotesTouch, len(s.touches))
	copy(out, s.touches)
	return out
}

func (s *TaskNotesStore) recordTouchLocked(op, rel, abs string, scope TaskNotesScope, fullRead bool) {
	s.touchSeq++
	s.touches = append(s.touches, TaskNotesTouch{
		Op:       op,
		RelPath:  rel,
		AbsPath:  abs,
		Scope:    scope,
		EntryID:  fmt.Sprintf("note-touch-%d", s.touchSeq),
		FullRead: fullRead,
	})
}

func (s *TaskNotesStore) ownScopeLocked() TaskNotesScope {
	return TaskNotesScope{Root: s.binding.Root, Scope: s.binding.Scope}
}

func (s *TaskNotesStore) ownsPathLocked(rel string) bool {
	if s.binding.Kind == "project" {
		return true
	}
	if _, ok := s.owned[noteLookupKey(rel)]; ok {
		return true
	}
	p, err := resolveNotePathInScope(s.ownScopeLocked(), rel)
	if err != nil {
		return false
	}
	_, err = os.Stat(p)
	return err == nil
}

func (s *TaskNotesStore) resolveInheritedLocked(rel string) (*TaskNotesScope, string, bool) {
	if s.binding.Kind != "fork" || s.binding.Source == nil {
		return nil, "", false
	}
	cur := s.binding.Source
	visited := make(map[string]struct{})
	for cur != nil {
		key := ScopeDirectory(*cur)
		if _, seen := visited[key]; seen {
			break
		}
		visited[key] = struct{}{}
		p, err := resolveNotePathInScope(*cur, rel)
		if err == nil {
			if info, err := os.Stat(p); err == nil && !info.IsDir() {
				cp := *cur
				return &cp, p, true
			}
		}
		if cur.Scope == "" {
			break
		}
		m, err := ReadTaskNotesManifest(ScopeDirectory(*cur))
		if err != nil || m == nil {
			rootScope := TaskNotesScope{Root: cur.Root, Scope: ""}
			cur = &rootScope
			continue
		}
		cur = m.Source
	}
	return nil, "", false
}

func (s *TaskNotesStore) Access(rawPath string) (TaskNotesAccess, error) {
	rel, err := NormalizeNoteRelativePath(rawPath)
	if err != nil {
		return TaskNotesAccess{}, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.accessLocked(rel)
}

func (s *TaskNotesStore) accessLocked(rel string) (TaskNotesAccess, error) {
	ownScope := s.ownScopeLocked()
	if s.ownsPathLocked(rel) {
		abs, err := resolveNotePathInScope(ownScope, rel)
		if err != nil {
			return TaskNotesAccess{}, err
		}
		return TaskNotesAccess{
			Kind:      "own",
			Inherited: false,
			Scope:     ownScope,
			RelPath:   rel,
			AbsPath:   abs,
		}, nil
	}
	if srcScope, abs, ok := s.resolveInheritedLocked(rel); ok {
		return TaskNotesAccess{
			Kind:      "inherited",
			Inherited: true,
			Scope:     *srcScope,
			RelPath:   rel,
			AbsPath:   abs,
		}, nil
	}
	abs, err := resolveNotePathInScope(ownScope, rel)
	if err != nil {
		return TaskNotesAccess{}, err
	}
	return TaskNotesAccess{
		Kind:      "own",
		Inherited: false,
		Scope:     ownScope,
		RelPath:   rel,
		AbsPath:   abs,
	}, nil
}

func copyFileVerified(srcPath, dstPath string, rel string, srcScope TaskNotesScope) (TaskNotesSeed, error) {
	beforeInfo, err := os.Stat(srcPath)
	if err != nil {
		return TaskNotesSeed{}, err
	}
	beforeID := fileIdentityFromInfo(beforeInfo)

	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return TaskNotesSeed{}, err
	}

	in, err := os.Open(srcPath)
	if err != nil {
		return TaskNotesSeed{}, err
	}
	defer in.Close()

	out, err := os.OpenFile(dstPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return TaskNotesSeed{}, err
	}

	h := sha256.New()
	_, copyErr := io.Copy(io.MultiWriter(out, h), in)
	closeErr := out.Close()
	if copyErr != nil {
		_ = os.Remove(dstPath)
		return TaskNotesSeed{}, copyErr
	}
	if closeErr != nil {
		_ = os.Remove(dstPath)
		return TaskNotesSeed{}, closeErr
	}

	afterInfo, err := os.Stat(srcPath)
	if err != nil {
		_ = os.Remove(dstPath)
		return TaskNotesSeed{}, err
	}
	if fileIdentityFromInfo(afterInfo) != beforeID {
		_ = os.Remove(dstPath)
		return TaskNotesSeed{}, fmt.Errorf("source note %s changed during copy", srcPath)
	}

	_ = os.Chtimes(dstPath, beforeInfo.ModTime(), beforeInfo.ModTime())
	dstInfo, err := os.Stat(dstPath)
	if err != nil {
		_ = os.Remove(dstPath)
		return TaskNotesSeed{}, err
	}

	addr := TaskNotesAddress{Root: srcScope.Root, Scope: srcScope.Scope, Path: rel}
	return TaskNotesSeed{
		Path:     rel,
		Source:   addr,
		Lineage:  addr,
		SHA256:   hex.EncodeToString(h.Sum(nil)),
		Identity: fileIdentityFromInfo(dstInfo),
	}, nil
}

func writeFileExclusive(p string, data []byte) error {
	f, err := os.OpenFile(p, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, writeErr := f.Write(data)
	closeErr := f.Close()
	if writeErr != nil {
		_ = os.Remove(p)
		return writeErr
	}
	if closeErr != nil {
		_ = os.Remove(p)
		return closeErr
	}
	return nil
}

func atomicWriteTaskNoteFile(dstPath string, data []byte) error {
	dir := filepath.Dir(dstPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, taskNotesStagingPrefix+"*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	success := false
	defer func() {
		if !success {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, dstPath); err != nil {
		return err
	}
	success = true
	return nil
}

func (s *TaskNotesStore) Snapshot(relPaths []string) (TaskNotesManifest, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.binding.Kind != "fork" {
		return s.binding, nil
	}
	ownScope := s.ownScopeLocked()
	container := ForkContainerDirectory(ownScope)
	if existing, err := ReadTaskNotesManifest(ScopeDirectory(ownScope)); err == nil && existing != nil {
		if existing.Owner == s.binding.Owner {
			s.binding = *existing
			return s.binding, nil
		}
		return TaskNotesManifest{}, fmt.Errorf("preserving unexpected notes manifest at %s", container)
	}
	if _, err := os.Lstat(container); err == nil {
		return TaskNotesManifest{}, fmt.Errorf("incomplete notes snapshot: preserving unexpected data at %s", container)
	}

	forksDir := filepath.Dir(container)
	if err := os.MkdirAll(forksDir, 0o755); err != nil {
		return TaskNotesManifest{}, err
	}
	stageDir, err := os.MkdirTemp(forksDir, taskNotesStagingPrefix)
	if err != nil {
		return TaskNotesManifest{}, err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(stageDir)
		}
	}()

	stageNotesDir := filepath.Join(stageDir, "notes")
	if err := os.MkdirAll(stageNotesDir, 0o755); err != nil {
		return TaskNotesManifest{}, err
	}

	seeds := make([]TaskNotesSeed, 0, len(relPaths))
	seen := make(map[string]struct{}, len(relPaths))
	for _, raw := range relPaths {
		rel, err := NormalizeNoteRelativePath(raw)
		if err != nil {
			return TaskNotesManifest{}, err
		}
		key := noteLookupKey(rel)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		srcScope, srcAbs, ok := s.resolveInheritedLocked(rel)
		if !ok {
			return TaskNotesManifest{}, fmt.Errorf("cannot snapshot missing source note %q", rel)
		}
		dstStagePath := filepath.Join(stageNotesDir, filepath.FromSlash(rel))
		seed, err := copyFileVerified(srcAbs, dstStagePath, rel, *srcScope)
		if err != nil {
			return TaskNotesManifest{}, err
		}
		seeds = append(seeds, seed)
	}

	complete := s.binding
	complete.Seeds = seeds
	manifestBytes, err := json.MarshalIndent(complete, "", "  ")
	if err != nil {
		return TaskNotesManifest{}, err
	}
	if err := writeFileExclusive(filepath.Join(stageDir, taskNotesManifestFile), manifestBytes); err != nil {
		return TaskNotesManifest{}, err
	}
	if err := os.Rename(stageDir, container); err != nil {
		return TaskNotesManifest{}, err
	}
	published = true
	s.binding = complete
	for _, seed := range seeds {
		s.owned[noteLookupKey(seed.Path)] = struct{}{}
	}
	return s.binding, nil
}

func (s *TaskNotesStore) ensureForkContainerLocked(initialSeed *TaskNotesSeed, stageSourceAbs string, stageRel string) error {
	if s.binding.Kind != "fork" {
		return nil
	}
	ownScope := s.ownScopeLocked()
	container := ForkContainerDirectory(ownScope)
	manifestPath := filepath.Join(container, taskNotesManifestFile)

	if _, err := os.Stat(manifestPath); err == nil {
		existing, err := ReadTaskNotesManifest(ScopeDirectory(ownScope))
		if err != nil || existing == nil || existing.Owner != s.binding.Owner {
			return fmt.Errorf("preserving unexpected notes manifest at %s", manifestPath)
		}
		return nil
	}

	if _, err := os.Lstat(container); err == nil {
		return fmt.Errorf("incomplete notes snapshot: preserving unexpected data at %s", container)
	}

	forksDir := filepath.Dir(container)
	if err := os.MkdirAll(forksDir, 0o755); err != nil {
		return err
	}
	stageDir, err := os.MkdirTemp(forksDir, taskNotesStagingPrefix)
	if err != nil {
		return err
	}
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(stageDir)
		}
	}()

	stageNotesDir := filepath.Join(stageDir, "notes")
	if err := os.MkdirAll(stageNotesDir, 0o755); err != nil {
		return err
	}

	complete := s.binding
	if initialSeed != nil && stageSourceAbs != "" && stageRel != "" {
		dstStagePath := filepath.Join(stageNotesDir, filepath.FromSlash(stageRel))
		seed, err := copyFileVerified(stageSourceAbs, dstStagePath, stageRel, TaskNotesScope{
			Root:  initialSeed.Source.Root,
			Scope: initialSeed.Source.Scope,
		})
		if err != nil {
			return err
		}
		*initialSeed = seed
		complete.Seeds = upsertSeed(complete.Seeds, seed)
	}

	manifestBytes, err := json.MarshalIndent(complete, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFileExclusive(filepath.Join(stageDir, taskNotesManifestFile), manifestBytes); err != nil {
		return err
	}
	if err := os.Rename(stageDir, container); err != nil {
		return err
	}
	published = true
	s.binding = complete
	return nil
}

func upsertSeed(seeds []TaskNotesSeed, seed TaskNotesSeed) []TaskNotesSeed {
	out := make([]TaskNotesSeed, 0, len(seeds)+1)
	key := noteLookupKey(seed.Path)
	for _, item := range seeds {
		if noteLookupKey(item.Path) != key {
			out = append(out, item)
		}
	}
	out = append(out, seed)
	return out
}

func (s *TaskNotesStore) persistForkManifestLocked() error {
	if s.binding.Kind != "fork" {
		return nil
	}
	container := ForkContainerDirectory(s.ownScopeLocked())
	manifestPath := filepath.Join(container, taskNotesManifestFile)
	data, err := json.MarshalIndent(s.binding, "", "  ")
	if err != nil {
		return err
	}
	return atomicWriteTaskNoteFile(manifestPath, data)
}

func (s *TaskNotesStore) Adopt(rawPath string) (bool, error) {
	rel, err := NormalizeNoteRelativePath(rawPath)
	if err != nil {
		return false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.adoptLocked(rel)
}

func (s *TaskNotesStore) adoptLocked(rel string) (bool, error) {
	if s.binding.Kind != "fork" {
		return false, nil
	}
	acc, err := s.accessLocked(rel)
	if err != nil {
		return false, err
	}
	if !acc.Inherited {
		return false, nil
	}

	ownScope := s.ownScopeLocked()
	container := ForkContainerDirectory(ownScope)
	manifestPath := filepath.Join(container, taskNotesManifestFile)

	if _, err := os.Stat(manifestPath); errors.Is(err, os.ErrNotExist) {
		seed := TaskNotesSeed{
			Path:   rel,
			Source: TaskNotesAddress{Root: acc.Scope.Root, Scope: acc.Scope.Scope, Path: rel},
		}
		if err := s.ensureForkContainerLocked(&seed, acc.AbsPath, rel); err != nil {
			return false, err
		}
		s.owned[noteLookupKey(rel)] = struct{}{}
		dstAbs, _ := resolveNotePathInScope(ownScope, rel)
		s.recordTouchLocked("adopt", rel, dstAbs, ownScope, false)
		return true, nil
	}

	dstAbs, err := resolveNotePathInScope(ownScope, rel)
	if err != nil {
		return false, err
	}
	if err := os.MkdirAll(filepath.Dir(dstAbs), 0o755); err != nil {
		return false, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(dstAbs), taskNotesStagingPrefix+"*")
	if err != nil {
		return false, err
	}
	tmpPath := tmp.Name()
	_ = tmp.Close()
	_ = os.Remove(tmpPath)

	seed, err := copyFileVerified(acc.AbsPath, tmpPath, rel, acc.Scope)
	if err != nil {
		return false, err
	}
	if err := os.Rename(tmpPath, dstAbs); err != nil {
		_ = os.Remove(tmpPath)
		return false, err
	}
	s.binding.Seeds = upsertSeed(s.binding.Seeds, seed)
	if err := s.persistForkManifestLocked(); err != nil {
		return false, err
	}
	s.owned[noteLookupKey(rel)] = struct{}{}
	s.recordTouchLocked("adopt", rel, dstAbs, ownScope, false)
	return true, nil
}

func (s *TaskNotesStore) Read(rawPath string, offset, limit int) (TaskNoteReadResult, error) {
	rel, err := NormalizeNoteRelativePath(rawPath)
	if err != nil {
		return TaskNoteReadResult{}, err
	}
	if offset < 1 {
		offset = 1
	}
	if limit <= 0 {
		limit = defaultTaskNotesReadLimit
	}
	if limit > maxTaskNotesReadLimit {
		limit = maxTaskNotesReadLimit
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	acc, err := s.accessLocked(rel)
	if err != nil {
		return TaskNoteReadResult{}, err
	}
	raw, err := os.ReadFile(acc.AbsPath)
	if err != nil {
		return TaskNoteReadResult{}, err
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:])

	content := string(raw)
	lines := strings.Split(strings.TrimRight(content, "\n"), "\n")
	totalLines := len(lines)
	if content == "" {
		lines = nil
		totalLines = 0
	}
	startIdx := offset - 1
	if startIdx > totalLines {
		startIdx = totalLines
	}
	endIdx := startIdx + limit
	if endIdx > totalLines {
		endIdx = totalLines
	}
	truncated := endIdx < totalLines
	var slice []string
	if startIdx < endIdx {
		slice = lines[startIdx:endIdx]
	}
	fullRead := offset == 1 && !truncated
	s.recordTouchLocked("read", rel, acc.AbsPath, acc.Scope, fullRead)

	return TaskNoteReadResult{
		Path:       rel,
		AbsPath:    filepath.ToSlash(acc.AbsPath),
		Scope:      filepath.ToSlash(ScopeDirectory(acc.Scope)),
		Inherited:  acc.Inherited,
		Offset:     offset,
		Limit:      limit,
		TotalLines: totalLines,
		Truncated:  truncated,
		FullRead:   fullRead,
		SHA256:     digest,
		Content:    strings.Join(slice, "\n"),
	}, nil
}

func (s *TaskNotesStore) Write(rawPath, content string) (TaskNoteWriteResult, error) {
	rel, err := NormalizeNoteRelativePath(rawPath)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	adopted, err := s.adoptLocked(rel)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}
	if err := s.ensureForkContainerLocked(nil, "", ""); err != nil {
		return TaskNoteWriteResult{}, err
	}

	ownScope := s.ownScopeLocked()
	dstAbs, err := resolveNotePathInScope(ownScope, rel)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}
	data := []byte(content)
	if err := atomicWriteTaskNoteFile(dstAbs, data); err != nil {
		return TaskNoteWriteResult{}, err
	}
	s.owned[noteLookupKey(rel)] = struct{}{}
	s.recordTouchLocked("write", rel, dstAbs, ownScope, false)

	sum := sha256.Sum256(data)
	return TaskNoteWriteResult{
		Status:    "ok",
		Op:        "write",
		Path:      rel,
		AbsPath:   filepath.ToSlash(dstAbs),
		Scope:     filepath.ToSlash(ScopeDirectory(ownScope)),
		Adopted:   adopted,
		Bytes:     int64(len(data)),
		SHA256:    hex.EncodeToString(sum[:]),
		CreatedAt: s.nowFunc().Format(time.RFC3339),
	}, nil
}

func (s *TaskNotesStore) Append(rawPath, content string) (TaskNoteWriteResult, error) {
	rel, err := NormalizeNoteRelativePath(rawPath)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	adopted, err := s.adoptLocked(rel)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}
	if err := s.ensureForkContainerLocked(nil, "", ""); err != nil {
		return TaskNoteWriteResult{}, err
	}

	ownScope := s.ownScopeLocked()
	dstAbs, err := resolveNotePathInScope(ownScope, rel)
	if err != nil {
		return TaskNoteWriteResult{}, err
	}
	existing, err := os.ReadFile(dstAbs)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return TaskNoteWriteResult{}, err
	}
	var combined strings.Builder
	combined.Write(existing)
	if len(existing) > 0 && !strings.HasSuffix(string(existing), "\n") && !strings.HasPrefix(content, "\n") {
		combined.WriteByte('\n')
	}
	combined.WriteString(content)
	data := []byte(combined.String())
	if err := atomicWriteTaskNoteFile(dstAbs, data); err != nil {
		return TaskNoteWriteResult{}, err
	}
	s.owned[noteLookupKey(rel)] = struct{}{}
	s.recordTouchLocked("append", rel, dstAbs, ownScope, false)

	sum := sha256.Sum256(data)
	return TaskNoteWriteResult{
		Status:    "ok",
		Op:        "append",
		Path:      rel,
		AbsPath:   filepath.ToSlash(dstAbs),
		Scope:     filepath.ToSlash(ScopeDirectory(ownScope)),
		Adopted:   adopted,
		Bytes:     int64(len(data)),
		SHA256:    hex.EncodeToString(sum[:]),
		CreatedAt: s.nowFunc().Format(time.RFC3339),
	}, nil
}

func (s *TaskNotesStore) List() ([]TaskNoteEntry, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.listLocked()
}

func (s *TaskNotesStore) listLocked() ([]TaskNoteEntry, error) {
	byKey := make(map[string]TaskNoteEntry)

	collectScope := func(scope TaskNotesScope, inherited bool) error {
		dir := ScopeDirectory(scope)
		if _, err := os.Stat(dir); errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return filepath.WalkDir(dir, func(p string, d os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return nil
			}
			if d.IsDir() {
				if p != dir && scope.Scope == "" && isManagedForksSegment(d.Name()) {
					return filepath.SkipDir
				}
				if strings.HasPrefix(d.Name(), taskNotesStagingPrefix) {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasPrefix(d.Name(), taskNotesStagingPrefix) {
				return nil
			}
			relOS, err := filepath.Rel(dir, p)
			if err != nil {
				return nil
			}
			rel, err := NormalizeNoteRelativePath(filepath.ToSlash(relOS))
			if err != nil {
				return nil
			}
			key := noteLookupKey(rel)
			if _, exists := byKey[key]; exists {
				return nil
			}
			info, err := d.Info()
			if err != nil {
				return nil
			}
			digest, _ := fileSHA256(p)
			byKey[key] = TaskNoteEntry{
				Path:      rel,
				AbsPath:   filepath.ToSlash(p),
				Scope:     filepath.ToSlash(dir),
				Inherited: inherited,
				Bytes:     info.Size(),
				SHA256:    digest,
			}
			return nil
		})
	}

	ownScope := s.ownScopeLocked()
	if err := collectScope(ownScope, false); err != nil {
		return nil, err
	}
	if s.binding.Kind == "fork" && s.binding.Source != nil {
		cur := s.binding.Source
		visited := make(map[string]struct{})
		for cur != nil {
			dirKey := ScopeDirectory(*cur)
			if _, seen := visited[dirKey]; seen {
				break
			}
			visited[dirKey] = struct{}{}
			if err := collectScope(*cur, true); err != nil {
				return nil, err
			}
			if cur.Scope == "" {
				break
			}
			m, err := ReadTaskNotesManifest(dirKey)
			if err != nil || m == nil {
				rootScope := TaskNotesScope{Root: cur.Root, Scope: ""}
				cur = &rootScope
				continue
			}
			cur = m.Source
		}
	}

	out := make([]TaskNoteEntry, 0, len(byKey))
	for _, item := range byKey {
		out = append(out, item)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
	return out, nil
}

func (s *TaskNotesStore) Search(query string, limit int) ([]TaskNoteSearchMatch, error) {
	query = strings.TrimSpace(query)
	if query == "" {
		return nil, fmt.Errorf("missing required field: query")
	}
	if limit <= 0 {
		limit = defaultTaskNotesSearchLimit
	}
	if limit > maxTaskNotesSearchLimit {
		limit = maxTaskNotesSearchLimit
	}

	s.mu.RLock()
	entries, err := s.listLocked()
	s.mu.RUnlock()
	if err != nil {
		return nil, err
	}

	lowerQuery := strings.ToLower(query)
	terms := strings.Fields(lowerQuery)
	matches := make([]TaskNoteSearchMatch, 0, len(entries))

	for _, entry := range entries {
		raw, err := os.ReadFile(filepath.FromSlash(entry.AbsPath))
		if err != nil {
			continue
		}
		body := string(raw)
		score := scoreTaskNoteText(lowerQuery, terms, entry.Path, body)
		if score <= 0 {
			continue
		}
		lineNum, snippet := extractTaskNoteSnippet(body, lowerQuery, terms, maxTaskNotesSnippetChars)
		matches = append(matches, TaskNoteSearchMatch{
			Path:      entry.Path,
			AbsPath:   entry.AbsPath,
			Scope:     entry.Scope,
			Inherited: entry.Inherited,
			Score:     score,
			Line:      lineNum,
			Snippet:   snippet,
		})
	}

	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Score != matches[j].Score {
			return matches[i].Score > matches[j].Score
		}
		return matches[i].Path < matches[j].Path
	})
	if len(matches) > limit {
		matches = matches[:limit]
	}
	return matches, nil
}

func scoreTaskNoteText(lowerQuery string, terms []string, relPath, body string) int {
	lPath := strings.ToLower(relPath)
	lBody := strings.ToLower(body)
	score := 0
	if strings.Contains(lPath, lowerQuery) {
		score += 8
	}
	if strings.Contains(lBody, lowerQuery) {
		score += 6
	}
	for _, term := range terms {
		if strings.Contains(lPath, term) {
			score += 3
		}
		if cnt := strings.Count(lBody, term); cnt > 0 {
			if cnt > 5 {
				cnt = 5
			}
			score += cnt
		}
	}
	return score
}

func extractTaskNoteSnippet(body, lowerQuery string, terms []string, maxChars int) (int, string) {
	lines := strings.Split(body, "\n")
	bestLine := ""
	bestIdx := 1
	for idx, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		lowerLine := strings.ToLower(trimmed)
		if strings.Contains(lowerLine, lowerQuery) {
			bestLine = trimmed
			bestIdx = idx + 1
			break
		}
		if bestLine == "" {
			for _, term := range terms {
				if strings.Contains(lowerLine, term) {
					bestLine = trimmed
					bestIdx = idx + 1
					break
				}
			}
		}
	}
	if bestLine == "" {
		bestLine = strings.TrimSpace(body)
	}
	if len(bestLine) > maxChars {
		return bestIdx, bestLine[:maxChars-3] + "..."
	}
	return bestIdx, bestLine
}

var (
	armedTaskNotes   atomic.Pointer[TaskNotesStore]
	taskNotesGate    sync.Once
	taskNotesEngOnce sync.Once
	activeTaskNotes  *taskNotesEngine
)

type taskNotesEngine struct{}

func (*taskNotesEngine) Caps() []abi.Capability { return nil }
func (*taskNotesEngine) WeightBearing() bool    { return false }

func (e *taskNotesEngine) Complete(ctx context.Context, c *abi.ToolCall) (*abi.Result, error) {
	body, m := decodeCallArgs(ctx, c.Args)
	st := armedTaskNotes.Load()
	if st == nil {
		out, _ := json.Marshal(map[string]any{"error": "task_notes tool is unarmed"})
		return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
	}
	if c.Tool != ToolTaskNotes {
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("unknown task_notes tool %q", c.Tool)})
		return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
	}

	op, _ := m["op"].(string)
	op = strings.ToLower(strings.TrimSpace(op))
	switch op {
	case "read":
		notePath, _ := m["path"].(string)
		offset := intArg(m, "offset", 1)
		limit := intArg(m, "limit", defaultTaskNotesReadLimit)
		res, err := st.Read(strings.TrimSpace(notePath), offset, limit)
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
		}
		out, _ := json.Marshal(res)
		return engineResult(ctx, c, body, out, false, EngineTaskNotes), nil

	case "write":
		notePath, _ := m["path"].(string)
		content, _ := m["content"].(string)
		res, err := st.Write(strings.TrimSpace(notePath), content)
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
		}
		out, _ := json.Marshal(res)
		return engineResult(ctx, c, body, out, false, EngineTaskNotes), nil

	case "append":
		notePath, _ := m["path"].(string)
		content, _ := m["content"].(string)
		res, err := st.Append(strings.TrimSpace(notePath), content)
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
		}
		out, _ := json.Marshal(res)
		return engineResult(ctx, c, body, out, false, EngineTaskNotes), nil

	case "list":
		notes, err := st.List()
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
		}
		out, _ := json.Marshal(map[string]any{
			"scope": filepath.ToSlash(st.Directory()),
			"notes": notes,
			"count": len(notes),
		})
		return engineResult(ctx, c, body, out, false, EngineTaskNotes), nil

	case "search":
		query, _ := m["query"].(string)
		limit := intArg(m, "limit", defaultTaskNotesSearchLimit)
		matches, err := st.Search(query, limit)
		if err != nil {
			out, _ := json.Marshal(map[string]any{"error": err.Error()})
			return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
		}
		out, _ := json.Marshal(map[string]any{
			"query":   strings.TrimSpace(query),
			"matches": matches,
			"count":   len(matches),
		})
		return engineResult(ctx, c, body, out, false, EngineTaskNotes), nil

	default:
		out, _ := json.Marshal(map[string]any{"error": fmt.Sprintf("unsupported task_notes op %q (allowed: read, write, append, list, search)", op)})
		return engineResult(ctx, c, body, out, true, EngineTaskNotes), nil
	}
}

type taskNotesToolGate struct{}

func (taskNotesToolGate) Caps() []abi.Capability { return nil }

func (taskNotesToolGate) Adjudicate(_ context.Context, c *abi.ToolCall) abi.Verdict {
	if armedTaskNotes.Load() == nil {
		return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameTaskNotes}
	}
	if c.Tool == ToolTaskNotes {
		c.Engine = EngineTaskNotes
		return abi.Verdict{Kind: abi.VerdictAllow, By: RungNameTaskNotes}
	}
	return abi.Verdict{Kind: abi.VerdictDefer, By: RungNameTaskNotes}
}

func ArmTaskNotesTools(cfg TaskNotesStoreConfig) ([]ToolDef, error) {
	st, err := NewTaskNotesStore(cfg)
	if err != nil {
		return nil, err
	}
	return ArmTaskNotesStore(st), nil
}

func ArmTaskNotesStore(st *TaskNotesStore) []ToolDef {
	armedTaskNotes.Store(st)
	taskNotesEngOnce.Do(func() {
		activeTaskNotes = &taskNotesEngine{}
		abi.RegisterEngine(EngineTaskNotes, activeTaskNotes)
	})
	taskNotesGate.Do(func() {
		abi.RegisterAdjudicator(taskNotesToolRank, taskNotesToolGate{})
	})
	return TaskNotesToolCatalog()
}

func DisarmTaskNotesTools() {
	armedTaskNotes.Store(nil)
}

func GetActiveTaskNotesStore() *TaskNotesStore {
	return armedTaskNotes.Load()
}

func TaskNotesToolCatalog() []ToolDef {
	if armedTaskNotes.Load() == nil {
		return nil
	}
	return []ToolDef{
		{
			Type: "function",
			Function: ToolDefFunction{
				Name: ToolTaskNotes,
				Description: "Read, write, append, list, and search durable task notes shared across Git worktrees " +
					"with Copy-on-First-Edit isolation for forked sessions.",
				Parameters: rawSchema(`{
  "type": "object",
  "properties": {
    "op": {"type": "string", "enum": ["read", "write", "append", "list", "search"], "description": "Operation to perform"},
    "path": {"type": "string", "description": "Relative note path (required for read, write, append)"},
    "content": {"type": "string", "description": "Note content (required for write and append)"},
    "query": {"type": "string", "description": "Search query (required for search)"},
    "offset": {"type": "integer", "description": "1-based starting line offset for read"},
    "limit": {"type": "integer", "description": "Maximum lines (read) or matches (search)"}
  },
  "required": ["op"]
}`),
			},
		},
	}
}

func taskNotesToolAllow() []string {
	if armedTaskNotes.Load() == nil {
		return nil
	}
	return []string{ToolTaskNotes}
}

func taskNotesToolMeta(tool string) (map[string]string, bool) {
	if armedTaskNotes.Load() == nil || tool != ToolTaskNotes {
		return nil, false
	}
	return map[string]string{
		"readOnlyHint":   "false",
		"idempotentHint": "false",
		"destructive":    "false",
		"consistency":    "BEST_EFFORT",
	}, true
}

type TrackedTaskNote struct {
	Path       string
	AbsPath    string
	Kind       string
	Proof      NoteProofKind
	EntryID    string
	UpdatedAt  string
	InRetained bool
	Order      int
}

type TaskNotesProvenance struct {
	PrimaryNotePath string
	Written         []TrackedTaskNote
	Read            []TrackedTaskNote
}

func ExtractTaskNoteProvenance(messages []Message, protectStart int) TaskNotesProvenance {
	if protectStart < 0 {
		protectStart = 0
	}
	type pendingCall struct {
		op         string
		relPath    string
		entryID    string
		inRetained bool
		order      int
	}
	calls := make(map[string]pendingCall)
	tracked := make(map[string]*TrackedTaskNote)
	order := 0

	applyEvent := func(op, relPath, absPath, entryID string, inRetained, fullRead bool) {
		key := noteLookupKey(relPath)
		prev := tracked[key]
		order++
		switch op {
		case "write":
			proof := NoteProofCompacted
			if inRetained {
				proof = NoteProofFull
			}
			tracked[key] = &TrackedTaskNote{
				Path:       relPath,
				AbsPath:    absPath,
				Kind:       "written",
				Proof:      proof,
				EntryID:    entryID,
				InRetained: inRetained,
				Order:      order,
			}
		case "append":
			proof := NoteProofCompacted
			updatedAt := ""
			if inRetained {
				if prev != nil && prev.Kind == "written" && prev.Proof == NoteProofFull {
					proof = NoteProofFull
					updatedAt = entryID
					entryID = prev.EntryID
				} else {
					proof = NoteProofPartial
				}
			}
			if absPath == "" && prev != nil {
				absPath = prev.AbsPath
			}
			tracked[key] = &TrackedTaskNote{
				Path:       relPath,
				AbsPath:    absPath,
				Kind:       "written",
				Proof:      proof,
				EntryID:    entryID,
				UpdatedAt:  updatedAt,
				InRetained: inRetained,
				Order:      order,
			}
		case "effect-only":
			if prev == nil || prev.Kind != "written" {
				tracked[key] = &TrackedTaskNote{
					Path:       relPath,
					AbsPath:    absPath,
					Kind:       "written",
					Proof:      NoteProofEffectOnly,
					EntryID:    entryID,
					InRetained: false,
					Order:      order,
				}
			}
		case "read":
			if prev != nil && prev.Kind == "written" {
				if absPath != "" {
					prev.AbsPath = absPath
				}
				if inRetained && fullRead && prev.Proof != NoteProofFull {
					prev.Proof = NoteProofFullRead
					prev.EntryID = entryID
					prev.InRetained = true
				}
				return
			}
			tracked[key] = &TrackedTaskNote{
				Path:       relPath,
				AbsPath:    absPath,
				Kind:       "read",
				EntryID:    entryID,
				InRetained: inRetained,
				Order:      order,
			}
		}
	}

	for i, msg := range messages {
		inRetained := i >= protectStart
		for _, tc := range msg.ToolCalls {
			if tc.Function.Name != ToolTaskNotes {
				continue
			}
			var args struct {
				Op   string `json:"op"`
				Path string `json:"path"`
			}
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &args); err != nil {
				continue
			}
			op := strings.ToLower(strings.TrimSpace(args.Op))
			if op != "read" && op != "write" && op != "append" {
				continue
			}
			rel, err := NormalizeNoteRelativePath(strings.TrimSpace(args.Path))
			if err != nil {
				continue
			}
			calls[tc.ID] = pendingCall{
				op:         op,
				relPath:    rel,
				entryID:    tc.ID,
				inRetained: inRetained,
				order:      i,
			}
		}
		if isMessageToolResult(msg) && msg.ToolCallID != "" {
			pc, ok := calls[msg.ToolCallID]
			if !ok {
				continue
			}
			delete(calls, msg.ToolCallID)
			if msg.ToolResultIsError {
				continue
			}
			var resMeta struct {
				Path      string `json:"path"`
				AbsPath   string `json:"abs_path"`
				Truncated bool   `json:"truncated"`
				Offset    int    `json:"offset"`
				FullRead  bool   `json:"full_read"`
			}
			_ = json.Unmarshal([]byte(msg.Content), &resMeta)
			fullRead := pc.op == "read" && (resMeta.FullRead || (!resMeta.Truncated && resMeta.Offset <= 1))
			applyEvent(pc.op, pc.relPath, resMeta.AbsPath, pc.entryID, pc.inRetained && inRetained, fullRead)
		}
	}

	if st := armedTaskNotes.Load(); st != nil {
		for _, touch := range st.Touches() {
			switch touch.Op {
			case "write", "append", "adopt":
				applyEvent("effect-only", touch.RelPath, filepath.ToSlash(touch.AbsPath), touch.EntryID, false, false)
			case "read":
				if _, exists := tracked[noteLookupKey(touch.RelPath)]; !exists {
					applyEvent("read", touch.RelPath, filepath.ToSlash(touch.AbsPath), touch.EntryID, false, false)
				}
			}
		}
	}

	var written, readOnly []TrackedTaskNote
	for _, note := range tracked {
		if note.Kind == "written" {
			written = append(written, *note)
		} else {
			readOnly = append(readOnly, *note)
		}
	}
	sort.Slice(written, func(i, j int) bool { return written[i].Order > written[j].Order })
	sort.Slice(readOnly, func(i, j int) bool { return readOnly[i].Order > readOnly[j].Order })
	if len(written) > maxWrittenProvenanceNotes {
		written = written[:maxWrittenProvenanceNotes]
	}
	if len(readOnly) > maxReadProvenanceNotes {
		readOnly = readOnly[:maxReadProvenanceNotes]
	}

	var primary string
	if len(written) > 0 {
		primary = written[0].Path
	}
	return TaskNotesProvenance{
		PrimaryNotePath: primary,
		Written:         written,
		Read:            readOnly,
	}
}

func RenderTaskNotesProvenance(prov TaskNotesProvenance, maxChars int) string {
	if len(prov.Written) == 0 && len(prov.Read) == 0 {
		return ""
	}
	if maxChars <= 0 {
		maxChars = MaxNotesSectionChars
	}

	const header = "Task notes in this session:"
	lines := make([]string, 0, len(prov.Written)+len(prov.Read))
	for i, note := range prov.Written {
		lines = append(lines, formatWrittenProvenanceLine(note, i == 0))
	}
	for _, note := range prov.Read {
		lines = append(lines, formatReadProvenanceLine(note))
	}
	action := formatProvenanceAction(prov)

	selected := make([]string, 0, len(lines))
	for _, line := range lines {
		candidate := strings.Join(append(append([]string{header}, selected...), line, action), "\n")
		if len(candidate) <= maxChars {
			selected = append(selected, line)
		}
	}
	if len(selected) == 0 {
		fallback := header + "\n" + lines[0] + "\n" + action
		if len(fallback) > maxChars {
			if maxChars <= 3 {
				return fallback[:maxChars]
			}
			return fallback[:maxChars-3] + "..."
		}
		return fallback
	}
	return strings.Join(append(append([]string{header}, selected...), action), "\n")
}

func formatWrittenProvenanceLine(note TrackedTaskNote, isPrimary bool) string {
	label := note.Path
	if note.AbsPath != "" && note.AbsPath != note.Path {
		label = fmt.Sprintf("%s (%s)", note.Path, note.AbsPath)
	}
	prefix := "- Active note (written):"
	if !isPrimary {
		prefix = "- Earlier note (written):"
	}
	switch note.Proof {
	case NoteProofFull:
		updated := ""
		if note.UpdatedAt != "" {
			updated = fmt.Sprintf(", updated at entry %s", note.UpdatedAt)
		}
		return fmt.Sprintf("%s %s [latest full write is in the retained tail above at entry %s%s]", prefix, label, note.EntryID, updated)
	case NoteProofFullRead:
		return fmt.Sprintf("%s %s [full note is in the retained tail above at entry %s]", prefix, label, note.EntryID)
	case NoteProofPartial:
		if isPrimary {
			return fmt.Sprintf("%s %s [only partial edits are in the retained tail above at entry %s — read full note now]", prefix, label, note.EntryID)
		}
		return fmt.Sprintf("%s %s [only partial edits are in the retained tail above at entry %s — read full note only if still relevant]", prefix, label, note.EntryID)
	case NoteProofEffectOnly:
		if isPrimary {
			return fmt.Sprintf("%s %s [verified effect at entry %s; full content is not retained — read this note now]", prefix, label, note.EntryID)
		}
		return fmt.Sprintf("%s %s [verified effect at entry %s; full content is not in window — read only if still relevant]", prefix, label, note.EntryID)
	default:
		if isPrimary {
			return fmt.Sprintf("%s %s [compacted before retained tail — read this note now]", prefix, label)
		}
		return fmt.Sprintf("%s %s [compacted before retained tail; not in window — read only if still relevant]", prefix, label)
	}
}

func formatReadProvenanceLine(note TrackedTaskNote) string {
	label := note.Path
	if note.AbsPath != "" && note.AbsPath != note.Path {
		label = fmt.Sprintf("%s (%s)", note.Path, note.AbsPath)
	}
	if note.InRetained {
		return fmt.Sprintf("- Referenced note (read): %s [read in the retained tail above at entry %s]", label, note.EntryID)
	}
	return fmt.Sprintf("- Referenced note (read): %s [compacted before retained tail]", label)
}

func formatProvenanceAction(prov TaskNotesProvenance) string {
	if len(prov.Written) == 0 {
		return "Read the referenced note again if its context is still needed, and keep one current-state note for this task."
	}
	primary := prov.Written[0]
	switch primary.Proof {
	case NoteProofFullRead:
		return fmt.Sprintf("Use the retained text of %s and keep that note current as work progresses.", primary.Path)
	case NoteProofFull:
		return fmt.Sprintf("Your latest full write to %s is already visible above at entry %s; do not rewrite it unless new findings require it.", primary.Path, primary.EntryID)
	default:
		return fmt.Sprintf("Read %s (task_notes read) before continuing to restore the saved goal, progress, decisions, and next steps, then keep that note current as work progresses.", primary.Path)
	}
}

func buildRolloverNotesSection(messages []Message, protectStart int) string {
	prov := ExtractTaskNoteProvenance(messages, protectStart)
	return RenderTaskNotesProvenance(prov, MaxNotesSectionChars)
}
